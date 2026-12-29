"""Time LoRA training steps of the v4 engine against bitsandbytes/peft and torch.compile.

README.md shows the modes. A step is one forward and backward pass. Prints sorted JSON. Exit codes:
0 done, 1 hardware or a dependency is absent or the remote run failed, 2 bad usage.
"""

import argparse
import gc
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from statistics import median, quantiles, variance

import fused_lora_bwd.dit_lora_adapters as adapters
import fused_lora_bwd.release_gate as gate
from fused_lora_bwd.dit_lora_fixtures import DitFamily

ROOT = Path(__file__).resolve().parents[1]
WARMUP, REPEATS, HEAD_DIM = 5, 30, 128
ARMS = "bnb_nf4 bnb_nf4_ckpt bf16_compile bf16_compile_ckpt ixapta_v4 ixapta_v4_ckpt".split()
STATISTICS = "median_ms variance_ms2 iqr_ms peak_mb samples_ms".split()
WAN, FFN = 5120, 13824
SHAPES = {"qkv": (WAN, WAN), "ffn_up": (WAN, FFN), "ffn_dn": (FFN, WAN)}
STACKS = {  # width, FFN width, blocks
    gate.WAN: (WAN, FFN, 4), gate.FLUX: (3072, 12288, 16)}
TARGETS = ["q", "k", "v", "o", "ffn.0", "ffn.2", "linear"]
MODAL = {
    "gpu": "L4", "image": "nvidia/cuda:12.6.3-devel-ubuntu24.04", "python": "3.12",
    "timeout_seconds": 7200, "torch_index": "https://download.pytorch.org/whl/cu126",
    "pip": ["torch==2.6.0", "bitsandbytes==0.51.0", "peft==0.22.0", "numpy>=2.0",
            "setuptools>=77", "wheel"],
    "apt": ["ninja-build"],
    "env": {"CC": "gcc", "CXX": "g++", "LDSHARED": "gcc -shared", "LDCXXSHARED": "g++ -shared"},
    "build": "CUDA_HOME=/usr/local/cuda python -m pip install --no-build-isolation "
             "--config-settings=--build-option=--torch-ext .",
    "command": ["python", "benchmarks/repro_vs_bnb_peft.py", "--mode", "local-gpu"]}


def build_matrix():
    cases = []
    for name in gate.l4_baseline_ledger().single_layer:
        kind, tokens, rank = name.rsplit("_", 2)
        d_in, d_out = SHAPES[kind]
        cases.append({"workload": name, "blocks": 0, "d_in": d_in, "d_out": d_out,
                      "tokens": int(tokens[:-1]) * 1024, "rank": int(rank[1:])})
    for name, (width, ffn, blocks) in STACKS.items():
        cases.append({"workload": name, "blocks": blocks, "d_in": width, "d_out": ffn,
                      "tokens": 4096, "rank": 32})
    return cases


def build_plan(mode):
    return {
        "mode": mode, "status": "planned", "warmup": WARMUP, "repeats": REPEATS, "arms": ARMS,
        "matrix": [case | {"results": {arm: dict.fromkeys(STATISTICS) for arm in ARMS}}
                   for case in build_matrix()],
        "modal": dict(MODAL), "source_sha256": gate.source_digests(ROOT),
        "note": "Only the widths follow the ledger, so absolute times need not equal it."}


def summarize(samples, peak_bytes):
    q1, _, q3 = quantiles(samples, method="inclusive")
    return dict(zip(STATISTICS, (
        median(samples), variance(samples), q3 - q1, peak_bytes / 2**20, samples), strict=True))


def _build_model(torch, case, arm):
    nn, functional = torch.nn, torch.nn.functional
    dense = arm.startswith("bf16")

    def linear(k, n):
        if dense:
            return nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
        return importlib.import_module("bitsandbytes").nn.Linear4bit(
            k, n, bias=False, compute_dtype=torch.bfloat16, compress_statistics=False,
            quant_type="nf4")

    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.q, self.k, self.v, self.o = (linear(width, width) for _ in range(4))

        def forward(self, x):
            q, k, v = (f(x).unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2)
                       for f in (self.q, self.k, self.v))
            return self.o(functional.scaled_dot_product_attention(q, k, v)
                          .transpose(1, 2).flatten(2))

    class Block(nn.Module):  # named as in Wan, so that its fused preset applies
        def __init__(self, width, ffn):
            super().__init__()
            self.norm1, self.norm2 = (nn.RMSNorm(width, eps=1e-6) for _ in range(2))
            self.self_attn = Attention(width)
            self.ffn = nn.Sequential(
                linear(width, ffn), nn.GELU(approximate="tanh"), linear(ffn, width))

        def forward(self, x):
            x = x + self.self_attn(self.norm1(x))
            return x + self.ffn(self.norm2(x))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            if case["blocks"]:
                self.blocks = nn.ModuleList(
                    Block(case["d_in"], case["d_out"]) for _ in range(case["blocks"]))
            else:
                self.linear = linear(case["d_in"], case["d_out"])

        def forward(self, x):
            for block in self.blocks if case["blocks"] else [self.linear]:
                x = (torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
                     if arm.endswith("_ckpt") else block(x))
            return x

    model, rank = Model().requires_grad_(False).to("cuda"), case["rank"]
    if arm.startswith("ixapta"):
        fused = {"scope": adapters.PatchScope.FUSED_DIT_BLOCKS,
                 "block_spec": adapters.resolve_dit_block_spec(DitFamily.WAN_2_2_14B)}
        adapters.patch_dit_lora_training(
            model, rank, float(rank), **fused if case["blocks"] else {},
            backend_mode=adapters.V4BackendMode.CUDA_V4_EXTENSION)
        return model
    peft = importlib.import_module("peft")
    model = peft.inject_adapter_in_model(
        peft.LoraConfig(r=rank, lora_alpha=rank, target_modules=TARGETS), model)
    if dense:
        model.compile()
    return model


def measure(torch, case, arm):
    torch.manual_seed(0)
    model = _build_model(torch, case, arm)
    x = torch.randn(1, case["tokens"], case["d_in"], device="cuda", dtype=torch.bfloat16,
                    requires_grad=True)
    samples = []
    for step in range(WARMUP + REPEATS):
        if step == WARMUP:
            torch.cuda.reset_peak_memory_stats()
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(x)
        y.float().square().mean().backward()
        stop.record()
        torch.cuda.synchronize()
        if step >= WARMUP:
            samples.append(start.elapsed_time(stop))
        model.zero_grad()
        x.grad = None
        del y
    return summarize(samples, torch.cuda.max_memory_allocated())


def _run_local(plan):
    needed = "torch", "bitsandbytes", "peft", "ixapta_lora_v4_ext"
    missing = [name for name in needed if importlib.util.find_spec(name) is None]
    torch = None if missing else importlib.import_module("torch")
    if torch is None or not torch.cuda.is_available():
        return 1, {"mode": plan["mode"], "status": "unavailable",
                   "missing": missing or ["a CUDA GPU"],
                   "fix": f"on a CUDA machine install {MODAL['pip']}, then run: {MODAL['build']}"}
    importlib.import_module("torch.utils.checkpoint")
    for case in plan["matrix"]:
        for arm in ARMS:
            case["results"][arm] = measure(torch, case, arm)
            gc.collect()
            torch.cuda.empty_cache()
    return 0, plan | {"status": "measured", "gpu_model": torch.cuda.get_device_name()}


def _run_modal(plan):
    if importlib.util.find_spec("modal") is None:
        return 1, {"mode": plan["mode"], "status": "unavailable", "missing": ["modal"],
                   "fix": "python -m pip install modal, then: modal setup"}
    modal = importlib.import_module("modal")
    image = (
        modal.Image.from_registry(MODAL["image"], add_python=MODAL["python"])
        .apt_install(*MODAL["apt"]).env(MODAL["env"])
        .pip_install(*MODAL["pip"], extra_index_url=MODAL["torch_index"])
        .add_local_dir(ROOT, "/repo", copy=True, ignore=[".git", ".venv"])
        .workdir("/repo").run_commands(MODAL["build"]))
    with modal.App("ixapta-lora-repro").run() as app:
        job = modal.Sandbox.create(*MODAL["command"], app=app, image=image, gpu=MODAL["gpu"],
                                   timeout=MODAL["timeout_seconds"], workdir="/repo")
        text = job.stdout.read()
        job.wait()
        if job.returncode != 0:
            return 1, {"mode": plan["mode"], "status": "failed", "stderr": job.stderr.read()}
    return 0, json.loads(text) | {"mode": plan["mode"]}


def run_repro_cli(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--mode", type=gate.ReproMode, choices=[*gate.ReproMode], required=True)
    try:
        mode = parser.parse_args(argv).mode
    except SystemExit as stop:  # argparse has printed the reason
        return stop.code
    runners = {gate.ReproMode.LOCAL_GPU: _run_local, gate.ReproMode.MODAL_L4: _run_modal}
    plan = build_plan(mode)
    status, document = runners[mode](plan) if mode in runners else (0, plan)
    print(json.dumps(document, sort_keys=True, indent=1))
    return status


if __name__ == "__main__":
    sys.exit(run_repro_cli(sys.argv[1:]))
