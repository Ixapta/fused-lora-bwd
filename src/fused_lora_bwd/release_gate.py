"""Offline release audit: the recorded L4 ledger, README.md, the package files and a GPU receipt.

Faults are (ReleaseFault, detail) pairs. A receipt has the fields of RECEIPT_TYPES and is checked
against itself and the tree, which does not prove its origin.
"""

import ast
import re
import runpy
import tomllib
from collections import namedtuple
from enum import StrEnum
from fnmatch import fnmatch
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import quantiles, variance

from fused_lora_bwd.v4_cuda_bridge import EXPECTED_V4_KERNELS, inspect_v4_ptx

ReproMode = StrEnum("ReproMode", {
    "DRY_RUN_PLAN": "dry-run-plan", "LOCAL_GPU": "local-gpu", "MODAL_L4": "modal-l4"})
EvidenceTier = StrEnum("EvidenceTier", "L4_BASELINE_RECORDED WHEEL_VERIFIED")
RegressionVerdict = StrEnum("RegressionVerdict", "PASS FAIL")
ReleaseFault = StrEnum(
    "ReleaseFault",
    "README_TABLE README_RATIO README_SNIPPET README_LINK README_TOKEN MISSING_FILE PACKAGING "
    "MISSING_KERNEL NODE_PACK RECEIPT_SCHEMA RECEIPT_STATISTICS RECEIPT_CLAIM "
    "RECEIPT_SANITIZER RECEIPT_SOURCE_DIGEST RECEIPT_PTX_DIGEST")
_F = ReleaseFault

Measurement = namedtuple("Measurement", "workload arm ms peak_mb")
Ledger = namedtuple("Ledger", "tier environment measurements single_layer checks")
Ratio = namedtuple("Ratio", "speedup vram_percent")
GateReport = namedtuple("GateReport", "verdict tier faults source_sha256 ratios")

WAN, FLUX = "Wan 2.2 14B, 4 blocks", "Flux.1-Dev 12B, 16 blocks"
CANDIDATES = "ixapta_v4", "ixapta_v4_ckpt"
SPEEDUP_TOLERANCE, MIN_RUNS = 0.02, 5
SOURCES = tuple(f"native/cuda/ixapta_lora_v4{end}" for end in (
    ".cu", "_common.cuh", "_gemm.cuh", "_torch_ext.inl")) + ("native/build_v4_kernels.sh",)
NODE_FILE = "comfyui_nodes/fused_lora_bwd_nodes.py"
NODES = "IxiLoRABwdModelPatcher", "IxiLoRABwdTrainStep", "IxiLoRABwdExportSafetensors"
REQUIRED = (*SOURCES, NODE_FILE, "comfyui_nodes/__init__.py", "LICENSE", "setup.py",
            "pyproject.toml", "README.md", "src/fused_lora_bwd/__init__.py")
RECEIPT_TYPES = {
    "tier": str, "gpu_model": str, "run_count": int, "flux_speedups_vs_bf16_compile": list,
    "variance": float, "iqr": float, "sanitizer_errors": int, "source_sha256": dict,
    "ptx": str, "ptx_sha256": dict}
# SHA-256 prefixes of AI vendor and model names, which this file must not contain either.
FORBIDDEN_WORDS = frozenset("""
    053ea480 1c33f1f4 2bf548d8 3fb22a55 53ddd800 57de4cf4 5a5110eb 5d724362 60965168 6749675d
    67f2d225 6f7ac182 6fcba5d9 72e8088a 756ec6d4 7d3194f7 92051019 a93236bf add92b9c b5d641b4
    bbdefa29 c70eca6b c857d09d c9750423 c9ad8f2c e12ce828 e4f9c522 fc5a1047""".split())


def l4_baseline_ledger():
    """The raw numbers of the single_layer shapes are not in this repository, so none are here."""
    rows = {
        WAN: (("ixapta_v4", 431.76, 2258.1), ("ixapta_v4_ckpt", 597.86, 1537.5),
              ("bnb_nf4", 560.83, 3719.8), ("bnb_nf4_ckpt", 781.02, 1844.6),
              ("bf16_compile", 454.88, 4532.0)),
        FLUX: (("ixapta_v4", 909.67, 4631.6), ("ixapta_v4_ckpt", 1255.61, 2225.2),
               ("bnb_nf4", 1211.68, 9021.6), ("bnb_nf4_ckpt", 1669.63, 2201.0),
               ("bf16_compile", 961.32, 10122.3))}
    return Ledger(
        EvidenceTier.L4_BASELINE_RECORDED,
        (("gpu", "NVIDIA L4"), ("arch", "sm_89"), ("tdp_watts", 72), ("cuda", "12.6"),
         ("torch", "2.6"), ("bitsandbytes", "0.51.0"), ("peft", "0.22.0")),
        tuple(Measurement(name, *row) for name, arms in rows.items() for row in arms),
        ("qkv_4k_r16", "qkv_4k_r32", "qkv_4k_r64", "ffn_up_4k_r32", "ffn_dn_4k_r32",
         "qkv_16k_r32", "ffn_up_16k_r32"),
        (("min_cos_sim_linear_qkv", 0.99994), ("min_cos_sim_ffn", 0.99981),
         ("adamw_10_step_max_rel_loss_diff", 0.001914), ("sanitizer_tools_clean", 4),
         ("sanitizer_errors", 0), ("ptxas_kernels", 15), ("stack_bytes", 0), ("spill_bytes", 0)))


def compute_pareto_ratios(ledger):
    """ratios[workload][candidate][arm]: how much faster the candidate is, and its extra VRAM."""
    ratios = {}
    for own, other in product(ledger.measurements, repeat=2):
        if own.arm in CANDIDATES and own.workload == other.workload:
            arms = ratios.setdefault(own.workload, {}).setdefault(own.arm, {})
            arms[other.arm] = Ratio(other.ms / own.ms, 100 * (own.peak_mb / other.peak_mb - 1))
    return ratios


def readme_rows(ledger):
    """(workload, arm) to the cells of its README row."""
    ratios = compute_pareto_ratios(ledger)
    return {(m.workload, m.arm): [f"{m.ms:.2f}", f"{m.peak_mb:.1f}"] + [
        cell for name in CANDIDATES for ratio in [ratios[m.workload][name][m.arm]]
        for cell in (f"{ratio.speedup:.2f}x", f"{ratio.vram_percent:+.1f}%")]
        for m in ledger.measurements}


def _found(*checks):
    return [(fault, str(detail)) for failed, fault, detail in checks if failed]


def _syntax_error(code):
    try:
        ast.parse(code)
    except SyntaxError as error:
        return str(error)
    return ""


def verify_readme_consistency(readme_text, repo_root, ledger):
    """Faults of the README. Its ratios must equal the recomputed ones as rounded in print."""
    want, seen, faults, title = readme_rows(ledger), [], [], ""
    for line in readme_text.splitlines():
        if line.startswith("#"):
            title = line.strip("# ")
        if line.startswith("| `"):
            arm, *cells = [cell.strip(" `") for cell in line.strip("| ").split("|")]
            seen.append((title, arm))
            expected = want.get((title, arm), [])
            faults += _found((cells[:2] != expected[:2], _F.README_TABLE, f"{title}: {line}"),
                             (cells[2:] != expected[2:], _F.README_RATIO, f"{title}: {line}"))
    printed = {cell for cells in want.values() for cell in cells[2:]}
    ratios = re.findall(r"[-+\u2212]?\d+(?:\.\d+)?\s?(?:[x\u00d7](?!\w)|%)", readme_text)
    snippets = re.findall(r"^```py\w*[^\n]*\n(.*?)(?:^```|\Z)", readme_text, re.M | re.S | re.I)
    faults += _found(
        (sorted(seen) != sorted(want), _F.README_TABLE, "want each arm once"),
        *((ratio not in printed, _F.README_RATIO, f"{ratio} is unknown") for ratio in ratios),
        (not snippets, _F.README_SNIPPET, "no Python example"),
        *((error, _F.README_SNIPPET, error) for error in map(_syntax_error, snippets)))

    root = Path(repo_root).resolve()
    links = re.findall(
        r"\]\(\s*<?([^)\s>]+)|^\s*\[[^\]]+\]:\s*<?([^\s>]+)", readme_text, re.M)
    for link in map("".join, links):
        target = (root / link.split("#")[0]).resolve()
        inside = target.exists() and target.is_relative_to(root)
        remote = re.match(r"[a-z][a-z0-9+.-]*:", link, re.I)
        faults += _found((not inside and not remote, _F.README_LINK, link))
    words = sorted({*re.findall(r"[a-z]+", readme_text.lower())})
    return (*faults, *_found(*(
        (sha256(word.encode()).hexdigest()[:8] in FORBIDDEN_WORDS, _F.README_TOKEN, word)
        for word in words)))


def source_digests(repo_root):
    return {name: sha256(Path(repo_root, name).read_bytes()).hexdigest() for name in SOURCES}


def _kernel_entries(root):
    text = "".join((root / name).read_text() for name in SOURCES[:3])
    names = {*re.findall(r"^__global__ (?:__launch_bounds__\(.*?\) )?void (\w+)\(", text, re.M)}
    for name, *flags in re.findall(r"^IXAPTA_EMIT\((\w+), (\w+), (\w+)\)", text, re.M):
        if name in names:
            values = [{"false": "0", "true": "1"}.get(flag, flag) for flag in flags]
            names = names - {name} | {f"{name}<{value}>" for value in values}
    return names


def _check_package(root):
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    init, notice, setup, exported = ((root / name).read_text() for name in (
        "src/fused_lora_bwd/__init__.py", "LICENSE", "setup.py",
        "comfyui_nodes/__init__.py"))
    shipped = re.findall(r'"([\w./*]+)"', setup)
    pack = runpy.run_path(str(root / NODE_FILE))
    classes = pack.get("NODE_CLASS_MAPPINGS", {})
    same = {*NODES} == {*classes} == {*pack.get("NODE_DISPLAY_NAME_MAPPINGS", {})}
    return _found(
        (f'__version__ = "{project["version"]}"' not in init, _F.PACKAGING, "versions differ"),
        (not notice.startswith(f"{project['license']} License"), _F.PACKAGING, "wrong LICENSE"),
        *((not any(fnmatch(name.removeprefix("native/"), pattern) for pattern in shipped),
           _F.PACKAGING, f"not shipped: {name}") for name in SOURCES),
        *((True, _F.MISSING_KERNEL, name)
          for name in sorted({*EXPECTED_V4_KERNELS} ^ _kernel_entries(root))),
        (not same, _F.NODE_PACK, f"registers {sorted(classes)}"),
        *((not callable(getattr(node, getattr(node, "FUNCTION", ""), None)), _F.NODE_PACK,
           name) for name, node in classes.items()),
        ("import NODE_CLASS_MAPPINGS, NODE_DISPLAY" not in exported, _F.NODE_PACK,
         "mappings not exported"))


def _check_receipt(receipt, root, ledger):
    if type(receipt) is not dict:
        return [(_F.RECEIPT_SCHEMA, "want a JSON object")]
    if {name: type(value) for name, value in receipt.items()} != RECEIPT_TYPES:
        return [(_F.RECEIPT_SCHEMA, f"want {RECEIPT_TYPES}")]
    samples = receipt["flux_speedups_vs_bf16_compile"]
    if not all(type(sample) is float and 0 < sample < 100 for sample in samples):
        return [(_F.RECEIPT_SCHEMA, "speedups must be floats in (0, 100)")]
    if not MIN_RUNS <= len(samples) == receipt["run_count"]:
        return [(_F.RECEIPT_STATISTICS, f"want run_count >= {MIN_RUNS} speedups")]
    low, middle, high = quantiles(samples, method="inclusive")
    claim = compute_pareto_ratios(ledger)[FLUX]["ixapta_v4"]["bf16_compile"].speedup
    actual, ptx_faults = inspect_v4_ptx(receipt["ptx"])
    return _found(
        (receipt["tier"] != EvidenceTier.WHEEL_VERIFIED, _F.RECEIPT_SCHEMA, "wrong tier"),
        (receipt["gpu_model"] != dict(ledger.environment)["gpu"], _F.RECEIPT_SCHEMA, "wrong GPU"),
        *((not abs(receipt[name] - value) <= 1e-9, _F.RECEIPT_STATISTICS, f"{name} is {value}")
          for name, value in (("variance", variance(samples)), ("iqr", high - low))),
        (not abs(middle - claim) <= SPEEDUP_TOLERANCE, _F.RECEIPT_CLAIM,
         f"median {middle}, published {claim:.2f}"),
        (low <= 1, _F.RECEIPT_CLAIM, f"lower quartile {low} shows no speedup"),
        (receipt["sanitizer_errors"] != 0, _F.RECEIPT_SANITIZER, receipt["sanitizer_errors"]),
        (receipt["source_sha256"] != source_digests(root), _F.RECEIPT_SOURCE_DIGEST,
         "built from other sources"),
        *((True, _F.MISSING_KERNEL, fault) for fault in ptx_faults),
        (receipt["ptx_sha256"] != dict(actual), _F.RECEIPT_PTX_DIGEST, "differs from the PTX"))


def run_release_regression_gate(repo_root, receipt=None):
    """Audit a checkout. This executes its node pack module."""
    root, ledger = Path(repo_root), l4_baseline_ledger()
    ratios, tier = compute_pareto_ratios(ledger), ledger.tier
    missing = tuple((_F.MISSING_FILE, name) for name in REQUIRED if not (root / name).is_file())
    if missing:
        return GateReport(RegressionVerdict.FAIL, tier, missing, {}, ratios)
    faults = [*_check_package(root)]
    faults += verify_readme_consistency((root / "README.md").read_text(), root, ledger)
    if receipt is not None:
        rejected = _check_receipt(receipt, root, ledger)
        tier = tier if rejected else EvidenceTier.WHEEL_VERIFIED
        faults += rejected
    verdict = RegressionVerdict.FAIL if faults else RegressionVerdict.PASS
    return GateReport(verdict, tier, tuple(faults), source_digests(root), ratios)
