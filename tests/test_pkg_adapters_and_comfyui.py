"""Checks on stand-ins. Real PyTorch, ComfyUI and GPU runs need another environment."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import fused_lora_bwd as package
import fused_lora_bwd.dit_lora_adapters as lora
from fused_lora_bwd.dit_lora_fixtures import DitFamily, Rejection

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(7)


class Module(SimpleNamespace):
    def named_children(self):
        return [(k, m) for k, m in vars(self).items() if isinstance(m, (Module, lora._Slot))]


class RMSNorm(Module):
    pass


class Quantized(np.ndarray):
    pass


def linear(k, n):
    weight = np.float32(RNG.normal(0, k**-0.5, (n, k)))
    return Module(in_features=k, out_features=n, bias=None, weight=weight)


def make_dit():
    norm = RMSNorm(weight=np.float32(RNG.uniform(0.5, 2, 128)), eps=1e-6)
    peft = Module(base_layer=linear(128, 128), lora_B={"x": Module(weight=np.zeros(2))})
    packed = linear(128, 128)  # as bitsandbytes stores it: code 0 is -1
    packed.weight = np.zeros((8192, 1), "u1").view(Quantized)
    packed.weight.quant_state = SimpleNamespace(
        quant_type="nf4", blocksize=64, absmax=np.full(256, 0.1, "f4"), state2=None)
    attn = Module(q=peft, k=packed, v=linear(128, 128))
    ffn = Module(**{"0": linear(128, 256), "1": Module(approximate="tanh"), "2": linear(256, 128)})
    block = Module(norm1=norm, self_attn=attn, norm2=norm, ffn=ffn)
    return Module(blocks=Module(**{"0": block}), head=linear(128, 20))


def rejects(code, call, *args, **options):
    with pytest.raises(Rejection) as caught:
        call(*args, **options)
    assert caught.value.code is code


def child(cwd, path, *args):
    return subprocess.run([sys.executable, "-B", *args], cwd=cwd, env={"PYTHONPATH": path},
                          capture_output=True, text=True, timeout=10)


def write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def exercise_nodes(pack, folder):
    names = ["IxiLoRABwdModelPatcher", "IxiLoRABwdTrainStep", "IxiLoRABwdExportSafetensors"]
    assert [*pack.NODE_CLASS_MAPPINGS] == [*pack.NODE_DISPLAY_NAME_MAPPINGS] == names
    patcher, step, export = nodes = [node() for node in pack.NODE_CLASS_MAPPINGS.values()]
    for node in nodes:
        code = getattr(node, node.FUNCTION).__code__
        assert ("self", *node.INPUT_TYPES()["required"]) == code.co_varnames[:code.co_argcount]
        assert type(node.RETURN_TYPES) is tuple

    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=make_dit()))
    same, handle = patcher.patch_model(model, 4, 8.0, "numpy_reference")
    assert same is model and handle.model is model.model.diffusion_model

    torch, export.directory = MagicMock(), folder
    step.torch = torch
    latent, factor, net = MagicMock(), MagicMock(grad=4.0), torch.net
    net.modules.return_value, net.named_buffers.return_value = [net], [("scale", latent)]
    patch, batch = SimpleNamespace(model=net, parameters=lambda: [factor]), {"samples": latent}
    assert step.train_step(patch, batch, batch, 500.0, [[latent, {}]], 0.25)[0] is patch
    order = r"inference_mode\(False\).*net\(.*mean\(\)\.backward\(\).*inference_mode\(\)\.__exit__"
    assert re.search(order, str(torch.mock_calls), re.DOTALL)
    clone = latent.to().clone()  # not an inference tensor
    assert net.call_args.args[::2] == (clone, clone) and net.scale is latent.clone()
    factor.__isub__.assert_called_once_with(1.0)

    path, = export.export(handle, "../lora", "ai_toolkit")
    assert Path(path) == Path(folder, "lora.safetensors") and Path(path).is_file()
    return names


def test_every_entry_point_with_witness(tmp_path):
    import comfyui_nodes

    dit, x = make_dit(), np.float32(RNG.normal(size=(2, 3, 128)))
    block, before = vars(dit.blocks)["0"], [*lora._walk(dit)]
    attn, ffn = block.self_attn, vars(block.ffn)
    y = x / np.sqrt((x**2).mean(-1, keepdims=True)) * block.norm1.weight
    dense = [y @ w.T for w in (attn.q.base_layer.weight, np.full((128, 128), -0.1), attn.v.weight)]

    patch, unaligned = lora.patch_dit_lora_training, lora.SkipReason.UNALIGNED_DIM
    rejects(unaligned, patch, dit, unaligned_policy="reject")
    plain = patch(
        dit, 4, 8.0, original_weight_retention=lora.OriginalWeightRetention.RETAIN_FOR_UNPATCH)
    lora.unpatch_dit_lora_training(plain)
    spec = lora.resolve_dit_block_spec(DitFamily.WAN_2_2_14B)
    handle = lora.patch_lora_training(
        dit, 4, 8.0, "fused_dit_blocks", block_spec=spec,
        original_weight_retention=lora.OriginalWeightRetention.RETAIN_FOR_UNPATCH)
    assert {*handle.report.patched_paths} == {*plain.report.patched_paths}
    assert plain.report.skipped == handle.report.skipped == (("head", unaligned),)
    h = block.norm1(x)
    error = np.subtract([attn.q(h), attn.k(h), attn.v(h)], dense)
    assert np.linalg.norm(error) < 0.15 * np.linalg.norm(dense)  # NF4 costs about 0.1
    assert ffn["2"](ffn["1"](ffn["0"](block.norm2(x)))).shape == x.shape
    rejects(lora.Fault.ALREADY_PATCHED, lora.patch_lora_training, dit)
    lora.unpatch_dit_lora_training(handle)
    rejects(lora.Fault.NOT_PATCHED, lora.unpatch_dit_lora_training, handle)
    assert [*lora._walk(dit)] == before  # compares by identity first
    attn.q.lora_B["x"].weight += 1  # a trained adapter must not be lost
    rejects(lora.Fault.ZERO_MATCHES, patch, dit, target_suffixes=["attn.q"])

    for layout, key in zip(lora.AdapterFormat, (
            "transformer.blocks.0.ffn.0.lora_A.weight", "diffusion_model.blocks.0.ffn.0.alpha",
            *["lora_unet_blocks_0_ffn_0.lora_down.weight"] * 2)):
        path = lora.export_lora_safetensors(handle, tmp_path / layout, layout)
        loaded = lora.load_lora_safetensors(path, layout).values()
        for new, old in zip(loaded, handle.factors().values(), strict=True):
            assert [np.array(v).tobytes() for v in new] == [np.array(v).tobytes() for v in old]
        blob = path.read_bytes()
        assert key in json.loads(blob[8:8 + int.from_bytes(blob[:8], "little")])
        path.write_bytes(blob[:-4])
        rejects(lora.Fault.BAD_FILE, lora.load_lora_safetensors, path, layout)

    assert package.dit_lora_adapters is lora and "dit_lora_adapters" in package.__all__
    witness = plain.report, handle.report, exercise_nodes(comfyui_nodes, tmp_path)
    write(tmp_path / "witness.json", json.dumps(witness))


def test_renamed_node_pack_runs_without_torch(tmp_path):
    write(tmp_path / "torch.py", "raise RuntimeError('torch was imported')")
    shutil.copytree(ROOT / "comfyui_nodes", tmp_path / "renamed")
    code = "import renamed, test_pkg_adapters_and_comfyui as t; t.exercise_nodes(renamed, '.')"
    done = child(tmp_path, f"{ROOT}/src:{ROOT}/tests", "-c", code)
    assert done.returncode == 0, done.stderr


def test_setup_license_and_bindings(tmp_path):
    for version in "77.0.1", "76.1":
        write(tmp_path / version / "setuptools.py", f"""import json
__version__ = {version!r}
setup = lambda **options: print(json.dumps(options))""")
    write(tmp_path / "gpu/bin/nvcc")
    write(tmp_path / "gpu/torch/utils/cpp_extension.py", """CUDA_HOME, BuildExtension = "gpu", ""
CUDAExtension = lambda name, sources, **options: [sources, options]""")

    def run(stubs, *options):  # -S hides installed packages
        done = child(tmp_path, stubs, "-S", ROOT / "setup.py", *options)
        return done.stderr if done.returncode else json.loads(done.stdout)

    kernels, native = run("77.0.1"), ROOT / "native"
    patterns, = kernels["package_data"].values()
    shipped = {path for pattern in patterns for path in native.glob(pattern)}
    assert shipped == {*(native / "cuda").iterdir(), native / "build_v4_kernels.sh"}
    assert "ext_modules" not in kernels

    (sources, options), = run("77.0.1:gpu", "--torch-ext")["ext_modules"]
    assert sources == ["native/cuda/ixapta_lora_v4.cu"]
    included = re.findall(r'#include "(.+)"', (ROOT / sources[0]).read_text())
    assert options["depends"] == [f"native/cuda/{name}" for name in included]
    flags = options["extra_compile_args"]["nvcc"]
    assert {"-DIXAPTA_LORA_V4_TORCH_EXT", "--optimize=3"} < {*flags}
    assert re.findall(r"sm_(\d+)", " ".join(flags)) == ["86", "89", "90", "120"]
    assert "setuptools >= 77" in run("76.1")
    assert "No module named 'torch'" in run("77.0.1", "--torch-ext")

    text = (ROOT / "LICENSE").read_text()
    assert text.startswith("MIT License") and "Ixapta Systems" in text and '"AS IS"' in text
    names = re.findall(r"\tDEF\((\w+)\);", (ROOT / options["depends"][-1]).read_text())
    bridge = (ROOT / "src/fused_lora_bwd/v4_cuda_bridge.py").read_text()
    assert len(names) == 7 and {*names} == {*re.findall(r"ops\.(\w+)\(", bridge)}
