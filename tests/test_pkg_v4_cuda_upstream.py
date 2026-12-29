"""v4 upstream: compile gate, NumPy mirrors, wrappers and fail-closed dispatch."""
import json
import re
import sys

import numpy as np
import pytest

import fused_lora_bwd.v4_cuda_bridge as v4
from fused_lora_bwd.dit_lora_fixtures import NF4_CODEBOOK, Rejection

FAULT = v4.V4Fault
SCRIPT = v4.NATIVE_ROOT / "build_v4_kernels.sh"


def rejects(fault, call, *args):
    with pytest.raises(Rejection) as caught:
        call(*args)
    assert caught.value.code is fault


def test_build_gate_and_script(tmp_path):
    report = v4.run_v4_build_gate(tmp_path)
    assert (report.status, report.faults) == ("passed", ())
    assert dict(report.ptx_sha256).keys() == {*v4.EXPECTED_V4_KERNELS}
    (tmp_path / "witness.json").write_text(json.dumps(report))

    def script(*args):
        return v4.run_tool(SCRIPT, v4.TOOLCHAIN / "nvcc", *args)

    (tmp_path / "again").mkdir()
    done = script("sm_89", tmp_path / "again", "3")
    log, ptx = done.stdout + done.stderr, (tmp_path / "again/ixapta_lora_v4.ptx").read_text()
    assert v4.audit_v4_ptxas_log(log) == (report.usages, ())
    assert v4.inspect_v4_ptx(ptx) == (report.ptx_sha256, ())
    for good in ("h_from", "0 bytes stack", "0 bytes spill stores", "0 bytes spill loads"):
        assert v4.audit_v4_ptxas_log(log.replace(good, "8" + good, 1)).faults
    assert all(v4.inspect_v4_ptx(ptx.replace(opcode, "nop")).faults for opcode in v4.V4_OPCODES)
    # Only the 5 steps of each 256-thread sum may name a full warp.
    assert [len(re.findall(f"shfl.*{mask};", body)) for body in ptx.split(".entry")
            for mask in re.findall(r"mov.u32\s+(%r\d+), -1;", body)] == [5, 5]

    for fault, arch, level, *extra in (
        (FAULT.RANGE_EXCEEDED, "sm_100", "3"), (FAULT.BAD_OPT_LEVEL, "sm_89", "4"),
        (FAULT.FAST_MATH_FORBIDDEN, "sm_89", "3", "--use_fast_math"),
    ):
        assert script(arch, ".", level, *extra).returncode == 2
        rejects(fault, v4.assemble_v4_nvcc_argv, tmp_path, arch, level, v4.TOOLCHAIN, extra)
    assert not re.search(r"-O\d|level=\d", SCRIPT.read_text())
    assert v4.run_v4_build_gate(tmp_path, toolchain=tmp_path).status == "toolchain_absent"


def test_mirrors_are_exact():
    header = v4.V4_SOURCE.with_name("ixapta_lora_v4_common.cuh").read_text()
    assert ", ".join(map(str, v4.STD_TO_PRMT)) in header
    words = re.findall(r"T[LH][01] = (\w+)u", header)
    assert [int(word, 16) for word in words] == [*v4.PRMT_WORDS.flat]
    pairs = np.arange(256, dtype=np.uint8)
    want = np.rint(127 * NF4_CODEBOOK[np.stack([pairs >> 4, pairs & 15], -1)])
    assert (v4.decode_nf4_prmt_lut_np(pairs) == want).all()

    rng = np.random.default_rng(4)
    codes = rng.integers(0, 256, (128, 96), np.uint8)
    bricks = v4.pack_nf4_bricks_np(codes)
    assert bricks.shape == (2, 3, 2048) and (v4.unpack_nf4_bricks_np(bricks) == codes).all()
    rejects(FAULT.BAD_ALIGNMENT, v4.pack_nf4_bricks_np, codes[:63])

    x = np.vstack([np.ones(128), np.zeros(128), rng.normal(size=128)])
    q, scale, total = v4.quantize_x_block64_np(x)
    assert total[0].tolist() == [8128, 8128] and (abs(total) <= 8128).all() and not q[1].any()
    assert abs(q * scale.repeat(64, 1) - x).max() < 0.51 * scale.max()
    rejects(FAULT.BAD_ALIGNMENT, v4.quantize_x_block64_np, x[:, :100])

    halves = np.arange(65536, dtype=np.uint16).view(np.float16)
    halves = halves[(halves >= -128.5) & (halves < 127.5)]
    assert (v4.requant_dy_f16_magic_np(halves, 1) == np.rint(halves)).all()
    for bad in (127.5, -128.75, np.inf, np.nan):
        rejects(FAULT.RANGE_EXCEEDED, v4.requant_dy_f16_magic_np, [bad], 1)


@pytest.mark.parametrize("kind, shapes", [
    (v4.IxiLoRALinear, [(192, 128)]), (v4.IxiRMSNormQKV, [(384, 128)]),
    (v4.IxiRMSNormFFN, [(256, 128), (128, 256)]),
])
def test_reference_gradients_match_differences(kind, shapes):
    """Steps along each gradient, large enough to drown the int8 error."""
    rng = np.random.default_rng(4)
    norm = [rng.uniform(0.5, 1.5, 128)] * (kind is not v4.IxiLoRALinear)
    bases, leaves = [], [rng.normal(size=(40, 128))]
    for n, k in shapes:
        bases.append((rng.integers(0, 256, (n, k // 2), np.uint8), np.full((n, k // 64), 0.07)))
        leaves += rng.normal(size=(k, 4 * kind.SECTIONS)) / 9, rng.normal(size=(n, 4)) / 9

    def run(x, *factors):
        layers = [(*base, a, b) for base, a, b in zip(bases, factors[::2], factors[1::2])]
        *ys, backward = kind(
            *norm, *layers, lora_scale=0.7, mode=v4.V4BackendMode.NUMPY_REFERENCE).forward(x)
        return np.hstack(ys), backward

    y, backward = run(*leaves)
    dy = rng.normal(size=y.shape)
    for i, gradient in enumerate(backward(*np.hsplit(dy, kind.SECTIONS))):
        step = 0.1 * np.linalg.norm(leaves[i]) / np.linalg.norm(gradient) * gradient
        up, down = (run(*leaves[:i], leaves[i] + d, *leaves[i + 1 :])[0] for d in (step, -step))
        assert np.vdot(dy, up - down) / 2 == pytest.approx(np.vdot(gradient, step), rel=0.02)


def test_import_is_torch_free_and_dispatch_fails_closed():
    code = ("import sys, fused_lora_bwd.v4_cuda_bridge as v4\n"
            "assert 'torch' not in sys.modules\n"
            "sys.modules[v4.V4_EXTENSION] = None\n"
            "v4.load_v4_extension(v4.V4BackendMode.CUDA_V4_EXTENSION)")
    done = v4.run_tool("env", "-C", v4.NATIVE_ROOT.parent / "src", sys.executable, "-B", "-c", code)
    assert "Rejection: extension_unavailable" in done.stderr
    assert v4.V4_BUILD_COMMAND in done.stderr
    rejects(FAULT.RANGE_EXCEEDED, v4.load_v4_extension, "cuda")
