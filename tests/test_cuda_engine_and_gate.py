"""Host engine against the reference oracle, and the CUDA kernels through a real offline nvcc build.
No CUDA code runs, and the torch stand-in checks the adapter contract, not real PyTorch."""

import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL, c_void_p
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as Space

import numpy as np
import pytest

import fused_lora_bwd.abi_bridge as ab
import fused_lora_bwd.autograd_adapter as adapter
import fused_lora_bwd.cuda_build_gate as gate
import fused_lora_bwd.dit_lora_fixtures as fx
import fused_lora_bwd.lora_bwd_oracle as oracle

CASES = fx.build_fixture_catalog(7).cases
VALID = [case for case in CASES if case.expected is fx.ExpectedOutcome.VALID]
Config, Status = gate.KernelBuildConfig, ab.Status
DEFAULT, SM_86, NATIVE = Config(), ("sm_86",), gate.NATIVE_ROOT
CONFIGS = (DEFAULT, Config(8, 3, 5, 1, 2), Config(48, 7, 12, 3, 8))
CHANGED = [Config(**change) for change in (
    {"tile_m": 64}, {"tile_n": 8}, {"tile_k": 16}, {"stages": 1}, {"vec_width": 2})]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Two g++ jobs run beside the gate, then two nvcc jobs beside the tests."""
    new = tmp_path_factory.mktemp
    planted = new("san") / "planted.cpp"
    planted.write_text("int main(int n, char**) { int* p = new int[4]; p[n + 3] = 1; delete[] p; }")
    checked = [NATIVE / "tests" / "test_lora_bwd_abi.cpp", *ab.HOST_SOURCES], [planted]
    *macros, level = map(str, vars(DEFAULT).values())
    script = [gate.BUILD_SCRIPT, gate.TOOLCHAIN / "nvcc", *SM_86, new("script"), level, *macros]
    with ThreadPoolExecutor(2) as host, ThreadPoolExecutor(2) as cuda:
        yield Space(
            libraries=[host.submit(ab.build_host_library, new("host"), c) for c in CONFIGS],
            sanitized=[host.submit(ab.compile_host, ab.SANITIZED_FLAGS, sources, new("san") / "run",
                                   Config(opt_level=0)) for sources in checked],
            report=gate.run_build_gate(new("gate")),
            changed=[cuda.submit(gate.build_artifacts, new("macro"), c, SM_86)
                     for c in (*CHANGED, Config(136, 65, 2, 5, 9))],
            script=(script, cuda.submit(output_of, *script)),
        )


@pytest.fixture(scope="module")
def libraries(built):
    return [ab.load_library(job.result()) for job in built.libraries]


@pytest.fixture(scope="module")
def report(built):
    assert built.report.status is gate.GateStatus.PASSED, built.report[:2]
    return built.report


def prepare(lib, case):
    """The layer, then dY, X and H as cells. The oracle's H varies with the BLAS threads."""
    layer = ab.LoraLayer(case.base, case.a, case.b, case.alpha, case.accumulation)
    dy, x = (ab.to_cells(v, layer[-1]) for v in (case.dy, oracle.run_forward(case)[0]))
    return layer, dy, x, ab.run_forward(lib, layer, x).h


def blob(got):
    return [None if v is None else v.tobytes() for v in (got.d_a, got.d_b, got.d_x)]


def digest(lib):
    made = [blob(ab.run_backward(lib, *prepare(lib, case))) for case in VALID]
    return sha256(b"".join(sum(made, []))).hexdigest()


def rejection(call, *args, **kwargs):
    with pytest.raises(fx.Rejection) as caught:
        call(*args, **kwargs)
    return caught.value.code


def output_of(*argv, **env):
    done = subprocess.run(argv, env=os.environ | env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


class Tensor(np.ndarray):
    """Stand-in for a CPU torch.Tensor."""

    detach = lambda self: self
    numpy = lambda self: np.asarray(self)


TORCH = Space(from_numpy=lambda array: array.view(Tensor), autograd=Space(
    Function=type("Function", (), {}), function=Space(once_differentiable=lambda f: f)))


def torch_round_trip(lib, case):
    function, ctx, source = adapter.make_torch_function(TORCH), Space(), case.x_source
    ctx.save_for_backward = lambda *tensors: setattr(ctx, "saved_tensors", tensors)
    x = source.x if source.boundary is None else fx.replay_block_input(source)
    call = adapter.TorchLayerCall(lib, case.base, case.alpha, case.accumulation, source)
    y = function.forward(ctx, *map(TORCH.from_numpy, (x, case.a, case.b)), call)
    d_x, d_a, d_b, last = function.backward(ctx, TORCH.from_numpy(case.dy))
    assert last is None and issubclass(function, TORCH.autograd.Function)
    return y.tobytes(), blob(Space(d_a=d_a, d_b=d_b, d_x=d_x)), ctx.checkpoint.replay_count


def test_native_parity_and_adapters(libraries):
    assert len({(c.x_source.kind, c.accumulation) for c in VALID}) == 8
    for lib, cfg in zip(libraries, CONFIGS):
        assert (lib.layout.tile_m, lib.layout.tile_k) == (cfg.tile_m, cfg.tile_k)
        assert all(any(len(c.dy) % n for c in VALID) for n in (cfg.tile_n, cfg.tile_k))
        for case in VALID:
            layer, dy, x, h = prepare(lib, case)
            got = ab.run_backward(lib, layer, dy, x, h)
            parity = oracle.evaluate_gradient_parity(got, oracle.reference_backward(case))
            assert parity.verdict is oracle.ParityVerdict.PASS, (cfg, case.ordinal, parity)

            y, context = adapter.adapter_forward(lib, layer, case.x_source)
            x32, h32 = (ab.from_cells(v, case.accumulation) for v in (x, context.h))
            want = x32 @ oracle.dequantize_base(case.base).T
            want += oracle.lora_scale(case) * (h32 @ case.b.T)
            assert np.abs(y - want).max() <= 1e-5 * max(1, np.abs(want).max())
            back = adapter.adapter_backward(lib, layer, context, case.dy)
            frozen = case.x_source.kind is fx.XSourceKind.FROZEN_A
            replayed = case.x_source.kind is fx.XSourceKind.BLOCK_REPLAY
            assert blob(back) == blob(replace(got, d_a=None) if frozen else got)
            assert context.replay_count == back.replay_count == replayed
            assert (context.x_source.x is None) == (replayed or frozen)
            assert torch_round_trip(lib, case) == (y.tobytes(), blob(back), replayed)
    assert "torch" not in sys.modules


def test_decode_is_bit_exact(tmp_path):
    source = tmp_path / "decode.cpp"
    source.write_text(f"""#include "{NATIVE / 'cuda' / 'lora_bwd_kernels.cuh'}"
    template <class F> void all(const void* c, const void* s, float* out, int n) {{
      const ixapta_lbd::Base<F> w = {{(const uint8_t*)c, (const float*)s, 60, 73, 1}};
      for (int i = 0; i < n; ++i) out[i] = w.at(i / 73, i % 73);
    }}
    extern "C" void decode(int nf4, const void* c, const void* s, float* out, int n) {{
      nf4 ? all<ixapta_lbd::Nf4>(c, s, out, n) : all<ixapta_lbd::Fp8E4M3>(c, s, out, n);
    }}""")
    lib = CDLL(ab.compile_host(("-fPIC", "-shared"), [source], tmp_path / "decode.so"))
    scales = np.array([1, 2**-149, 1e-39, 1e35, 0, 0.1, 2**-126, 3, 7e-42], np.float32)
    every = np.arange(256, dtype=np.uint8)
    fp8, nf4 = fx.BaseQuant
    for quant, codes in (fp8, np.resize(every[(every & 127) != 127], 511)), (nf4, every):
        for shift in range(9):
            part = np.roll(scales, shift)  # the last block is partial
            want = oracle.dequantize_base(fx.QuantizedBase(quant, codes, part, 7, 73, 60))
            got = np.empty_like(want)
            spans = (c_void_p(array.ctypes.data) for array in (codes, part, got))
            lib.decode(quant is nf4, *spans, 511)
            assert got.tobytes() == want.tobytes()


def test_null_inputs_rejections_and_thread_counts(libraries):
    lib = libraries[0]
    layer, dy, x, h = prepare(lib, VALID[0])
    d_a, d_b, d_x = blob(ab.run_backward(lib, layer, dy, x, h))
    assert blob(ab.run_backward(lib, layer, dy, None, h, ab.Want.D_B)) == [None, d_b, None]
    assert blob(ab.run_backward(lib, layer, dy, wants=ab.Want.D_X)) == [None, None, d_x]
    assert rejection(ab.run_backward, lib, layer, dy, None, h) is Status.NULL_POINTER
    for run, args in (ab.run_forward, (x,)), (ab.run_backward, (dy, x, h)):
        made = run(lib, layer, *args, backend=ab.Backend.CUDA)
        assert (made.status, made.backend) == (Status.BACKEND_UNAVAILABLE, None)
        assert "array(" not in repr(made)
    codes = set()
    for case in {*CASES} - {*VALID}:
        layer = ab.LoraLayer(case.base, case.a, case.b, case.alpha, fx.Accumulation.FP32)
        x, h = np.ascontiguousarray(case.x_source.x), np.zeros((len(case.dy), case.rank), "f4")
        codes.add(rejection(ab.run_backward, lib, layer, case.dy, x, h))
    assert codes == {
        Status.NON_FINITE_INPUT, Status.NAN_BASE_CODE, Status.BAD_BLOCK_SCALE, Status.BAD_RANK,
        Status.BAD_DIMENSION, ab.BridgeFault.SHAPE, ab.BridgeFault.DTYPE,
    }
    argv = (sys.executable, "-B", __file__, lib.handle._name)
    assert {output_of(*argv, OMP_NUM_THREADS=n).strip() for n in "12"} == {digest(lib)}


def test_sanitizers_c11_exports_and_build_failures(built, libraries, tmp_path):
    abi, planted = (job.result() for job in built.sanitized)
    options = {"ASAN_OPTIONS": "detect_leaks=0"}  # needs ptrace
    assert " 0 failures" in output_of(abi, **options)
    with pytest.raises(AssertionError, match="insufficient space|heap-buffer-overflow"):
        output_of(planted, **options)

    header, unit = NATIVE / "include" / "fused_lora_bwd.h", tmp_path / "unit.c"
    unit.write_text(f'#include "{header}"\nint main(void) {{ return (int)IXAPTA_LBD_OK; }}\n')
    output_of("g++", "-x", "c", "-std=c11", "-pedantic-errors", "-Wall", "-fsyntax-only", unit)
    enum = re.findall(r"^  IXAPTA_LBD_(\w+)", header.read_text().split("} ixapta_lbd_status")[0], re.M)
    assert enum == [status.name for status in Status]

    listing = output_of("nm", "-D", "--defined-only", libraries[0].handle._name).splitlines()
    listed = re.findall(r"ixapta_lbd_\w+", (NATIVE / "exports.map").read_text())
    assert len(listed) == 4 and {line.split()[-1] for line in listing} == set(listed)
    build = ab.build_host_library
    assert rejection(build, tmp_path, DEFAULT, "no-g++") is ab.BridgeFault.COMPILER_MISSING
    with pytest.raises(fx.Rejection, match="IXAPTA_LBD_TILE_N range"):
        build(tmp_path, Config(tile_n=65))


def test_gate_fails_closed(report, tmp_path):
    item = report.artifacts[1]
    sass = output_of(gate.TOOLCHAIN / "cuobjdump", "--dump-sass", item.path)
    usage = [(f"0 bytes {what}", f"8 bytes {what}") for what in ("stack", "spill st", "spill lo")]
    for parse, text, plants in (
        (gate.parse_ptxas_log, item.log, usage),
        (gate.parse_sass, sass, [(" MOV ", " LDL "), (" MOV ", " STL ")]),
    ):
        assert not parse(text, SM_86).faults
        plants = [*plants, (gate.EXPECTED_KERNELS[0], "other"), (text, ""), (text[-300:], "")]
        for bad in (text[: len(text) // 2], *(text.replace(*plant, 1) for plant in plants)):
            assert bad != text and parse(bad, SM_86).faults
    path = tmp_path / "cut.cubin"
    path.write_bytes(item.path.read_bytes()[:4096])
    assert gate.scan_sass(path, SM_86).faults
    for flag in ("--use_fast_math", "-use_fast_math", "--use-fast-math=true"):
        fault = rejection(gate.assemble_nvcc_argv, DEFAULT, path, SM_86, extra=[flag])
        assert fault is gate.GateFault.FAST_MATH
    path.write_text(gate.BUILD_SCRIPT.read_text() + "nvcc --use_fast_math\n")
    assert gate.run_build_gate(tmp_path, script=path).status is gate.GateStatus.FAILED
    empty = gate.run_build_gate(tmp_path, toolchain=tmp_path)
    assert empty.status is gate.GateStatus.TOOLCHAIN_ABSENT
    for level in (4, -1, 2.0, "3", True):
        assert rejection(Config, opt_level=level) is gate.GateFault.BAD_CONFIG
    assert "--optimize=1" in gate.assemble_nvcc_argv(Config(opt_level=1), path, SM_86)


def test_activation_witness(libraries, report, tmp_path):
    def witness(lib):
        case, item = VALID[-1], report.artifacts[1]
        layer, *cells = prepare(lib, case)
        y, context = adapter.adapter_forward(lib, layer, case.x_source)
        made = {
            "run_forward": ab.run_forward(lib, layer, cells[1]).y.tobytes(),
            "run_backward": blob(ab.run_backward(lib, layer, *cells)),
            "adapter_forward": y.tobytes(),
            "adapter_backward": blob(adapter.adapter_backward(lib, layer, context, case.dy)),
            "make_torch_function": torch_round_trip(lib, case),
            "assemble_nvcc_argv": gate.assemble_nvcc_argv(DEFAULT, Path("k"), SM_86),
            "parse_ptxas_log": gate.parse_ptxas_log(item.log, SM_86).faults,
            "scan_sass": gate.scan_sass(item.path, SM_86),
            "run_build_gate": [artifact.sass for artifact in report.artifacts],
        }
        return json.dumps({k: sha256(repr(v).encode()).hexdigest() for k, v in made.items()})

    path = tmp_path / "witness.json"
    path.write_text(witness(ab.load_library(ab.build_host_library(tmp_path, Config(opt_level=1)))))
    assert path.read_text() == witness(libraries[0])  # built at another level


def test_macros_change_code_and_have_ranges(built, report):
    *made, bad = (job.result()[0] for job in built.changed)
    for item in made:
        assert not item.faults and item.sass != report.artifacts[1].sass
    assert not bad.sass and len({*re.findall(r'"IXAPTA_LBD_\w+ range"', bad.faults[0])}) == 5


def test_gate_artifacts_and_script(built, report):
    fatbin, *cubins = report.artifacts
    assert report.evidence == "COMPILE_ONLY" and fatbin.architectures == gate.ARCHITECTURES
    assert [item.architectures for item in cubins] == [(arch,) for arch in gate.ARCHITECTURES]
    for item in report.artifacts:
        data = item.path.read_bytes()
        assert data and item.sha256 == sha256(data).hexdigest()
        assert item.compiler_version.startswith("13.0.") and str(gate.KERNEL_SOURCE) in item.argv
        count = 16 * len(item.architectures)
        assert [usage[2:] for usage in item.usages] == [(0, 0, 0)] * count
        assert [f.local_opcodes for f in item.sass] == [0] * count
    argv, done = built.script
    done.result()
    assert (argv[3] / "lora_bwd_sm_86.cubin").read_bytes() == cubins[0].path.read_bytes()
    for at, bad in (1, "/absent/nvcc"), (2, "sm_1"), (4, "9"), (5, "7"), (6, "x"):
        with pytest.raises(AssertionError):
            output_of(*argv[:at], bad, *argv[at + 1 :])


if __name__ == "__main__":
    print(digest(ab.load_library(Path(sys.argv[1]))))
