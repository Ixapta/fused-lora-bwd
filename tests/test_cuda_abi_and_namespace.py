"""Offline compiler, wheel and tensor dispatch tests."""

import ctypes
from pathlib import Path
import sysconfig
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import setup
from fused_lora_bwd import v4_cuda_bridge as v4
from fused_lora_bwd.dit_lora_fixtures import Rejection

SYMBOLS = ("abi_version pack_nf4 quantize_x rmsnorm_quant_x rmsnorm_bwd quant_u_gelu_z "
           "h_from_xi8 fwd prep_dy_norm dx_and_da").split()


def test_compile(tmp_path):
    out = tmp_path / v4.V4_C_ABI_LIBRARY
    assert "--cubin" in v4.assemble_v4_nvcc_argv(out)
    argv = v4.assemble_v4_c_abi_nvcc_argv(out)
    assert {"--shared", "-Xcompiler", "-fPIC", "-DIXAPTA_LORA_V4_C_ABI", "-std=c++20"} < set(argv)
    assert all(flag in " ".join(argv) for flag in (
        "--warn-on-spills", "--warn-on-local-memory-usage", "--warning-as-error", "code=sm_86"))
    nvcc = v4.TOOLCHAIN / "nvcc"
    assert setup.c_abi_nvcc_argv(out, nvcc_path=nvcc) == argv
    for archs, level in [((), 3), (("sm_86", "sm_70"), 3), (("sm_89",), 4), (("sm_89",), True)]:
        with pytest.raises(Rejection):
            v4.assemble_v4_c_abi_nvcc_argv(out, archs, level)
    with pytest.raises(Rejection):
        v4.build_v4_c_abi_library(tmp_path, toolchain=tmp_path)
    assert v4.build_v4_c_abi_library(tmp_path, archs=("sm_86",)) == out
    lib = ctypes.CDLL(str(out))
    assert lib.ixapta_lora_v4_abi_version() == v4.V4_C_ABI_VERSION == 4
    assert all(lib["ixapta_lora_v4_" + name] for name in SYMBOLS)
    ops = v4.load_v4_extension(v4.V4BackendMode.CUDA_V4_EXTENSION, library_path=out)
    assert isinstance(ops, v4.V4CAbiOps)
    assert ops.lib.ixapta_lora_v4_pack_nf4(None, None, None, None, None, 64, 64, None) == -1


def test_loader(tmp_path, monkeypatch):
    path = tmp_path / "test.so"
    assert v4.load_v4_extension(v4.V4BackendMode.NUMPY_REFERENCE) is None
    with pytest.raises(Rejection) as error:
        v4.load_v4_extension(library_path=path)
    assert error.value.code is v4.V4Fault.EXTENSION_UNAVAILABLE
    assert v4.V4_BUILD_COMMAND in str(error.value)
    path.write_bytes(b"invalid")
    assert v4.load_v4_c_abi_library(path) is None
    monkeypatch.setenv("IXAPTA_LORA_V4_LIBRARY", str(path))
    lib = FakeCAbiLib()
    monkeypatch.setattr(ctypes, "CDLL", lambda filename: lib)
    assert v4.load_v4_extension(torch_mod=FakeTorch).torch is FakeTorch
    lib.ixapta_lora_v4_abi_version.return_value = 3
    assert v4.load_v4_c_abi_library() is None
    lib.ixapta_lora_v4_abi_version.return_value = 4
    del lib.ixapta_lora_v4_dx_and_da
    assert v4.load_v4_c_abi_library() is None
    del lib.ixapta_lora_v4_abi_version
    assert v4.load_v4_c_abi_library() is None


def test_distribution(tmp_path, monkeypatch):
    class Base:
        build_lib = tmp_path
        run = Mock()
        get_outputs = Mock(return_value=["base"])

    package = setup.PACKAGE
    assert setup.build_setup_kwargs()["packages"] == [package, "comfyui_nodes"]
    dist = setup.build_distribution_kwargs(setup.BuildMode.CUDA_C_ABI, base_build_py=Base,
                                           nvcc_version=(13, 0), cpp_extension=object())
    nodes = f"{package}.comfyui_nodes"
    assert dist["packages"] == [package, nodes]
    assert dist["package_dir"] == {package: f"src/{package}", nodes: "comfyui_nodes"}
    assert dist["options"]["bdist_wheel"]["plat_name"] == sysconfig.get_platform()
    assert dist["options"]["build"] != setup.build_distribution_kwargs()["options"]["build"]
    assert "ext_modules" not in dist and set(dist["cmdclass"]) == {"build_py"}
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    compiler = tmp_path / "bin/nvcc"
    compiler.parent.mkdir()
    compiler.touch(mode=0o755)
    assert setup.find_nvcc() == compiler
    monkeypatch.setattr(setup, "copy_bundled_assets", Mock())
    monkeypatch.setattr(setup, "subprocess", Mock())
    setup.subprocess.run.side_effect = lambda cmd, check: Path(cmd[-2]).touch()
    build = dist["cmdclass"]["build_py"]()
    build.run()
    out = tmp_path / package / "_native" / v4.V4_C_ABI_LIBRARY
    Base.run.assert_called_once_with()
    assert out.is_file()
    assert str(out) in build.get_outputs()
    argv = v4.assemble_v4_c_abi_nvcc_argv(out, ("sm_86", "sm_89", "sm_90", "sm_120"),
                                         toolchain=compiler.parent)
    setup.subprocess.run.assert_called_once_with(argv, check=True)
    assert "setuptools.setup(**build_distribution_kwargs(chosen))" in Path(setup.__file__).read_text()


STREAM = 2**40 + 3


class Tensor(np.ndarray):
    device, is_cuda = "cuda:1", True
    pointers = {}

    def data_ptr(self):
        self.pointers[id(self)] = self
        return id(self)

    def to(self, dtype):
        return self.astype(dtype, copy=False)

    def contiguous(self):
        return self if self.flags.c_contiguous else self.copy()


def tensor(*shape, dtype=np.float64):
    return np.ones(shape, dtype=dtype).view(Tensor)


class FakeTorch:
    cuda = MagicMock()
    cuda.current_stream.return_value.cuda_stream = STREAM
    bfloat16, float32, float16 = np.float64, np.float32, np.float16
    uint8, int8, int16 = np.uint8, np.int8, np.int16
    zeros_like = staticmethod(np.zeros_like)

    @staticmethod
    def empty(shape, dtype, device):
        assert device == Tensor.device
        return tensor(*shape, dtype=dtype)

    @staticmethod
    def mm(x, y, out_dtype=np.float64):
        assert x.dtype == y.dtype == FakeTorch.bfloat16
        return x.to(out_dtype) @ y.to(out_dtype)

    @staticmethod
    def cat(xs, dim):
        return np.concatenate(xs, axis=dim).view(Tensor)


class FakeCAbiLib:
    def __init__(self):
        self.calls = []
        self.ixapta_lora_v4_abi_version = Mock(return_value=4)
        for name in SYMBOLS[1:]:
            def launch(*args, name=name):
                self.calls.append((name, args))
                return 0
            vars(self)["ixapta_lora_v4_" + name] = launch

    def expect(self, name, *expected):
        """Match pointer identities or shapes for scratch buffers."""
        actual, args = self.calls.pop(0)
        assert actual == name
        fn = vars(self)["ixapta_lora_v4_" + name]
        assert fn.restype is ctypes.c_int32 and len(fn.argtypes) == len(args)
        for arg, want in zip(args, (*expected, STREAM), strict=True):
            if isinstance(want, tuple):
                assert Tensor.pointers[arg].shape == want
            else:
                assert arg == (id(want) if isinstance(want, Tensor) else want)
        return [Tensor.pointers[x] if x in Tensor.pointers else x for x in args]


def test_ops():
    lib = FakeCAbiLib()
    ops = v4.V4CAbiOps(lib, torch_mod=FakeTorch)
    m, k, scale, eps = 5, 64, 0.5, 1e-6
    x, gamma = tensor(m, k), tensor(k)

    def layer(n, width, r, s=1):
        codes = tensor(n, width // 2, dtype=np.uint8)
        scales = tensor(n, width // 64, dtype=np.float32) * 127
        w, sc, sigma, rho = ops.pack_nf4_v3(codes, scales, n, width)
        lib.expect("pack_nf4", codes, scales, w, sigma, rho, n, width)
        tiles = n // 64 * (width // 64)
        assert w.shape == (n // 64, width // 64, 2048) and np.all(sc == 1)
        assert sigma.shape == (tiles,) and rho.shape == (tiles, 64)
        return w, sc, sigma, rho, tensor(width, r * s, dtype=np.float32), tensor(n, r, dtype=np.float32)

    def weights(layer):
        return *layer[:2], *layer[4:]

    def norm(q, sc, inv):
        args = lib.expect("rmsnorm_quant_x", x, gamma, q, sc, (m, k // 64), inv, m, k, eps)
        assert inv.shape == (m,)
        return args[4]

    def project(layer, q, sc, sums, h, *ys):
        w, ws, a, b = weights(layer)
        s, (n, r), width = len(ys), b.shape, a.shape[0]
        assert q.shape == (m, width) and sc.shape == (m, width // 64)
        assert h.shape == (m, s * r)
        if layer is not linear:
            lib.expect("h_from_xi8", q, sc, a, h, m, width, s * r)
        args = lib.expect("fwd", s, q, sc, sums, w, ws, h, b, *ys, *([None] * (3 - s)),
                          scale, m, width, n // s, r)
        assert all(y.shape == (m, n // s) for y in args[8:8 + s])
        return args[8]

    def pull(layer, dys, q, sc, grads, gelu, inv=None):
        w, _, sigma, rho, a, b = layer
        s, (n, r), width = len(dys), b.shape, a.shape[0]
        dx, da, db = grads
        assert da.shape == a.shape and not da.any() and db.shape == b.shape
        prep = lib.expect("prep_dy_norm", s, *dys, *([None] * (3 - s)),
                          (m, n), (m, n // 64), m, n // s)
        args = lib.expect("dx_and_da", gelu, *prep[4:6], w, sigma, rho, (m, width // 64),
                          (m, s * r), a, q, sc, (m, width), da, scale, m, n, width, s * r)
        assert np.all(args[6] == n) and np.all(args[7] == n // s)
        assert np.all(db == m * scale * (width if layer is linear else 1))
        if inv is not None:
            assert dx.shape == (m, width)
            lib.expect("rmsnorm_bwd", args[11], q, sc, gamma, inv, dx, m, width)
        elif dx is not None:
            assert dx is args[11]
        return args[11]

    linear = layer(192, k, 4)
    y, h, q, sc = ops.linear_forward(x, *weights(linear), scale)
    sums = lib.expect("quantize_x", x, q, sc, (m, 1), m, k)[3]
    project(linear, q, sc, sums, h, y)
    grads = ops.linear_backward(y, q, sc, h, *linear, scale, 0, None, None)
    pull(linear, (y,), q, sc, grads, 0)

    qkv = layer(384, k, 3, 3)
    y0, y1, y2, h, q, sc, inv = ops.rmsnorm_qkv_forward(x, gamma, *weights(qkv), scale, eps)
    project(qkv, q, sc, norm(q, sc, inv), h, y0, y1, y2)
    grads = ops.rmsnorm_qkv_backward(y0, y1, y2, q, sc, inv, gamma, h, *qkv, scale)
    pull(qkv, (y0, y1, y2), q, sc, grads, 0, inv)

    first, second = layer(128, k, 5), layer(k, 128, 7)
    y, q, sc, inv, h1, uq, usc, h2 = ops.rmsnorm_ffn_forward(
        x, gamma, *weights(first), *weights(second), scale, eps)
    u = project(first, q, sc, norm(q, sc, inv), h1, (m, 128))
    z = lib.expect("quant_u_gelu_z", u, uq, usc, (m, 128), (m, 2), (m, 2), m, 128)
    project(second, *z[3:6], h2, y)
    dx, da, db, da2, db2 = ops.rmsnorm_ffn_backward(
        y, q, sc, inv, gamma, h1, uq, usc, h2, *first, *second, scale)
    du = pull(second, (y,), uq, usc, (None, da2, db2), 1)
    pull(first, (du,), q, sc, (dx, da, db), 0, inv)
    gamma.device = "cuda:0"
    with pytest.raises(Rejection) as error:
        ops.rmsnorm_qkv_forward(x, gamma, *weights(qkv), scale, eps)
    assert error.value.code is v4.V4Fault.BAD_DEVICE
    assert not lib.calls
    FakeTorch.cuda.device.assert_called_with(Tensor.device)
