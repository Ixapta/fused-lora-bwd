"""v4 CUDA engine: build gate (never runs a kernel), NumPy reference, extension dispatch."""

import ctypes
import os
import re
from collections import namedtuple
from enum import StrEnum
from hashlib import sha256
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fused_lora_bwd.cuda_build_gate import (
    _USAGE, TOOLCHAIN, Audit, KernelUsage, _resolve_native_root, run_tool, uses_fast_math,
)
from fused_lora_bwd.dit_lora_fixtures import require
from fused_lora_bwd.lora_bwd_oracle import bf16_round

V4GateStatus = StrEnum("V4GateStatus", "PASSED FAILED TOOLCHAIN_ABSENT")
V4BackendMode = StrEnum("V4BackendMode", "CUDA_V4_EXTENSION NUMPY_REFERENCE")
V4Fault = StrEnum("V4Fault", "BAD_SHAPE BAD_ALIGNMENT BAD_OPT_LEVEL FAST_MATH_FORBIDDEN "
                  "EXTENSION_UNAVAILABLE RANGE_EXCEEDED BAD_DEVICE")

V4_C_ABI_VERSION = 4
V4_C_ABI_LIBRARY = "libixapta_lora_v4.so"
NATIVE_ROOT = _resolve_native_root()
V4_SOURCE = NATIVE_ROOT / "cuda" / "ixapta_lora_v4.cu"
V4_TARGETS = ("sm_86", "sm_89", "sm_90", "sm_90a", "sm_120")
EXPECTED_V4_KERNELS = tuple(  # bool template arguments are 0 and 1
    "pack_nf4_bricks_kernel build_bwd_scales_kernel quantize_x_block64_v3_kernel "
    "rmsnorm_quant_x_i8_kernel rmsnorm_bwd_from_yi8_kernel quant_u_and_gelu_quant_z_kernel "
    "prep_dy_norm_v3_kernel<1> prep_dy_norm_v3_kernel<3> i8tc_v3_fwd_kernel<1> "
    "i8tc_v3_fwd_kernel<3> i8tc_v3_dx_kernel<0> i8tc_v3_dx_kernel<1> h_from_xi8_kernel "
    "splitk_da_from_xi8_v3_kernel<0> splitk_da_from_xi8_v3_kernel<1>".split())
V4_OPCODES = (  # each dX kernel uses all of them
    "fma.rn.f16x2", "prmt.b32", "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
    "ldmatrix.sync.aligned.m8n8.x4.shared.b16", "cp.async.cg.shared.global",
)
V4GateReport = namedtuple("V4GateReport", "status faults usages ptx_sha256", defaults=((), ()))
V4_EXTENSION = "ixapta_lora_v4_ext"
V4_BUILD_COMMAND = ("CUDA_HOME=/usr/local/cuda python -m pip install --no-build-isolation "
                    "--config-settings=--build-option=--torch-ext .")


def assemble_v4_nvcc_argv(output_path, target="sm_89", opt_level=3, toolchain=TOOLCHAIN, extra=(),
                          native_root=None):
    source = V4_SOURCE if native_root is None else Path(native_root) / "cuda" / "ixapta_lora_v4.cu"
    require(target in V4_TARGETS, V4Fault.RANGE_EXCEEDED, f"{target} not in {V4_TARGETS}")
    require(str(opt_level) in "0 1 2 3".split(), V4Fault.BAD_OPT_LEVEL, f"{opt_level} not in 0..3")
    require(not uses_fast_math(" ".join(extra)), V4Fault.FAST_MATH_FORBIDDEN, f"{extra}")
    return (
        str(toolchain / "nvcc"), "-std=c++20", "--cubin", "--keep",
        f"--keep-dir={output_path.parent}", f"--optimize={opt_level}",
        f"--ptxas-options=--verbose,--opt-level={opt_level},--warn-on-spills,"
        "--warn-on-local-memory-usage,--warning-as-error",
        f"--gpu-architecture={target}", *extra, "-o", str(output_path), str(source),
    )


def assemble_v4_c_abi_nvcc_argv(output_path, archs=("sm_86", "sm_89", "sm_90"), opt_level=3,
                                toolchain=TOOLCHAIN, native_root=None):
    source = V4_SOURCE if native_root is None else Path(native_root, "cuda/ixapta_lora_v4.cu")
    archs = tuple(archs)
    require(archs and all(a in V4_TARGETS for a in archs), V4Fault.RANGE_EXCEEDED, str(archs))
    require(type(opt_level) is int and 0 <= opt_level <= 3, V4Fault.BAD_OPT_LEVEL, str(opt_level))
    return (
        str(Path(toolchain, "nvcc")), "--shared", "-Xcompiler", "-fPIC", "-DIXAPTA_LORA_V4_C_ABI",
        "-std=c++20", f"--optimize={opt_level}",
        f"--ptxas-options=--verbose,--opt-level={opt_level},"
        "--warn-on-spills,--warn-on-local-memory-usage,--warning-as-error",
        *(f"--generate-code=arch=compute_{a[3:]},code={a}" for a in archs),
        "-o", str(output_path), str(source),
    )


def build_v4_c_abi_library(output_dir, *, archs=("sm_86",), opt_level=3, toolchain=TOOLCHAIN,
                           native_root=None) -> Path:
    """Publish atomically after all targets pass the ptxas audit."""
    output = Path(output_dir, V4_C_ABI_LIBRARY)
    output.parent.mkdir(parents=True, exist_ok=True)
    archs = tuple(archs)
    with TemporaryDirectory(dir=output.parent) as stage:
        lib = Path(stage, output.name)
        argv = assemble_v4_c_abi_nvcc_argv(lib, archs, opt_level, toolchain, native_root)
        require(os.access(argv[0], os.X_OK), V4Fault.EXTENSION_UNAVAILABLE, f"need {argv[0]}")
        done = run_tool(*argv)
        log = done.stdout + done.stderr
        require(done.returncode == 0 and lib.is_file() and lib.stat().st_size and
                not audit_v4_ptxas_log(log, archs).faults, V4Fault.EXTENSION_UNAVAILABLE,
                f"nvcc exit {done.returncode}: {log}")
        lib.replace(output)
    return output


def _kernel_name(symbol):
    pattern = r"_ZN9ixapta_v4\d+(\w+?_kernel)(?:IL[ib](\d)E)?\w*"
    return re.sub(pattern, r"\1<\2>", symbol).removesuffix("<>")


def audit_v4_ptxas_log(log, target="sm_89"):
    """Demand exactly the expected kernels, without stack or spills."""
    rows = [KernelUsage(_kernel_name(r[0]), r[1], *map(int, r[2:])) for r in _USAGE.findall(log)]
    targets = (target,) if isinstance(target, str) else target
    want = {KernelUsage(name, t, 0, 0, 0) for t in targets for name in EXPECTED_V4_KERNELS}
    return Audit(tuple(rows), tuple(f"extra or missing {row}" for row in sorted(want ^ {*rows})))


def inspect_v4_ptx(ptx):
    """Records are (kernel, SHA-256 of its PTX without comments and layout)."""
    _, *parts = re.split(r"\.entry\s+(\w+)\(", re.sub(r"//.*", "", ptx))
    bodies = {_kernel_name(name): " ".join(text.split("\n}")[0].split())
              for name, text in zip(parts[::2], parts[1::2])}
    faults = tuple(f"{name} lacks {opcode}" for name in EXPECTED_V4_KERNELS
                   for opcode in (V4_OPCODES if "_dx_" in name else ("ret;",))
                   if opcode not in bodies.get(name, ""))
    return Audit(tuple((n, sha256(b.encode()).hexdigest()) for n, b in bodies.items()), faults)


def run_v4_build_gate(output_dir, target="sm_89", opt_level=3, toolchain=TOOLCHAIN,
                      native_root=None):
    cubin = Path(output_dir, "ixapta_lora_v4.cubin")
    ptx = cubin.with_suffix(".ptx")
    argv = assemble_v4_nvcc_argv(cubin, target, opt_level, toolchain, native_root=native_root)
    if not Path(argv[0]).is_file():
        return V4GateReport(V4GateStatus.TOOLCHAIN_ABSENT, (f"{argv[0]} is missing",))
    done = run_tool(*argv)
    log = done.stdout + done.stderr
    if done.returncode or not ptx.is_file():
        return V4GateReport(V4GateStatus.FAILED, (f"nvcc exit {done.returncode}: {log}",))
    usages, faults = audit_v4_ptxas_log(log, target)
    digests, ptx_faults = inspect_v4_ptx(ptx.read_text())
    faults += ptx_faults
    status = V4GateStatus.FAILED if faults else V4GateStatus.PASSED
    return V4GateReport(status, faults, usages, digests)


# NumPy mirrors. BF16 tensors are FP32 arrays of BF16 values.
STD_TO_PRMT = np.array([0, 2, 10, 8, 1, 3, 9, 11, 4, 6, 14, 12, 5, 7, 15, 13], np.uint8)
PRMT_WORDS = np.array([[0x1758247F, 0x46133709], [0xFFBCF3CD, 0x5B1E7E2A]], "<u4")  # TL, TH
_N, _K = np.ogrid[:8, :8]
_BRICK = np.arange(4096).reshape(2, 8, 4, 2, 8, 4).transpose(0, 3, 1, 4, 2, 5)  # code order
_BRICK = _BRICK[:, :, _N, _K ^ (_N & 2) * 2].reshape(2048, 2)


def _nibbles(packed):
    return np.stack([packed >> 4, packed & 15], -1)


def decode_nf4_prmt_lut_np(packed):
    """Packed NF4, high nibble first, to int8 rint(127 * nf4) [..., 2]."""
    s = STD_TO_PRMT[_nibbles(packed)]
    low, high = PRMT_WORDS.view(np.int8)[:, s & 7]
    # selector bit 3 replicates the sign
    return (np.where(s & 8, low >> 7, low) ^ np.where(s & 8, high, high >> 7)) + np.int8(1)


def pack_nf4_bricks_np(codes):
    """[N, K/2] packed codes to swizzled [N/64, K/64, 2048] bricks."""
    n, k = codes.shape[0] // 64, codes.shape[-1] // 32
    require(codes.shape == (n * 64, k * 32), V4Fault.BAD_ALIGNMENT, f"codes {codes.shape}")
    tiles = STD_TO_PRMT[_nibbles(codes)].reshape(n, 64, k, 64).swapaxes(1, 2).reshape(n, k, 4096)
    return tiles[..., _BRICK[:, 0]] | tiles[..., _BRICK[:, 1]] << 4


def unpack_nf4_bricks_np(bricks):
    require(bricks.shape[2:] == (2048,), V4Fault.BAD_SHAPE, f"bricks {bricks.shape}")
    n, k, _ = bricks.shape
    tiles = np.empty((n, k, 4096), np.uint8)
    tiles[..., _BRICK] = np.argsort(STD_TO_PRMT)[_nibbles(bricks)[..., ::-1]]
    codes = tiles.reshape(n, k, 64, 64).swapaxes(1, 2).reshape(n * 64, k * 64)
    return codes[:, ::2] << 4 | codes[:, 1::2]


def quantize_x_block64_np(x):
    """int8 [M, K], BF16 scales and int16 sums [M, K/64]; |sum| <= 64 * 127."""
    require(x.shape[-1] % 64 == 0, V4Fault.BAD_ALIGNMENT, f"width {x.shape[-1]}")
    blocks = np.float32(x).reshape(len(x), -1, 64)
    scale = bf16_round(np.abs(blocks).max(-1) * np.float32(1 / 127))
    q = np.rint(blocks * _inverse(scale)[..., None]).clip(-127, 127).astype(np.int8)
    return q.reshape(x.shape), scale, q.sum(-1, dtype=np.int16)


def requant_dy_f16_magic_np(dy_norm, rho):
    """rint(dy_norm * rho) as the low byte of FP16 fma(dy_norm, rho, 1536)."""
    total = np.float16(np.float64(np.float16(dy_norm)) * np.float16(rho) + 1536)
    fits = np.abs(total - np.float32(1535.5)) < 128  # false for NaN too
    require(fits.all(), V4Fault.RANGE_EXCEEDED, "must round into [-128, 127]")
    return total.view(np.uint16).astype(np.uint8).view(np.int8)


def _inverse(x, floor=0):
    return np.divide(1, x, out=np.zeros_like(x), where=np.abs(x) > floor)


def _dequantize(q, scale, *_):
    return q * np.repeat(scale.astype(np.float64), 64, 1)


def _gelu_tanh(u):
    c, k = 1.5957691216, 0.044715 * u * u
    s = (1 + np.tanh(c / 2 * u * (1 + k))) / 2
    return u * s, s + u * s * (1 - s) * c * (1 + 3 * k)


def _take(tensor, dtype, *shape):
    return _shaped(tensor, *shape).to(dtype).contiguous()


class V4CAbiOps:
    """Borrow torch tensor pointers on the current CUDA stream."""

    def __init__(self, cdll, torch_mod=None):
        self.lib, self._torch = cdll, torch_mod
        p, i, n, f = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_float

        def bind(fn, *args):
            fn.restype, fn.argtypes = i, args

        bind(cdll.ixapta_lora_v4_abi_version)
        bind(cdll.ixapta_lora_v4_pack_nf4, p, p, p, p, p, n, n, p)
        bind(cdll.ixapta_lora_v4_quantize_x, p, p, p, p, n, n, p)
        bind(cdll.ixapta_lora_v4_rmsnorm_quant_x, p, p, p, p, p, p, n, n, f, p)
        bind(cdll.ixapta_lora_v4_rmsnorm_bwd, p, p, p, p, p, p, n, n, p)
        bind(cdll.ixapta_lora_v4_quant_u_gelu_z, p, p, p, p, p, p, n, n, p)
        bind(cdll.ixapta_lora_v4_h_from_xi8, p, p, p, p, n, n, n, p)
        bind(cdll.ixapta_lora_v4_fwd, i, *([p] * 10), f, n, n, n, n, p)
        bind(cdll.ixapta_lora_v4_prep_dy_norm, i, p, p, p, p, p, n, n, p)
        bind(cdll.ixapta_lora_v4_dx_and_da, i, *([p] * 12), f, n, n, n, n, p)

    @property
    def torch(self):
        if self._torch is None:
            self._torch = importlib.import_module("torch")
        return self._torch

    def _launch(self, kernel, *args):
        tensors = [t for t in args if hasattr(t, "data_ptr")]
        device = tensors[0].device
        require(all(t.is_cuda and t.device == device for t in tensors), V4Fault.BAD_DEVICE,
                "expected CUDA tensors on one device")
        with self.torch.cuda.device(device):
            stream = self.torch.cuda.current_stream().cuda_stream
            code = kernel(*(t.data_ptr() if hasattr(t, "data_ptr") else t for t in args), stream)
        if code:
            raise RuntimeError(f"v4 CUDA launch failed with status {code}")

    def _empty(self, like, dtype, *shape):
        return self.torch.empty(shape, dtype=dtype, device=like.device)

    def pack_nf4_v3(self, codes, scales, n, k):
        t = self.torch
        require(n > 0 and k > 0 and not (n % 64 or k % 64), V4Fault.BAD_ALIGNMENT, str((n, k)))
        tiles = n // 64 * (k // 64)
        codes = _take(codes, t.uint8, n, k // 2)
        sc = _take(scales, t.float32, n, k // 64)
        w = self._empty(codes, t.uint8, n // 64, k // 64, 2048)
        sigma = self._empty(sc, t.float32, tiles)
        rho = self._empty(sc, t.float16, tiles, 64)
        self._launch(self.lib.ixapta_lora_v4_pack_nf4, codes, sc, w, sigma, rho, n, k)
        return w, (sc * (1 / 127)).to(t.bfloat16), sigma, rho

    def _quantized(self, x):
        t, (m, k) = self.torch, x.shape
        return (self._empty(x, t.int8, m, k), self._empty(x, t.bfloat16, m, k // 64),
                self._empty(x, t.int16, m, k // 64))

    def _norm(self, x, gamma, eps):
        t, (m, k) = self.torch, x.shape
        y = self._quantized(x)
        inv = self._empty(x, t.float32, m)
        self._launch(self.lib.ixapta_lora_v4_rmsnorm_quant_x, _take(x, t.bfloat16, m, k),
                     _take(gamma, t.bfloat16, k), *y, inv, m, k, eps)
        return y, inv

    def _layer(self, s, k, w, sc, a, b):
        t, (n, r) = self.torch, b.shape
        unit = 64 if s == 1 else 128 * s
        require(min(n, k, r) > 0 and not (k % 64 or n % unit), V4Fault.BAD_ALIGNMENT,
                str((n, k, r)))
        return (_take(w, t.uint8, n // 64, k // 64, 2048), _take(sc, t.bfloat16, n, k // 64),
                _take(a, t.float32, k, s * r), _take(b, t.float32, n, r))

    def _project(self, s, quant, w, sc, a, b, scale, x=None):
        t, (m, k) = self.torch, quant[0].shape
        w, sc, a, b = self._layer(s, k, w, sc, a, b)
        n, r = b.shape
        sec = n // s
        if x is None:
            h = self._empty(a, t.bfloat16, m, s * r)
            self._launch(self.lib.ixapta_lora_v4_h_from_xi8, *quant[:2], a, h, m, k, s * r)
        else:
            h = _take(t.mm(x, a.to(t.bfloat16)), t.bfloat16, m, r)
        ys = tuple(self._empty(h, t.bfloat16, m, sec) for _ in range(s))
        self._launch(self.lib.ixapta_lora_v4_fwd, s, *quant, w, sc, h, b, *ys,
                     *([None] * (3 - s)), scale, m, k, sec, r)
        return *ys, h

    def _mm32(self, a, b):
        t = self.torch
        try:
            return t.mm(a, b, out_dtype=t.float32)
        except TypeError:  # older torch.mm lacks out_dtype
            return t.mm(a.to(t.float32), b.to(t.float32)).to(t.float32)

    def _pull(self, dys, q, x_sc, h, w, sc, sigma, rho, a, b, scale, gelu, norm=None):
        t, (m, k), s = self.torch, q.shape, len(dys)
        w, sc, a, b = self._layer(s, k, w, sc, a, b)
        n, r = b.shape
        sec, nb = n // s, k // 64
        tiles = n // 64 * nb
        sigma, rho = _take(sigma, t.float32, tiles), _take(rho, t.float16, tiles, 64)
        q, x_sc = _take(q, t.int8, m, k), _take(x_sc, t.bfloat16, m, nb)
        h = _take(h, t.bfloat16, m, s * r)
        dys = tuple(_take(d, t.bfloat16, m, sec) for d in dys)
        db, ps = [], []
        # Per section, dY @ [B | W_sc/127] yields P and one contribution to E_zp.
        for j, dy in enumerate(dys):
            rows = slice(j * sec, (j + 1) * sec)
            db.append(self._mm32(dy.T, h[:, j * r:(j + 1) * r]) * scale)
            pe = self._mm32(dy, t.cat((b[rows].to(t.bfloat16), sc[rows]), 1))
            ps.append(pe[:, :r])
            e = pe[:, r:]
            e_zp = e if j == 0 else e_zp + e
        p = (ps[0] if s == 1 else t.cat(ps, 1)).contiguous()
        dyn = self._empty(q, t.float16, m, n)
        dy_sc = self._empty(q, t.float32, m, n // 64)
        self._launch(self.lib.ixapta_lora_v4_prep_dy_norm, s, *dys, *([None] * (3 - s)),
                     dyn, dy_sc, m, sec)
        dx, da = self._empty(q, t.bfloat16, m, k), t.zeros_like(a)
        self._launch(self.lib.ixapta_lora_v4_dx_and_da, int(gelu), dyn, dy_sc, w, sigma, rho,
                     e_zp.contiguous(), p, a, q, x_sc, dx, da, scale, m, n, k, s * r)
        del dyn, dy_sc
        if norm is not None:
            gamma, inv = norm
            out = self._empty(q, t.bfloat16, m, k)
            self._launch(self.lib.ixapta_lora_v4_rmsnorm_bwd, dx, q, x_sc, _take(gamma, t.bfloat16, k),
                         _take(inv, t.float32, m), out, m, k)
            dx = out
        return dx, da, db[0] if s == 1 else t.cat(db, 0)

    def linear_forward(self, x, w, sc, a, b, scale):
        m, k = x.shape
        x = _take(x, self.torch.bfloat16, m, k)
        quant = self._quantized(x)
        self._launch(self.lib.ixapta_lora_v4_quantize_x, x, *quant, m, k)
        return *self._project(1, quant, w, sc, a, b, scale, x), *quant[:2]

    def linear_backward(self, dy, x_q, x_sc, h, w, sc, sigma, rho, a, b, scale, gelu, u_q, u_sc):
        q, sc_x = (u_q, u_sc) if gelu else (x_q, x_sc)
        return self._pull((dy,), q, sc_x, h, w, sc, sigma, rho, a, b, scale, gelu)

    def rmsnorm_qkv_forward(self, x, gamma, w, sc, a, b, scale, eps):
        norm, inv = self._norm(x, gamma, eps)
        return *self._project(3, norm, w, sc, a, b, scale), *norm[:2], inv

    def rmsnorm_qkv_backward(self, dq, dk, dv, y_q, y_sc, inv, gamma, h, w, sc, sigma, rho, a, b,
                             scale):
        return self._pull((dq, dk, dv), y_q, y_sc, h, w, sc, sigma, rho, a, b, scale, 0, (gamma, inv))

    def rmsnorm_ffn_forward(self, x, gamma, w1, sc1, a1, b1, w2, sc2, a2, b2, scale, eps):
        t, f = self.torch, b1.shape[0]
        require(f == a2.shape[0], V4Fault.BAD_SHAPE, "fc1 and fc2 do not fit")
        norm, inv = self._norm(x, gamma, eps)
        u, h1 = self._project(1, norm, w1, sc1, a1, b1, scale)
        q, sc = norm[:2]
        del norm
        m = x.shape[0]
        uq, usc = self._empty(u, t.int8, m, f), self._empty(u, t.bfloat16, m, f // 64)
        z = self._quantized(u)
        self._launch(self.lib.ixapta_lora_v4_quant_u_gelu_z, u, uq, usc, *z, m, f)
        del u
        out, h2 = self._project(1, z, w2, sc2, a2, b2, scale)
        return out, q, sc, inv, h1, uq, usc, h2

    def rmsnorm_ffn_backward(self, dy, y_q, y_sc, inv, gamma, h1, u_q, u_sc, h2,
                             w1, sc1, sigma1, rho1, a1, b1, w2, sc2, sigma2, rho2, a2, b2, scale):
        du, da2, db2 = self._pull((dy,), u_q, u_sc, h2, w2, sc2, sigma2, rho2, a2, b2, scale, 1)
        g1 = self._pull((du,), y_q, y_sc, h1, w1, sc1, sigma1, rho1, a1, b1, scale, 0, (gamma, inv))
        return *g1, da2, db2


def load_v4_c_abi_library(library_path=None, *, torch_mod=None) -> V4CAbiOps | None:
    packaged = Path(__file__).resolve().parent / "_native" / V4_C_ABI_LIBRARY
    path = Path(library_path or os.environ.get("IXAPTA_LORA_V4_LIBRARY", packaged) or packaged).resolve()
    if not path.is_file():
        return None
    try:
        cdll = ctypes.CDLL(str(path))
        if cdll.ixapta_lora_v4_abi_version() != V4_C_ABI_VERSION:
            return None
        return V4CAbiOps(cdll, torch_mod=torch_mod)
    except (OSError, AttributeError):
        return None


def load_v4_extension(mode=V4BackendMode.CUDA_V4_EXTENSION, *, library_path=None, torch_mod=None):
    """Prefer the C ABI, then the torch extension. NumPy is explicit."""
    if mode == V4BackendMode.NUMPY_REFERENCE:
        return None
    require(mode == V4BackendMode.CUDA_V4_EXTENSION, V4Fault.RANGE_EXCEEDED, f"mode {mode}")
    ops = load_v4_c_abi_library(library_path=library_path, torch_mod=torch_mod)
    if ops is not None:
        return ops
    require(importlib.util.find_spec(V4_EXTENSION), V4Fault.EXTENSION_UNAVAILABLE,
            f"{V4_EXTENSION} is not built; in the repository run: {V4_BUILD_COMMAND}")
    importlib.import_module("torch")  # its libraries must load first
    return importlib.import_module(V4_EXTENSION)


def _shaped(array, *shape):
    require(tuple(array.shape) == shape, V4Fault.BAD_SHAPE, f"{tuple(array.shape)} is not {shape}")
    return array


class IxiLoRALinear:
    """A layer is (NF4 codes [N, K/2], scales [N, K/64], LoRA A [K, R], B [N, R]).

    forward(x) returns (*ys, backward); backward(*dys) returns dx, then dA and dB per layer."""

    SECTIONS, gamma = 1, None

    def __init__(self, *layers, lora_scale=1.0, eps=1e-6, mode=V4BackendMode.CUDA_V4_EXTENSION):
        self.ops, self.scale, self.eps = load_v4_extension(mode), lora_scale, eps
        self.layers = [self._pack(*layer) for layer in layers]

    def _pack(self, codes, scales, a, b):
        (n, r), k, s = b.shape, len(a), self.SECTIONS
        unit = 64 if s == 1 else 128 * s  # a 128-wide CTA must not span two sections
        require((n % unit, k % 64) == (0, 0), V4Fault.BAD_ALIGNMENT, f"[{n}, {k}] vs [{unit}, 64]")
        _shaped(codes, n, k // 2), _shaped(scales, n, k // 64), _shaped(a, k, s * r)
        if self.ops is not None:
            return *self.ops.pack_nf4_v3(codes, scales, n, k), a, b
        w = decode_nf4_prmt_lut_np(codes).reshape(n, k)
        sections = b.reshape(s, -1, 1, r) * np.eye(s)[:, None, :, None]  # block diagonal
        return _dequantize(w, bf16_round(scales * np.float32(1 / 127))), a, sections.reshape(n, -1)

    def forward(self, x):
        _shaped(x, len(x), len(self.layers[0][-2]))
        run = self._reference if self.ops is None else self._engine
        *ys, backward = run(x, *self.layers)
        return *ys, lambda *dys: backward(
            *(_shaped(dy, *y.shape) for dy, y in zip(dys, ys, strict=True)))

    def _reference(self, x, *layers):
        """int8 x and W as in the kernels, FP64 otherwise. dY stays unquantized."""
        scale, gamma, s, tape, slope = self.scale, self.gamma, self.SECTIONS, [], 1
        if gamma is not None:
            inv_rms = (np.mean(x * x, 1, keepdims=True) + self.eps) ** -0.5
            x = x * inv_rms * gamma
        for w, a, b in layers:
            if tape:
                slope = _gelu_tanh(_dequantize(*quantize_x_block64_np(x)))[1]
                x = _gelu_tanh(x)[0]
            x_q = _dequantize(*quantize_x_block64_np(x))
            tape = [(x_q, slope, w, a, b), *tape]
            x = x_q @ w.T + scale * x_q @ a @ b.T

        def backward(*dys):
            dy, grads = np.hstack(dys), []
            for x_q, slope, w, a, b in tape:
                p, db = scale * dy @ b, scale * dy.T @ (x_q @ a)
                db = db.reshape(s, len(w) // s, s, -1)[range(s), :, range(s)]
                grads = [x_q.T @ p, np.vstack(db), *grads]
                dy = (dy @ w + p @ a.T) * slope
            if gamma is not None:
                radial = x_q * _inverse(gamma, 1e-6) * np.mean(dy * x_q, 1, keepdims=True)
                dy = inv_rms * (dy * gamma - radial)
            return dy, *grads

        return *np.hsplit(x, s), backward

    def _engine(self, x, layer):
        y, h, *x_q = self.ops.linear_forward(x, *layer[:2], *layer[4:], self.scale)
        return y, lambda dy: self.ops.linear_backward(dy, *x_q, h, *layer, self.scale, False, *x_q)


class IxiRMSNormQKV(IxiLoRALinear):
    """RMSNorm (gamma [K]), then fused Q, K, V: N = 3 * D, A [K, 3 * R]."""

    SECTIONS = 3

    def __init__(self, gamma, *layers, **options):
        super().__init__(*layers, **options)
        self.gamma = _shaped(gamma, len(layers[0][2]))

    def _engine(self, x, layer):
        q, k, v, h, *saved = self.ops.rmsnorm_qkv_forward(
            x, self.gamma, *layer[:2], *layer[4:], self.scale, self.eps)
        return q, k, v, lambda *dys: self.ops.rmsnorm_qkv_backward(
            *dys, *saved, self.gamma, h, *layer, self.scale)


class IxiRMSNormFFN(IxiRMSNormQKV):
    """RMSNorm, fc1, GELU(approximate="tanh"), fc2."""

    SECTIONS = 1

    def _engine(self, x, fc1, fc2):
        y, *saved, h1, u_i8, u_sc, h2 = self.ops.rmsnorm_ffn_forward(
            x, self.gamma, *fc1[:2], *fc1[4:], *fc2[:2], *fc2[4:], self.scale, self.eps)
        return y, lambda dy: self.ops.rmsnorm_ffn_backward(
            dy, *saved, self.gamma, h1, u_i8, u_sc, h2, *fc1, *fc2, self.scale)
