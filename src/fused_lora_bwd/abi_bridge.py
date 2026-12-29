"""Build, load and call the native LoRA engine through its C ABI.
X, H and dY cross it as cells: FP32 values, or BF16 bit patterns in uint16 arrays."""

import ctypes
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag, StrEnum
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy import ndarray

from fused_lora_bwd.cuda_build_gate import NATIVE_ROOT, KernelBuildConfig, run_tool
from fused_lora_bwd.dit_lora_fixtures import (
    Accumulation, BaseQuant, QuantizedBase, XSourceKind, require,
)
from fused_lora_bwd.lora_bwd_oracle import GradientSet, bf16_round

ABI_VERSION = 1
BridgeFault = StrEnum("BridgeFault", "COMPILER_MISSING BUILD_FAILED LAYOUT_MISMATCH DTYPE SHAPE")
Status = IntEnum(  # mirrors ixapta_lbd_status
    "Status",
    "OK NULL_POINTER MISALIGNED SIZE_OVERFLOW SHORT_EXTENT BAD_RANK BAD_ENUM BAD_STRUCT_SIZE "
    "BAD_ABI_VERSION RESERVED_NONZERO ALIASED_OUTPUT NON_FINITE_INPUT NAN_BASE_CODE "
    "BAD_BLOCK_SCALE BAD_DIMENSION NO_OUTPUT BACKEND_UNAVAILABLE OUT_OF_MEMORY", start=0,
)
Backend = IntEnum("Backend", "HOST CUDA")
Want = IntFlag("Want", "D_A D_B D_X")
ALL_GRADIENTS = Want(7)


def _struct(name: str, *members: tuple[str, type], spans: str = "") -> type[ctypes.Structure]:
    """`members` pair names with a type. A span is a pointer and an extent."""
    fields = [("struct_size abi_version", ctypes.c_uint32), *members]
    for span in spans.split():
        fields += (span, ctypes.c_void_p), (f"{span}_extent", ctypes.c_uint64)
    flat = [(field, kind) for names, kind in fields for field in names.split()]
    flat.append(("reserved", ctypes.c_uint32 * 2))
    return type(name, (ctypes.Structure,), {"_fields_": flat})


CallArgs = _struct(
    "CallArgs", ("base_format accumulation backend", ctypes.c_uint32), ("scale", ctypes.c_float),
    ("tokens d_in d_out rank block_size", ctypes.c_uint64),
    spans="codes block_scales a b x dy h y d_a d_b d_x",
)
ResultArgs = _struct("ResultArgs", ("backend_used", ctypes.c_uint32))
_LAYOUT = "args_size result_size tile_m tile_n tile_k stages vec_width"
LayoutArgs = _struct("LayoutArgs", (_LAYOUT, ctypes.c_uint32))


def new_struct(kind: type[ctypes.Structure]) -> ctypes.Structure:
    return kind(struct_size=ctypes.sizeof(kind), abi_version=ABI_VERSION)


SANITIZED_FLAGS = ("-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all")
HOST_SOURCES = [NATIVE_ROOT / f"src/lora_bwd_{name}.cpp" for name in ("c_abi", "host_ref")]


def compile_host(
    flags: Sequence[str], sources: Sequence[Path], output: Path,
    config: KernelBuildConfig = KernelBuildConfig(), compiler: str = "g++",
) -> Path:
    """Compile as C++20, or raise Rejection with the compiler output."""
    require(shutil.which(compiler), BridgeFault.COMPILER_MISSING, compiler)
    done = run_tool(
        compiler, "-std=c++20", f"-O{config.opt_level}", "-Wall", "-Wextra", "-Werror",
        "-ffp-contract=off", "-fopenmp", *flags, *config.macros(), "-o", output, *sources,
    )
    require(done.returncode == 0, BridgeFault.BUILD_FAILED, done.stderr)
    return output


def build_host_library(
    output_dir: Path, config: KernelBuildConfig = KernelBuildConfig(), compiler: str = "g++"
) -> Path:
    exports = f"-Wl,--no-undefined,--version-script={NATIVE_ROOT / 'exports.map'}"
    output = output_dir / "libixapta_lbd.so"
    return compile_host(("-fPIC", "-shared", exports), HOST_SOURCES, output, config, compiler)


class NativeLibrary(NamedTuple):
    handle: ctypes.CDLL
    layout: ctypes.Structure


def load_library(path: Path) -> NativeLibrary:
    """Load, then compare the ABI version and struct sizes with ctypes."""
    handle, layout = ctypes.CDLL(str(path)), new_struct(LayoutArgs)
    status = handle.ixapta_lbd_query_layout(ctypes.byref(layout))
    native = (handle.ixapta_lbd_abi_version(), status, layout.args_size, layout.result_size)
    ours = (ABI_VERSION, Status.OK, ctypes.sizeof(CallArgs), ctypes.sizeof(ResultArgs))
    require(native == ours, BridgeFault.LAYOUT_MISMATCH, f"{native} != {ours}")
    return NativeLibrary(handle, layout)


def to_cells(array: ndarray, mode: Accumulation) -> ndarray:
    """C-ordered cells; block replay yields Fortran order."""
    require(array.dtype == np.float32, BridgeFault.DTYPE, "want FP32")
    array = np.ascontiguousarray(array)
    if mode is Accumulation.FP32:
        return array
    return (bf16_round(array).view(np.uint32) >> 16).astype(np.uint16)


def from_cells(cells: ndarray, mode: Accumulation) -> ndarray:
    if mode is Accumulation.FP32:
        return cells
    return (cells.astype(np.uint32) << 16).view(np.float32)


class LoraLayer(NamedTuple):
    base: QuantizedBase
    a: ndarray
    b: ndarray
    alpha: float
    accumulation: Accumulation


_CODES = {BaseQuant.FP8_E4M3_BLOCKWISE: 1, BaseQuant.NF4_BLOCKWISE: 2,
          Accumulation.FP32: 1, Accumulation.BF16: 2}
_CELLS = {Accumulation.FP32: np.float32, Accumulation.BF16: np.uint16}


def _bind(args: ctypes.Structure, dtype: type, **spans: tuple) -> None:
    """Point spans at their (array, *shape). None stays null for the ABI to judge."""
    for name, (array, *shape) in spans.items():
        if array is not None:
            good = array.dtype == dtype and array.flags.c_contiguous
            require(good, BridgeFault.DTYPE, f"{name} is not C-ordered {dtype}")
            require([*array.shape] == shape, BridgeFault.SHAPE, f"{name} is not {shape}")
            setattr(args, name, array.ctypes.data)
            setattr(args, f"{name}_extent", array.size)


def _call(
    entry: object, layer: LoraLayer, tokens: int, backend: Backend, cells: dict, floats: dict
) -> tuple[Status, Backend | None]:
    """The status and the backend that ran, or Rejection."""
    args, result, base = new_struct(CallArgs), new_struct(ResultArgs), layer.base
    rank = args.rank = layer.a.shape[-1]
    args.base_format, args.accumulation = _CODES[base.quant], _CODES[layer.accumulation]
    args.backend, args.scale = backend, layer.alpha / max(rank, 1)  # the ABI rejects rank 0
    args.tokens, args.block_size = tokens, base.block_size
    args.d_in, args.d_out = base.d_in, base.d_out
    _bind(args, np.uint8, codes=(base.codes, base.codes.size))
    _bind(args, np.float32, block_scales=(base.scales, base.scales.size),
          a=(layer.a, base.d_in, rank), b=(layer.b, base.d_out, rank), **floats)
    _bind(args, _CELLS[layer.accumulation], **cells)
    status = Status(entry(ctypes.byref(args), ctypes.byref(result)))
    require(status in (Status.OK, Status.BACKEND_UNAVAILABLE), status, status.name)
    return status, Backend(result.backend_used) if status is Status.OK else None


class NativeForward(NamedTuple):
    status: Status
    backend: Backend | None  # None when nothing ran
    h: ndarray | None
    y: ndarray | None


@dataclass(frozen=True)
class NativeGradients(GradientSet):
    status: Status = Status.OK
    backend: Backend | None = None


def run_forward(
    library: NativeLibrary, layer: LoraLayer, x: ndarray, backend: Backend = Backend.HOST
) -> NativeForward:
    """H = X A as cells, and Y = X W^T + s H B^T in FP32."""
    h = np.empty((len(x), layer.a.shape[-1]), _CELLS[layer.accumulation])
    y = np.empty((len(x), layer.base.d_out), np.float32)
    status, used = _call(
        library.handle.ixapta_lbd_forward, layer, len(x), backend,
        {"x": (x, len(x), layer.base.d_in), "h": (h, *h.shape)}, {"y": (y, *y.shape)},
    )
    return NativeForward(status, used, *((h, y) if used else (None, None)))


def run_backward(
    library: NativeLibrary, layer: LoraLayer, dy: ndarray, x: ndarray | None = None,
    h: ndarray | None = None, wants: Want = ALL_GRADIENTS,
    kind: XSourceKind = XSourceKind.BOUNDARY_RETAINED, backend: Backend = Backend.HOST,
) -> NativeGradients:
    """The wanted gradients. dA reads x, dB reads h, and dX reads neither."""
    d_in, d_out, tokens, rank = layer.base.d_in, layer.base.d_out, len(dy), layer.a.shape[-1]
    shapes = {Want.D_A: (d_in, rank), Want.D_B: (d_out, rank), Want.D_X: (tokens, d_in)}
    made = {want.name.lower(): np.empty(shapes[want], np.float32) for want in wants}
    status, used = _call(
        library.handle.ixapta_lbd_backward, layer, tokens, backend,
        {"dy": (dy, tokens, d_out), "x": (x, tokens, d_in), "h": (h, tokens, rank)},
        {name: (array, *array.shape) for name, array in made.items()},
    )
    made = dict.fromkeys(("d_a", "d_b", "d_x")) | (made if used else {})
    return NativeGradients(layer.accumulation, kind, **made, status=status, backend=used)
