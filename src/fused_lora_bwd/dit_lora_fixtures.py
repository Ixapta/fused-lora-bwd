"""Deterministic DiT LoRA fixtures: production dimensions, and small cases to execute.

A dimension is verified (read from the named upstream source on 2026-12-26) or assumed (chosen
here). Cases keep each family's layer topology and width ratios.
"""

import hashlib
import json
from dataclasses import dataclass, replace
from enum import StrEnum, auto

import numpy as np
from numpy import ndarray


class Rejection(ValueError):
    """Typed refusal. `code` is an ExpectedOutcome here and in the oracle, else a RejectCode."""

    def __init__(self, code: StrEnum, detail: str) -> None:
        super().__init__(f"{code.value}: {detail}")
        self.code = code


def require(condition: object, code: StrEnum, detail: str) -> None:
    if not condition:
        raise Rejection(code, detail)


class DitFamily(StrEnum):
    WAN_2_2_14B = "wan-2.2-14b-lora"
    FLUX_2_32B = "flux.2-32b-lora"
    HUNYUAN_VIDEO_1_5 = "hunyuanvideo-1.5-lora"
    LTX_2 = "ltx-2-lora"


class BaseQuant(StrEnum):
    FP8_E4M3_BLOCKWISE = auto()
    NF4_BLOCKWISE = auto()


class Accumulation(StrEnum):
    """BF16 stores X, H and dY in BF16 and accumulates in FP32."""

    BF16 = auto()
    FP32 = auto()


LayerRole = StrEnum("LayerRole", "Q K V OUTPUT FFN_IN FFN_OUT FUSED_IN FUSED_OUT")
XSourceKind = StrEnum("XSourceKind", "BOUNDARY_RETAINED SIBLING_SHARED BLOCK_REPLAY FROZEN_A")
ExpectedOutcome = StrEnum(
    "ExpectedOutcome",
    "VALID NAN_INPUT INFINITE_INPUT NAN_BASE_CODE BAD_BLOCK_SCALE ZERO_RANK EXCESSIVE_RANK "
    "SHAPE_MISMATCH EMPTY_ARRAY MIXED_DTYPE_POLICY MISSING_X_SOURCE",
)
Adversarial = StrEnum(
    "Adversarial",
    "NONE EXTREME_SCALE SUBNORMAL_SCALE UNDERFLOW_TO_ZERO UNTILED_SEQUENCE PARTIAL_BLOCK "
    "SQUARE_FULL_RANK NAN_X INF_X NAN_DY INF_DY NAN_CODE_POSITIVE NAN_CODE_NEGATIVE "
    "NONFINITE_SCALE ZERO_RANK RANK_ABOVE_LIMIT SHAPE_MISMATCH EMPTY_SEQUENCE MIXED_DTYPE",
)


@dataclass(frozen=True)
class Dimension:
    value: int
    provenance: str  # starts with "verified: " or "assumed "


@dataclass(frozen=True)
class LayerSpec:
    """Layers of one block with equal x_tap read one X."""

    role: LayerRole
    d_in: Dimension
    d_out: Dimension
    x_tap: int
    x_source: XSourceKind


@dataclass(frozen=True)
class BlockGroup:
    count: Dimension
    layers: tuple[LayerSpec, ...]


@dataclass(frozen=True)
class FamilySpec:
    family: DitFamily
    hidden: Dimension
    groups: tuple[BlockGroup, ...]
    tokens: Dimension
    height: int
    width: int
    frames: int
    scope: str


@dataclass(frozen=True, eq=False)
class QuantizedBase:
    """Row-major codes of W [d_out, d_in], one FP32 scale per block_size consecutive weights."""

    quant: BaseQuant
    codes: ndarray
    scales: ndarray
    d_out: int
    d_in: int
    block_size: int


@dataclass(frozen=True, eq=False)
class XSource:
    """Where X comes from. BLOCK_REPLAY stores only the block boundary and the frozen prefix."""

    kind: XSourceKind
    x: ndarray | None = None
    boundary: ndarray | None = None
    index: ndarray | None = None
    gain: ndarray | None = None


@dataclass(frozen=True, eq=False)
class FixtureCase:
    ordinal: int
    family: DitFamily
    role: LayerRole
    accumulation: Accumulation
    adversarial: Adversarial
    expected: ExpectedOutcome
    rank: int
    alpha: float
    x_source: XSource
    base: QuantizedBase
    a: ndarray
    b: ndarray
    dy: ndarray


@dataclass(frozen=True, eq=False)
class FixtureCatalog:
    seed: int
    families: tuple[FamilySpec, ...]
    cases: tuple[FixtureCase, ...]

    def manifest_bytes(self) -> bytes:
        """Canonical JSON: every typed field plus dtype, shape and SHA-256 of every array."""
        return json.dumps(_plain(self), sort_keys=True).encode()


def _plain(value: object) -> object:
    if isinstance(value, ndarray):
        return [value.dtype.str, value.shape, hashlib.sha256(value.tobytes()).hexdigest()]
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return {name: _plain(item) for name, item in vars(value).items()}
    return value


def _seal(array: ndarray) -> ndarray:
    array.setflags(write=False)
    return array


def _fp8_table() -> ndarray:
    code = np.arange(256)
    exponent, mantissa = (code >> 3) & 15, code & 7
    normal = np.ldexp(1.0 + mantissa / 8.0, exponent - 7)
    value = np.where(exponent == 0, np.ldexp(mantissa / 8.0, -6), normal)
    value[(code & 127) == 127] = np.nan
    return _seal(np.where(code & 128, -value, value))


FP8_E4M3_VALUES = _fp8_table()
NF4_CODEBOOK = _seal(np.array([
    -1, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.091050036, 0,
    0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1,
], np.float32))


def quantize_base(dense: ndarray, quant: BaseQuant, block_size: int) -> QuantizedBase:
    """Nearest-code quantization with an absolute-maximum scale for each block."""
    flat = dense.reshape(-1)
    peak = np.maximum.reduceat(np.abs(flat), np.arange(0, flat.size, block_size))
    peak += peak == 0  # an all-zero block gets scale 1
    is_fp8 = quant is BaseQuant.FP8_E4M3_BLOCKWISE
    scales = (peak / 448.0 if is_fp8 else peak).astype(np.float32)
    table = FP8_E4M3_VALUES if is_fp8 else NF4_CODEBOOK
    usable = np.flatnonzero(np.isfinite(table) & ~((table == 0) & np.signbit(table)))
    usable = usable[np.argsort(table[usable])]
    midpoints = (table[usable][1:] + table[usable][:-1]) / 2
    unit = flat / np.repeat(scales.astype(np.float64), block_size)[: flat.size]
    codes = usable[np.searchsorted(midpoints, unit)].astype(np.uint8)
    if not is_fp8:
        padded = np.append(codes, np.zeros(codes.size % 2, dtype=np.uint8))
        codes = (padded[0::2] << 4) | padded[1::2]
    return QuantizedBase(quant, _seal(codes), _seal(scales), *dense.shape, block_size)


def replay_block_input(source: XSource) -> ndarray:
    """Rebuild X bit for bit with the frozen elementwise prefix: gather, gain, leaky rectifier."""
    z = source.boundary[:, source.index] * source.gain
    return np.maximum(z, z * np.float32(0.125))


def _family(
    family: DitFamily, source: str, hidden: int, ffn: tuple[int, int, str], blocks: int,
    fused: int, tokens: tuple[int, str], size: tuple[int, int, int], scope: str,
) -> FamilySpec:
    """ffn is (FFN_IN d_out, FFN_OUT d_in, field); fused is the number of fused blocks."""

    def dim(value: int, field: str) -> Dimension:
        return Dimension(value, f"verified: {source}: {field}")

    up, down, field = ffn
    width, role = dim(hidden, "hidden width"), LayerRole
    retained, shared, replayed, _ = XSourceKind
    layers = (
        LayerSpec(role.Q, width, width, 0, retained),
        LayerSpec(role.K, width, width, 0, shared),
        LayerSpec(role.V, width, width, 0, shared),
        LayerSpec(role.OUTPUT, width, width, 1, replayed),
        LayerSpec(role.FFN_IN, width, dim(up, field), 2, replayed),
        LayerSpec(role.FFN_OUT, dim(down, field), width, 3, replayed),
    )
    groups = (BlockGroup(dim(blocks, "block count"), layers),)
    if fused:
        wide_out = dim(3 * hidden + up, "linear1 = 3 * hidden + 2 * mlp_hidden")
        wide_in = dim(hidden + down, "linear2 = hidden + mlp_hidden")
        single = (
            LayerSpec(role.FUSED_IN, width, wide_out, 0, retained),
            LayerSpec(role.FUSED_OUT, wide_in, width, 1, replayed),
        )
        groups += (BlockGroup(dim(fused, "depth_single_blocks"), single),)
    count = Dimension(tokens[0], f"assumed reference workload: {tokens[1]}")
    return FamilySpec(family, width, groups, count, *size, scope)


def production_families() -> tuple[FamilySpec, ...]:
    return (
        _family(
            DitFamily.WAN_2_2_14B, "Wan-AI/Wan2.2-T2V-A14B high_noise_model/config.json",
            5120, (13824, 13824, "ffn_dim"), 40, 0,
            (75600, "21 x 45 x 80 at VAE stride 4x8x8 and patch 1x2x2"), (720, 1280, 81),
            "one of the two expert models; self-attention and FFN; cross-attention excluded",
        ),
        _family(
            DitFamily.FLUX_2_32B, "black-forest-labs/flux2 src/flux2/model.py Flux2Params",
            6144, (36864, 18432, "gated MLP, mlp_ratio 3, mlp_mult_factor 2"), 8, 48,
            (4608, "64 x 64 image tokens plus 512 text tokens"), (1024, 1024, 1),
            "image and text streams summed; Q, K, V split as in the diffusers port",
        ),
        _family(
            DitFamily.HUNYUAN_VIDEO_1_5,
            "tencent/HunyuanVideo-1.5 transformer/720p_t2v/config.json",
            2048, (8192, 8192, "mlp_width_ratio 4"), 54, 0,
            (111600, "31 x 45 x 80 at VAE stride 4x16x16"), (720, 1280, 121),
            "video stream only; text tokens excluded",
        ),
        _family(
            DitFamily.LTX_2, "Lightricks/LTX-2 transformer/config.json",
            4096, (16384, 16384, "diffusers FeedForward default mult 4"), 48, 0,
            (15360, "16 x 24 x 40 at VAE stride 8x32x32"), (768, 1280, 121),
            "video stream only; audio stream and cross-attention excluded",
        ),
    )


RANKS = (1, 2, 4, 8, 16, 32, 64, 128)
_ALPHA = 24.0  # s = 24 / r is exact in binary for every power-of-two rank and never equals 1
_UNIT = 20  # executable width that stands for one production hidden width


def _draw(
    seed: int, ordinal: int, family: DitFamily, role: LayerRole, quant: BaseQuant,
    accumulation: Accumulation, kind: XSourceKind, rank: int, d_in: int, d_out: int,
    x_key: tuple[int, ...], n: int = 37, block: int = 64,
    adversarial: Adversarial = Adversarial.NONE,
) -> FixtureCase:
    """Draw one case. X is keyed by its tap, so Q, K and V of one block read identical bytes."""
    x_rng = np.random.default_rng([seed, 1, *x_key])
    rng = np.random.default_rng([seed, 2, ordinal])

    def normal(gen: np.random.Generator, scale: float, *shape: int) -> ndarray:
        return _seal((gen.standard_normal(shape) * scale).astype(np.float32))

    boundary = normal(x_rng, 1.0, n, _UNIT)
    index = _seal(x_rng.integers(0, _UNIT, d_in))
    source = XSource(XSourceKind.BLOCK_REPLAY, None, boundary, index, normal(x_rng, 1.0, d_in))
    if kind is not XSourceKind.BLOCK_REPLAY:
        source = XSource(kind, _seal(replay_block_input(source)))
    dense = rng.standard_normal((d_out, d_in)) / np.sqrt(d_in)
    expected, _, change = _ADVERSARIAL[adversarial]
    return change(FixtureCase(
        ordinal, family, role, accumulation, adversarial, expected, rank, _ALPHA, source,
        quantize_base(dense, quant, block), a=normal(rng, 0.25, d_in, rank),
        b=normal(rng, 0.25, d_out, rank), dy=normal(rng, 0.5, n, d_out),
    ))


def _poke(array: ndarray, value: float) -> ndarray:
    changed = array.copy()
    changed.reshape(-1)[changed.size // 2] = value
    return _seal(changed)


def _with_x(case: FixtureCase, x: ndarray, dy: ndarray) -> FixtureCase:
    return replace(case, x_source=replace(case.x_source, x=_seal(x)), dy=_seal(dy))


def _with_code(case: FixtureCase, code: int) -> FixtureCase:
    return replace(case, base=replace(case.base, codes=_poke(case.base.codes, code)))


def _rescale(case: FixtureCase, factor: float) -> FixtureCase:
    """Multiply every second block scale."""
    scales = case.base.scales.copy()
    scales[::2] *= np.float32(factor)
    return replace(case, base=replace(case.base, scales=_seal(scales)))


def _same(case: FixtureCase) -> FixtureCase:
    return case


_A, _E, _TINY = Adversarial, ExpectedOutcome, np.float32(1e-30)
# Expected outcome, size overrides, and the change applied to the drawn case.
_ADVERSARIAL = {
    _A.NONE: (_E.VALID, {}, _same),
    _A.EXTREME_SCALE: (_E.VALID, {}, lambda c: _rescale(c, 2.0**100)),
    _A.SUBNORMAL_SCALE: (_E.VALID, {}, lambda c: _rescale(c, 2.0**-128)),
    _A.UNDERFLOW_TO_ZERO: (_E.VALID, {}, lambda c: _with_x(c, c.x_source.x * _TINY, c.dy * _TINY)),
    _A.UNTILED_SEQUENCE: (_E.VALID, {"n": 41}, _same),
    _A.PARTIAL_BLOCK: (_E.VALID, {"d_in": 23, "d_out": 29, "block": 60}, _same),
    _A.SQUARE_FULL_RANK: (_E.VALID, {"rank": 16, "d_in": 16, "d_out": 16}, _same),
    _A.NAN_X: (_E.NAN_INPUT, {}, lambda c: _with_x(c, _poke(c.x_source.x, np.nan), c.dy)),
    _A.INF_X: (_E.INFINITE_INPUT, {}, lambda c: _with_x(c, _poke(c.x_source.x, np.inf), c.dy)),
    _A.NAN_DY: (_E.NAN_INPUT, {}, lambda c: replace(c, dy=_poke(c.dy, np.nan))),
    _A.INF_DY: (_E.INFINITE_INPUT, {}, lambda c: replace(c, dy=_poke(c.dy, -np.inf))),
    _A.NAN_CODE_POSITIVE: (_E.NAN_BASE_CODE, {}, lambda c: _with_code(c, 0x7F)),
    _A.NAN_CODE_NEGATIVE: (_E.NAN_BASE_CODE, {}, lambda c: _with_code(c, 0xFF)),
    _A.NONFINITE_SCALE: (_E.BAD_BLOCK_SCALE, {}, lambda c: _rescale(c, np.inf)),
    _A.ZERO_RANK: (_E.ZERO_RANK, {"rank": 0}, _same),
    _A.RANK_ABOVE_LIMIT: (_E.EXCESSIVE_RANK, {"rank": 25}, _same),
    _A.SHAPE_MISMATCH: (_E.SHAPE_MISMATCH, {}, lambda c: replace(c, b=c.b[:-1])),
    _A.EMPTY_SEQUENCE: (_E.EMPTY_ARRAY, {}, lambda c: _with_x(c, c.x_source.x[:0], c.dy[:0])),
    _A.MIXED_DTYPE: (_E.MIXED_DTYPE_POLICY, {}, lambda c: replace(c, dy=c.dy.astype(np.float64))),
}


def _plans(families: tuple[FamilySpec, ...]) -> list[dict[str, object]]:
    """Keyword arguments of _draw for every case."""
    plans: list[dict[str, object]] = []
    policies = [{"quant": q, "accumulation": acc} for q in BaseQuant for acc in Accumulation]
    sites = [(f, g, spec) for f, spec in enumerate(families) for g in range(len(spec.groups))]
    for f, g, spec in sites:
        for index, policy in enumerate(policies):
            for layer in spec.groups[g].layers:
                plans.append({
                    **policy, "family": spec.family, "role": layer.role, "kind": layer.x_source,
                    "rank": RANKS[len(plans) % 5], "x_key": (f, g, index, layer.x_tap),
                    "d_in": layer.d_in.value * _UNIT // spec.hidden.value,
                    "d_out": layer.d_out.value * _UNIT // spec.hidden.value,
                })
    plain = {
        "family": DitFamily.WAN_2_2_14B, "role": LayerRole.Q, "x_key": (99,), "rank": 8,
        "kind": XSourceKind.BOUNDARY_RETAINED, "d_in": 24, "d_out": 24,
    }
    for policy in policies:
        base = plain | policy
        sizes = [(rank, max(24, rank)) for rank in RANKS]
        plans += [base | {"rank": rank, "d_in": size, "d_out": size} for rank, size in sizes]
        plans += [base | {"role": LayerRole.FFN_IN, "kind": kind} for kind in XSourceKind]
        for adversarial, (outcome, overrides, _) in _ADVERSARIAL.items():
            # NF4 has no NaN code, so the rejection rows use FP8 only.
            if outcome is _E.VALID or policy["quant"] is BaseQuant.FP8_E4M3_BLOCKWISE:
                plans.append(base | {"adversarial": adversarial} | overrides)
    return plans


def build_fixture_catalog(seed: int) -> FixtureCatalog:
    """Full catalog, byte-identical for equal seeds."""
    families = production_families()
    cases = tuple(_draw(seed, at, **plan) for at, plan in enumerate(_plans(families)))
    return FixtureCatalog(seed, families, cases)
