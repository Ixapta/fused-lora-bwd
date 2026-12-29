"""Backward oracle for LoRA over a quantized base, and exact activation byte accounting.

Row-vector layout: X [N, d_in], W [d_out, d_in], A [d_in, r], B [d_out, r], dY [N, d_out].
    H = X A                      Y = X W^T + s H B^T          s = alpha / r
    dB = s dY^T H                needs the saved H only
    dX = dY W + s (dY B) A^T     needs neither X nor H
    dA = s X^T (dY B)            needs X; H cannot replace it
"""

from dataclasses import dataclass, replace
from enum import StrEnum
from fractions import Fraction

import numpy as np
from numpy import ndarray

from fused_lora_bwd.dit_lora_fixtures import (
    FP8_E4M3_VALUES, NF4_CODEBOOK, Accumulation, BaseQuant,ExpectedOutcome, FamilySpec,
    FixtureCase, LayerRole, QuantizedBase, XSource, XSourceKind, replay_block_input, require,
)

_E = ExpectedOutcome
L_INF_LIMIT = {Accumulation.BF16: 1e-3, Accumulation.FP32: 1e-5}
COS_SIM_LIMIT = 0.99999
SEQUENCE_TILE = 16


def _require_finite(name: str, array: ndarray) -> None:
    require(not np.isnan(array).any(), _E.NAN_INPUT, f"{name} contains NaN")
    require(not np.isinf(array).any(), _E.INFINITE_INPUT, f"{name} is infinite")


def validate_base(base: QuantizedBase) -> None:
    count = base.d_out * base.d_in
    require(count > 0 and base.block_size > 0, _E.EMPTY_ARRAY, "base has no weights")
    typed = base.codes.dtype == np.uint8 and base.scales.dtype == np.float32
    require(typed, _E.MIXED_DTYPE_POLICY, "base needs uint8 codes and FP32 scales")
    is_nf4 = base.quant is BaseQuant.NF4_BLOCKWISE
    shapes = (((count + 1) // 2 if is_nf4 else count,), (-(-count // base.block_size),))
    require((base.codes.shape, base.scales.shape) == shapes, _E.SHAPE_MISMATCH, "base arrays")
    usable = np.isfinite(base.scales).all() and (base.scales >= 0).all()
    require(usable, _E.BAD_BLOCK_SCALE, "scales must be finite and non-negative")
    has_nan = not is_nf4 and ((base.codes & 0x7F) == 0x7F).any()
    require(not has_nan, _E.NAN_BASE_CODE, "FP8 code 0x7F or 0xFF in base")


def _validate_source(source: XSource) -> tuple[ndarray, int]:
    """The array the forward reads and the width of its X."""
    if source.kind is not XSourceKind.BLOCK_REPLAY:
        require(source.x is not None, _E.MISSING_X_SOURCE, f"{source.kind} needs X")
        return source.x, source.x.shape[-1]
    boundary, index, gain = source.boundary, source.index, source.gain
    known = all(part is not None for part in (boundary, index, gain))
    require(known, _E.MISSING_X_SOURCE, "replay needs its boundary and prefix")
    require(index.shape == gain.shape, _E.SHAPE_MISMATCH, "replay prefix")
    return boundary, index.size


def validate_case(case: FixtureCase) -> None:
    x, x_width = _validate_source(case.x_source)
    arrays = {"X source": x, "A": case.a, "B": case.b, "dY": case.dy}
    for name, array in arrays.items():
        require(array.dtype == np.float32, _E.MIXED_DTYPE_POLICY, f"{name} is not FP32")
        require(array.ndim == 2, _E.SHAPE_MISMATCH, f"{name} must be 2-D")
    require(case.rank > 0, _E.ZERO_RANK, "rank must be positive")
    for name, array in arrays.items():
        require(array.size > 0, _E.EMPTY_ARRAY, f"{name} is empty")
    base = case.base
    limit = min(base.d_out, base.d_in)
    require(case.rank <= limit, _E.EXCESSIVE_RANK, f"rank {case.rank} > {limit}")
    shapes = (x_width, case.a.shape, case.b.shape, case.dy.shape)
    outer = (len(x), base.d_out)
    wanted = (base.d_in, (base.d_in, case.rank), (base.d_out, case.rank), outer)
    require(shapes == wanted, _E.SHAPE_MISMATCH, f"{shapes} != {wanted}")
    validate_base(base)
    for name, array in arrays.items():
        _require_finite(name, array)


def bf16_round(array: ndarray) -> ndarray:
    """Round FP32 to the nearest BF16 value, ties to even, on the uint32 bit patterns."""
    bits = array.astype(np.float32, copy=False).view(np.uint32)
    odd = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + odd) & np.uint32(0xFFFF0000)
    return np.where(np.isnan(array), np.float32(np.nan), rounded.view(np.float32))


def _store(name: str, array: ndarray, accumulation: Accumulation) -> ndarray:
    """Apply the storage dtype, rejecting BF16 overflow."""
    stored = bf16_round(array) if accumulation is Accumulation.BF16 else array
    _require_finite(name, stored)
    return stored


def _unit_values(base: QuantizedBase, index: ndarray) -> ndarray:
    if base.quant is BaseQuant.FP8_E4M3_BLOCKWISE:
        return FP8_E4M3_VALUES[base.codes[index]]
    shift = np.where(index % 2 == 0, 4, 0)  # high nibble first
    return NF4_CODEBOOK[(base.codes[index // 2] >> shift) & 15]


def dequantize_base(base: QuantizedBase, dtype: type = np.float32) -> ndarray:
    """Dense W [d_out, d_in] = scale * code value, with one rounding in `dtype`."""
    validate_base(base)
    index = np.arange(base.d_out * base.d_in)
    scales = base.scales[index // base.block_size].astype(dtype)
    return (scales * _unit_values(base, index).astype(dtype)).reshape(base.d_out, base.d_in)


def _tiled_product(left: ndarray, right: ndarray) -> ndarray:
    """left^T right, accumulated over sequence tiles."""
    total = np.zeros((left.shape[1], right.shape[1]), dtype=left.dtype)
    for at in range(0, len(left), SEQUENCE_TILE):
        total += left[at : at + SEQUENCE_TILE].T @ right[at : at + SEQUENCE_TILE]
    return total


def grad_b_from_h(dy: ndarray, h: ndarray, s: float) -> ndarray:
    """dB = s dY^T H, without X."""
    return s * _tiled_product(dy, h)


def grad_a_from_x(x: ndarray, p: ndarray, s: float) -> ndarray:
    """dA = s X^T P with P = dY B."""
    return s * _tiled_product(x, p)


def grad_x_from_dy(dy: ndarray, base: QuantizedBase, a: ndarray, p: ndarray, s: float) -> ndarray:
    """dX = dY W + s P A^T, decoding one block of W at a time. Admits neither X nor H."""
    d_x = s * (p @ a.T)
    dtype = dy.dtype.type
    for block, scale in enumerate(base.scales):
        start = block * base.block_size
        index = np.arange(start, min(start + base.block_size, base.d_out * base.d_in))
        weights = dtype(scale) * _unit_values(base, index).astype(dtype)
        row, column = np.divmod(index, base.d_in)  # a block may span several rows of W
        np.add.at(d_x, (slice(None), column), dy[:, row] * weights)
    return d_x


@dataclass(frozen=True)
class LowRankCheckpoint:
    """Stored H and the declared X source, which holds no array for FROZEN_A."""

    accumulation: Accumulation
    h: ndarray
    x_source: XSource


@dataclass(frozen=True)
class GradientSet:
    """d_a is None, never zeros, when A is frozen."""

    accumulation: Accumulation
    kind: XSourceKind
    d_a: ndarray | None
    d_b: ndarray
    d_x: ndarray
    replay_count: int = 0
    replay_bytes: int = 0


def lora_scale(case: FixtureCase) -> float:
    return case.alpha / case.rank


def _stored_x(source: XSource, accumulation: Accumulation) -> ndarray:
    if source.kind is XSourceKind.BLOCK_REPLAY:
        boundary = _store("boundary X", source.boundary, accumulation)
        return _store("X", replay_block_input(replace(source, boundary=boundary)), accumulation)
    return _store("X", source.x, accumulation)


def run_forward(case: FixtureCase) -> tuple[ndarray, ndarray]:
    """Validate the case and return X and H as stored."""
    validate_case(case)
    x = _stored_x(case.x_source, case.accumulation)
    return x, _store("H", x @ case.a, case.accumulation)


def make_checkpoint(case: FixtureCase) -> LowRankCheckpoint:
    """Keep stored H and the X source. BLOCK_REPLAY keeps the boundary and drops X."""
    x, h = run_forward(case)
    source = case.x_source
    if source.kind is XSourceKind.BLOCK_REPLAY:
        kept = replace(source, boundary=_store("X", source.boundary, case.accumulation))
    else:
        kept = replace(source, x=None if source.kind is XSourceKind.FROZEN_A else x)
    return LowRankCheckpoint(case.accumulation, h, kept)


def reference_backward(case: FixtureCase) -> GradientSet:
    """Dense backward from full X and a merged weight; dX and dA use other product orders."""
    x, h = run_forward(case)
    dy, s = _store("dY", case.dy, case.accumulation), lora_scale(case)
    d_a = s * ((dy.T @ x).T @ case.b)
    d_x = dy @ (dequantize_base(case.base) + s * (case.b @ case.a.T))
    kind = XSourceKind.BOUNDARY_RETAINED
    return GradientSet(case.accumulation, kind, d_a, s * (dy.T @ h), d_x)


def checkpoint_backward(
    case: FixtureCase, checkpoint: LowRankCheckpoint | None = None
) -> GradientSet:
    """Backward from H, the declared X source and blockwise on-the-fly dequantization."""
    validate_case(case)
    saved = make_checkpoint(case) if checkpoint is None else checkpoint
    same = saved.accumulation is case.accumulation
    require(same, _E.MIXED_DTYPE_POLICY, "checkpoint uses another policy")
    require(saved.h.shape == (len(case.dy), case.rank), _E.SHAPE_MISMATCH, "H shape")
    _require_finite("H", saved.h)
    dy, s = _store("dY", case.dy, case.accumulation), lora_scale(case)
    p = dy @ case.b
    d_b = grad_b_from_h(dy, saved.h, s)
    d_x = grad_x_from_dy(dy, case.base, case.a, p, s)
    kind, d_a, replays, replay_bytes = saved.x_source.kind, None, 0, 0
    if kind is not XSourceKind.FROZEN_A:
        _validate_source(saved.x_source)
        x = _stored_x(saved.x_source, case.accumulation)
        d_a = grad_a_from_x(x, p, s)
        if kind is XSourceKind.BLOCK_REPLAY:
            replays, replay_bytes = 1, x.size * STORAGE_BYTES[case.accumulation]
    return GradientSet(case.accumulation, kind, d_a, d_b, d_x, replays, replay_bytes)


class ParityVerdict(StrEnum):
    PASS = "pass"
    PASS_A_ABSENT = "pass_a_absent_not_standard_lora"
    FAIL = "fail"


@dataclass(frozen=True)
class GradientMetric:
    """l_inf is the largest absolute error divided by max(1, peak of the reference)."""

    name: str
    l_inf: float
    cos_sim: float
    within: bool


@dataclass(frozen=True)
class ParityReport:
    verdict: ParityVerdict
    metrics: tuple[GradientMetric, ...]


def cosine_similarity(left: ndarray, right: ndarray) -> float:
    """1 for two exactly zero arrays, 0 when only one is zero. FP64 holds any FP32 square."""
    u, v = (item.astype(np.float64).reshape(-1) for item in (left, right))
    norm = np.sqrt((u @ u) * (v @ v))
    return float(u @ v / norm) if norm else float(not u.any() and not v.any())


def _metric(name: str, got: ndarray, want: ndarray, limit: float) -> GradientMetric:
    require(got.shape == want.shape, _E.SHAPE_MISMATCH, f"{name} shape")
    require(got.dtype == want.dtype, _E.MIXED_DTYPE_POLICY, f"{name} dtype")
    require(want.size > 0, _E.EMPTY_ARRAY, f"{name} is empty")
    _require_finite(name, got)
    _require_finite(name, want)
    error = np.abs(got.astype(np.float64) - want).max()
    l_inf, cos = float(error / max(1.0, np.abs(want).max())), cosine_similarity(got, want)
    return GradientMetric(name, l_inf, cos, l_inf <= limit and cos >= COS_SIM_LIMIT)


def evaluate_gradient_parity(candidate: GradientSet, reference: GradientSet) -> ParityReport:
    """Judge dA, dB and dX separately. A frozen A never yields a plain PASS."""
    same = candidate.accumulation is reference.accumulation
    require(same, _E.MIXED_DTYPE_POLICY, "policies differ")
    frozen = candidate.kind is XSourceKind.FROZEN_A
    declared = (candidate.d_a is None) == frozen and reference.d_a is not None
    require(declared, _E.MISSING_X_SOURCE, "dA must be absent exactly for FROZEN_A")
    pairs = [("dB", candidate.d_b, reference.d_b), ("dX", candidate.d_x, reference.d_x)]
    if not frozen:
        pairs.insert(0, ("dA", candidate.d_a, reference.d_a))
    limit = L_INF_LIMIT[reference.accumulation]
    metrics = tuple(_metric(*pair, limit) for pair in pairs)
    passed = ParityVerdict.PASS_A_ABSENT if frozen else ParityVerdict.PASS
    verdict = passed if all(metric.within for metric in metrics) else ParityVerdict.FAIL
    return ParityReport(verdict, metrics)


def directional_derivative_check(case: FixtureCase, seed: int = 0) -> dict[str, float]:
    """Relative error of the engine's X, A and B gradients against FP64 central differences.

    L = <dY, Y> is linear in each argument, so a unit step is exact up to roundoff. Differencing
    the base and LoRA terms apart keeps a huge base scale from absorbing the LoRA term.
    """
    wide = np.float64
    x, a, b, dy = (v.astype(wide) for v in (run_forward(case)[0], case.a, case.b, case.dy))
    weight, s, p = dequantize_base(case.base, wide), lora_scale(case), dy @ b
    d_x = grad_x_from_dy(dy, case.base, a, p, s)
    gradients = {"X": d_x, "A": grad_a_from_x(x, p, s), "B": grad_b_from_h(dy, x @ a, s)}

    def loss_terms(x_: ndarray, a_: ndarray, b_: ndarray) -> ndarray:
        return np.array([np.sum(dy * (x_ @ weight.T)), s * np.sum(dy * ((x_ @ a_) @ b_.T))])

    rng = np.random.default_rng([seed, case.ordinal])
    errors = {}
    for slot, (name, gradient) in enumerate(gradients.items()):
        ahead, behind = [x, a, b], [x, a, b]
        direction = rng.standard_normal(gradient.shape) * np.abs(ahead[slot]).max()
        ahead[slot] = ahead[slot] + direction
        behind[slot] = behind[slot] - direction
        numeric = float(np.sum(loss_terms(*ahead) - loss_terms(*behind)) / 2)
        analytic = float(np.sum(gradient * direction))
        scale = max(abs(numeric), abs(analytic))
        errors[name] = abs(numeric - analytic) / scale if scale else 0.0
    return errors


STORAGE_BYTES = {Accumulation.BF16: 2, Accumulation.FP32: 4}


@dataclass(frozen=True)
class LedgerRow:
    """`reduction` is exact, whether below or above the quoted 161x."""

    role: LayerRole
    x_bytes: int
    h_bytes: int
    reduction: Fraction


@dataclass(frozen=True)
class VramLedger:
    """Exact but MODELED bytes of LoRA layer inputs. FROZEN_A is not standard LoRA training."""

    evidence: str
    a_policy: XSourceKind
    rows: tuple[LedgerRow, ...]
    boundary_x_bytes: int
    h_bytes: int
    transient_replay_bytes: int
    replay_count: int
    total_bytes: int
    uncheckpointed_bytes: int
    gradient_checkpointed_bytes: int
    reduction_vs_uncheckpointed: Fraction
    reduction_vs_gradient_checkpointed: Fraction


def activation_vram_ledger(
    spec: FamilySpec,
    rank: int,
    x_dtype: Accumulation = Accumulation.BF16,
    h_dtype: Accumulation = Accumulation.BF16,
    a_policy: XSourceKind = XSourceKind.BLOCK_REPLAY,
) -> VramLedger:
    """One boundary per block is retained; replay is charged every distinct input of the largest
    block. The gradient-checkpointed baseline holds the same boundaries and recomputed block."""
    require(type(rank) is int and rank > 0, _E.ZERO_RANK, "rank must be positive")
    whole_block = a_policy in (XSourceKind.BLOCK_REPLAY, XSourceKind.FROZEN_A)
    require(whole_block, _E.MISSING_X_SOURCE, f"{a_policy} cannot feed OUTPUT and FFN layers")
    tokens = spec.tokens.value
    x_unit, h_unit = tokens * STORAGE_BYTES[x_dtype], tokens * STORAGE_BYTES[h_dtype]
    rows = []
    boundary = h_total = retained = blocks = peak = 0
    for group in spec.groups:
        count = group.count.value
        taps: dict[int, int] = {}
        for layer in group.layers:
            limit = min(layer.d_in.value, layer.d_out.value)
            require(rank <= limit, _E.EXCESSIVE_RANK, f"rank {rank} > {limit}")
            x_bytes, h_bytes = layer.d_in.value * x_unit, rank * h_unit
            taps[layer.x_tap] = x_bytes  # shared inputs are counted once
            rows.append(LedgerRow(layer.role, x_bytes, h_bytes, Fraction(x_bytes, h_bytes)))
            h_total += count * h_bytes
        block_x = sum(taps.values())
        peak = max(peak, block_x)
        retained += count * block_x
        boundary += count * spec.hidden.value * x_unit
        blocks += count
    checkpointed = boundary + peak
    frozen = a_policy is XSourceKind.FROZEN_A
    held, transient, replays = (0, 0, 0) if frozen else (boundary, peak, blocks)
    total = held + h_total + transient
    return VramLedger(
        "MODELED", a_policy, tuple(rows), held, h_total, transient, replays, total,
        retained, checkpointed, Fraction(retained, total), Fraction(checkpointed, total),
    )