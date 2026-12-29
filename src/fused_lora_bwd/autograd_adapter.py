"""Autograd-style forward and backward that save H and a typed X source, never full X on replay.
torch is never imported. The tests use a stand-in, which does not verify real PyTorch."""

from dataclasses import dataclass, replace
from types import ModuleType
from typing import NamedTuple

from numpy import array_equal, ndarray

from fused_lora_bwd.abi_bridge import (
    ALL_GRADIENTS, LoraLayer, NativeGradients, NativeLibrary, Want, from_cells, run_backward,
    run_forward, to_cells,
)
from fused_lora_bwd.dit_lora_fixtures import (
    Accumulation, ExpectedOutcome, QuantizedBase, XSource, XSourceKind, replay_block_input, require,
)


@dataclass(eq=False)
class LowRankCheckpointContext:
    """H and X cells. BLOCK_REPLAY keeps the boundary instead of X, FROZEN_A neither."""

    h: ndarray
    x_source: XSource
    replay_count: int = 0


def _materialize(source: XSource, mode: Accumulation) -> ndarray | None:
    """X cells, replayed per call under BLOCK_REPLAY."""
    if source.kind is not XSourceKind.BLOCK_REPLAY:
        return source.x
    boundary = from_cells(source.boundary, mode)
    return to_cells(replay_block_input(replace(source, boundary=boundary)), mode)


def adapter_forward(
    library: NativeLibrary, layer: LoraLayer, source: XSource
) -> tuple[ndarray, LowRankCheckpointContext]:
    """Y and the context, from an FP32 source."""
    name = "boundary" if source.kind is XSourceKind.BLOCK_REPLAY else "x"
    array = getattr(source, name)
    require(array is not None, ExpectedOutcome.MISSING_X_SOURCE, f"{source.kind} needs {name}")
    empty = replace(source, x=None, boundary=None)
    stored = replace(empty, **{name: to_cells(array, layer.accumulation)})
    made = run_forward(library, layer, _materialize(stored, layer.accumulation))
    kept = empty if source.kind is XSourceKind.FROZEN_A else stored
    return made.y, LowRankCheckpointContext(made.h, kept)


def adapter_backward(
    library: NativeLibrary, layer: LoraLayer, context: LowRankCheckpointContext, dy: ndarray
) -> NativeGradients:
    """Gradients for an FP32 dy. d_a is None for FROZEN_A."""
    kind = context.x_source.kind
    wants = Want.D_B | Want.D_X if kind is XSourceKind.FROZEN_A else ALL_GRADIENTS
    x, cells = _materialize(context.x_source, layer.accumulation), to_cells(dy, layer.accumulation)
    got = run_backward(library, layer, cells, x, context.h, wants, kind)
    if kind is XSourceKind.BLOCK_REPLAY:
        context.replay_count += 1
        got = replace(got, replay_count=1, replay_bytes=x.nbytes)
    return got


class TorchLayerCall(NamedTuple):
    """Non-tensor arguments. Only BLOCK_REPLAY reads arrays from x_source."""

    library: NativeLibrary
    base: QuantizedBase
    alpha: float
    accumulation: Accumulation
    x_source: XSource


def make_torch_function(torch_module: ModuleType) -> type:
    """A torch.autograd.Function subclass: apply(x, a, b, call) -> y, for FP32 CPU tensors."""

    def layer_of(call, *factors):
        arrays = (tensor.detach().numpy() for tensor in factors)
        return LoraLayer(call.base, *arrays, call.alpha, call.accumulation)

    class QuantizedLoraFunction(torch_module.autograd.Function):
        @staticmethod
        def forward(ctx, x, a, b, call):
            array, source = x.detach().numpy(), call.x_source
            if source.kind is XSourceKind.BLOCK_REPLAY:
                same = array_equal(replay_block_input(source), array)
                require(same, ExpectedOutcome.MISSING_X_SOURCE, "replay does not rebuild X")
            else:
                source = replace(source, x=array)
            y, ctx.checkpoint = adapter_forward(call.library, layer_of(call, a, b), source)
            ctx.save_for_backward(a, b)
            ctx.call = call
            return torch_module.from_numpy(y)

        @staticmethod
        @torch_module.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            layer, dy = layer_of(ctx.call, *ctx.saved_tensors), grad_output.detach().numpy()
            got = adapter_backward(ctx.call.library, layer, ctx.checkpoint, dy)
            grads = (got.d_x, got.d_a, got.d_b)
            return (*(None if g is None else torch_module.from_numpy(g) for g in grads), None)

    return QuantizedLoraFunction
