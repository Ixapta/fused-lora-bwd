"""LoRA training patches for DiT module trees, and a safetensors codec."""

import gc
import json
import re
from collections import namedtuple
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cache, wraps
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fused_lora_bwd.dit_lora_fixtures import (
    BaseQuant, DitFamily, quantize_base, require)
from fused_lora_bwd.v4_cuda_bridge import (
    IxiLoRALinear, IxiRMSNormFFN, IxiRMSNormQKV, V4BackendMode)

PatchScope = StrEnum("PatchScope", "LINEAR_ONLY FUSED_DIT_BLOCKS")
AdapterFormat = StrEnum("AdapterFormat", "PEFT_DIFFUSERS AI_TOOLKIT MUSUBI_TUNER KOHYA_SS")
UnalignedPolicy = StrEnum("UnalignedPolicy", "SKIP_WITH_REASON REJECT")
OriginalWeightRetention = StrEnum(  # the last two allow unpatching
    "OriginalWeightRetention", "RELEASE_ORIGINAL RETAIN_ON_CPU RETAIN_FOR_UNPATCH")
SkipReason = StrEnum("SkipReason", """
    UNALIGNED_DIM UNSUPPORTED_MODULE TARGET_FILTERED MISSING_WEIGHT""")
Fault = StrEnum(
    "Fault", "ZERO_MATCHES ALREADY_PATCHED NOT_PATCHED BAD_ARGUMENT TOPOLOGY_MISMATCH BAD_FILE")


@dataclass(frozen=True)
class DiTBlockSpec:
    block_pattern: str
    qkv: tuple = ()  # paths in the block of RMSNorm, q, k, v
    ffn: tuple = ()  # RMSNorm, fc1, tanh GELU, fc2


def resolve_dit_block_spec(family):
    """Wan: module names of its own repository. The others: those of diffusers."""
    require(family in {*DitFamily}, Fault.BAD_ARGUMENT, f"no preset for {family!r}")
    if family == DitFamily.WAN_2_2_14B:
        return DiTBlockSpec(r"blocks\.\d+", ("norm1", "self_attn.q", "self_attn.k", "self_attn.v"),
                            ("norm2", "ffn.0", "ffn.1", "ffn.2"))
    attn = "attn1" if family == DitFamily.LTX_2 else "attn"
    return DiTBlockSpec(
        r"transformer_blocks\.\d+", ("norm1", *(f"{attn}.to_{name}" for name in "qkv")))


def _array(t):
    if hasattr(t, "detach"):
        t = t.detach().cpu()
        t = (t.float() if t.is_floating_point() else t).numpy()
    return np.asarray(t)


def _flat(t):
    return t.reshape(-1, t.shape[-1])


def _kinds(tensors):
    return [(t.shape[:-1], t.dtype, t.device) for t in tensors]


class _Group(SimpleNamespace):
    """An engine and what its slots share. The slots before `first` return X.

    The forward_* and backward_* methods keep no tensor: the caller has to save what the backward
    needs. `kinds` are the leading shape, dtype and device of each input.
    """

    def evaluate(self, *inputs):
        native = self.engine.ops is not None
        return (self.forward_native if native else self.forward_reference)(*inputs)[0]

    def _leave(self, tensors, kinds):
        return tuple(self.convert(t, dtype=dtype, device=device).reshape(*lead, t.shape[-1])
                     for t, (lead, dtype, device) in zip(tensors, kinds))

    def _layers(self, ab):
        return [(*old[:-2], *new) for old, *new in zip(self.engine.layers, ab[::2], ab[1::2])]

    def forward_native(self, *inputs):
        engine, kinds = self.engine, _kinds(inputs)
        ops, scale = engine.ops, engine.scale
        x, *ab = (_flat(t).detach() for t in inputs)
        layers = [part for layer in self._layers(ab) for part in (*layer[:2], *layer[4:])]
        if isinstance(engine, IxiRMSNormFFN):  # before its base class
            y, *saved = ops.rmsnorm_ffn_forward(x, engine.gamma, *layers, scale, engine.eps)
            ys = [y]
        elif isinstance(engine, IxiRMSNormQKV):
            q, k, v, *saved = ops.rmsnorm_qkv_forward(x, engine.gamma, *layers, scale, engine.eps)
            ys = [q, k, v]
        else:
            y, *saved = ops.linear_forward(x, *layers, scale)
            ys = [y]
        return self._leave(ys, kinds[:1] * len(ys)), tuple(saved), kinds

    def backward_native(self, dys, saved, ab, kinds):
        engine, dys = self.engine, map(_flat, dys)
        ops, scale = engine.ops, engine.scale
        layers = [part for layer in self._layers(ab) for part in layer]
        if isinstance(engine, IxiRMSNormFFN):
            grads = ops.rmsnorm_ffn_backward(
                *dys, *saved[:3], engine.gamma, *saved[3:], *layers, scale)
        elif isinstance(engine, IxiRMSNormQKV):
            h, *y = saved
            grads = ops.rmsnorm_qkv_backward(*dys, *y, engine.gamma, h, *layers, scale)
        else:
            h, *x_q = saved
            grads = ops.linear_backward(*dys, *x_q, h, *layers, scale, False, *x_q)
        return self._leave(grads, kinds)

    def _run_reference(self, inputs):
        x, *ab = (_array(_flat(t)) for t in inputs)
        ab[1::2] = map(np.float64, ab[1::2])  # as the engine stores B; FP32 would round P
        if self.engine.SECTIONS > 1:  # the reference stores B block-diagonally
            ab[1] = np.vstack([np.kron(e, b) for e, b in zip(np.eye(3), np.vsplit(ab[1], 3))])
        return self.engine._reference(x, *self._layers(ab))

    def forward_reference(self, *inputs):
        kinds, (*ys, _) = _kinds(inputs), self._run_reference(inputs)
        return self._leave(ys, kinds[:1] * len(ys)), kinds

    def backward_reference(self, dys, saved_inputs, kinds):
        """Runs the forward again for its pullback."""
        *_, pull = self._run_reference(saved_inputs)
        return self._leave(pull(*(_array(_flat(dy)) for dy in dys)), kinds)


class _Slot:
    """Stands in for one module. Slot 0 runs the engine and registers the factors."""

    def __init__(self, group, stage):
        super().__init__()
        self.group, self.stage = group, stage
        for i, factor in enumerate(() if stage else group.factors):
            setattr(self, f"lora_{i}", factor)

    def forward(self, x):
        group, i = self.group, self.stage - self.group.first
        if self.stage == 0:
            group.x, group.ys = x, dict(enumerate(group.run(group, x, *group.factors)))
        require(x is group.x and (i < 0 or i in group.ys),
                Fault.TOPOLOGY_MISMATCH, "fused modules must share X; use LINEAR_ONLY")
        if i < 0:
            return x
        y, bias = group.ys.pop(i), group.biases[i]
        group.x = x if group.ys else None
        return y if bias is None else y + bias

    __call__ = forward


@cache
def _torch_backend(torch):
    class Projection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, group, *inputs):
            # Tensors go through save_for_backward only, where checkpointing can drop them.
            ctx.group, ctx.n_ab = group, len(inputs) - 1
            if group.engine.ops is None:
                ys, ctx.kinds = group.forward_reference(*inputs)
                ctx.save_for_backward(*inputs)
            else:
                ys, saved, ctx.kinds = group.forward_native(*inputs)
                ctx.save_for_backward(*inputs[1:], *saved)
            return ys

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, *dys):
            group, n_ab, saved = ctx.group, ctx.n_ab, ctx.saved_tensors
            if group.engine.ops is None:
                return None, *group.backward_reference(dys, saved, ctx.kinds)
            return None, *group.backward_native(dys, saved[n_ab:], saved[:n_ab], ctx.kinds)

    module = torch.nn.Module
    slot = type("TorchSlot", (_Slot, module), {"__call__": module.__call__})
    return slot, Projection.apply, torch.as_tensor


def _core(module):
    return getattr(module, "base_layer", module)  # peft


def _shape(module):
    return tuple(getattr(_core(module), f"{side}_features", None) for side in ("out", "in"))


def _walk(module, prefix=""):  # path to (parent, name, module)
    for name, child in getattr(module, "named_children", tuple)():
        yield prefix + name, (module, name, child)
        if None in _shape(child):
            yield from _walk(child, f"{prefix}{name}.")


def _has_valid_bnb_state2(state) -> bool:
    """Whether the scales are plain, or compressed the way bitsandbytes does it."""
    s2 = state.state2
    if s2 is None:
        return True
    absmax, code, size = (getattr(s2, name, None) for name in ("absmax", "code", "blocksize"))
    return (getattr(s2, "state2", None) is None and absmax is not None and code is not None
            and isinstance(size, int) and size > 0 and _array(code).size == 256
            and _array(state.absmax).dtype == np.uint8
            and _array(absmax).size * size >= _array(state.absmax).size)


def _extract_bnb_nf4_absmax(state) -> np.ndarray:
    """One FP32 scale per 64 weights."""
    s2 = state.state2
    if s2 is None:
        return np.asarray(_array(state.absmax), dtype=np.float32).reshape(-1)
    q_idx = np.asarray(_array(state.absmax), dtype=np.uint8).reshape(-1)
    code2 = np.asarray(_array(s2.code), dtype=np.float32).reshape(-1)
    absmax2 = np.asarray(_array(s2.absmax), dtype=np.float32).reshape(-1)
    dequant = code2[q_idx] * absmax2[np.arange(q_idx.size, dtype=np.int64) // int(s2.blocksize)]
    offset = getattr(state, "offset", None)
    offset = 0.0 if offset is None else float(_array(offset).item())
    return (dequant + offset).astype(np.float32)


def _unfit(module):
    core, shape = _core(module), _shape(module)
    if core.weight is None:
        return SkipReason.MISSING_WEIGHT
    if any(size % 64 for size in shape):
        return SkipReason.UNALIGNED_DIM
    state = getattr(core.weight, "quant_state", None)  # bitsandbytes
    readable = (state.quant_type == "nf4" and state.blocksize == 64
                and _has_valid_bnb_state2(state) if state else core.weight.shape == shape
                and "float" in str(core.weight.dtype))
    hooked = "forward" in {**vars(module), **vars(core)}  # by CPU offload
    trained = any(_array(b.weight).any() for b in getattr(module, "lora_B", {}).values())  # peft
    return SkipReason.UNSUPPORTED_MODULE if hooked or trained or not readable else None


def _fusible(norm, first, middle, last):
    (n, k), mid, end = shapes = [*map(_shape, (first, middle, last))]
    fits = (n % 128 == 0 and len({*shapes}) == 1) if None not in mid else (
        n == end[1] and _core(first).bias is None and getattr(middle, "approximate", "") == "tanh")
    return (fits and "rmsnorm" in type(norm).__name__.lower() and type(norm.eps) is float
            and getattr(norm.weight, "shape", None) == (k,))


def _read(module, rank, rng):
    """NF4 codes, scales, A and B."""
    weight, (n, k) = _core(module).weight, _shape(module)
    if state := getattr(weight, "quant_state", None):
        codes, scales = _array(weight), _extract_bnb_nf4_absmax(state)
    else:
        base = quantize_base(_array(weight), BaseQuant.NF4_BLOCKWISE, 64)
        codes, scales = base.codes, base.scales
    a, b = np.float32(rng.uniform(-1, 1, (k, rank)) / k**0.5), np.zeros((n, rank), "f4")
    return codes.reshape(n, k // 2), np.float32(scales).reshape(n, k // 64), a, b


# A is [d_in, rank] and B is [d_out, rank]. W gains alpha / rank * B @ A.T.
LoRAFactors = namedtuple("LoRAFactors", "a b alpha")
PatchReport = namedtuple("PatchReport", "patched_paths skipped")  # skipped: (path, SkipReason)


@dataclass(eq=False)
class PatchHandle:
    model: object
    report: PatchReport
    rank: int
    alpha: float
    sources: dict  # path to (A, B, section, sections)
    installed: list  # (parent, name, original module, slot); empty under RELEASE_ORIGINAL
    original_weight_retention: OriginalWeightRetention = OriginalWeightRetention.RELEASE_ORIGINAL
    original_devices: dict = field(default_factory=dict)  # by id(original), under RETAIN_ON_CPU

    def parameters(self):
        return [f for a, b, i, _ in self.sources.values() if i == 0 for f in (a, b)]

    def factors(self):
        return {p: LoRAFactors(np.hsplit(_array(a), s)[i], np.vsplit(_array(b), s)[i], self.alpha)
                for p, (a, b, i, s) in self.sources.items()}


def _collect_released(patch):
    """A bitsandbytes weight refers back to its module, so only the collector frees the pair."""
    @wraps(patch)
    def run(*args, **options):
        handle = patch(*args, **options)
        if handle.original_weight_retention is OriginalWeightRetention.RELEASE_ORIGINAL:
            gc.collect()
        return handle
    return run


@_collect_released
def patch_dit_lora_training(
    model, rank=16, alpha=16.0, scope=PatchScope.LINEAR_ONLY,
    unaligned_policy=UnalignedPolicy.SKIP_WITH_REASON, block_spec=None, target_suffixes=None,
    backend_mode=V4BackendMode.NUMPY_REFERENCE,
    original_weight_retention: OriginalWeightRetention = OriginalWeightRetention.RELEASE_ORIGINAL,
):
    """Replace the eligible linear layers in place, or raise and leave the model as it was.

    Move it to its device first. Biases and norms stay frozen. By default the handle does not keep
    the replaced modules; unpatch_dit_lora_training needs one of the RETAIN_* policies.
    """
    fused = PatchScope(scope) is PatchScope.FUSED_DIT_BLOCKS
    native = V4BackendMode(backend_mode) is V4BackendMode.CUDA_V4_EXTENSION
    require(type(rank) is int and rank > 0 and 0 < alpha < float("inf"),
            Fault.BAD_ARGUMENT, f"rank {rank!r}, alpha {alpha!r}")
    require(original_weight_retention in [*OriginalWeightRetention],
            Fault.BAD_ARGUMENT, f"original_weight_retention {original_weight_retention!r}")
    retention = OriginalWeightRetention(original_weight_retention)
    require(fused == (block_spec is not None), Fault.BAD_ARGUMENT, "scope and block_spec disagree")
    nodes = dict(_walk(model))
    modules = {path: node[2] for path, node in nodes.items()}
    require(not any(isinstance(module, _Slot) for module in modules.values()),
            Fault.ALREADY_PATCHED, "unpatch first")
    torch, slot_type, run, convert = None, _Slot, _Group.evaluate, np.asarray
    if hasattr(model, "register_parameter"):
        import torch
        slot_type, run, convert = _torch_backend(torch)
    reasons = {
        path: SkipReason.TARGET_FILTERED if not path.endswith(tuple(target_suffixes or [""]))
        else _unfit(module) for path, module in modules.items() if None not in _shape(module)}
    require(unaligned_policy == UnalignedPolicy.SKIP_WITH_REASON
            or SkipReason.UNALIGNED_DIM not in reasons.values(), SkipReason.UNALIGNED_DIM, reasons)
    jobs = [(kind, [f"{block}.{name}" for name in names])
            for block in nodes if fused and re.fullmatch(block_spec.block_pattern, block)
            for kind, names in ((IxiRMSNormQKV, block_spec.qkv), (IxiRMSNormFFN, block_spec.ffn))
            if names] + [(IxiLoRALinear, [path]) for path in reasons]
    scale, rng = alpha / rank, np.random.default_rng(0)
    sources, skipped, installed, unknown = {}, [], [], SkipReason.UNSUPPORTED_MODULE
    for kind, paths in jobs:
        linears = paths[1::2 if kind is IxiRMSNormFFN else 1] or paths
        if linears[0] in sources:
            continue
        reason = next(filter(None, (reasons.get(p, unknown) for p in linears)), None)
        if len(paths) > 1 and not reason and not _fusible(*map(modules.get, paths)):
            reason = unknown
        if reason:
            skipped.append((paths[0], reason))
            continue
        s, head, last = kind.SECTIONS, modules[paths[0]], _core(modules[paths[-1]])
        layers = [_read(modules[path], rank, rng) for path in linears]
        if s > 1:
            layers = [[np.concatenate(p, int(i == 2)) for i, p in enumerate(zip(*layers))]]
        gamma = [_array(head.weight)] if len(paths) > 1 else []
        factors = [factor for layer in layers for factor in layer[2:]]
        biases = [_core(modules[path]).bias for path in linears[-s:]]
        if torch:
            def place(part):
                return [torch.tensor(t, device=last.weight.device) for t in part]

            with torch.inference_mode(False):  # autograd cannot use inference tensors
                factors = [*map(torch.nn.Parameter, place(factors))]
                # Moving an original to the CPU must not move the bias that its slot adds.
                biases = [bias if bias is None else bias.detach() for bias in biases]
                if native:
                    gamma, *layers = map(place, (gamma, *layers))
        group = _Group(
            engine=kind(*gamma, *layers, lora_scale=scale, mode=backend_mode,
                        eps=getattr(head, "eps", 0)),
            factors=factors, biases=biases, run=run, convert=convert, first=len(paths) - s)
        for i, path in enumerate(linears):
            sources[path] = *factors[i // s * 2:][:2], i % s, s
        installed += [(*nodes[p], slot_type(group, stage)) for stage, p in enumerate(paths)]
    require(installed, Fault.ZERO_MATCHES, f"nothing to patch; skipped {skipped[:8]}")
    for parent, name, _, slot in installed:
        setattr(parent, name, slot)
    devices = {}
    if retention is OriginalWeightRetention.RELEASE_ORIGINAL:
        installed = []
    elif retention is OriginalWeightRetention.RETAIN_ON_CPU:
        originals = {id(original): original for _, _, original, _ in installed}
        for key, original in originals.items():
            devices[key] = getattr(getattr(_core(original), "weight", None), "device", None)
            if callable(getattr(original, "to", None)):
                original.to("cpu")
    return PatchHandle(
        model, PatchReport((*sources,), (*skipped,)), rank, float(alpha), sources, installed,
        retention, devices)


patch_lora_training = patch_dit_lora_training


def unpatch_dit_lora_training(handle):
    """Restore the original modules. The factors stay in the handle."""
    intact = [getattr(parent, name) is slot for parent, name, _, slot in handle.installed]
    released = handle.original_weight_retention is OriginalWeightRetention.RELEASE_ORIGINAL
    require(not released and intact and all(intact), Fault.NOT_PATCHED,
            "originals released; patch with a RETAIN_* policy" if released else "not in place")
    for parent, name, original, _ in handle.installed:
        device = handle.original_devices.get(id(original))
        if device is not None and callable(getattr(original, "to", None)):
            original.to(device)
        setattr(parent, name, original)
    handle.installed, handle.original_devices = [], {}


_AB = "lora_A.weight", "lora_B.weight"
_KOHYA = "lora_unet_", "lora_down.weight", "lora_up.weight"
_KEYS = dict(zip(AdapterFormat, (  # key prefix, names of A and B
    ("transformer.", *_AB), ("diffusion_model.", *_AB), _KOHYA, _KOHYA)))


def export_lora_safetensors(handle, path, adapter_format=AdapterFormat.PEFT_DIFFUSERS):
    """Write the factors of a PatchHandle as FP32."""
    (prefix, down, up), factors = _KEYS[adapter_format], handle.factors()
    names = {p.replace(".", "_") if prefix.endswith("_") else p: p for p in factors}
    require(len(names) == len(factors), Fault.BAD_ARGUMENT, "flattened paths collide")
    config = json.dumps({f"{prefix}r": handle.rank, f"{prefix}lora_alpha": handle.alpha,
                         f"{prefix}target_modules": [*factors]})
    header, data = {"__metadata__": {"lora_adapter_metadata": config}}, bytearray()
    for short, name in names.items():
        a, b, alpha = factors[name]
        tensors = {down: a.T, up: b, "alpha": np.float32(alpha)}
        if adapter_format == AdapterFormat.PEFT_DIFFUSERS:
            del tensors["alpha"]  # diffusers takes it from the metadata
        for key, t in tensors.items():
            begin = len(data)
            data += t.astype("<f4").tobytes()
            header[f"{prefix}{short}.{key}"] = {
                "dtype": "F32", "shape": t.shape, "data_offsets": [begin, len(data)]}
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    Path(path).write_bytes(len(text).to_bytes(8, "little") + text + data)
    return Path(path)


def load_lora_safetensors(path, adapter_format=AdapterFormat.PEFT_DIFFUSERS):
    """LoRAFactors by path. The "lora_unet_" formats have "_" in place of the dots."""
    (prefix, down, up), blob = _KEYS[adapter_format], Path(path).read_bytes()
    start, found = 8 + int.from_bytes(blob[:8], "little"), {}
    header, data = json.loads(blob[8:start]), blob[start:]
    config = json.loads(header.pop("__metadata__", {}).get("lora_adapter_metadata", "{}"))
    ends = [e["data_offsets"][1] for e in header.values() if e["dtype"] == "F32"]
    require(len(ends) == len(header) and len(data) == max(ends, default=0),
            Fault.BAD_FILE, "not an intact FP32 file")
    tensors = {key: np.frombuffer(data[slice(*e["data_offsets"])], "<f4").reshape(e["shape"])
               for key, e in header.items()}
    for key in [key for key in tensors if key.startswith(prefix) and key.endswith(down)]:
        stem = key.removesuffix(down)
        if stem + up in tensors:
            a, b = tensors.pop(key).T, tensors.pop(stem + up)
            alpha = tensors.pop(stem + "alpha", config.get(prefix + "lora_alpha", a.shape[1]))
            found[stem[len(prefix):-1]] = LoRAFactors(a, b, float(alpha))
    require(found and not tensors, Fault.BAD_FILE, f"unpaired keys {[*tensors][:4]}")
    return found
