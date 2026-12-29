"""Saved tensors, original weights, double-quantized NF4 and the node clone, all on stand-ins."""

import copy
import json
import re
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import fused_lora_bwd.dit_lora_adapters as lora
from comfyui_nodes.fused_lora_bwd_nodes import IxiLoRABwdModelPatcher
from fused_lora_bwd.dit_lora_fixtures import Rejection

ROOT = Path(__file__).resolve().parents[1]
Retention, Fault = lora.OriginalWeightRetention, lora.Fault
SCALE, RANK = 0.5, 4
PACKED = [tuple(f"{part}{i}" for part in ("w", "sc", "sigma", "rho")) for i in (1, 2)]
TAGS = ["x_sc", "inv", "h", "h1", "u_q", "u_sc", "h2"]
NF4 = np.array([
    -1, -0.69619280, -0.52507305, -0.39491749, -0.28444138, -0.18477343, -0.09105004, 0,
    0.07958030, 0.16093020, 0.24611230, 0.33791524, 0.44070983, 0.56261700, 0.72295684, 1])


class FakeTensor:
    def __init__(self, data, dtype="bf16", device="cuda:0"):
        self.data, self.dtype, self.device = np.asarray(data), dtype, device
        self.shape = self.data.shape

    def reshape(self, *shape):
        return FakeTensor(self.data.reshape(*shape), self.dtype, self.device)

    def detach(self):
        return self.reshape(self.shape)

    cpu = float = detach

    def is_floating_point(self):
        return True

    def numpy(self):
        return self.data


class Context:
    """autograd's ctx under checkpoint(use_reentrant=False): packing drops the live tensors."""

    def save_for_backward(self, *tensors):
        self.packed = [(weakref.ref(t), t.data.copy(), t.dtype, t.device) for t in tensors]

    @property
    def saved_tensors(self):
        return tuple(FakeTensor(*cold) for _, *cold in self.packed)


class Function:
    @classmethod
    def apply(cls, *inputs):
        ctx = Context()
        return cls.forward(ctx, *inputs), ctx, cls.backward


class FakeModule:
    def __call__(self, x):
        return self.forward(x)


class FakeTorch:
    nn = SimpleNamespace(Module=FakeModule)
    autograd = SimpleNamespace(
        Function=Function, function=SimpleNamespace(once_differentiable=lambda f: f))

    @staticmethod
    def as_tensor(t, dtype, device):
        return FakeTensor(getattr(t, "data", t), dtype, device)


class Ops:
    """The extension's signatures. x_q carries X, every other activation just its own tag, and the
    gradients come from the NumPy reference: a lost or swapped tensor cannot go unnoticed."""

    def __init__(self, engine):
        self.twin = lora._Group(engine=engine, convert=np.asarray)

    def run(self, x, ab, *names):
        ys, _ = self.twin.forward_reference(x.data, *(t.data for t in ab))
        return *map(FakeTensor, ys), *(
            FakeTensor(x.data.copy(), "int8") if name == "x_q"
            else FakeTensor([[TAGS.index(name)]]) for name in names)

    def pull(self, dys, x_q, ab, **tagged):
        assert {name: TAGS[t.data.item()] for name, t in tagged.items()} == {k: k for k in tagged}
        inputs = [t.data for t in (x_q, *ab)]
        return [*map(FakeTensor, self.twin.backward_reference(
            [dy.data for dy in dys], inputs, lora._kinds(inputs)))]

    def linear_forward(self, x, w, sc, a, b, scale):
        assert (w, sc, scale) == (*PACKED[0][:2], SCALE)
        return self.run(x, (a, b), "h", "x_q", "x_sc")

    def linear_backward(self, dy, x_q, x_sc, h, w, sc, sigma, rho, a, b, scale, gelu, u_q, u_sc):
        assert ((w, sc, sigma, rho), scale, gelu) == (PACKED[0], SCALE, False)
        assert u_q is x_q and u_sc is x_sc
        return self.pull([dy], x_q, (a, b), x_sc=x_sc, h=h)

    def rmsnorm_qkv_forward(self, x, gamma, w, sc, a, b, scale, eps):
        assert gamma is self.twin.engine.gamma and (w, sc, scale) == (*PACKED[0][:2], SCALE)
        return self.run(x, (a, b), "h", "x_q", "x_sc", "inv")

    def rmsnorm_qkv_backward(
            self, dq, dk, dv, x_q, x_sc, inv, gamma, h, w, sc, sigma, rho, a, b, scale):
        assert gamma is self.twin.engine.gamma
        assert ((w, sc, sigma, rho), scale) == (PACKED[0], SCALE)
        return self.pull([dq, dk, dv], x_q, (a, b), x_sc=x_sc, inv=inv, h=h)

    def rmsnorm_ffn_forward(self, x, gamma, w1, sc1, a1, b1, w2, sc2, a2, b2, scale, eps):
        assert gamma is self.twin.engine.gamma and scale == SCALE
        assert [(w1, sc1), (w2, sc2)] == [names[:2] for names in PACKED]
        return self.run(
            x, (a1, b1, a2, b2), "x_q", "x_sc", "inv", "h1", "u_q", "u_sc", "h2")

    def rmsnorm_ffn_backward(self, dy, x_q, x_sc, inv, gamma, h1, u_q, u_sc, h2, *layers):
        assert gamma is self.twin.engine.gamma and layers[-1] == SCALE
        assert [layers[:4], layers[6:10]] == PACKED
        return self.pull([dy], x_q, (*layers[4:6], *layers[10:12]),
                         x_sc=x_sc, inv=inv, h1=h1, u_q=u_q, u_sc=u_sc, h2=h2)


def project(kind, native):
    """One forward and backward of Projection against engine.forward."""
    rng, s = np.random.default_rng(3), kind.SECTIONS
    layers = [(rng.integers(0, 256, (n, k // 2), "u1"),
               np.float32(rng.uniform(0.1, 1, (n, k // 64))),
               np.float32(rng.normal(size=(k, s * RANK))), np.float32(rng.normal(size=(n, RANK))))
              for n, k in ([(256, 128), (128, 256)] if kind is lora.IxiRMSNormFFN
                           else [(128 * s, 128)])]
    gamma = [] if kind is lora.IxiLoRALinear else [np.float32(rng.uniform(0.5, 2, 128))]
    engine = kind(*gamma, *layers, lora_scale=SCALE, mode="numpy_reference")
    x = np.float32(rng.normal(size=(6, 128)))
    *ys, pull = engine.forward(x)
    dys = [np.float32(rng.normal(size=y.shape)) for y in ys]
    want = pull(*dys)

    used = copy.copy(engine)
    if native:
        used.ops = Ops(engine)
        used.layers = [(*names, *layer[2:]) for names, layer in zip(PACKED, layers)]
    _, apply, convert = lora._torch_backend(FakeTorch)
    group = lora._Group(engine=used, convert=convert)
    inputs = [FakeTensor(x.reshape(2, 3, 128)),
              *(FakeTensor(t, "f32") for layer in layers for t in layer[2:])]
    out, ctx, backward = apply(group, *inputs)
    for y, expected in zip(out, ys, strict=True):
        assert (y.shape, y.dtype) == ((2, 3, 128), "bf16")
        np.testing.assert_array_equal(np.float32(y.data.reshape(6, 128)), np.float32(expected))

    assert not hasattr(ctx, "pullback") and {*vars(ctx)} == {"group", "n_ab", "kinds", "packed"}
    assert {*vars(group)} == {"engine", "convert"}
    assert not any(isinstance(part, FakeTensor) for kind in ctx.kinds for part in kind)
    live = [ref() for ref, *_ in ctx.packed]
    if native:  # A and B, then activations that nothing else keeps alive, and never X
        assert live[:len(inputs) - 1] == inputs[1:]
        assert {*live[len(inputs) - 1:]} == {None}
    else:
        assert live == inputs

    nothing, *grads = backward(ctx, *(FakeTensor(dy.reshape(2, 3, 128)) for dy in dys))
    assert nothing is None
    for grad, given, expected in zip(grads, inputs, want, strict=True):
        assert (grad.shape, grad.dtype) == (given.shape, given.dtype)
        np.testing.assert_array_equal(
            np.float32(grad.data.reshape(expected.shape)), np.float32(expected))
    return len(ctx.packed)


@pytest.mark.parametrize("kind, saved", [
    (lora.IxiLoRALinear, 5), (lora.IxiRMSNormQKV, 6), (lora.IxiRMSNormFFN, 11)])
def test_autograd_owns_every_saved_tensor(kind, saved):
    assert project(kind, native=True) == saved
    assert project(kind, native=False) == (5 if kind is lora.IxiRMSNormFFN else 3)


class Module(SimpleNamespace):
    def named_children(self):
        return [(k, m) for k, m in vars(self).items() if isinstance(m, (Module, lora._Slot))]


class Movable(Module):
    def to(self, device):
        self.moves.append(device)
        self.weight.device = device


class Weight(np.ndarray):
    device = "cuda:1"


def linear(k=128, n=128):
    weight = np.random.default_rng(5).normal(0, 0.1, (n, k)).astype("f4").view(Weight)
    return Movable(in_features=k, out_features=n, bias=None, weight=weight, moves=[])


def quantized(**changes):
    """A bitsandbytes layer with compress_statistics=True. Its weight refers back to it."""
    rng, module = np.random.default_rng(11), linear(256, 128)
    nested = {"absmax": np.float32([0.03, 0.02]), "code": np.linspace(-1, 1, 256, dtype="f4"),
              "blocksize": 256, "state2": None}
    module.weight = rng.integers(0, 256, (128 * 128, 1), "u1").view(Weight)
    module.weight.quant_state = SimpleNamespace(
        quant_type="nf4", blocksize=64, absmax=rng.integers(0, 256, 512, "u1"),
        offset=np.float32(0.05), state2=SimpleNamespace(**nested | changes))
    module.weight.module = module
    return module


def rejects(code, call, *args, **options):
    with pytest.raises(Rejection) as caught:
        call(*args, **options)
    assert caught.value.code is code


def test_default_releases_the_originals(tmp_path):
    dit = Module(plain=linear(), packed=quantized())
    refs = [weakref.ref(t) for m in (dit.plain, dit.packed) for t in (m, m.weight)]
    handle = lora.patch_dit_lora_training(dit, RANK, 8.0)
    assert [ref() for ref in refs] == [None] * 4 and handle.installed == []
    assert handle.original_weight_retention is Retention.RELEASE_ORIGINAL
    assert len(handle.parameters()) == 4
    path = lora.export_lora_safetensors(handle, tmp_path / "lora.safetensors")
    assert {*lora.load_lora_safetensors(path)} == {"plain", "packed"}
    rejects(Fault.NOT_PATCHED, lora.unpatch_dit_lora_training, handle)
    assert isinstance(dit.plain, lora._Slot)


@pytest.mark.parametrize("policy, on_patch, on_unpatch", [
    (Retention.RETAIN_ON_CPU, ["cpu"], ["cpu", "cuda:1"]),
    (Retention.RETAIN_FOR_UNPATCH, [], [])])
def test_retained_originals_come_back(policy, on_patch, on_unpatch):
    dit = Module(a=linear(), b=linear())
    originals = [dit.a, dit.b]
    for _ in range(2):  # an unpatched model can be patched again
        handle = lora.patch_dit_lora_training(dit, RANK, original_weight_retention=policy)
        assert [m.moves for m in originals] == [on_patch] * 2
        lora.unpatch_dit_lora_training(handle)
        assert dit.a is originals[0] and dit.b is originals[1]
        assert [m.moves for m in originals] == [on_unpatch] * 2
        assert [m.weight.device for m in originals] == ["cuda:1"] * 2
        rejects(Fault.NOT_PATCHED, lora.unpatch_dit_lora_training, handle)
        for module in originals:
            module.moves.clear()


@pytest.mark.parametrize("policy", ["keep", None, True])
def test_unknown_retention_is_rejected(policy):
    dit = Module(a=linear())
    rejects(Fault.BAD_ARGUMENT, lora.patch_dit_lora_training, dit,
            original_weight_retention=policy)
    assert type(dit.a) is Movable


def test_double_quantized_nf4():
    module = quantized()
    state, codes = module.weight.quant_state, np.array(module.weight).ravel()
    want = np.array([state.state2.code[q] * state.state2.absmax[i // 256] + 0.05
                     for i, q in enumerate(state.absmax)])
    assert lora._unfit(module) is None
    got = lora._extract_bnb_nf4_absmax(state)
    assert got.dtype == np.float32 and np.abs(got - want).max() < 1e-6
    np.testing.assert_array_equal(
        lora._read(module, RANK, np.random.default_rng(0))[1].ravel(), got)

    weight = NF4[np.stack([codes >> 4, codes & 15], 1)].reshape(-1, 64) * want[:, None]
    x = np.float32(np.random.default_rng(2).normal(size=(5, 256)))
    dense = x @ weight.reshape(128, 256).T
    dit = Module(layer=module)
    lora.patch_dit_lora_training(dit, RANK)
    assert np.linalg.norm(dit.layer(x) - dense) < 0.02 * np.linalg.norm(dense)


@pytest.mark.parametrize("changes", [
    {"code": np.zeros(255, "f4")}, {"code": None}, {"absmax": None}, {"blocksize": 0},
    {"blocksize": 255}, {"state2": SimpleNamespace()}])
def test_malformed_state2_is_skipped(changes):
    bad, dit = quantized(**changes), Module(good=linear())
    assert lora._unfit(bad) is lora.SkipReason.UNSUPPORTED_MODULE
    dit.bad = bad
    report = lora.patch_dit_lora_training(dit, RANK).report
    assert report == (("good",), (("bad", lora.SkipReason.UNSUPPORTED_MODULE),))
    assert dit.bad is bad


class FakeModelPatcher:
    clones = 0

    def __init__(self, diffusion_model):
        self.model = SimpleNamespace(diffusion_model=diffusion_model)

    def clone(self):
        self.clones += 1
        return FakeModelPatcher(copy.deepcopy(self.model.diffusion_model))


def test_node_patches_the_clone():
    model = FakeModelPatcher(Module(a=linear()))
    layer = model.model.diffusion_model.a
    patched, handle = IxiLoRABwdModelPatcher().patch_model(model, RANK, 8.0, "numpy_reference")
    assert model.clones == 1 and patched is not model
    assert model.model.diffusion_model.a is layer
    assert handle.model is patched.model.diffusion_model
    assert isinstance(patched.model.diffusion_model.a, lora._Slot)


def test_torch_extension_source():
    text = (ROOT / "native/cuda/ixapta_lora_v4_torch_ext.inl").read_text()
    body = {name: re.search(rf"^\w+ {name}\(.*?^}}", text, re.M | re.S)[0]
            for name in ("pull", "linear_forward", "rmsnorm_ffn_forward")}
    assert "int split_k = (m >= 4096) ? 16 : ((m >= 512) ? 8 : 2);" in body["pull"]
    assert "at::cat(dy, 1)" not in text and "at::zeros({n, r + nb}" not in text
    assert "torch::mm(x, l.a.to(kBF))" in body["linear_forward"]
    ffn = body["rmsnorm_ffn_forward"]
    order = [ffn.index(part) for part in (
        "LAUNCH(quant_u_and_gelu", "mid[0] = Tensor();", "project<1>(z, fc2")]
    assert order == sorted(order) and "Quantized u" not in ffn
    assert re.findall(r"^\tDEF\((\w+)\);$", text, re.M) == [
        "pack_nf4_v3", "linear_forward", "linear_backward", "rmsnorm_qkv_forward",
        "rmsnorm_qkv_backward", "rmsnorm_ffn_forward", "rmsnorm_ffn_backward"]


def test_activation_surface_witness(tmp_path):
    assert threading.current_thread() is threading.main_thread()
    module = quantized()
    facts = {"_torch_backend": project(lora.IxiRMSNormFFN, native=True),
             "_unfit": lora._unfit(module),
             "_read": [t.shape for t in lora._read(module, RANK, np.random.default_rng(0))]}
    model = FakeModelPatcher(Module(a=linear()))  # deepcopy would lose a quant_state
    _, handle = IxiLoRABwdModelPatcher().patch_model(model, RANK, 8.0, "numpy_reference")
    facts["IxiLoRABwdModelPatcher"] = handle.report
    kept = lora.patch_dit_lora_training(
        model.model.diffusion_model, RANK, original_weight_retention="retain_on_cpu")
    facts["patch_dit_lora_training"] = kept.report
    lora.unpatch_dit_lora_training(kept)
    facts["unpatch_dit_lora_training"] = kept.installed
    path = tmp_path / "witness.json"
    path.write_text(json.dumps(facts, sort_keys=True))
    assert len(json.loads(path.read_text())) == 6
