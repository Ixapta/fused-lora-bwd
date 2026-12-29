import inspect
import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import fused_lora_bwd.dit_lora_fixtures as fx
import fused_lora_bwd.lora_bwd_oracle as oracle
import fused_lora_bwd.lora_bench_contract as sota

E, Kind, Acc, Adv = fx.ExpectedOutcome, fx.XSourceKind, fx.Accumulation, fx.Adversarial
FP8, NF4 = fx.BaseQuant
MUSUBI, AITK, PIPE = sota.TrainerKind
WAN, FLUX, HUNYUAN, LTX = fx.DitFamily
CATALOG = fx.build_fixture_catalog(7)
VALID = [case for case in CATALOG.cases if case.expected is E.VALID]


def pick(adversarial, quant=FP8, acc=Acc.FP32, kind=Kind.BOUNDARY_RETAINED):
    want = (adversarial, quant, acc, kind)
    return next(
        c for c in CATALOG.cases if c.rank in (8, 16)
        and (c.adversarial, c.base.quant, c.accumulation, c.x_source.kind) == want
    )


def decode(quant, codes, scales, d_in, block):
    arrays = np.array(codes, np.uint8), np.array(scales, np.float32)
    return oracle.dequantize_base(fx.QuantizedBase(quant, *arrays, 1, d_in, block))[0]


def refused(call, *args):
    with pytest.raises(fx.Rejection) as caught:
        call(*args)
    return caught.value.code


def test_catalog_is_deterministic_and_complete():
    assert fx.build_fixture_catalog(7).manifest_bytes() == CATALOG.manifest_bytes()
    assert fx.build_fixture_catalog(8).manifest_bytes() != CATALOG.manifest_bytes()
    seen = {(c.family, c.base.quant, c.accumulation) for c in VALID}
    assert seen == {(f, q, a) for f in fx.DitFamily for q in fx.BaseQuant for a in Acc}
    assert {c.role for c in VALID} == set(fx.LayerRole)
    assert {c.rank for c in VALID} == {1, 2, 4, 8, 16, 32, 64, 128}
    assert {c.adversarial for c in CATALOG.cases} == set(Adv)
    for spec in CATALOG.families:
        dims = [spec.hidden, spec.tokens, *(g.count for g in spec.groups)]
        dims += [d for g in spec.groups for x in g.layers for d in (x.d_in, x.d_out)]
        assert all(d.value > 0 for d in dims)
        assert all(d.provenance.startswith(("verified: ", "assumed ")) for d in dims)


def test_fp8_and_nf4_decode_tables():
    codes = [c for c in range(256) if c & 127 != 127]
    got = decode(FP8, codes, [1], 254, 254)
    want = []
    for code in codes:
        exponent, mantissa = code >> 3 & 15, code & 7
        size = (8 + mantissa) * 2.0 ** (exponent - 10) if exponent else mantissa * 2.0**-9
        want.append(-size if code >> 7 else size)
    assert got.tolist() == want
    assert (got[0x7E], got[1], got[0x38], got[8]) == (448, 2**-9, 1, 2**-6)
    assert np.signbit(got).tolist() == [code >= 128 for code in codes]
    for code in (0x7F, 0xFF):
        assert refused(decode, FP8, [code], [1], 1, 1) is E.NAN_BASE_CODE
    table = [-1, -0.696193, -0.525073, -0.394917, -0.284441, -0.184773, -0.091050, 0,
             0.079580, 0.160930, 0.246112, 0.337915, 0.440710, 0.562617, 0.722957, 1]
    packed = [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]
    np.testing.assert_allclose(decode(NF4, packed, [1], 16, 16), table, rtol=0, atol=6e-7)
    for quant, ones in ((FP8, [0x38] * 5), (NF4, [0xFF, 0xFF, 0xF0])):
        assert decode(quant, ones, [1, 10, 100], 5, 2).tolist() == [1, 1, 10, 10, 100]


def test_parity_and_directional_derivatives_on_every_valid_case():
    assert oracle.L_INF_LIMIT == {Acc.BF16: 1e-3, Acc.FP32: 1e-5}
    assert oracle.COS_SIM_LIMIT == 0.99999
    ties = oracle.bf16_round(np.float32([1 + 2**-8, 1 + 3 * 2**-8]))
    assert ties.tolist() == [1, 1 + 2**-6]
    for case in VALID:
        got, want = oracle.checkpoint_backward(case), oracle.reference_backward(case)
        report = oracle.evaluate_gradient_parity(got, want)
        frozen = case.x_source.kind is Kind.FROZEN_A
        assert report.verdict == ("pass_a_absent_not_standard_lora" if frozen else "pass")
        assert [m.name for m in report.metrics] == ["dA", "dB", "dX"][frozen:]
        errors = oracle.directional_derivative_check(case)
        assert set(errors) == set("XAB") and max(errors.values()) <= 1e-8, case.ordinal


def test_data_dependencies_and_null_space():
    assert list(inspect.signature(oracle.grad_b_from_h).parameters) == ["dy", "h", "s"]
    assert list(inspect.signature(oracle.grad_x_from_dy).parameters) == "dy base a p s".split()
    case = pick(Adv.NONE)
    x, q = case.x_source.x, np.linalg.qr(case.a.astype(np.float64))[0]
    z = np.random.default_rng(0).standard_normal(x.shape)
    moved = (x + z - z @ q @ q.T).astype(np.float32)
    other = replace(case, x_source=replace(case.x_source, x=moved))
    h, h_moved = (oracle.make_checkpoint(c).h for c in (case, other))
    old, new = oracle.checkpoint_backward(case), oracle.checkpoint_backward(other)
    assert np.abs(h - h_moved).max() < 1e-5 and np.abs(old.d_b - new.d_b).max() < 1e-4
    assert np.array_equal(old.d_x, new.d_x)
    assert np.abs(old.d_a - new.d_a).max() > 1


def test_x_source_contract():
    case = pick(Adv.NONE, kind=Kind.BLOCK_REPLAY)
    x = fx.replay_block_input(case.x_source)
    replayed = oracle.checkpoint_backward(case)
    assert oracle.make_checkpoint(case).x_source.x is None
    assert (replayed.replay_count, replayed.replay_bytes) == (1, 4 * x.size)
    for kind in (Kind.BOUNDARY_RETAINED, Kind.SIBLING_SHARED):
        got = oracle.checkpoint_backward(replace(case, x_source=fx.XSource(kind, x=x)))
        assert np.array_equal(got.d_a, replayed.d_a) and got.replay_count == 0
    frozen = replace(case, x_source=fx.XSource(Kind.FROZEN_A, x=x))
    assert oracle.checkpoint_backward(frozen).d_a is None


@pytest.mark.parametrize("acc", list(Acc))
@pytest.mark.parametrize("quant", list(fx.BaseQuant))
def test_negative_controls_are_detected(quant, acc):
    case = pick(Adv.SQUARE_FULL_RANK, quant, acc)
    good, want = oracle.checkpoint_backward(case), oracle.reference_backward(case)
    saved, s = oracle.make_checkpoint(case), oracle.lora_scale(case)
    poked = good.d_a.copy()
    poked[3, 5] += 0.01 * np.abs(poked).max()
    codes, scales = case.base.codes, case.base.scales

    def with_base(**fields):
        return oracle.checkpoint_backward(replace(case, base=replace(case.base, **fields)), saved)

    faults = [
        replace(good, d_a=good.d_a / s),
        replace(good, d_b=good.d_b / s),
        oracle.checkpoint_backward(replace(case, b=case.b.T), saved),
        oracle.checkpoint_backward(case, replace(saved, h=np.roll(saved.h, 1, axis=0))),
        with_base(scales=np.roll(scales, 1)),
        replace(good, d_a=poked),
    ]
    if quant is NF4:
        faults.append(with_base(codes=(codes >> 4) | (codes << 4)))
    verdicts = [oracle.evaluate_gradient_parity(g, want).verdict for g in (good, *faults)]
    assert verdicts == ["pass"] + ["fail"] * len(faults)


def test_typed_rejections():
    plain = pick(Adv.NONE)
    no_x = replace(plain, x_source=replace(plain.x_source, x=None), expected=E.MISSING_X_SOURCE)
    rejected = [c for c in CATALOG.cases if c.expected is not E.VALID] + [no_x]
    assert {c.expected for c in rejected} == set(E) - {E.VALID}
    for case in rejected:
        for backward in (oracle.reference_backward, oracle.checkpoint_backward):
            assert refused(backward, case) is case.expected


def test_vram_ledger_is_exact_and_unclamped():
    for spec in CATALOG.families:
        ledger = oracle.activation_vram_ledger(spec, 32)
        parts = (ledger.boundary_x_bytes, ledger.h_bytes, ledger.transient_replay_bytes)
        assert all(type(n) is int and n > 0 for n in parts) and sum(parts) == ledger.total_bytes
        ratio = Fraction(ledger.uncheckpointed_bytes, ledger.total_bytes)
        assert ledger.reduction_vs_uncheckpointed == ratio >= 4
        ratio = Fraction(ledger.gradient_checkpointed_bytes, ledger.total_bytes)
        assert ledger.reduction_vs_gradient_checkpointed == ratio < 1
        assert ledger.evidence == "MODELED"
    wan = CATALOG.families[0]
    ledger, unit = oracle.activation_vram_ledger(wan, 32), 75600 * 2
    assert [row.reduction for row in ledger.rows] == [Fraction(160, 1)] * 5 + [432]
    assert ledger.total_bytes == (40 * 5120 + 40 * 6 * 32 + 3 * 5120 + 13824) * unit
    assert ledger.uncheckpointed_bytes == 40 * (3 * 5120 + 13824) * unit
    assert oracle.activation_vram_ledger(wan, 1024).reduction_vs_uncheckpointed < 4
    frozen = oracle.activation_vram_ledger(wan, 32, a_policy=Kind.FROZEN_A)
    assert frozen.reduction_vs_uncheckpointed == 152


def request(trainer=MUSUBI, family=WAN, **fields):
    values = dict(config="job.toml", output_dir="out", rank=32, max_steps=25, seed=0,
                  blocks_to_swap=20)
    return sota.TrainerRequest(trainer, family, **(values | fields))


def test_trainer_argv_is_allowlisted(tmp_path):
    for trainer, spec in sota.TRAINERS.items():
        for family, entry in spec.families.items():
            argv = sota.build_trainer_argv(request(trainer, family), tmp_path)
            assert type(argv) is tuple and all(type(item) is str for item in argv)
            assert argv[: len(spec.launcher)] == spec.launcher
            assert {str(tmp_path / entry[0]), str(tmp_path / "job.toml")} < set(argv)
    argv = sota.build_trainer_argv(request(options=(("--dit", "models/dit"),)), tmp_path)
    assert argv[-2:] == ("--dit", str(tmp_path / "models/dit"))
    assert {"--fp8_base", "--gradient_checkpointing"} < set(argv)
    assert argv[argv.index("--blocks_to_swap") + 1] == "20"


@pytest.mark.parametrize(("code", "fields"), [
    ("unknown_flag", {"options": (("--evil", "1"),)}),
    ("duplicate_flag", {"options": (("--dit", "a"), ("--dit", "b"))}),
    ("unsafe_value", {"options": (("--output_name", "x;reboot"),)}),
    ("unsafe_value", {"config": "$(id)"}),
    ("path_outside_checkout", {"config": "../job.toml"}),
    ("path_outside_checkout", {"output_dir": "/etc"}),
    ("bad_integer", {"blocks_to_swap": 40}),
    ("bad_integer", {"rank": True}),
    ("unsupported_family", {"trainer": AITK, "family": HUNYUAN}),
])
def test_trainer_argv_rejections(code, fields, tmp_path):
    assert refused(sota.build_trainer_argv, request(**fields), tmp_path) == code


def test_probe_reports_availability_without_timings(tmp_path):
    root, pin = tmp_path / "repo", sota.TRAINERS[PIPE].commit
    absent = sota.probe_trainer(PIPE, WAN, root)
    assert absent.status == "UNAVAILABLE" and "absent" in absent.reason
    assert set(vars(absent)) == {"trainer", "family", "status", "reason"}
    assert sota.probe_trainer(PIPE, LTX, root).status == "UNSUPPORTED_FAMILY"
    (root / ".git").mkdir(parents=True)
    (root / "train.py").touch()
    (tmp_path / "deepspeed").touch(mode=0o755)
    for commit, path, want in (("0" * 40, tmp_path, "UNAVAILABLE"), (pin, root, "UNAVAILABLE"),
                               (pin, tmp_path, "AVAILABLE")):
        (root / ".git" / "HEAD").write_text(commit + "\n")
        assert sota.probe_trainer(PIPE, WAN, root, str(path)).status == want


PEAK, END = "[ixapta-bench] peak_vram: 21504 MiB\n", "[ixapta-bench] end: exit_code=0\n"
BAR = "steps:   1%|▏    | {}/1600 [00:52<1:22:11,  3.10{}, avr_loss=0.1]\n"
LOGS = {  # leading text, one timing record, the same record without its unit
    MUSUBI: ("steps:   0%|     | 0/1600 [00:00<?, ?it/s]\r" + BAR.format(1, "s/it"),
             BAR.format(2, "s/it"), BAR.format(2, "")),
    AITK: ("Timer 'job':\n - 0.2000s avg - reset_batch, num = 10\n",
           " - 3.10s avg - train_loop, num = 10\n", " - 3.10 avg - train_loop, num = 10\n"),
    PIPE: ("", "steps: 1 loss: 0.12 iter time (s): 3.10 samples/sec: 0.323\n",
           "steps: 1 loss: 0.12 iter time: 3.10 samples/sec: 0.323\n"),
}


@pytest.mark.parametrize("trainer", list(LOGS))
def test_log_parser_fails_closed(trainer):
    head, line, bare = LOGS[trainer]
    log = sota.parse_trainer_log(trainer, head + line + PEAK + END)
    assert set(log.step_seconds) == {3.1} and log.peak_vram_bytes == 21504 * 2**20
    tail = PEAK + END
    faults = [("non_finite", line.replace("3.10", bad) + tail) for bad in ("nan", "inf")]
    faults += [("non_positive", line.replace("3.10", bad) + tail) for bad in ("0.00", "-3.1")]
    faults += [
        ("truncated", line + PEAK), ("truncated", line[: line.index("3.10") + 3] + "\n" + tail),
        ("duplicate", line + line + tail), ("duplicate", line + PEAK + tail),
        ("no_unit", bare + tail), ("no_unit", line + PEAK.replace(" MiB", "") + END),
        ("missing", line + END),
    ]
    assert refused(sota.parse_trainer_log, trainer, tail) == "log_missing"
    failed = line + PEAK + END.replace("0", "1")
    assert refused(sota.parse_trainer_log, trainer, failed) == "trainer_failed"
    for code, body in faults:
        assert refused(sota.parse_trainer_log, trainer, head + body) == "log_" + code, body


class Interrupted(sota.SpendLedger):
    def _publish(self, temporary):
        raise OSError("interrupted before replacement")


WORKER = """
import sys, pathlib
import fused_lora_bwd.lora_bench_contract as sota
ledger = sota.SpendLedger(pathlib.Path(sys.argv[1]), 100)
for index in range(5):
    try:
        ledger.reserve(f"{sys.argv[2]}-{index}", 7)
    except ValueError as refusal:
        print(refusal.code)
"""


def test_spend_ledger_cap_interruption_and_processes(tmp_path):
    path = tmp_path / "spend.json"
    ledger = sota.SpendLedger(path, 1_000_000)
    assert ledger.reserve("a", 999_999) == 999_999
    before = path.read_bytes()
    assert refused(ledger.reserve, "b", 2) == "over_cap"
    assert refused(ledger.reserve, "a", 1) == "duplicate_reservation"
    with pytest.raises(OSError, match="interrupted"):
        Interrupted(path, 1_000_000).reserve("b", 1)
    assert path.read_bytes() == before and ledger.total() == 999_999
    assert ledger.reserve("b", 1) == 1_000_000
    shared, source = tmp_path / "shared.json", Path(fx.__file__).parents[1]
    workers = [
        subprocess.Popen([sys.executable, "-B", "-c", WORKER, str(shared), f"w{index}"],
                         cwd=source, stdout=subprocess.PIPE, text=True)
        for index in range(4)
    ]
    refusals = "".join(worker.communicate(timeout=60)[0] for worker in workers).split()
    assert [worker.returncode for worker in workers] == [0] * 4
    assert refusals == ["over_cap"] * 6
    assert sota.SpendLedger(shared, 100).total() == 98


def test_benchmark_plan_is_deterministic_and_unmeasured():
    text = sota.build_benchmark_plan().to_json()
    plan = json.loads(text)
    assert text == sota.build_benchmark_plan().to_json()
    assert text == json.dumps(plan, sort_keys=True, indent=1) and "MEASURED" not in text
    cells = {(c["trainer"], c["family"], c["architecture"]) for c in plan["cells"]}
    assert {cell[2] for cell in cells} == {"sm_86", "sm_89", "sm_120", "sm_90a", "sm_100a"}
    assert len(cells) == len(plan["cells"]) == 9 * 5 and len(plan["exclusions"]) == 3


def test_activation_surface_witness(tmp_path):
    def witness():
        catalog = fx.build_fixture_catalog(3)
        case = catalog.cases[0]
        got, want = oracle.checkpoint_backward(case), oracle.reference_backward(case)
        ledger = oracle.activation_vram_ledger(catalog.families[0], 32)
        return json.dumps(dict(
            build_fixture_catalog=len(catalog.cases),
            dequantize_base=oracle.dequantize_base(case.base).shape,
            reference_backward=want.d_a.shape,
            checkpoint_backward=got.d_a.shape,
            evaluate_gradient_parity=oracle.evaluate_gradient_parity(got, want).verdict,
            directional_derivative_check=sorted(oracle.directional_derivative_check(case)),
            activation_vram_ledger=str(ledger.reduction_vs_uncheckpointed),
            build_trainer_argv=sota.build_trainer_argv(request(), Path("/checkout")),
            probe_trainer=sota.probe_trainer(MUSUBI, WAN, tmp_path / "none").status,
            parse_trainer_log=sota.parse_trainer_log(PIPE, LOGS[PIPE][1] + PEAK + END).steps,
            build_benchmark_plan=len(sota.build_benchmark_plan().cells),
        ), sort_keys=True).encode()
    path = tmp_path / "activation_witness.json"
    path.write_bytes(witness())
    assert path.read_bytes() == witness()
    assert b'"evaluate_gradient_parity": "pass"' in path.read_bytes()
