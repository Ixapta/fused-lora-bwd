"""The release gate on this checkout, and on copies with one defect each. Needs no GPU."""

import json
import shutil
from hashlib import sha256
from pathlib import Path
from statistics import quantiles, variance

import pytest

import benchmarks.repro_vs_bnb_peft as repro
import benchmarks.verify_package_regression as regression
import fused_lora_bwd as package
import fused_lora_bwd.release_gate as gate
from fused_lora_bwd.v4_cuda_bridge import EXPECTED_V4_KERNELS, V4_OPCODES

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
FAULT = gate.ReleaseFault


def codes(faults):
    return {code for code, _ in faults}


def swap(text, old, new):
    assert old in text
    return text.replace(old, new, 1)


@pytest.fixture
def checkout(tmp_path):
    for name in (*gate.REQUIRED, "src/fused_lora_bwd/release_gate.py",
                 "benchmarks/repro_vs_bnb_peft.py", "benchmarks/verify_package_regression.py"):
        path = tmp_path / "repo" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)  # drops a read-only mode
    return tmp_path / "repo"


def make_receipt():
    """A synthetic receipt with the least PTX that names every kernel and opcode."""
    ptx = ""
    for kernel in EXPECTED_V4_KERNELS:
        name, _, flag = kernel.rstrip(">").partition("<")
        symbol = f"_ZN9ixapta_v4{len(name)}{name}" + (f"ILi{flag}EEv" if flag else "Ev")
        ptx += f".entry {symbol}(\n)\n{{\n{' '.join(V4_OPCODES)} // {kernel}\nret;\n}}\n"
    digests = dict(gate.inspect_v4_ptx(ptx).records)
    samples = [1.04, 1.05, 1.06, 1.07, 1.08]
    low, _, high = quantiles(samples, method="inclusive")
    return {
        "tier": "wheel_verified", "gpu_model": "NVIDIA L4", "run_count": 5,
        "flux_speedups_vs_bf16_compile": samples, "variance": variance(samples),
        "iqr": high - low, "sanitizer_errors": 0, "source_sha256": gate.source_digests(ROOT),
        "ptx": ptx, "ptx_sha256": digests}


def test_ratios_follow_from_raw_numbers():
    ratios = gate.compute_pareto_ratios(gate.l4_baseline_ledger())
    for workload, arm, speedup, vram in (
        (gate.WAN, "bnb_nf4", 1.30, -39.3), (gate.WAN, "bnb_nf4_ckpt", 1.81, 22.4),
        (gate.WAN, "bf16_compile", 1.05, -50.2), (gate.FLUX, "bnb_nf4", 1.33, -48.7),
        (gate.FLUX, "bnb_nf4_ckpt", 1.84, 110.4), (gate.FLUX, "bf16_compile", 1.06, -54.2),
    ):
        ratio = ratios[workload]["ixapta_v4"][arm]
        assert (round(ratio.speedup, 2), round(ratio.vram_percent, 1)) == (speedup, vram)
    slower = gate.l4_baseline_ledger()
    rows = [row._replace(ms=2 * row.ms) if row.arm == "ixapta_v4" else row
            for row in slower.measurements]
    changed = gate.compute_pareto_ratios(slower._replace(measurements=rows))
    assert round(changed[gate.WAN]["ixapta_v4"]["bnb_nf4"].speedup, 2) == 0.65


def test_live_repository_with_witness(tmp_path, capsys):
    ledger = gate.l4_baseline_ledger()
    assert gate.verify_readme_consistency(README, ROOT, ledger) == ()
    report = gate.run_release_regression_gate(ROOT)
    assert (report.verdict, report.faults) == ("pass", ())
    assert report.tier == gate.EvidenceTier.L4_BASELINE_RECORDED

    assert regression.run_regression_cli([]) == 0
    audited = capsys.readouterr().out
    assert regression.run_regression_cli(["--repo-root", str(ROOT)]) == 0
    assert capsys.readouterr().out == audited

    assert repro.run_repro_cli(["--mode", "dry-run-plan"]) == 0
    planned = capsys.readouterr().out
    assert repro.run_repro_cli(["--mode", "dry-run-plan"]) == 0
    assert capsys.readouterr().out == planned
    plan = json.loads(planned)
    assert planned == json.dumps(plan, sort_keys=True, indent=1) + "\n"
    assert "measured" not in planned.lower()
    assert [case["workload"] for case in plan["matrix"]] == [
        *ledger.single_layer, gate.WAN, gate.FLUX]
    for case in plan["matrix"]:
        assert {*case["results"]} == {
            "bnb_nf4", "bnb_nf4_ckpt", "bf16_compile", "bf16_compile_ckpt", "ixapta_v4",
            "ixapta_v4_ckpt"}
        for result in case["results"].values():
            assert {"variance_ms2", "iqr_ms", "peak_mb"} < {*result}
            assert {*result.values()} == {None}

    assert package.release_gate is gate and "release_gate" in package.__all__
    assert package.__version__ == "0.1.0"
    witness = {"plan": plan, "gate": json.loads(audited), "ratios": report.ratios}
    (tmp_path / "witness.json").write_text(json.dumps(witness, sort_keys=True))


@pytest.mark.parametrize("old, new, fault", [
    ("| 1.30x |", "| 1.31x |", FAULT.README_RATIO),
    ("| -39.3% |", "| -39.4% |", FAULT.README_RATIO),
    ("The 1.06x and", "The 1.60x and", FAULT.README_RATIO),
    ("| 431.76 |", "| 413.76 |", FAULT.README_TABLE),
    ("| `bf16_compile` | 454.88", "| bf16_compile | 454.88", FAULT.README_TABLE),
    ("](LICENSE)", "](LICENCE)", FAULT.README_LINK),
    ("](LICENSE)", "](../)", FAULT.README_LINK),
    ("def train(", "def train((", FAULT.README_SNIPPET),
    ("Status:", "Kiwi status:", FAULT.README_TOKEN),
])
def test_readme_defects(old, new, fault, monkeypatch):
    kiwi = sha256(b"kiwi").hexdigest()[:8]  # stands in for a real name
    monkeypatch.setattr(gate, "FORBIDDEN_WORDS", gate.FORBIDDEN_WORDS | {kiwi})
    text = swap(README, old, new)
    assert codes(gate.verify_readme_consistency(text, ROOT, gate.l4_baseline_ledger())) == {fault}


@pytest.mark.parametrize("name, old, new, fault", [
    ("native/cuda/ixapta_lora_v4_common.cuh", "void pack_nf4_bricks_kernel", "void renamed",
     FAULT.MISSING_KERNEL),
    ("native/cuda/ixapta_lora_v4.cu", "IXAPTA_EMIT(i8tc_v3_dx_kernel, false, true)", "",
     FAULT.MISSING_KERNEL),
    ("setup.py", '"cuda/*.inl", ', "", FAULT.PACKAGING),
    ("LICENSE", "MIT", "Other", FAULT.PACKAGING),
    ("pyproject.toml", '"0.1.0"', '"0.2.0"', FAULT.PACKAGING),
    ("comfyui_nodes/fused_lora_bwd_nodes.py", "IxiLoRABwdTrainStep, IxiLoRABwdExport",
     "IxiLoRABwdExport", FAULT.NODE_PACK),
])
def test_package_defects(checkout, capsys, name, old, new, fault):
    assert gate.run_release_regression_gate(checkout).verdict == "pass"
    path = checkout / name
    path.write_text(swap(path.read_text(), old, new))
    assert codes(gate.run_release_regression_gate(checkout).faults) == {fault}
    assert regression.run_regression_cli(["--repo-root", str(checkout)]) == 1
    path.unlink()
    assert gate.run_release_regression_gate(checkout).faults == ((FAULT.MISSING_FILE, name),)


def test_receipts(tmp_path, capsys):
    good = make_receipt()
    report = gate.run_release_regression_gate(ROOT, good)
    assert (report.faults, report.tier) == ((), gate.EvidenceTier.WHEEL_VERIFIED)
    source, kernel = gate.SOURCES[0], EXPECTED_V4_KERNELS[0]
    slow = [0.99, 0.995, 1.05, 1.07, 1.08]
    for change, fault in (
        ({"source_sha256": good["source_sha256"] | {source: "0" * 64}},
         FAULT.RECEIPT_SOURCE_DIGEST),
        ({"ptx_sha256": good["ptx_sha256"] | {kernel: "0" * 64}}, FAULT.RECEIPT_PTX_DIGEST),
        ({"ptx": good["ptx"].replace("ret;", "nop; ret;", 1)}, FAULT.RECEIPT_PTX_DIGEST),
        ({"ptx": good["ptx"].replace(".entry ", ".func ", 1)}, FAULT.MISSING_KERNEL),
        ({"sanitizer_errors": 1}, FAULT.RECEIPT_SANITIZER),
        ({"variance": 0.0}, FAULT.RECEIPT_STATISTICS), ({"iqr": 0.0}, FAULT.RECEIPT_STATISTICS),
        ({"run_count": 6}, FAULT.RECEIPT_STATISTICS),
        ({"flux_speedups_vs_bf16_compile": slow}, FAULT.RECEIPT_CLAIM),
        ({"gpu_model": "NVIDIA T4"}, FAULT.RECEIPT_SCHEMA), ({"extra": 1}, FAULT.RECEIPT_SCHEMA),
        ({"sanitizer_errors": False}, FAULT.RECEIPT_SCHEMA),
    ):
        report = gate.run_release_regression_gate(ROOT, good | change)
        assert report.verdict == "fail" and fault in codes(report.faults)
        assert report.tier == gate.EvidenceTier.L4_BASELINE_RECORDED
    assert codes(gate.run_release_regression_gate(ROOT, []).faults) == {FAULT.RECEIPT_SCHEMA}

    path = tmp_path / "receipt.json"
    for text, status in (json.dumps(good), 0), ("{}", 1), ("null", 2), ("{", 2):
        path.write_text(text)
        assert regression.run_regression_cli(["--receipt", str(path)]) == status
        json.loads(capsys.readouterr().out)


def test_bad_usage_and_missing_hardware(capsys, monkeypatch):
    for argv in [], ["--mode", "quick"], ["--mode"], ["--help"]:
        assert repro.run_repro_cli(argv) == 2
    assert regression.run_regression_cli(["--unknown"]) == 2
    capsys.readouterr()
    monkeypatch.setattr(repro.importlib.util, "find_spec", lambda name: None)
    for mode, missing in ("local-gpu", "bitsandbytes"), ("modal-l4", "modal"):
        assert repro.run_repro_cli(["--mode", mode]) == 1
        document = json.loads(capsys.readouterr().out)
        assert document["status"] == "unavailable" and missing in document["missing"]
        assert "pip install" in document["fix"]


def test_summary_statistics():
    result = repro.summarize([1.0, 2.0, 3.0, 4.0, 10.0], 2**21)
    assert (result["median_ms"], result["iqr_ms"], result["peak_mb"]) == (3.0, 2.0, 2.0)
    assert result["variance_ms2"] == 12.5
