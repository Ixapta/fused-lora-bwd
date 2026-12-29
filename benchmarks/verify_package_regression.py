"""Audit a checkout before a release. Needs no GPU.

    python benchmarks/verify_package_regression.py [--repo-root DIR] [--receipt FILE]

Prints sorted JSON. Exit codes: 0 pass, 1 fail, 2 bad usage or an unreadable input.
"""

import argparse
import json
import sys
from pathlib import Path

import fused_lora_bwd.release_gate as gate


def _audit(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--receipt", type=Path)
    options = parser.parse_args(argv)
    receipt = None
    if options.receipt is not None:
        receipt = json.loads(options.receipt.read_text())
        if receipt is None:
            raise ValueError("the receipt is null")
    return gate.run_release_regression_gate(options.repo_root, receipt)


def run_regression_cli(argv):
    try:
        report = _audit(argv)
        status = int(report.verdict != gate.RegressionVerdict.PASS)
        document = report._asdict()
        document["ratios"] = {
            workload: {name: {arm: ratio._asdict() for arm, ratio in arms.items()}
                       for name, arms in candidates.items()}
            for workload, candidates in report.ratios.items()}
    except (SystemExit, OSError, ValueError, SyntaxError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        status, document = 2, {"verdict": gate.RegressionVerdict.FAIL, "error": "invalid input"}
    print(json.dumps(document, sort_keys=True, indent=1))
    return status


if __name__ == "__main__":
    sys.exit(run_regression_cli(sys.argv[1:]))
