"""Offline nvcc build gate. It compiles and inspects the CUDA kernels but never runs them, so
PASSED says nothing about CUDA parity or speed."""

import re
import subprocess
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import NamedTuple

from fused_lora_bwd.dit_lora_fixtures import require

_NATIVE_SENTINEL = Path("cuda/ixapta_lora_v4.cu")


def _resolve_native_root(module_file: Path | str | None = None) -> Path:
    """The checkout's native/, else the _native/ that a wheel bundles beside this module."""
    origin = Path(__file__ if module_file is None else module_file).resolve()
    packaged = origin.parent / "_native"
    checkout = origin.parents[2] / "native" if len(origin.parents) > 2 else packaged
    for root in (checkout, packaged):
        if (root / _NATIVE_SENTINEL).is_file():
            return root
    return checkout


NATIVE_ROOT = _resolve_native_root()
KERNEL_SOURCE = NATIVE_ROOT / "cuda" / "lora_bwd_kernels.cu"
BUILD_SCRIPT = NATIVE_ROOT / "build_kernels.sh"
TOOLCHAIN = Path("/usr/local/cuda/bin")
ARCHITECTURES = ("sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120")
_STEPS = ("h", "p", "db", "da", "dx_fp8", "dx_nf4", "y_fp8", "y_nf4")
EXPECTED_KERNELS = [f"ixapta_lbd_{step}_{mode}" for step, mode in product(_STEPS, ("fp32", "bf16"))]

GateStatus = StrEnum("GateStatus", "PASSED FAILED TOOLCHAIN_ABSENT")
GateFault = StrEnum("GateFault", "BAD_CONFIG FAST_MATH")


@dataclass(frozen=True)
class KernelBuildConfig:
    """The kernel macros, range-checked by the kernel header, and the optimization level."""

    tile_m: int = 32
    tile_n: int = 16
    tile_k: int = 32
    stages: int = 2
    vec_width: int = 4
    opt_level: int = 3

    def __post_init__(self) -> None:
        integers = all(type(value) is int for value in vars(self).values())
        require(integers and 0 <= self.opt_level <= 3, GateFault.BAD_CONFIG, str(self))

    def macros(self) -> tuple[str, ...]:
        *settings, _ = vars(self).items()
        return tuple(f"-DIXAPTA_LBD_{name.upper()}={value}" for name, value in settings)


def uses_fast_math(text: str) -> bool:
    return "fast_math" in text.lower().replace("-", "_")


def assemble_nvcc_argv(
    config: KernelBuildConfig, output: Path, targets: Sequence[str], toolchain: Path = TOOLCHAIN,
    extra: Sequence[str] = (), native_root: Path | None = None,
) -> tuple[str, ...]:
    """A cubin for one architecture; for several a fatbin and its cubins, by two jobs.
    nvcc's own level covers host code only, so ptxas gets it too."""
    level, kind = config.opt_level, ("--cubin",)
    source = (KERNEL_SOURCE if native_root is None
              else Path(native_root) / "cuda" / "lora_bwd_kernels.cu")
    if len(targets) > 1:
        kind = ("--fatbin", "--threads=2", "--keep", f"--keep-dir={output.parent}")
    argv = (
        str(toolchain / "nvcc"), "-std=c++20", *kind,
        f"--optimize={level}", f"--ptxas-options=--verbose,--opt-level={level}",
        *(f"--generate-code=arch=compute_{arch[3:]},code={arch}" for arch in targets),
        *config.macros(), *extra, "-o", str(output), str(source),
    )
    require(not uses_fast_math(" ".join(argv)), GateFault.FAST_MATH, "fast math is forbidden")
    return argv


class KernelUsage(NamedTuple):
    kernel: str
    architecture: str
    stack_frame: int
    spill_stores: int
    spill_loads: int


class SassFunction(NamedTuple):
    kernel: str
    architecture: str
    local_opcodes: int  # LDL and STL
    complete: bool
    sha256: str


class Audit(NamedTuple):
    records: tuple = ()  # of KernelUsage or SassFunction
    faults: tuple[str, ...] = ()


def _faults(rows: Iterable[tuple], targets: Sequence[str], *clean: object) -> tuple[str, ...]:
    """Demand exactly one clean row per expected kernel and architecture."""
    found, want = Counter(rows), Counter(product(EXPECTED_KERNELS, targets, *zip(clean)))
    return (*(f"extra {row}" for row in found - want), *(f"missing {row}" for row in want - found))


_USAGE = re.compile(
    r"Compiling entry function '(\w+)' for '(\w+)'\s*\nptxas info\s*: Function properties for \1\s*"
    r"\n.*?(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s*\n"
    r"ptxas info\s*: Used \d+ registers"
)


def parse_ptxas_log(text: str, targets: Sequence[str]) -> Audit:
    """Demand zero bytes of stack frame, spill stores and spill loads."""
    rows = [KernelUsage(*row[:2], *map(int, row[2:])) for row in _USAGE.findall(text)]
    stray = ("a stack record belongs to no kernel",) * (text.count("stack frame") != len(rows))
    return Audit(tuple(rows), stray + _faults(rows, targets, 0, 0, 0))


def parse_sass(text: str, targets: Sequence[str]) -> Audit:
    """Demand complete kernels free of LDL and STL."""
    _, *sections = re.split(r"(?m)^\s*code for (sm_\w+)\s*$", text)
    rows = []
    for arch, section in zip(sections[0::2], sections[1::2]):
        _, *parts = re.split(r"(?m)^\s*Function : (\w+)\s*$", section)
        for name, body in zip(parts[0::2], parts[1::2]):
            code = "\n".join(re.findall(r"(?m)^\s*/\*[0-9a-f]{4,}\*/\s+(.*?);", body))
            complete = "EXIT" in code and bool(re.search(r"(?m)^\s*\.{10}\s*$", body))
            local, digest = len(re.findall(r"\b(?:LDL|STL)\b", code)), sha256(code.encode())
            rows.append(SassFunction(name, arch, local, complete, digest.hexdigest()))
    return Audit(tuple(rows), _faults([row[:4] for row in rows], targets, 0, True))


def run_tool(*argv: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=600)


def scan_sass(artifact: Path, targets: Sequence[str], toolchain: Path = TOOLCHAIN) -> Audit:
    """Audit the cuobjdump disassembly of a cubin or fatbin."""
    dump = run_tool(toolchain / "cuobjdump", "--dump-sass", artifact)
    records, faults = parse_sass(dump.stdout, targets)
    return Audit(records, (f"cuobjdump: {dump.stderr}",) * (dump.returncode != 0) + faults)


class ArtifactRecord(NamedTuple):
    architectures: tuple[str, ...]
    path: Path
    sha256: str
    argv: tuple[str, ...]
    compiler_version: str
    log: str
    usages: tuple[KernelUsage, ...]
    sass: tuple[SassFunction, ...]
    faults: tuple[str, ...]


class GateReport(NamedTuple):
    status: GateStatus
    faults: tuple[str, ...]
    artifacts: tuple[ArtifactRecord, ...] = ()
    evidence: str = "COMPILE_ONLY"


def build_artifacts(
    output_dir: Path, config: KernelBuildConfig, targets: tuple[str, ...], toolchain: Path = TOOLCHAIN
) -> tuple[ArtifactRecord, ...]:
    """Audit one nvcc run: a cubin, or a fatbin and then the cubins inside it."""
    banner = run_tool(toolchain / "nvcc", "--version").stdout
    version = "".join(re.findall(r"\bV(\d+\.\d+\.\d+)", banner))
    main = output_dir / f"{'_'.join(targets)}.bin"
    outputs, kept = {main: targets}, f"{KERNEL_SOURCE.stem}.compute_"
    if len(targets) > 1:
        outputs |= {output_dir / f"{kept}{arch[3:]}.cubin": (arch,) for arch in targets}
    for path in outputs:
        path.unlink(missing_ok=True)  # stale files must not hide a failed build
    argv = assemble_nvcc_argv(config, main, targets, toolchain)
    done = run_tool(*argv)
    log = done.stdout + done.stderr

    def audit(path: Path) -> ArtifactRecord:
        archs, own, data = outputs[path], log, path.read_bytes() if path.is_file() else b""
        if path != main:
            own = "\n".join(row[0] for row in _USAGE.finditer(log) if row[2] in archs)
        faults = (f"nvcc version {version!r}",) * (not version.startswith("13.0."))
        usage = sass = Audit()
        if done.returncode != 0 or not data:
            faults += (f"{path.name}: nvcc exit {done.returncode}, {len(data)} bytes: {log}",)
        else:
            usage, sass = parse_ptxas_log(own, archs), scan_sass(path, archs, toolchain)
        return ArtifactRecord(
            archs, path, sha256(data).hexdigest(), argv, version, own,
            usage.records, sass.records, faults + usage.faults + sass.faults,
        )

    with ThreadPoolExecutor(2) as pool:
        return tuple(pool.map(audit, outputs))


def run_build_gate(
    output_dir: Path, config: KernelBuildConfig = KernelBuildConfig(), toolchain: Path = TOOLCHAIN,
    script: Path = BUILD_SCRIPT,
) -> GateReport:
    absent = [name for name in ("nvcc", "ptxas", "cuobjdump") if not (toolchain / name).is_file()]
    if absent:
        return GateReport(GateStatus.TOOLCHAIN_ABSENT, (f"{toolchain} lacks {absent}",))
    if uses_fast_math(script.read_text()):
        return GateReport(GateStatus.FAILED, (f"{script.name} enables fast math",))
    artifacts = build_artifacts(output_dir, config, ARCHITECTURES, toolchain)
    faults = sum((item.faults for item in artifacts), ())
    return GateReport(GateStatus.FAILED if faults else GateStatus.PASSED, faults, artifacts)
