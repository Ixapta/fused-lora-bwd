"""Offline benchmark contract for three competitor trainers. Nothing here installs or runs one.

Scripts, flags, family support and commits were read from the upstream repositories on 2026-12-26.
"""

import fcntl
import json
import math
import os
import re
import shutil
from dataclasses import asdict, dataclass
from enum import StrEnum
from fractions import Fraction
from pathlib import Path

from fused_lora_bwd.dit_lora_fixtures import DitFamily, production_families, require


class TrainerKind(StrEnum):
    MUSUBI_TUNER = "kohya-ss/musubi-tuner"
    AI_TOOLKIT = "ostris/ai-toolkit"
    DIFFUSION_PIPE = "tdrussell/diffusion-pipe"


RejectCode = StrEnum(
    "RejectCode",
    "UNSUPPORTED_FAMILY UNKNOWN_FLAG DUPLICATE_FLAG UNSAFE_VALUE BAD_INTEGER TRAINER_FAILED "
    "PATH_OUTSIDE_CHECKOUT OVER_CAP DUPLICATE_RESERVATION CORRUPT_LEDGER LOG_MISSING "
    "LOG_DUPLICATE LOG_TRUNCATED LOG_NON_FINITE LOG_NON_POSITIVE LOG_NO_UNIT LOG_MALFORMED",
)
_R = RejectCode


def _require_int(name: str, value: object, low: int, high: int) -> None:
    valid = type(value) is int and low <= value <= high
    require(valid, _R.BAD_INTEGER, f"{name} must be an int in [{low}, {high}]")


@dataclass(frozen=True)
class TrainerSpec:
    """`families` maps each supported family to its script and that script's fixed arguments."""

    commit: str
    launcher: tuple[str, ...]
    families: dict[DitFamily, tuple[str, ...]]
    unsupported_reason: str
    path_flags: tuple[str, ...] = ()
    token_flags: tuple[str, ...] = ()


_WAN, _FLUX, _HV, _LTX = DitFamily
TRAINERS = {
    TrainerKind.MUSUBI_TUNER: TrainerSpec(
        "f8a1b03794a49239a3539015075f5123d6c07d66",
        ("accelerate", "launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16"),
        {
            _WAN: ("src/musubi_tuner/wan_train_network.py",
                   "--task", "t2v-A14B", "--network_module", "networks.lora_wan"),
            _FLUX: ("src/musubi_tuner/flux_2_train_network.py",
                    "--model_version", "dev", "--network_module", "networks.lora_flux_2"),
            _HV: ("src/musubi_tuner/hv_1_5_train_network.py",
                  "--task", "t2v", "--network_module", "networks.lora_hv_1_5"),
        },
        "pinned commit has no LTX-2 script",
        ("--dit", "--dit_high_noise", "--vae", "--text_encoder", "--byt5"),
        ("--output_name",),
    ),
    TrainerKind.AI_TOOLKIT: TrainerSpec(
        "06b9f3fe6e3544450b5525de241e5fa0cd037927",
        ("python",),
        dict.fromkeys((_WAN, _FLUX, _LTX), ("run.py",)),
        "pinned commit does not list HunyuanVideo-1.5",
    ),
    TrainerKind.DIFFUSION_PIPE: TrainerSpec(
        "fa36dccb1c5cd0b9f70303a63d1670809b1fff2c",
        ("deepspeed", "--num_gpus=1"),
        dict.fromkeys((_WAN, _FLUX, _HV), ("train.py",)),
        "pinned commit documents LTX 2.3 only, not LTX-2",
    ),
}


@dataclass(frozen=True)
class TrainerRequest:
    """`config` is the dataset TOML for musubi-tuner, whose model files go in `options`. For the
    other two it is the full job file, which must itself set rank, steps, seed and block swap."""

    trainer: TrainerKind
    family: DitFamily
    config: str
    output_dir: str
    rank: int
    max_steps: int
    seed: int
    blocks_to_swap: int
    options: tuple[tuple[str, str], ...] = ()


def _safe_token(name: str, value: object) -> str:
    safe = isinstance(value, str) and re.fullmatch(r"[\w./][\w.,/=+-]*", value, re.ASCII)
    require(safe, _R.UNSAFE_VALUE, f"{name} has characters outside the allowlist")
    return value


def _inside(checkout: Path, name: str, value: object) -> str:
    """Absolute path under the checkout, after resolving `..` and symbolic links."""
    root = checkout.resolve()
    path = (root / _safe_token(name, value)).resolve()
    contained = path != root and path.is_relative_to(root)
    require(contained, _R.PATH_OUTSIDE_CHECKOUT, f"{name} leaves the checkout")
    return _safe_token(name, str(path))


def build_trainer_argv(request: TrainerRequest, checkout: Path) -> tuple[str, ...]:
    """Argument tuple for exec without a shell; every element comes from an allowlist."""
    spec = TRAINERS[request.trainer]
    entry = spec.families.get(request.family)
    require(entry, _R.UNSUPPORTED_FAMILY, spec.unsupported_reason)
    dims = next(row for row in production_families() if row.family is request.family)
    blocks = sum(group.count.value for group in dims.groups)
    _require_int("rank", request.rank, 1, 128)
    _require_int("max_steps", request.max_steps, 1, 10**6)
    _require_int("seed", request.seed, 0, 2**32 - 1)
    _require_int("blocks_to_swap", request.blocks_to_swap, 0, blocks - 1)
    extra: dict[str, str] = {}
    for flag, value in request.options:
        is_path = flag in spec.path_flags
        require(is_path or flag in spec.token_flags, _R.UNKNOWN_FLAG, repr(flag))
        require(flag not in extra, _R.DUPLICATE_FLAG, flag)
        extra[flag] = _inside(checkout, flag, value) if is_path else _safe_token(flag, value)
    script = _inside(checkout, "script", entry[0])
    config = _inside(checkout, "config", request.config)
    output = _inside(checkout, "output_dir", request.output_dir)
    own = {
        TrainerKind.MUSUBI_TUNER: (
            *entry[1:], "--dataset_config", config, "--output_dir", output, "--sdpa",
            "--mixed_precision", "bf16", "--fp8_base", "--gradient_checkpointing",
            "--blocks_to_swap", str(request.blocks_to_swap),
            "--network_dim", str(request.rank), "--max_train_steps", str(request.max_steps),
            "--seed", str(request.seed),
        ),
        TrainerKind.AI_TOOLKIT: (config,),
        TrainerKind.DIFFUSION_PIPE: ("--deepspeed", "--config", config),
    }
    options = (item for pair in extra.items() for item in pair)
    return (*spec.launcher, script, *own[request.trainer], *options)


class ProbeStatus(StrEnum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    UNSUPPORTED_FAMILY = "UNSUPPORTED_FAMILY"


@dataclass(frozen=True)
class ProbeResult:
    """Availability only, never a timing."""

    trainer: TrainerKind
    family: DitFamily
    status: ProbeStatus
    reason: str


def probe_trainer(
    trainer: TrainerKind, family: DitFamily, checkout: Path, search_path: str | None = None
) -> ProbeResult:
    """Report, without running anything, if a checkout detached at the pinned commit could run."""
    spec = TRAINERS[trainer]
    entry = spec.families.get(family)
    head = checkout / ".git" / "HEAD"
    commit = head.read_text(encoding="utf-8").strip() if head.is_file() else "an unknown commit"
    status, reason = ProbeStatus.UNAVAILABLE, ""
    if entry is None:
        status, reason = ProbeStatus.UNSUPPORTED_FAMILY, spec.unsupported_reason
    elif not checkout.is_dir():
        reason = "checkout directory is absent"
    elif not (checkout / entry[0]).is_file():
        reason = f"checkout has no {entry[0]}"
    elif commit != spec.commit:
        reason = f"checkout is at {commit}, not the pinned commit"
    elif shutil.which(spec.launcher[0], path=search_path) is None:
        reason = f"{spec.launcher[0]} is not on the search path"
    else:
        status, reason = ProbeStatus.AVAILABLE, "script, pinned commit and launcher are present"
    return ProbeResult(trainer, family, status, reason)


# What one reported time means; the trainers do not log the same quantity.
TimingKind = StrEnum("TimingKind", "PER_STEP CUMULATIVE_MEAN WINDOW_MEAN")


@dataclass(frozen=True)
class TrainerLog:
    """`steps` holds step numbers, or window numbers for WINDOW_MEAN."""

    timing: TimingKind
    steps: tuple[int, ...]
    step_seconds: tuple[float, ...]
    peak_vram_bytes: int


# The first pattern finds a timing record; the second must then match it completely.
_LOG_FORMATS = {
    # tqdm(desc="steps", smoothing=0): the rate is the mean since the first step.
    TrainerKind.MUSUBI_TUNER: (
        TimingKind.CUMULATIVE_MEAN,
        r"steps:",
        r"steps:\s+\d+%\|.*\|\s*(?P<step>\d+)/\d+ \[[\d:]+<[\d:?]+,\s*"
        r"(?P<value>[^\s,\]a-zA-Z]+|nan|-?inf)(?P<unit>s/it|it/s)?(, [^\]]*)?\]",
    ),
    # Timer.print(): one mean per "Timer" block; complete lines of other timers are skipped.
    TrainerKind.AI_TOOLKIT: (
        TimingKind.WINDOW_MEAN,
        r" - (?!\S+s avg - (?!train_loop)\w+, num = \d+$)([-+.\d]|nan|inf)",
        r" - (?P<value>[^\sa-zA-Z]+|nan|-?inf)(?P<unit>s)? avg - train_loop, num = \d+",
    ),
    # DeepSpeed PipelineEngine.train_batch with steps_per_print = 1.
    TrainerKind.DIFFUSION_PIPE: (
        TimingKind.PER_STEP,
        r"steps:",
        r"steps: (?P<step>\d+) loss: .*iter time(?P<unit> \(s\))?: (?P<value>\S+)"
        r" samples/sec: \d+\.\d+",
    ),
}
# No trainer prints its peak VRAM, so the wrapper that will run them appends these two lines.
_FOOTER = "[ixapta-bench] "
_PEAK = r"\[ixapta-bench\] peak_vram: (?P<value>\S+)(?: (?P<unit>MiB))?"
_END = r"\[ixapta-bench\] end: exit_code=(-?\d+)"


def _positive(match: re.Match[str], name: str) -> Fraction:
    text = match["value"]
    require(text.lstrip("+-") not in ("nan", "inf"), _R.LOG_NON_FINITE, f"{name} is {text}")
    require(re.fullmatch(r"-?\d+(\.\d+)?", text), _R.LOG_MALFORMED, f"{name} is not a number")
    require(match["unit"], _R.LOG_NO_UNIT, f"{name} has no unit")
    require(Fraction(text) > 0, _R.LOG_NON_POSITIVE, f"{name} is {text}")
    return Fraction(text)


def parse_trainer_log(trainer: TrainerKind, text: str) -> TrainerLog:
    """Extract step times and peak VRAM, or raise Rejection for the first fault."""
    timing, marker, pattern = _LOG_FORMATS[trainer]
    lines = [line for line in text.split("\n") if line.strip()] or [""]
    end = re.fullmatch(_END, lines.pop())
    require(end, _R.LOG_TRUNCATED, "the end record is absent")
    require(int(end[1]) == 0, _R.TRAINER_FAILED, f"exit code {end[1]}")
    timings: dict[int, Fraction] = {}
    peaks: list[Fraction] = []
    window, last = 0, -1
    for line in lines:
        window += line.startswith("Timer '")
        if line.startswith(_FOOTER):
            match = re.fullmatch(_PEAK, line)
            require(match, _R.LOG_MALFORMED, "unknown benchmark record")
            peaks.append(_positive(match, "peak VRAM") * 2**20)
        redrawn: dict[int, Fraction] = {}  # tqdm redraws one step on one line: keep the last
        for record in line.split("\r"):
            if not re.match(marker, record):
                continue
            match = re.fullmatch(pattern, record.rstrip())
            require(match, _R.LOG_TRUNCATED, "incomplete timing record")
            step = int(match.groupdict().get("step", window))
            if step == 0 and match["value"] == "?":
                continue  # the bar tqdm draws before the first step
            value = _positive(match, f"step {step} time")
            redrawn[step] = 1 / value if match["unit"] == "it/s" else value
        for step, value in redrawn.items():
            require(step > last, _R.LOG_DUPLICATE, f"step {step} repeats or goes backwards")
            timings[step], last = value, step
    require(timings and peaks, _R.LOG_MISSING, "a log needs a step time and a peak VRAM")
    require(len(peaks) == 1, _R.LOG_DUPLICATE, "more than one peak VRAM record")
    seconds = tuple(float(value) for value in timings.values())
    return TrainerLog(timing, tuple(timings), seconds, math.ceil(peaks[0]))


class SpendLedger:
    """Hard spending cap in integer micro-USD, shared by processes through a lock file."""

    def __init__(self, path: Path, cap_micro_usd: int) -> None:
        _require_int("cap", cap_micro_usd, 0, 10**15)
        self.path = path
        self.cap = cap_micro_usd

    def _load(self) -> dict[str, int]:
        if not self.path.exists():
            return {}
        state = json.loads(self.path.read_text(encoding="utf-8"))
        entries = state.get("reservations")
        same = state.get("cap_micro_usd") == self.cap and isinstance(entries, dict)
        require(same, _R.CORRUPT_LEDGER, "reservations missing or stored cap differs")
        whole = all(type(amount) is int and amount > 0 for amount in entries.values())
        within = whole and sum(entries.values()) <= self.cap
        require(within, _R.CORRUPT_LEDGER, "bad reservation amounts")
        return entries

    def _publish(self, temporary: Path) -> None:
        os.replace(temporary, self.path)

    def _save(self, entries: dict[str, int]) -> None:
        state = {"cap_micro_usd": self.cap, "reservations": entries}
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(state, sort_keys=True))
            stream.flush()
            os.fsync(stream.fileno())
        self._publish(temporary)
        directory = os.open(self.path.parent, os.O_RDONLY)
        os.fsync(directory)
        os.close(directory)

    def reserve(self, reservation_id: str, micro_usd: int) -> int:
        """Record a reservation and return the new total, or refuse and change nothing."""
        _require_int("reservation", micro_usd, 1, 10**15)
        _safe_token("reservation_id", reservation_id)
        with self.path.with_name(self.path.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = self._load()
            require(reservation_id not in entries, _R.DUPLICATE_RESERVATION, reservation_id)
            total = sum(entries.values()) + micro_usd
            require(total <= self.cap, _R.OVER_CAP, f"{total} exceeds cap {self.cap}")
            self._save({**entries, reservation_id: micro_usd})
        return total

    def total(self) -> int:
        """Replacement is atomic, so reading needs no lock."""
        return sum(self._load().values())


ARCHITECTURES = ("sm_86", "sm_89", "sm_120", "sm_90a", "sm_100a")


@dataclass(frozen=True)
class PairedSettings:
    """Shared by both arms of a cell; arm order alternates between repeats."""

    height: int
    width: int
    frames: int
    rank: int = 32
    seed: int = 0
    dtype: str = "bf16"
    warmup_steps: int = 5
    timed_steps: int = 20
    repeats: int = 3


@dataclass(frozen=True)
class PlanCell:
    evidence: str
    trainer: TrainerKind
    pinned_commit: str
    family: DitFamily
    architecture: str
    settings: PairedSettings


@dataclass(frozen=True)
class BenchmarkPlan:
    cells: tuple[PlanCell, ...]
    exclusions: tuple[ProbeResult, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=1)


def build_benchmark_plan() -> BenchmarkPlan:
    """Every supported trainer and family on every architecture, without results."""
    cells: list[PlanCell] = []
    exclusions: list[ProbeResult] = []
    for trainer, spec in TRAINERS.items():
        for row in production_families():
            if row.family not in spec.families:
                status, reason = ProbeStatus.UNSUPPORTED_FAMILY, spec.unsupported_reason
                exclusions.append(ProbeResult(trainer, row.family, status, reason))
                continue
            settings = PairedSettings(row.height, row.width, row.frames)
            head = ("PLANNED", trainer, spec.commit, row.family)
            cells += [PlanCell(*head, arch, settings) for arch in ARCHITECTURES]
    return BenchmarkPlan(tuple(cells), tuple(exclusions))
