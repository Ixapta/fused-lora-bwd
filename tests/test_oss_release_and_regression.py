"""Packaging checks on stand-ins. Needs no setuptools, PyTorch, nvcc or network."""

import builtins
import importlib.util
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import benchmarks.repro_vs_bnb_peft as repro
import fused_lora_bwd.cuda_build_gate as gate
import fused_lora_bwd.v4_cuda_bridge as v4

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "fused_lora_bwd"
BASE, FULL = ["86", "89", "90"], ["86", "89", "90", "120"]
BANNER = "Cuda compilation tools, release {0}, V{0}.85"
OPTION = "--config-settings=--build-option=--torch-ext"


def load_setup(version="77.0.0"):
    """setup.py as a module that sees a stand-in for setuptools. Leaves sys.modules alone."""
    def importer(name, *args, **options):
        if name == "setuptools":
            return SimpleNamespace(__version__=version)
        return builtins.__import__(name, *args, **options)

    spec = importlib.util.spec_from_file_location("ixapta_setup_script", ROOT / "setup.py")
    module = importlib.util.module_from_spec(spec)
    vars(module)["__builtins__"] = vars(builtins) | {"__import__": importer}
    spec.loader.exec_module(module)
    return module


setup = load_setup()


class FakeBuildPy:
    def __init__(self, build_lib):
        self.build_lib, self.ran = str(build_lib), []

    def run(self):
        self.ran.append("base")

    def get_outputs(self, include_bytecode=1):
        return [f"base-{include_bytecode}"]


def fake_cpp(home, banner="", status=0):
    """torch.utils.cpp_extension with an executable nvcc that prints the banner."""
    nvcc = home / "bin/nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text(f"#!/bin/sh\necho '{banner}'\nexit {status}\n")
    nvcc.chmod(0o755)
    return SimpleNamespace(
        CUDA_HOME=str(home), BuildExtension=type("BuildExtension", (), {}),
        CUDAExtension=lambda name, sources, **options: options | {"sources": sources})


def nvcc_flags(kwargs):
    return kwargs["ext_modules"][0]["extra_compile_args"]["nvcc"]


def archs(kwargs):
    return re.findall(r"code=sm_(\d+)", " ".join(nvcc_flags(kwargs)))


def tree(folder):
    return {path.relative_to(folder).as_posix(): path.read_bytes()
            for path in folder.rglob("*") if path.is_file() and path.suffix != ".pyc"}


def make_wheel_install(folder):
    """The package directory of a non-editable install."""
    package = folder / "lib/site-packages" / PACKAGE
    command = setup.make_build_py_class(FakeBuildPy)(package.parent)
    command.run()
    return package


@pytest.mark.parametrize("banner, version", [
    (BANNER.format("12.4"), (12, 4)), (BANNER.format("12.10"), (12, 10)),
    ("nvcc V12.6.85", (12, 6)), ("release 13.0", (13, 0)), ("", None), ("V12", None)])
def test_parse_nvcc_version(banner, version):
    assert setup.parse_nvcc_version(banner) == version


@pytest.mark.parametrize("release, expected", [
    ("12.4", BASE), ("12.6", BASE), ("12.8", FULL), ("12.10", FULL), ("13.0", FULL)])
def test_nvcc_version_selects_architectures(tmp_path, release, expected):
    version = tuple(map(int, release.split(".")))
    assert [*map(str, setup.select_cuda_archs(version))] == expected
    live = fake_cpp(tmp_path / "live", BANNER.format(release))
    assert setup.detect_nvcc_version(Path(live.CUDA_HOME, "bin/nvcc")) == version
    assert archs(setup.torch_extension(cpp_extension=live)) == expected
    silent = fake_cpp(tmp_path / "silent")
    assert archs(setup.torch_extension(nvcc_version=version, cpp_extension=silent)) == expected


def test_undetectable_nvcc(tmp_path):
    assert setup.select_cuda_archs(None) == (86, 89, 90)
    assert setup.detect_nvcc_version(tmp_path / "absent") is None
    for name, banner, status in ("failing", BANNER.format("12.8"), 1), ("garbled", "nvcc", 0):
        cpp = fake_cpp(tmp_path / name, banner, status)
        nvcc = Path(cpp.CUDA_HOME, "bin/nvcc")
        assert setup.detect_nvcc_version(nvcc) is None
        assert archs(setup.torch_extension(cpp_extension=cpp)) == BASE
    nvcc.chmod(0o644)  # compiles nothing, so it is not gated
    assert setup.detect_nvcc_version(nvcc) is None
    assert archs(setup.torch_extension(cpp_extension=cpp)) == FULL


def test_torch_extension_options(tmp_path):
    cpp = fake_cpp(tmp_path / "gpu", BANNER.format("12.6"))
    for level in range(4):
        built = setup.torch_extension(level, cpp_extension=cpp)
        flags = nvcc_flags(built)
        assert {f"--optimize={level}", f"--ptxas-options=--opt-level={level}"} < {*flags}
        assert f"-O{level}" in built["ext_modules"][0]["extra_compile_args"]["cxx"]
    assert Path(flags[flags.index("-include") + 1]).is_file()
    for level in (-1, 4, True, "3", 2.0):
        with pytest.raises(ValueError, match="opt_level"):
            setup.torch_extension(level, cpp_extension=cpp)
    with pytest.raises(RuntimeError, match="needs nvcc"):
        setup.torch_extension(cpp_extension=SimpleNamespace(CUDA_HOME=None))
    with pytest.raises(RuntimeError, match="setuptools >= 77"):
        load_setup("76.1")


def test_build_py_bundles_assets(tmp_path):
    before = tree(ROOT / "src")
    kwargs = setup.build_setup_kwargs(base_build_py=FakeBuildPy)
    # setuptools warns of native.cuda only if a package holds native/, and ignores package_data
    # of a package that is not listed.
    assert kwargs["packages"] == [PACKAGE, "comfyui_nodes"]
    assert kwargs["package_dir"] == {PACKAGE: f"src/{PACKAGE}", "comfyui_nodes": "comfyui_nodes"}
    assert all((ROOT / path / "__init__.py").is_file() for path in kwargs["package_dir"].values())
    assert not {*kwargs["package_data"]} & {*kwargs["packages"]}
    assert {*kwargs["cmdclass"]} == {"build_py"} and "ext_modules" not in kwargs
    assert kwargs["cmdclass"]["build_py"].__name__ == setup.BuildPyWithAssets.__name__

    command = kwargs["cmdclass"]["build_py"](tmp_path / "build_lib")
    command.run()
    bundle = tmp_path / "build_lib" / PACKAGE
    for path in bundle.rglob("*.cu"):
        path.chmod(0o444)
    command.run()  # over the read-only files of an earlier build
    assert command.ran == ["base"] * 2
    native = {name: data for name, data in tree(ROOT / "native").items()
              if not name.startswith("tests/")}
    assert tree(bundle / "_native") == native
    nodes = {name: data for name, data in tree(ROOT / "comfyui_nodes").items()
             if name.endswith(".py")}
    assert tree(bundle / "_comfyui_nodes") == nodes and "__init__.py" in nodes
    base, *outputs = command.get_outputs(0)
    assert base == "base-0"
    assert outputs == sorted(str(path) for path in bundle.rglob("*") if path.is_file())
    assert tree(ROOT / "src") == before


def test_manifest():
    assert (ROOT / "MANIFEST.in").read_text().splitlines() == [
        "include LICENSE", "include README.md", "recursive-include native *",
        "recursive-include comfyui_nodes *.py"]


def test_native_root(tmp_path):
    assert gate._resolve_native_root() == gate.NATIVE_ROOT == v4.NATIVE_ROOT == ROOT / "native"
    package = make_wheel_install(tmp_path)
    module, bundled = package / "cuda_build_gate.py", package / "_native"
    assert gate._resolve_native_root(module) == bundled
    checkout = tmp_path / "lib/native"  # beside site-packages, where a checkout has it
    checkout.mkdir()
    assert gate._resolve_native_root(str(module)) == bundled  # lacks the kernel
    (checkout / "cuda").mkdir()
    (checkout / "cuda/ixapta_lora_v4.cu").touch()
    assert gate._resolve_native_root(module) == checkout
    nowhere = tmp_path / "a/b/c/module.py"
    assert gate._resolve_native_root(nowhere) == tmp_path / "a/native"


def test_modal_image_and_build_command(monkeypatch):
    assert OPTION in v4.V4_BUILD_COMMAND.split() and OPTION in repro.MODAL["build"].split()
    modal = MagicMock()
    job = modal.Sandbox.create.return_value
    job.returncode, job.stdout.read.return_value = 0, "{}"
    monkeypatch.setattr(repro.importlib.util, "find_spec", lambda name: name)
    monkeypatch.setattr(repro.importlib, "import_module", lambda name: modal)
    assert repro._run_modal({"mode": "modal-l4"}) == (0, {"mode": "modal-l4"})
    steps = [name.rpartition(".")[2] for name, *_ in modal.Image.mock_calls]
    assert steps == ["from_registry", "apt_install", "env", "pip_install", "add_local_dir",
                     "workdir", "run_commands"]
    calls = {name.rpartition(".")[2]: args for name, args, _ in modal.Image.mock_calls}
    assert calls["apt_install"] == ("ninja-build",) and calls["env"] == (repro.MODAL["env"],)


def test_activation_surface_with_witness(tmp_path):
    witness = {}

    def run(function, *args, **options):
        result = function(*args, **options)
        witness[f"{function.__module__}:{function.__name__}"] = threading.current_thread().name
        return result

    cpp = fake_cpp(tmp_path / "gpu", BANNER.format("12.6"))
    assert archs(run(setup.torch_extension, cpp_extension=cpp)) == BASE
    kwargs = run(setup.build_setup_kwargs, setup.BuildMode.TORCH_EXT, base_build_py=FakeBuildPy,
                 cpp_extension=cpp)
    assert archs(kwargs) == BASE and kwargs["cmdclass"]["build_ext"] is cpp.BuildExtension
    assert issubclass(kwargs["cmdclass"]["build_py"], FakeBuildPy)

    bundled, out = make_wheel_install(tmp_path) / "_native", tmp_path / "out.cubin"
    old = run(gate.assemble_nvcc_argv, gate.KernelBuildConfig(), out, ["sm_89"], native_root=bundled)
    new = run(v4.assemble_v4_nvcc_argv, out, native_root=bundled)
    for argv, name in (old, "lora_bwd_kernels.cu"), (new, "ixapta_lora_v4.cu"):
        assert Path(argv[-1]) == bundled / "cuda" / name and Path(argv[-1]).is_file()
    assert v4.assemble_v4_nvcc_argv(out)[-1] == str(v4.V4_SOURCE)
    report = v4.run_v4_build_gate(tmp_path, toolchain=tmp_path / "none", native_root=bundled)
    assert report.status == v4.V4GateStatus.TOOLCHAIN_ABSENT

    shapes = {case["workload"]: (case["d_in"], case["d_out"]) for case in run(repro.build_matrix)}
    qkv = [shape for name, shape in shapes.items() if name.startswith("qkv_")]
    assert qkv and {*qkv} == {(5120, 5120)}
    modal = run(repro.build_plan, "dry-run-plan")["modal"]
    assert modal["apt"] == ["ninja-build"] and modal["env"] == {
        "CC": "gcc", "CXX": "g++", "LDSHARED": "gcc -shared", "LDCXXSHARED": "g++ -shared"}

    assert len(witness) == 6 and {*witness.values()} == {threading.main_thread().name}
    path = tmp_path / "witness.json"
    path.write_text(json.dumps(witness, sort_keys=True))
    assert json.loads(path.read_text()) == witness
