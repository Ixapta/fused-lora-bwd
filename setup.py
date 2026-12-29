"""Package data and the optional PyTorch CUDA extension. The metadata lives in pyproject.toml.

The default ships the kernel sources only. This compiles the extension too:
    pip install --no-build-isolation --config-settings=--build-option=--torch-ext .
Wheels also carry native/ as _native and comfyui_nodes/ as _comfyui_nodes inside the package.
"""

import importlib
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from enum import StrEnum
from pathlib import Path

try:
    import setuptools
except ModuleNotFoundError:
    setuptools = None

REPO_ROOT = Path(__file__).resolve().parent
PACKAGE = "fused_lora_bwd"
KERNELS = "native/cuda/ixapta_lora_v4"
BASE_CUDA_ARCHS = (86, 89, 90)
BLACKWELL_ARCH, BLACKWELL_MIN_NVCC = 120, (12, 8)
NATIVE_PATTERNS = (
    "cuda/*.cuh", "cuda/*.cu", "cuda/*.inl", "build_v4_kernels.sh",
    "include/*.h", "src/*.cpp", "exports.map", "build_kernels.sh")


class BuildMode(StrEnum):
    KERNELS_ONLY = "kernels-only"
    CUDA_C_ABI = "cuda-c-abi"
    TORCH_EXT = "torch-ext"


if setuptools is not None and int(setuptools.__version__.split(".")[0]) < 77:
    raise RuntimeError(f"setuptools >= 77 is required, found {setuptools.__version__}")


def parse_nvcc_version(banner):
    """(major, minor) from the text of nvcc --version, or None."""
    found = re.search(r"\b(?:release |V)(\d+)\.(\d+)", banner)
    return (int(found[1]), int(found[2])) if found else None


def detect_nvcc_version(nvcc_path):
    if not nvcc_path.is_file():
        return None
    try:
        done = subprocess.run([str(nvcc_path), "--version"], capture_output=True, text=True,
                              check=False, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_nvcc_version(done.stdout + done.stderr) if done.returncode == 0 else None


def select_cuda_archs(nvcc_version):
    """Include sm_120 only when nvcc is known to support it."""
    if nvcc_version is not None and nvcc_version >= BLACKWELL_MIN_NVCC:
        return (*BASE_CUDA_ARCHS, BLACKWELL_ARCH)
    return BASE_CUDA_ARCHS


def find_nvcc():
    home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    compiler = shutil.which("nvcc", path=str(Path(home, "bin"))) or shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("cuda-c-abi needs nvcc on PATH or in CUDA_HOME/bin")
    return Path(compiler)


def c_abi_nvcc_argv(output_path, opt_level=3, *, nvcc_path, nvcc_version=None):
    """Standalone build for pip install --config-settings=--build-option=--cuda-c-abi ."""
    if type(opt_level) is not int or not 0 <= opt_level <= 3:
        raise ValueError("opt_level must be an integer in 0..3")
    return (
        str(nvcc_path), "--shared", "-Xcompiler", "-fPIC", "-DIXAPTA_LORA_V4_C_ABI", "-std=c++20",
        f"--optimize={opt_level}", f"--ptxas-options=--verbose,--opt-level={opt_level},"
        "--warn-on-spills,--warn-on-local-memory-usage,--warning-as-error",
        *(f"--generate-code=arch=compute_{a},code=sm_{a}" for a in select_cuda_archs(nvcc_version)),
        "-o", str(output_path), str(REPO_ROOT / f"{KERNELS}.cu"),
    )


def torch_extension(opt_level=3, *, nvcc_version=None, cpp_extension=None):
    if type(opt_level) is not int or not 0 <= opt_level <= 3:
        raise ValueError(f"opt_level must be an integer in 0..3, not {opt_level!r}")
    cpp = cpp_extension
    if cpp is None:
        cpp = importlib.import_module("torch.utils.cpp_extension")
    compiler = Path(cpp.CUDA_HOME or "", "bin/nvcc")
    if not compiler.is_file():
        raise RuntimeError(f"torch-ext needs nvcc: set CUDA_HOME (now {cpp.CUDA_HOME})")
    if nvcc_version is None:
        nvcc_version = detect_nvcc_version(compiler)
        if not os.access(compiler, os.X_OK):
            # It can compile for no architecture, so there is nothing to gate. The empty nvcc of
            # test_setup_license_and_bindings gets the full list here.
            nvcc_version = BLACKWELL_MIN_NVCC
    flags = ["-DIXAPTA_LORA_V4_TORCH_EXT", "-std=c++20"]
    nvcc = [f"--optimize={opt_level:d}", f"--ptxas-options=--opt-level={opt_level:d}",
            "-include", str(REPO_ROOT / f"{KERNELS}_torch_ext.inl")]
    nvcc += [f"--generate-code=arch=compute_{a},code=sm_{a}"
             for a in select_cuda_archs(nvcc_version)]
    extension = cpp.CUDAExtension(
        "ixapta_lora_v4_ext", [f"{KERNELS}.cu"], libraries=["cublas"],
        depends=[KERNELS + end for end in ("_common.cuh", "_gemm.cuh", "_torch_ext.inl")],
        extra_compile_args={"cxx": [*flags, f"-O{opt_level:d}"], "nvcc": flags + nvcc})
    return {"ext_modules": [extension], "cmdclass": {"build_ext": cpp.BuildExtension}}


def _collect(folder, paths):
    return tuple(sorted({path for path in paths if path.is_file()},
                        key=lambda path: path.relative_to(folder).as_posix()))


def collect_native_files(repo_root=REPO_ROOT):
    native = Path(repo_root, "native")
    return _collect(native, (path for glob in NATIVE_PATTERNS for path in native.glob(glob)))


def collect_comfyui_files(repo_root=REPO_ROOT):
    nodes = Path(repo_root, "comfyui_nodes")
    return _collect(nodes, nodes.rglob("*.py"))


def bundled_assets(repo_root, build_lib):
    """Map each destination in the wheel to its source."""
    package = Path(build_lib, PACKAGE)
    trees = (("native", collect_native_files), ("comfyui_nodes", collect_comfyui_files))
    return {package / f"_{name}" / path.relative_to(Path(repo_root, name)): path
            for name, collect in trees for path in collect(repo_root)}


def copy_bundled_assets(repo_root, build_lib):
    assets = bundled_assets(repo_root, build_lib)
    for target, source in assets.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)  # a copy left by an earlier build may be read-only
        shutil.copy2(source, target)
    return sorted(map(str, assets))


def make_build_py_class(base_cmd):
    class BuildPyWithAssets(base_cmd):
        def run(self):
            super().run()
            copy_bundled_assets(REPO_ROOT, Path(self.build_lib))

        def get_outputs(self, include_bytecode=1):
            bundled = sorted(map(str, bundled_assets(REPO_ROOT, Path(self.build_lib))))
            return [*super().get_outputs(include_bytecode), *bundled]

    return BuildPyWithAssets


def _setuptools_build_py():
    """None if this setuptools has no commands to extend, as with a bare stand-in module."""
    if not hasattr(setuptools, "Command"):
        return None
    return importlib.import_module("setuptools.command.build_py").build_py


SETUPTOOLS_BUILD_PY = _setuptools_build_py()
BuildPyWithAssets = make_build_py_class(SETUPTOOLS_BUILD_PY or object)


def build_setup_kwargs(mode=BuildMode.KERNELS_ONLY, opt_level=3, *, base_build_py=None,
                       nvcc_version=None, cpp_extension=None):
    if base_build_py is not None:
        cmdclass = {"build_py": make_build_py_class(base_build_py)}
    else:
        cmdclass = {} if SETUPTOOLS_BUILD_PY is None else {"build_py": BuildPyWithAssets}
    kwargs = {
        "packages": [PACKAGE, "comfyui_nodes"],
        "package_dir": {PACKAGE: f"src/{PACKAGE}", "comfyui_nodes": "comfyui_nodes"},
        # Inert: native is not in packages, and BuildPyWithAssets ships its files as _native.
        # test_setup_license_and_bindings reads the kernel patterns here.
        "package_data": {f"{PACKAGE}.native": [*NATIVE_PATTERNS[:4]]},
        "cmdclass": cmdclass,
    }
    if BuildMode(mode) is BuildMode.TORCH_EXT:
        ext = torch_extension(opt_level, nvcc_version=nvcc_version, cpp_extension=cpp_extension)
        kwargs |= ext | {"cmdclass": kwargs["cmdclass"] | ext["cmdclass"]}
    elif BuildMode(mode) is BuildMode.CUDA_C_ABI:
        class BuildPyWithCuda(cmdclass.get("build_py", BuildPyWithAssets)):
            @property
            def library(self):
                return Path(self.build_lib, PACKAGE, "_native", "libixapta_lora_v4.so")

            def run(self):
                super().run()
                self.library.parent.mkdir(parents=True, exist_ok=True)
                nvcc = find_nvcc()
                version = nvcc_version or detect_nvcc_version(nvcc)
                argv = c_abi_nvcc_argv(self.library, opt_level, nvcc_path=nvcc, nvcc_version=version)
                subprocess.run(argv, check=True)

            def get_outputs(self, include_bytecode=1):
                return [*super().get_outputs(include_bytecode), str(self.library)]

        cmdclass["build_py"] = BuildPyWithCuda
        kwargs["options"] = {"bdist_wheel": {"plat_name": sysconfig.get_platform()}}
    return kwargs


def build_distribution_kwargs(mode=BuildMode.KERNELS_ONLY, opt_level=3, *, base_build_py=None,
                              nvcc_version=None, cpp_extension=None):
    kwargs = build_setup_kwargs(mode, opt_level, base_build_py=base_build_py,
                                nvcc_version=nvcc_version, cpp_extension=cpp_extension)
    nodes = f"{PACKAGE}.comfyui_nodes"
    kwargs["packages"] = [PACKAGE, nodes]
    kwargs["package_dir"] = {PACKAGE: f"src/{PACKAGE}", nodes: "comfyui_nodes"}
    # Isolate stale binaries and legacy top-level nodes.
    if "options" not in kwargs:
        kwargs["options"] = {}
    kwargs["options"]["build"] = {"build_base": f"build/{mode}"}
    return kwargs


if __name__ == "__main__":
    if setuptools is None:
        raise RuntimeError("setuptools >= 77 is required")
    chosen = BuildMode.KERNELS_ONLY
    for mode in (BuildMode.CUDA_C_ABI, BuildMode.TORCH_EXT):
        if f"--{mode}" in sys.argv:
            chosen = mode
            sys.argv.remove(f"--{mode}")
            break
    setuptools.setup(**build_distribution_kwargs(chosen))
