"""Offline host launch checks. The two isolated children run this file with -I."""

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import sysconfig
import threading
import tomllib
import zipfile
from base64 import urlsafe_b64encode
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from email import message_from_bytes
from hashlib import sha256
from itertools import chain, combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "fused_lora_bwd"


def _sanitizers(tmp_path, run):
    from fused_lora_bwd import abi_bridge as ab
    from fused_lora_bwd.cuda_build_gate import KernelBuildConfig

    assert shutil.which("gcc") and shutil.which("g++")
    native = ROOT / "native"
    header = run("gcc", "-x", "c", "-std=c11", "-pedantic-errors", "-Wall", "-Werror",
                 "-fsyntax-only", native / "include/fused_lora_bwd.h")
    assert ab.HOST_SOURCES == [native / "src/lora_bwd_c_abi.cpp",
                               native / "src/lora_bwd_host_ref.cpp"]
    sources = [native / "tests/test_lora_bwd_abi.cpp", *ab.HOST_SOURCES]
    # compile_host emits the config level first. GCC uses the last level supplied.
    binary = ab.compile_host(
        (*ab.SANITIZED_FLAGS, "-fno-omit-frame-pointer", "-fno-pie", "-no-pie", "-O2"),
        sources, tmp_path / "abi_san", KernelBuildConfig(opt_level=1))
    symbols = run("nm", "-D", binary).stdout.splitlines()
    refs = [line.split()[-1] for line in symbols if line.strip().startswith("U ")]
    asan = [s for s in refs if s == "__asan_init"]
    ubsan = [s for s in refs if s.startswith("__ubsan_handle_")]
    assert asan and ubsan
    result = run(binary)
    assert result.stdout.strip() == "16 rejection statuses, 0 failures"
    assert result.stderr == ""
    return {"c11_exit": header.returncode, "asan": asan, "ubsan": ubsan,
            "stdout": result.stdout.strip(), "stderr": result.stderr, "exit": result.returncode}


def _verify_wheel(wheel_path, info, pkg_info):
    # Inventory the checkout independently of the build hook. Exact membership also
    # rules out top-level nodes, tests, binary extensions, bytecode and path aliases.
    modules = list((ROOT / "src" / PACKAGE).glob("*.py"))
    nodes = list((ROOT / "comfyui_nodes").glob("*.py"))
    native = ROOT / "native"
    patterns = ("cuda/*.cu", "cuda/*.cuh", "cuda/*.inl", "include/*.h", "src/*.cpp",
                "exports.map", "build_kernels.sh", "build_v4_kernels.sh")
    assets = [p for pattern in patterns for p in native.glob(pattern)]
    assert (len(modules), len(nodes), len(assets)) == (10, 2, 13)
    sources = {f"{PACKAGE}/{p.name}": p for p in modules}
    for namespace in ("comfyui_nodes", "_comfyui_nodes"):
        sources.update({f"{PACKAGE}/{namespace}/{p.name}": p for p in nodes})
    sources.update({f"{PACKAGE}/_native/{p.relative_to(native)}": p for p in assets})
    sources[f"{info}/LICENSE"] = ROOT / "LICENSE"
    record = f"{info}/RECORD"
    expected = sorted([*sources, record, f"{info}/WHEEL", f"{info}/METADATA"])
    with zipfile.ZipFile(wheel_path) as archive:
        assert sorted(archive.namelist()) == expected
        for name, source in sources.items():
            assert archive.read(name) == source.read_bytes(), name
        assert archive.read(f"{info}/METADATA") == pkg_info.encode()
        headers = message_from_bytes(archive.read(f"{info}/WHEEL"))
        assert headers.get_all("Wheel-Version") in (["1.0"], ["1.1"])
        assert headers.get_all("Root-Is-Purelib") == ["true"]
        assert headers.get_all("Tag") == ["py3-none-any"]
        wheel_record = list(csv.reader(archive.read(record).decode().splitlines()))
        assert sorted(row[0] for row in wheel_record) == expected
        for name, digest, size in wheel_record:
            if name == record:
                assert digest == size == ""
            else:
                data = archive.read(name)
                encoded = urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
                assert digest == f"sha256={encoded}", name
                assert size == str(len(data)), name


def _install_wheel(tmp_path, run):
    import setup

    assert Path(setup.__file__).resolve() == ROOT / "setup.py"
    env = tmp_path / "env"
    run(sys.executable, "-I", "-B", "-m", "venv", env)
    envpy = env / "bin" / "python"
    query = "import sysconfig\nprint(sysconfig.get_path('purelib'))"
    purelib = Path(run(envpy, "-I", "-B", "-c", query).stdout.strip()).resolve()
    assert purelib.is_relative_to(env)
    origin = Path(sysconfig.get_path("purelib"))
    for name in ("numpy", "numpy.libs", f"numpy-{np.__version__}.dist-info"):
        assert (origin / name).is_dir()
        (purelib / name).symlink_to(origin / name, target_is_directory=True)

    stage = tmp_path / "stage"
    stage.mkdir()

    class PurePythonBuilder:
        build_lib = stage

        def run(self):
            for name, directory in dist["package_dir"].items():
                dest = stage.joinpath(*name.split("."))
                dest.mkdir(parents=True, exist_ok=True)
                for path in (ROOT / directory).glob("*.py"):
                    shutil.copy2(path, dest / path.name)

    dist = setup.build_distribution_kwargs(setup.BuildMode.KERNELS_ONLY,
                                           base_build_py=PurePythonBuilder)
    assert dist["packages"] == [PACKAGE, f"{PACKAGE}.comfyui_nodes"]
    assert dist["package_dir"] == {PACKAGE: f"src/{PACKAGE}",
                                   f"{PACKAGE}.comfyui_nodes": "comfyui_nodes"}
    dist["cmdclass"]["build_py"]().run()

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    name, version = project["name"], project["version"]
    assert name.replace("-", "_") == PACKAGE and version == "0.1.0"
    info = f"{PACKAGE}-{version}.dist-info"
    (stage / info).mkdir()
    pkg_info = "\n".join([
        "Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}",
        f"License: {project['license']}", f"Requires-Python: {project['requires-python']}",
        *(f"Requires-Dist: {dep}" for dep in project["dependencies"]), "", ""])
    (stage / info / "METADATA").write_text(pkg_info, encoding="utf-8")
    shutil.copy2(ROOT / "LICENSE", stage / info / "LICENSE")
    wheel_path = tmp_path / f"{PACKAGE}-{version}-py3-none-any.whl"
    run(envpy, "-I", "-B", "-c",
        "import sys\nfrom pip._vendor.distlib.wheel import Wheel\n"
        "Wheel(sys.argv[1]).build({'purelib': sys.argv[2]}, "
        "tags={'pyver': ['py3'], 'abi': ['none'], 'arch': ['any']})",
        str(wheel_path), str(stage))
    assert list(tmp_path.glob("*.whl")) == [wheel_path]
    _verify_wheel(wheel_path, info, pkg_info)
    run(envpy, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "--no-cache-dir", "install", "--no-build-isolation", "--no-index", "--no-deps",
        "--no-compile", str(wheel_path))
    with zipfile.ZipFile(wheel_path) as archive:
        for member in archive.namelist():
            if member != f"{info}/RECORD":  # pip records additional installation files.
                assert (purelib / member).read_bytes() == archive.read(member), member
    return envpy, sha256(wheel_path.read_bytes()).hexdigest()


def _installed_paths(*modules):
    purelib = Path(sysconfig.get_path("purelib")).resolve()
    assert purelib.is_relative_to(Path.cwd() / "env")
    paths = {}
    for module in modules:
        path = Path(module.__file__).resolve()
        assert path.is_relative_to(purelib / PACKAGE) and path.is_relative_to(Path.cwd())
        location = purelib.joinpath(*module.__name__.split("."))
        expected = location / "__init__.py" if location.is_dir() else location.with_suffix(".py")
        assert path == expected
        paths[module.__name__] = str(path)
    assert {PACKAGE, f"{PACKAGE}.abi_bridge", f"{PACKAGE}.comfyui_nodes",
            f"{PACKAGE}.comfyui_nodes.fused_lora_bwd_nodes"} <= paths.keys()
    return paths


def _installed_host():
    import fused_lora_bwd as package
    from fused_lora_bwd import abi_bridge as ab, comfyui_nodes, cuda_build_gate
    from fused_lora_bwd import v4_cuda_bridge as v4
    from fused_lora_bwd.comfyui_nodes import fused_lora_bwd_nodes as impl
    from fused_lora_bwd.cuda_build_gate import KernelBuildConfig

    paths = _installed_paths(package, ab, cuda_build_gate, v4, comfyui_nodes, impl)
    assert f"{PACKAGE}.v4_cuda_bridge" in paths
    assert package.__version__ == "0.1.0"
    native = Path(package.__file__).resolve().parent / "_native"
    assert cuda_build_gate.NATIVE_ROOT == ab.NATIVE_ROOT == v4.NATIVE_ROOT == native
    assert [p.resolve() for p in ab.HOST_SOURCES] == [
        native / "src/lora_bwd_c_abi.cpp", native / "src/lora_bwd_host_ref.cpp"]
    tmp_path = Path.cwd()
    library = ab.build_host_library(tmp_path, KernelBuildConfig(opt_level=1))
    assert library == tmp_path / "libixapta_lbd.so"
    ab.load_library(library)
    assert v4.load_v4_extension(v4.V4BackendMode.NUMPY_REFERENCE) is None
    codes = np.arange(64 * 32, dtype=np.uint8).reshape(64, 32)
    decoded = v4.unpack_nf4_bricks_np(v4.pack_nf4_bricks_np(codes.copy()))
    np.testing.assert_array_equal(decoded, codes, strict=True)
    return {"paths": paths, "version": package.__version__, "native": str(native),
            "nf4_sha256": sha256(decoded.tobytes()).hexdigest()}


def _outputs(lib, layer, x, dy):
    from fused_lora_bwd import abi_bridge as ab

    forward = ab.run_forward(lib, layer, x)
    assert forward.status is ab.Status.OK and forward.backend is ab.Backend.HOST
    back = ab.run_backward(lib, layer, dy, x, forward.h)
    assert back.status is ab.Status.OK and back.backend is ab.Backend.HOST
    return forward.h, forward.y, back.d_a, back.d_b, back.d_x


def _replay(lib):
    import pytest
    from fused_lora_bwd import abi_bridge as ab, dit_lora_fixtures as fx

    rng = random.Random(80824)
    inputs, results = sha256(), sha256()
    valid, rejected = 0, []

    def matrix(rows, cols, values=range(-2, 3)):
        cells = rng.choices(values, k=rows * cols)
        return np.array(cells, dtype=np.float32).reshape(rows, cols)

    def record(digest, *arrays):
        for array in arrays:
            digest.update(f"{array.dtype.str}{array.shape}".encode())
            digest.update(array.tobytes())

    def reject(code, call, *args):
        with pytest.raises(fx.Rejection) as caught:
            call(lib, *args)
        assert caught.value.code is code
        rejected.append(caught.value.code.name)

    ranks = (1, 2, 6, 7)
    for tokens in (1, 2, 15, 16, 17, 31, 32, 33, 0):
        for rank in ((*ranks, 0, 8) if tokens else ranks):
            w = matrix(9, 7, (-1, 1))
            base = fx.quantize_base(w.copy(), fx.BaseQuant.NF4_BLOCKWISE, block_size=4)
            x, a, b, dy = matrix(tokens, 7), matrix(7, rank), matrix(9, rank), matrix(tokens, 9)
            layer = ab.LoraLayer(base, a, b, rank / 2, fx.Accumulation.FP32)
            record(inputs, w, base.codes, base.scales, x, a, b, dy)
            if rank in (0, 8):
                reject(ab.Status.BAD_RANK, ab.run_forward, layer, x)
                continue
            if not tokens:
                reject(ab.Status.BAD_DIMENSION, ab.run_forward, layer, x)
                continue

            # The NF4 endpoints, integer dot products and half scale are all exact in FP32.
            h, p = x @ a, dy @ b
            expected = (h, x @ w.T + 0.5 * (h @ b.T), 0.5 * (x.T @ p),
                        0.5 * (dy.T @ h), dy @ w + 0.5 * (p @ a.T))
            outputs = _outputs(lib, layer, x, dy)
            for actual, want in zip(outputs, expected, strict=True):
                assert actual.dtype == np.float32 and np.isfinite(actual).all()
                np.testing.assert_array_equal(actual, want, strict=True)
            record(results, *outputs)
            valid += 1
            for shape in ((tokens, 8), (tokens, 10), (tokens + 1, 9)):
                bad_dy = matrix(*shape)
                record(inputs, bad_dy)
                reject(ab.BridgeFault.SHAPE, ab.run_backward, layer, bad_dy, x, outputs[0])

    counts = dict(Counter(rejected))
    assert valid == 32 and len(rejected) == 116
    assert counts == {"BAD_RANK": 16, "BAD_DIMENSION": 4, "SHAPE": 96}
    return {"valid": valid, "rejected": len(rejected), "counts": counts,
            "inputs": inputs.hexdigest(), "results": results.hexdigest(),
            "rejections": sha256(json.dumps(rejected).encode()).hexdigest()}


def _node_types(nodes, impl, adapters):
    contracts = {
        "IxiLoRABwdModelPatcher": ("Ixapta LoRA ModelPatcher", "patch_model", {
            "model": ("MODEL",), "rank": ("INT", {"default": 16}),
            "alpha": ("FLOAT", {"default": 16.0}),
            "backend_mode": (list(adapters.V4BackendMode),)}),
        "IxiLoRABwdTrainStep": ("Ixapta LoRA TrainStep", "train_step", {
            "patch": ("IXAPTA_LORA_PATCH",), "noisy": ("LATENT",), "target": ("LATENT",),
            "timestep": ("FLOAT", {"default": 500.0}), "conditioning": ("CONDITIONING",),
            "learning_rate": ("FLOAT", {"default": 1e-4, "step": 1e-6})}),
        "IxiLoRABwdExportSafetensors": ("Ixapta LoRA ExportSafetensors", "export", {
            "patch": ("IXAPTA_LORA_PATCH",), "filename": ("STRING", {"default": "ixapta_lora"}),
            "adapter_format": (list(adapters.AdapterFormat),)}),
    }
    classes = nodes.NODE_CLASS_MAPPINGS
    displays = nodes.NODE_DISPLAY_NAME_MAPPINGS
    assert classes is impl.NODE_CLASS_MAPPINGS and displays is impl.NODE_DISPLAY_NAME_MAPPINGS
    assert classes.keys() == displays.keys() == contracts.keys()
    for name, (display, function, required) in contracts.items():
        cls = classes[name]
        assert cls is getattr(impl, name)
        assert cls.__name__ == name and cls.__module__ == impl.__name__
        assert displays[name] == display and cls.CATEGORY == "Ixapta/LoRA Training"
        assert cls.FUNCTION == function and callable(getattr(cls, function))
        assert cls.INPUT_TYPES() == {"required": required}
    return tuple(classes[name] for name in contracts)


def _concurrent():
    barrier = threading.Barrier(4, timeout=5)

    def worker(u):
        snapshots, instances, buffers, rounds = [], [], [], []
        for v in range(1, 9):
            barrier.wait()
            import fused_lora_bwd as package
            from fused_lora_bwd import abi_bridge as ab, comfyui_nodes as nodes
            from fused_lora_bwd import dit_lora_adapters as adapters
            from fused_lora_bwd import dit_lora_fixtures as fx
            from fused_lora_bwd.comfyui_nodes import fused_lora_bwd_nodes as impl

            modules = dict(package=package, bridge=ab, nodes=nodes, impl=impl,
                           adapters=adapters, fixtures=fx)
            if v == 1:
                _installed_paths(*modules.values())
                lib = ab.load_library(Path.cwd() / "libixapta_lbd.so")
            classes = _node_types(nodes, impl, adapters)
            snapshots.append({**modules, "classes": nodes.NODE_CLASS_MAPPINGS,
                              "displays": nodes.NODE_DISPLAY_NAME_MAPPINGS,
                              **nodes.NODE_CLASS_MAPPINGS})
            for cls in classes:
                node = cls()
                assert type(node) is cls
                assert node.FUNCTION == cls.FUNCTION and callable(getattr(node, node.FUNCTION))
                instances.append(node)

            base = fx.QuantizedBase(fx.BaseQuant.FP8_E4M3_BLOCKWISE, np.full(63, 0x38, np.uint8),
                                    np.full(16, 2, np.float32), 9, 7, 4)
            layer = ab.LoraLayer(base, np.ones((7, 2), np.float32), np.ones((9, 2), np.float32),
                                 1, fx.Accumulation.FP32)
            x, dy = np.full((5, 7), u, np.float32), np.full((5, 9), v, np.float32)
            barrier.wait()
            outputs = _outputs(lib, layer, x, dy)
            # Let all four calls finish before reading back any potentially shared buffers.
            barrier.wait()
            values = (7 * u, 21 * u, 22.5 * u * v, 17.5 * u * v, 27 * v)
            shapes = ((5, 2), (5, 9), (7, 2), (9, 2), (5, 7))
            for array, value, shape in zip(outputs, values, shapes, strict=True):
                assert array.shape == shape and array.dtype == np.float32
                assert np.all(array == value), (u, v, array, value)
            buffers.extend(outputs)
            names = ("H", "Y", "dA", "dB", "dX")
            rounds.append({"v": v, **{k: a.item(0) for k, a in zip(names, outputs, strict=True)}})
        evidence = {"thread": threading.get_ident(), "u": u, "rounds": rounds}
        return snapshots, instances, buffers, evidence

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, u) for u in range(1, 5)]
        results = [future.result(timeout=10) for future in futures]
    histories, groups, batches, workers = zip(*results, strict=True)
    snapshots = list(chain.from_iterable(histories))
    first = snapshots[0]
    for snapshot in snapshots:
        assert all(snapshot[key] is obj for key, obj in first.items())
    nodes = first["nodes"]
    types = _node_types(nodes, first["impl"], first["adapters"])
    assert all(cls is first[cls.__name__] for cls in types)
    assert nodes.NODE_CLASS_MAPPINGS is first["classes"]
    assert nodes.NODE_DISPLAY_NAME_MAPPINGS is first["displays"]
    instances = list(chain.from_iterable(groups))
    assert len(instances) == len({id(node) for node in instances}) == 96
    # dX is identical across workers within a round, even if their buffers alias.
    buffers = list(chain.from_iterable(batches))
    assert len(buffers) == 160
    assert not any(np.shares_memory(a, b) for a, b in combinations(buffers, 2))
    assert len({w["thread"] for w in workers}) == 4
    completed = sum(len(w["rounds"]) for w in workers)
    assert completed == len(snapshots) == 32
    return {"workers": workers, "completed": completed, "constructions": len(instances),
            "buffers": len(buffers), "node_keys": sorted(first["classes"]),
            "displays": first["displays"]}


def test_packaging_release(tmp_path):
    import pytest
    from fused_lora_bwd import abi_bridge as ab

    def run(*argv):
        try:
            return subprocess.run(argv, cwd=tmp_path, capture_output=True, text=True,
                                  timeout=15, check=True)
        except subprocess.CalledProcessError as error:
            error.add_note(error.stdout + error.stderr)
            raise

    def installed(check):
        child = run(envpy, "-I", "-B", Path(__file__).resolve(), check)
        return json.loads(child.stdout)

    # Scope cwd and environment for the compiler launched internally by compile_host too.
    with pytest.MonkeyPatch.context() as context:
        context.chdir(tmp_path)
        for key in ("PYTHONHOME", "PYTHONPATH"):
            context.delenv(key, raising=False)
        for key, value in {
            "TMPDIR": str(tmp_path), "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "PIP_CONFIG_FILE": os.devnull, "PIP_NO_INDEX": "1", "PIP_NO_CACHE_DIR": "1",
            "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1",
            "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
        }.items():
            context.setenv(key, value)

        sanitizer = _sanitizers(tmp_path, run)
        envpy, wheel_sha256 = _install_wheel(tmp_path, run)
        host = installed("host")
        lib = ab.load_library(tmp_path / "libixapta_lbd.so")
        replays = [_replay(lib), _replay(lib)]
        assert replays[0] == replays[1]
        concurrent = installed("threads")

    witness = {"sanitizer": sanitizer, "wheel_sha256": wheel_sha256, "installed": host,
               "replays": replays, "concurrent": concurrent}
    (tmp_path / 'packaging_release_witness.json').write_text(json.dumps(witness, sort_keys=True), encoding='utf-8')
    assert json.loads((tmp_path / 'packaging_release_witness.json').read_text(encoding='utf-8')) == witness


if __name__ == "__main__":
    # -I keeps the script directory and the invoking checkout off the child import path.
    assert sys.flags.isolated and __debug__
    assert {ROOT, ROOT / "src"}.isdisjoint(Path(p).resolve() for p in sys.path)
    print(json.dumps({"host": _installed_host, "threads": _concurrent}[sys.argv[1]]()))
