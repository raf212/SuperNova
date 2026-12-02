"""Build and verify the optional oneMath BLAS dependency."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .adaptivecpp import BACKENDS as DEVICE_BACKENDS, init_submodules
from .common import (HOST, ROOT, InstallError, build_lock, compile_targets, configure,
                     definition, extra_definitions, read_cache, root_path, run)
from .cuda_runtime import cuda_nvcc, prepend_paths
from .dependencies import (MATH_BACKENDS as BACKENDS, OPENBLAS_DLL, OPENBLAS_HEADERS, OPENBLAS_PROBE,
                           WINDOWS_CUBLAS_FILES, WINDOWS_MATH_BACKENDS, dll_imports,
                           system_runtime_environment, windows_acpp_metadata,
                           windows_dll_closure, windows_openblas)
from .windows_runtime import install_runtime, sha256

OPENBLAS_HINT = ("Install LP64 OpenBLAS headers and libraries (Ubuntu: libopenblas-pthread-dev, "
                 "macOS: brew install openblas). For a custom installation use --prefix-path, "
                 "or --rebuild-onemath with OPENBLAS_INCLUDE and OPENBLAS_LIBRARY overrides. "
                 "See external/onemath.md.")
MATH_HINT = ("Check the oneMath BLAS diagnostic above. See external/onemath.md. "
             "Use the repository's oneMath submodule or a compatible --onemath-source checkout.")
PROBE_HINT = ("Check the selected AdaptiveCpp device, oneMath package, and runtime loader paths. "
              "See external/onemath.md.")


@dataclass(frozen=True)
class OneMath:
    config_dir: Path
    backends: tuple[str, ...]
    env: dict[str, str]
    runtime: dict[str, Path] = field(default_factory=dict)

    def definitions(self):
        return {"oneMath_DIR:PATH": self.config_dir,
                "SUPERNOVA_ONEMATH_BACKENDS": ";".join(self.backends)}


def host_record():
    distribution = {}
    if HOST == "linux":
        try:
            release = platform.freedesktop_os_release()
            distribution = {key.lower(): release.get(key) for key in ("ID", "VERSION_ID")}
        except OSError:
            pass
    return {"os": HOST, "distribution": distribution, "macos_version": platform.mac_ver()[0],
            "architecture": platform.machine(), "wsl": "microsoft" in platform.release().lower()}


def warn_unverified_platform():
    if HOST == "windows":
        return
    host = host_record()
    if (host["distribution"] != {"id": "ubuntu", "version_id": "22.04"}
            or not host["wsl"] or host["architecture"] != "x86_64"):
        print("WARNING: This platform is outside the recorded Ubuntu 22.04 x86-64 WSL2 "
              "oneMath baseline. Some profiles are untested here. Continuing with dependency "
              "configuration and runtime checks.",
              file=sys.stderr, flush=True)


def git_revision(path):
    # --show-prefix prevents an unpacked source directory from accidentally
    # inheriting the parent SuperNova repository's commit.
    try:
        result = subprocess.run(["git", "-C", path, "rev-parse", "--show-prefix", "HEAD"],
                                capture_output=True, text=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    relative, _, commit = result.stdout.rstrip("\n").partition("\n")
    return commit if not relative and commit else None


def source_identity(source):
    commit = git_revision(source)
    if commit:
        try:
            diff = subprocess.run(["git", "-C", source, "diff", "--no-ext-diff", "--binary", "HEAD", "--"],
                                  capture_output=True, check=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as error:
            raise InstallError(f"Could not record the oneMath source state at {source}: {error}") from error
        return {"commit": commit, "local_changes": hashlib.sha256(diff.stdout).hexdigest()
                if diff.stdout else None}
    cmake = source / "CMakeLists.txt"
    return {"cmake": file_record(cmake)} if cmake.is_file() else {}


def file_record(path):
    path = Path(path).absolute()
    resolved = path.resolve()
    info = resolved.stat()
    return {"path": str(path), "resolved": str(resolved), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def first_file(directories, names):
    return next((directory / name for directory in directories for name in names
                 if (directory / name).is_file()), None)


def library_dirs(root):
    return [root / "lib", root / "lib64", *sorted(root.glob("lib/*-linux-*"))]


def package_version(config):
    if config:
        text = config.read_text(encoding="utf-8", errors="replace")
        match = re.search(r'\bset\s*\(\s*PACKAGE_VERSION\s+"([^"]+)"', text, re.IGNORECASE)
        if match:
            return match[1]
    return None


def package_dir(location):
    directories = [location, location / "share/cmake/oneMath", location / "share/oneMath/cmake"]
    directories.extend(path / "cmake/oneMath" for path in library_dirs(location))
    export = first_file(directories, ["oneMathTargets.cmake"])
    return export.parent if export else None


def openblas(args, acpp, build, overrides):
    # Search corresponding headers and libraries at each prefix. Requiring
    # openblas_config.h avoids pairing a generic Netlib/ATLAS header with OpenBLAS.
    hinted = [acpp.env.get("OPENBLAS_DIR"), *args.prefix_path, acpp.env.get("CONDA_PREFIX")]
    if HOST == "macos":
        hinted.extend(("/opt/homebrew/opt/openblas", "/usr/local/opt/openblas"))
    hinted.extend(("/usr/local", "/usr"))
    multiarch = sysconfig.get_config_var("MULTIARCH") or ""
    variants = ("openblas-pthread", "openblas", "openblas-openmp", "openblas-serial", "")
    include_override = overrides.get("OPENBLAS_INCLUDE")
    library_override = overrides.get("OPENBLAS_LIBRARY")
    for prefix in dict.fromkeys(root_path(path) for path in hinted if path):
        include_root = prefix / "include"
        include_roots = [include_root / multiarch, *sorted(include_root.glob("*-linux-*")), include_root]
        headers = ([root_path(include_override)] if include_override else
                   [root / variant for root in include_roots for variant in variants])
        include = next((path for path in headers
                        if all((path / name).is_file() for name in OPENBLAS_HEADERS)), None)
        library = (root_path(library_override) if library_override else
                   first_file([root / variant for root in library_dirs(prefix) for variant in variants],
                              ["libopenblas.dylib" if HOST == "macos" else "libopenblas.so"]))
        if include and library and library.is_file():
            break
    else:
        raise InstallError("Could not find matching OpenBLAS development files. " + OPENBLAS_HINT)
    with tempfile.TemporaryDirectory(prefix="sn-openblas-", dir=build) as temporary:
        source = Path(temporary) / "openblas.cpp"
        source.write_text(OPENBLAS_PROBE, encoding="utf-8")
        executable = Path(temporary) / "openblas-check"
        run([acpp.compiler, "-std=c++20", "-I", include, source, library,
             f"-Wl,-rpath,{library.parent}", "-o", executable], env=acpp.env, hint=OPENBLAS_HINT)
        version_env = acpp.env.copy()
        prepend_paths(version_env, "DYLD_LIBRARY_PATH" if HOST == "macos" else "LD_LIBRARY_PATH",
                      [library.parent, library.resolve().parent])
        config = run([executable], env=version_env, capture=True, timeout=30, hint=OPENBLAS_HINT).strip()
    return include, library, config


def source_options(args, acpp, build, prefix, backends):
    options = {
        "CMAKE_INSTALL_PREFIX": prefix, "BUILD_SHARED_LIBS": True,
        "ONEMATH_SYCL_IMPLEMENTATION": "adaptivecpp", "TARGET_DOMAINS": "blas",
        "ENABLE_MKLCPU_BACKEND": False, "ENABLE_MKLGPU_BACKEND": False,
        "ENABLE_NETLIB_BACKEND": False, "ENABLE_GENERIC_BLAS_BACKEND": False,
        "BUILD_FUNCTIONAL_TESTS": False, "BUILD_EXAMPLES": False,
        **{f"ENABLE_{backend.upper()}_BACKEND": backend in backends for backend in BACKENDS},
    }
    reserved = {*options, "CMAKE_PREFIX_PATH", "CMAKE_CXX_COMPILER", "CMAKE_MAKE_PROGRAM",
                "CMAKE_BUILD_TYPE", "CMAKE_TOOLCHAIN_FILE", "AdaptiveCpp_DIR", "ACPP_TARGETS",
                "ACPP_CLANG", "CMAKE_INSTALL_RPATH", "CMAKE_INSTALL_RPATH_USE_LINK_PATH",
                "CUDA_TOOLKIT_ROOT_DIR", "CUDA_NVCC_EXECUTABLE", "CUDAToolkit_ROOT",
                "CUDA_cublas_LIBRARY", "hip_DIR", "rocblas_DIR"}
    extra = extra_definitions(args.onemath_cmake_arg, reserved)
    options["CMAKE_EXPORT_COMPILE_COMMANDS"] = True
    overrides = {}
    for item in extra:
        key, _, value = item[2:].partition("=")
        overrides[key.split(":", 1)[0]] = value
    prefixes = [acpp.prefix, *(root_path(path) for path in args.prefix_path)]
    rpaths = [*library_dirs(acpp.prefix), *library_dirs(Path(acpp.compiler).resolve().parent.parent)]
    vendor = {}
    if "cublas" in backends:
        cuda = acpp.cuda_root
        nvcc = cuda_nvcc(cuda) if cuda else None
        targets = sorted(cuda.glob("targets/*")) if cuda else []
        libdirs = [*library_dirs(cuda), *(path / "lib" for path in targets)] if cuda else []
        cublas = first_file(libdirs, ["libcublas.so"])
        header = first_file([cuda / "include", *(path / "include" for path in targets)],
                            ["cublas_v2.h"]) if cuda else None
        if not (nvcc and cublas and header):
            raise InstallError(f"cuBLAS development files are missing from the selected CUDA Toolkit ({cuda}). "
                               "Install the complete Toolkit with nvcc, cuBLAS headers and libraries, "
                               "or point --cuda-root at the Toolkit used by AdaptiveCpp.")
        prefixes.append(cuda)
        rpaths.extend(libdirs)
        options.update(CUDA_TOOLKIT_ROOT_DIR=cuda, CUDA_NVCC_EXECUTABLE=nvcc,
                       CUDA_cublas_LIBRARY=cublas)
        vendor["cuda"] = {"root": str(cuda), "library": file_record(cublas),
                          "version": run([nvcc, "--version"], env=acpp.env, capture=True).strip()}
    if "rocblas" in backends:
        rocm = acpp.rocm_root
        if not rocm:
            raise InstallError("rocBLAS needs the AdaptiveCpp ROCm/HIP SDK root. Install hip and rocblas "
                               "development packages and use --rocm-root PATH.")
        prefixes.insert(0, rocm)
        rocm_libdirs = library_dirs(rocm)
        rpaths.extend(rocm_libdirs)
        for package in ("hip", "rocblas"):
            configs = [path / "cmake" / package for path in rocm_libdirs]
            configs += [rocm / "share" / package / "cmake", rocm / "share/cmake" / package]
            config = first_file(configs, [f"{package}-config.cmake", f"{package}Config.cmake"])
            if not config:
                raise InstallError(f"Missing the {package} development CMake package under {rocm}. "
                                   "Install the matching ROCm development packages or correct --rocm-root.")
            options[f"{package}_DIR"] = config.parent
        version_file = rocm / ".info/version"
        vendor["rocm"] = {"root": str(rocm), "version": version_file.read_text().strip()
                          if version_file.is_file() else None}
        library = first_file(library_dirs(rocm), ["librocblas.so"])
        if library:
            vendor["rocm"]["library"] = file_record(library)
    if "openblas" in backends:
        include, library, config = openblas(args, acpp, build, overrides)
        options.update(OPENBLAS_INCLUDE=include, OPENBLAS_LIBRARY=library)
        extra = [item for item in extra if item[2:].split("=", 1)[0].split(":", 1)[0]
                 not in {"OPENBLAS_INCLUDE", "OPENBLAS_LIBRARY"}]
        rpaths.extend((library.parent, library.resolve().parent))
        vendor["openblas"] = {"header": file_record(include / "openblas_config.h"),
                              "library": file_record(library), "version": config}
    origin = "@loader_path" if HOST == "macos" else "$ORIGIN"
    rpaths = [origin, *(str(path) for path in dict.fromkeys(rpaths) if path.is_dir())]
    options.update(CMAKE_PREFIX_PATH=";".join(map(str, dict.fromkeys(prefixes))),
                   CMAKE_INSTALL_RPATH=";".join(rpaths), CMAKE_INSTALL_RPATH_USE_LINK_PATH=False)
    return [*acpp.definitions(), *(definition(key, value) for key, value in options.items()), *extra], vendor


def verify(args, tools, acpp, math, build, env):
    probe = build / "_deps" / "build-test" / "onemath"
    definitions = math.definitions()
    definitions["SUPERNOVA_ENABLE_ONEMATH"] = True
    definitions["SUPERNOVA_MIN_ADAPTIVECPP_VERSION"] = "" if HOST == "windows" else args.acpp_version or ""
    if HOST == "windows":
        definitions["SUPERNOVA_ADAPTIVECPP_PREFIX:PATH"] = acpp.prefix
    cmake_args = [*acpp.definitions(), *(definition(key, value) for key, value in definitions.items())]
    if args.prefix_path:
        cmake_args.append(definition("CMAKE_PREFIX_PATH",
                                     ";".join(str(root_path(path)) for path in args.prefix_path)))
    cache = read_cache(probe)
    changed = any(cache.get(key) != str(value) for key, value in
                  (("CMAKE_CXX_COMPILER", acpp.compiler), ("AdaptiveCpp_DIR", acpp.config_dir),
                   ("oneMath_DIR", math.config_dir)))
    configure(tools.cmake, tools.ninja, ROOT / "install-files/BuildTest", probe,
              "Release", acpp.compiler, cmake_args, math.env, MATH_HINT,
              fresh=bool(cache and changed) or args.fresh or args.rebuild_acpp or args.rebuild_onemath)
    executable = "supernova-onemath-probe"
    compile_targets(tools.cmake, probe, "Release", args.jobs, [executable], math.env, MATH_HINT)
    binary = probe / executable
    runtime_dir = (tempfile.TemporaryDirectory(prefix="sn-math-runtime-")
                   if HOST == "windows" else nullcontext())
    with tempfile.TemporaryDirectory(prefix="sn-onemath-jit-") as cache_root, runtime_dir as staging:
        cwd = None
        if HOST == "windows":
            cwd = Path(staging)
            binary = cwd / f"{executable}.exe"
            shutil.copy2(probe / binary.name, binary)
            install_runtime({
                "SUPERNOVA_ENABLE_ADAPTIVECPP": "ON",
                "AdaptiveCpp_DIR": str(acpp.config_dir),
                "ACPP_TARGETS": acpp.targets,
            }, cwd, cuda=acpp.cuda_root, math_runtime=math.runtime)
            env = dict(system_runtime_environment(env), LOCALAPPDATA=cache_root,
                       ACPP_RT_NO_JIT_CACHE_POPULATION="0")
        for name in math.backends:
            device = BACKENDS[name]
            mask = "omp" if device == "omp" else DEVICE_BACKENDS[device][1]
            run([binary, "--cpu" if device == "omp" else "--gpu"], cwd=cwd,
                env=dict(env, ACPP_VISIBILITY_MASK=mask, ACPP_APPDB_DIR=cache_root),
                timeout=120, hint=f"{name} GEMM failed. {PROBE_HINT}")


def read_manifest(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


def write_manifest(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def resolve(args, plan, tools, directory, acpp, devices):
    backends = plan.math_backends or tuple(
        name for name, device in BACKENDS.items() if device in devices or (device == "omp" and plan.cpu))
    if HOST == "windows":
        return resolve_windows(args, tools, directory, acpp, backends)
    if "rocblas" in backends:
        print("WARNING: rocBLAS is experimental in SuperNova. Continuing with HIP and GEMM checks.",
              file=sys.stderr, flush=True)
    deps = directory / "_deps"
    deps.mkdir(parents=True, exist_ok=True)
    managed = not args.onemath_prefix
    location = root_path(args.onemath_prefix) if not managed else deps / "onemath-install"
    config = package_dir(location)
    source = root_path(args.onemath_source or "external/oneMath")
    build = deps / "onemath-build"
    manifest = deps / "dependency-manifest.json"
    compiler_version = run([acpp.compiler, "--version"], env=acpp.env, capture=True).splitlines()[0]
    package = first_file([acpp.config_dir], ["AdaptiveCppConfig.cmake", "adaptivecpp-config.cmake"])
    if package is None:
        raise InstallError(f"AdaptiveCpp package disappeared from {acpp.config_dir}.")
    runtime_names = ("libacpp-rt.so", "libacpp-rt.dylib")
    runtime = first_file(library_dirs(acpp.prefix), runtime_names)
    version_file = first_file([acpp.config_dir],
                              ["adaptivecpp-config-version.cmake", "AdaptiveCppConfigVersion.cmake"])
    identity = {"schema_version": 1, "platform": host_record(),
                "compiler": file_record(acpp.compiler), "compiler_version": compiler_version,
                "adaptivecpp": {"config": file_record(package), "targets": acpp.targets,
                                "runtime": file_record(runtime or acpp.prefix / "bin/acpp-info"),
                                "version_config": file_record(version_file) if version_file else None,
                                "checkout_commit": git_revision(ROOT / "external/AdaptiveCpp")},
                "oneMath": {"source": str(source), **source_identity(source),
                            "domain": "blas", "backends": list(backends), "location": str(location),
                            "cmake_options": args.onemath_cmake_arg,
                            "dependency_prefixes": [str(root_path(path)) for path in args.prefix_path],
                            "openblas_dir": acpp.env.get("OPENBLAS_DIR")},
                "cuda_root": str(acpp.cuda_root) if acpp.cuda_root else None,
                "rocm_root": str(acpp.rocm_root) if acpp.rocm_root else None}
    stamp = location / ".supernova-onemath-build.json"
    recorded = read_manifest(stamp) if managed else {}
    compatible = (config and recorded.get("identity") == identity and
                  vendors_unchanged(recorded.get("vendor_dependencies", {})))
    can_build = not (args.check or args.just_supernova)
    rebuild = args.rebuild_onemath or (managed and can_build and not compatible)
    if managed and not rebuild and not compatible:
        raise InstallError("No compatible installer-managed oneMath package for this profile. "
                           "Run with --onemath and the same device/toolchain options without --check or "
                           "--just-supernova, or select an installed package with --onemath-prefix.")
    vendor = recorded.get("vendor_dependencies", {}) if compatible else {}
    if rebuild:
        if (location == config or location in (ROOT, directory, deps)
                or any(location.is_relative_to(path) or path.is_relative_to(location)
                       for path in (source, build, acpp.prefix))):
            raise InstallError(f"Choose a dedicated oneMath installation prefix, got {location}.")
        if not (source / "CMakeLists.txt").is_file() and not (args.no_submodules or args.onemath_source):
            init_submodules(tools.env, "external/oneMath")
            identity["oneMath"].update(source_identity(source))
        if not (source / "CMakeLists.txt").is_file():
            raise InstallError(f"Missing oneMath sources at {source}. Run git submodule update --init --recursive "
                               "or select --onemath-source with --rebuild-onemath.")
        cmake_source = (source / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
        for backend in backends:
            if f"ENABLE_{backend.upper()}_BACKEND" not in cmake_source:
                raise InstallError(f"This oneMath checkout lacks the dedicated {backend} backend: {source}. {MATH_HINT}")
        with build_lock(location):
            options, vendor = source_options(args, acpp, deps, location, backends)
            stamp.unlink(missing_ok=True)
            configure(tools.cmake, tools.ninja, source, build, "Release", acpp.compiler,
                      options, acpp.env, MATH_HINT, fresh=True)
            compile_targets(tools.cmake, build, "Release", args.jobs, ["install"], acpp.env, MATH_HINT)
            config = package_dir(location)
            if not config:
                raise InstallError(f"The oneMath build did not install oneMathTargets.cmake under {location}.")
            math = check_package(args, tools, acpp, config, backends, directory, installed_here=True)
            write_manifest(stamp, {"identity": identity, "vendor_dependencies": vendor})
    else:
        if not config:
            raise InstallError(f"No oneMathTargets.cmake found under {location}. "
                               "Select an installed oneMath prefix or add --rebuild-onemath.")
        print(f"Reusing oneMath package: {config}", flush=True)
        math = check_package(args, tools, acpp, config, backends, directory, installed_here=managed)
    math_version = first_file([config], ["oneMathConfigVersion.cmake", "onemath-config-version.cmake"])
    write_manifest(manifest, {**identity, "vendor_dependencies": vendor,
                              "adaptivecpp_version": package_version(version_file),
                              "oneMath_package": str(config), "oneMath_version": package_version(math_version),
                              "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                              "verification": {name: "GEMM passed" for name in backends}})
    return math


def vendors_unchanged(vendor):
    try:
        return all(file_record(entry[key]["path"]) == entry[key]
                   for entry in vendor.values() for key in ("header", "library") if key in entry)
    except (KeyError, OSError, TypeError):
        return False


def check_package(args, tools, acpp, config, backends, directory, *, installed_here):
    env = acpp.env.copy()
    loader = "DYLD_LIBRARY_PATH" if HOST == "macos" else "LD_LIBRARY_PATH"
    prepend_paths(env, loader, [config.parent.parent])
    # Managed builds carry their loader paths. Verify those paths from an
    # ordinary process environment before writing a successful manifest.
    probe_env = dict(tools.env) if installed_here else env
    if installed_here:
        probe_env.pop(loader, None)
    math = OneMath(config, backends, env)
    verify(args, tools, acpp, math, directory, probe_env)
    return math


def hashed_file(path):
    return {**file_record(path), "sha256": sha256(path)}


def windows_source_identity(source):
    adapter = source / "supernova-windows"
    identity = source_identity(source)
    if not identity.get("commit"):
        # Unpacked snapshots have no Git diff to invalidate old builds.
        digest = hashlib.sha256()
        for directory in ("include", "src/blas", "src/include"):
            for path in sorted((source / directory).rglob("*")):
                if path.is_file():
                    digest.update(path.relative_to(source).as_posix().encode("utf-8"))
                    digest.update(bytes.fromhex(sha256(path)))
        config_template = source / "src/config.hpp.in"
        if config_template.is_file():
            digest.update(bytes.fromhex(sha256(config_template)))
        identity["sources_sha256"] = digest.hexdigest()
    identity["adapter"] = {path.relative_to(adapter).as_posix(): sha256(path)
                           for path in sorted(adapter.rglob("*"))
                           if path.is_file() and path.suffix in {".cmake", ".in", ".def", ".txt"}}
    identity["launcher"] = sha256(ROOT / "install-files/adaptivecpp-launcher.cmake")
    return identity


def windows_blas_options(args, acpp, build, backends):
    options = {f"ENABLE_{name.upper()}_BACKEND": name in backends for name in WINDOWS_MATH_BACKENDS}
    options["SUPERNOVA_ADAPTIVECPP_PREFIX:PATH"] = acpp.prefix
    options["SUPERNOVA_SYCL_LAUNCHER:FILEPATH"] = ROOT / "install-files/adaptivecpp-launcher.cmake"
    reserved = {key.split(":", 1)[0] for key in options} | {
        "AdaptiveCpp_DIR", "ACPP_CLANG", "ACPP_TARGETS", "CUDAToolkit_ROOT",
        "CMAKE_INSTALL_PREFIX", "CMAKE_TOOLCHAIN_FILE", "CMAKE_PREFIX_PATH",
        "CMAKE_CXX_COMPILER", "CMAKE_MAKE_PROGRAM", "CMAKE_BUILD_TYPE",
    }
    extra = extra_definitions(args.onemath_cmake_arg, reserved)
    options["CMAKE_EXPORT_COMPILE_COMMANDS"] = True
    overrides = {}
    for item in extra:
        key, _, value = item[2:].partition("=")
        overrides[key.split(":", 1)[0]] = value
    vendor = {}
    openblas_runtime = ()
    if "openblas" in backends:
        selected = windows_openblas(args, acpp, build, overrides)
        options.update(OPENBLAS_INCLUDE=selected.include, OPENBLAS_LIBRARY=selected.library)
        extra = [item for item in extra if item[2:].split("=", 1)[0].split(":", 1)[0]
                 not in {"OPENBLAS_INCLUDE", "OPENBLAS_LIBRARY"}]
        openblas_runtime = selected.runtime
        vendor["openblas"] = {"provider": selected.provider,
                              "headers": [hashed_file(selected.include / name)
                                          for name in OPENBLAS_HEADERS],
                              "library": hashed_file(selected.library), "version": selected.config,
                              "runtime": [hashed_file(path) for path in openblas_runtime]}
    if "cublas" in backends:
        cuda = acpp.cuda_root
        if (not cuda or not cuda_nvcc(cuda).is_file()
                or any(not (cuda / path).is_file() for path in WINDOWS_CUBLAS_FILES)):
            raise InstallError(f"cuBLAS development files are missing from AdaptiveCpp's CUDA Toolkit ({cuda}). "
                               "Install the complete NVIDIA Toolkit or select it with --cuda-root.")
        options["CUDAToolkit_ROOT"] = cuda
        vendor["cuda"] = {"root": str(cuda), "files": [file_record(cuda / path) for path in WINDOWS_CUBLAS_FILES],
                          "version": run([cuda_nvcc(cuda), "--version"], env=acpp.env, capture=True).strip()}
    return [*acpp.definitions(), *(definition(key, value) for key, value in options.items()), *extra], vendor, openblas_runtime


def windows_math_runtime(acpp, config, backends, openblas_runtime):
    names = ("onemath.dll", *(f"onemath_blas_{name}.dll" for name in backends))
    bin_dir = next((parent / "bin" for parent in (config, *config.parents[:3])
                    if (parent / "bin" / names[0]).is_file()), None)
    if not bin_dir:
        raise InstallError(f"No onemath.dll in the bin directory of {config}.")
    binaries = [bin_dir / name for name in names]
    for path in binaries:
        if not path.is_file():
            raise InstallError(f"The installed oneMath package lacks {path}.")
    if "openblas" in backends:
        imported = {name.lower() for name in dll_imports(bin_dir / "onemath_blas_openblas.dll", acpp.env)
                    if OPENBLAS_DLL.fullmatch(name)}
        if not imported or not imported.issubset(path.name.lower() for path in openblas_runtime):
            raise InstallError("This oneMath package imports a different OpenBLAS DLL. "
                               "Select its original OpenBLAS prefix or rebuild oneMath.")
    cuda_dirs = []
    if "cublas" in backends:
        cuda_dirs = [acpp.cuda_root / "bin", acpp.cuda_root / "bin/x64"]
    runtime = {path.name.lower(): path for path in (*binaries, *openblas_runtime)}
    # AdaptiveCpp is deployed by the existing Windows runtime installer.
    # Look up CUDA imports in the same Toolkit used to link the cuBLAS adapter.
    for path in windows_dll_closure(binaries, cuda_dirs, acpp.env):
        key = path.name.lower()
        if key in runtime and runtime[key] != path and sha256(runtime[key]) != sha256(path):
            raise InstallError(f"OpenBLAS and CUDA provide conflicting DLLs named {path.name}.")
        runtime.setdefault(key, path)
    return {path.name: path for path in runtime.values()}


def resolve_windows(args, tools, directory, acpp, backends):
    deps = directory / "_deps"
    deps.mkdir(parents=True, exist_ok=True)
    managed = not args.onemath_prefix
    location = root_path(args.onemath_prefix) if not managed else deps / "onemath-install"
    config = package_dir(location)
    source = root_path(args.onemath_source or "external/oneMath")
    adapter = source / "supernova-windows"
    build = deps / "onemath-windows-build"
    stamp_root = location
    if location == config and len(config.parents) >= 3 and config.parent.name.lower() == "cmake":
        stamp_root = config.parents[2]
    stamp = stamp_root / ".supernova-onemath-build.json"
    can_build = not (args.check or args.just_supernova)
    if (args.rebuild_onemath or (managed and can_build)) and not (adapter / "CMakeLists.txt").is_file() and not (
            args.no_submodules or args.onemath_source):
        init_submodules(tools.env, "external/oneMath")
    release, metadata = windows_acpp_metadata(acpp.prefix)
    package = first_file([acpp.config_dir], ["AdaptiveCppConfig.cmake", "adaptivecpp-config.cmake"])
    if not package:
        raise InstallError(f"Missing AdaptiveCpp package under {acpp.config_dir}.")
    if not managed and not config and not args.rebuild_onemath:
        raise InstallError(f"No installed oneMath package under {location}. Check --onemath-prefix "
                           "or use --rebuild-onemath.")
    options, vendor, openblas_runtime = windows_blas_options(args, acpp, deps, backends)
    acpp_runtime = first_file([acpp.prefix / "bin"], ["acpp-rt.dll", "hipsycl-rt.dll"])
    acpp_source = root_path(args.acpp_source or "external/AdaptiveCpp")
    identity = {
        "schema_version": 2, "platform": {**host_record(), "release": platform.release()},
        "compiler": file_record(acpp.compiler),
        "compiler_version": run([acpp.compiler, "--version"], env=acpp.env, capture=True).splitlines()[0],
        "adaptivecpp": {"release": release, "metadata": hashed_file(metadata),
                        "info": file_record(acpp.prefix / "bin/acpp-info.exe"),
                        "config": hashed_file(package), "targets": acpp.targets,
                        "runtime": hashed_file(acpp_runtime) if acpp_runtime else None,
                        "checkout_commit": git_revision(acpp_source)},
        "oneMath": {"source": str(source), **windows_source_identity(source),
                    "domain": "blas", "backends": list(backends), "location": str(location),
                    "cmake_options": args.onemath_cmake_arg},
        "vendor_dependencies": vendor,
    }
    recorded = read_manifest(stamp) if config else {}
    compatible = bool(config and recorded.get("identity") == identity)
    rebuild = args.rebuild_onemath or (managed and can_build and not compatible)
    if managed and not rebuild and not compatible:
        raise InstallError("The installed oneMath package does not match the requested Windows profile, "
                           "compiler or math dependency selection. Run --rebuild-onemath with the same options.")
    if not managed and not rebuild and recorded:
        original = recorded.get("identity", {}).get("vendor_dependencies", {})
        for name, selected in vendor.items():
            # A prefix can be spelled differently while resolving to the same
            # provider. Match the actual development and runtime files.
            expected = original.get(name, {})
            if any(expected.get(key) != value for key, value in selected.items() if key != "provider"):
                raise InstallError(f"The explicit oneMath package used a different {name} installation. "
                                   "Select the original vendor prefix or use --rebuild-onemath.")
    if not rebuild and not config:
        raise InstallError(f"No installed oneMath package under {location}. Use --rebuild-onemath.")
    if rebuild and (location == config or location in (ROOT, directory, deps)
                    or any(location.is_relative_to(path) or path.is_relative_to(location)
                           for path in (source, build, acpp.prefix))):
        raise InstallError(f"Choose a dedicated oneMath installation prefix, got {location}.")
    if rebuild and not (adapter / "CMakeLists.txt").is_file():
        raise InstallError(f"Missing the Windows oneMath adapter at {adapter}. Verify the oneMath submodule revision.")
    env = acpp.env.copy()
    prepend_paths(env, "PATH", [path.parent for path in openblas_runtime])
    prefix_lock = build_lock(location) if rebuild or managed else nullcontext()
    with prefix_lock:
        if rebuild:
            previous_export = (config / "oneMathTargets.cmake").read_text(encoding="utf-8") if config else ""
            owned = {name for name in WINDOWS_MATH_BACKENDS
                     if managed or f"add_library(ONEMATH::onemath_blas_{name} " in previous_export}
            stamp.unlink(missing_ok=True)
            configure(tools.cmake, tools.ninja, adapter, build, "Release", acpp.compiler,
                      [definition("CMAKE_INSTALL_PREFIX", location), *options], env, MATH_HINT, fresh=True)
            compile_targets(tools.cmake, build, "Release", args.jobs, ["install"], env, MATH_HINT)
            config = package_dir(location)
            if not config:
                raise InstallError(f"The Windows adapter did not install oneMathTargets.cmake under {location}.")
            for stale in owned.difference(backends):
                (location / "bin" / f"onemath_blas_{stale}.dll").unlink(missing_ok=True)
                (location / "lib" / f"onemath_blas_{stale}.lib").unlink(missing_ok=True)
        else:
            print(f"Reusing Windows oneMath package: {config}", flush=True)
        runtime = windows_math_runtime(acpp, config, backends, openblas_runtime)
        prepend_paths(env, "PATH", [path.parent for path in runtime.values()])
        math = OneMath(config, backends, env, runtime)
        verify(args, tools, acpp, math, directory, env)
        if rebuild:
            write_manifest(stamp, {"identity": identity})
    math_version = first_file([config], ["oneMathConfigVersion.cmake", "onemath-config-version.cmake"])
    version_file = first_file([acpp.config_dir],
                              ["adaptivecpp-config-version.cmake", "AdaptiveCppConfigVersion.cmake"])
    write_manifest(deps / "dependency-manifest.json",
                   {**identity, "adaptivecpp_package_version": package_version(version_file),
                    "oneMath_package": str(config), "oneMath_version": package_version(math_version),
                    "windows_runtime": {name: hashed_file(path) for name, path in runtime.items()},
                    "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                    "verification": {name: "GEMM passed" for name in backends}})
    return math
