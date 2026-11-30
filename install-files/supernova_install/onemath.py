"""Build and verify the optional oneMath BLAS dependency."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .adaptivecpp import BACKENDS as DEVICE_BACKENDS, init_submodules
from .common import (HOST, ROOT, InstallError, build_lock, compile_targets, configure,
                     definition, extra_definitions, read_cache, root_path, run)
from .cuda_runtime import cuda_nvcc, prepend_paths

BACKENDS = {"openblas": "omp", "cublas": "cuda", "rocblas": "hip"}
WINDOWS_UNAVAILABLE = ("Native Windows oneMath integration is pending. "
                       "Omit the oneMath options for the existing Windows installer, or use Linux/WSL for oneMath.")
OPENBLAS_HINT = ("Install LP64 OpenBLAS headers and libraries (Ubuntu: libopenblas-pthread-dev, "
                 "macOS: brew install openblas). For a custom installation use --prefix-path, "
                 "or --rebuild-onemath with OPENBLAS_INCLUDE and OPENBLAS_LIBRARY overrides. "
                 "See install-files/dependencies.md.")
MATH_HINT = ("Check the oneMath BLAS diagnostic above. See install-files/dependencies.md. "
             "Use the repository's oneMath submodule or a compatible --onemath-source checkout.")
PROBE_HINT = ("Check the selected AdaptiveCpp device, oneMath package, and runtime loader paths. "
              "See install-files/dependencies.md.")


@dataclass(frozen=True)
class OneMath:
    config_dir: Path
    backends: tuple[str, ...]
    env: dict[str, str]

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
                        if all((path / name).is_file() for name in ("cblas.h", "openblas_config.h"))), None)
        library = (root_path(library_override) if library_override else
                   first_file([root / variant for root in library_dirs(prefix) for variant in variants],
                              ["libopenblas.dylib" if HOST == "macos" else "libopenblas.so"]))
        if include and library and library.is_file():
            break
    else:
        raise InstallError("Could not find matching OpenBLAS development files. " + OPENBLAS_HINT)
    with tempfile.TemporaryDirectory(prefix="sn-openblas-", dir=build) as temporary:
        source = Path(temporary) / "openblas.cpp"
        source.write_text("#include <cstdio>\n#include <cstring>\n"
                          "#include <openblas_config.h>\n#include <cblas.h>\n"
                          "static_assert(sizeof(blasint) == 4, \"OpenBLAS must use LP64 integers\");\n"
                          "int main() { const char* config = openblas_get_config(); "
                          "if (std::strstr(config, \"USE64BITINT\")) return 2; "
                          "std::puts(config); float a = 1, c = 0; "
                          "cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, "
                          "1, 1, 1, 1, &a, 1, &a, 1, 0, &c, 1); return c != 1; }\n",
                          encoding="utf-8")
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
    definitions["SUPERNOVA_MIN_ADAPTIVECPP_VERSION"] = args.acpp_version or ""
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
    with tempfile.TemporaryDirectory(prefix="sn-onemath-jit-") as cache_root:
        for name in math.backends:
            device = BACKENDS[name]
            mask = "omp" if device == "omp" else DEVICE_BACKENDS[device][1]
            run([probe / executable, "--cpu" if device == "omp" else "--gpu"],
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
