"""Resolve, build and execute a device smoke test against AdaptiveCpp."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from .common import (HOST, ROOT, InstallError, build_lock, compile_targets, configure, definition,
                     extra_definitions, read_cache, root_path, run, tool, version)
from .cuda_runtime import CUDA_LIBDEVICE, cuda_environment, cuda_nvcc, cuda_root, prepend_paths, select_cuda_sdk
from .toolchain import host_compiler, llvm_tools
from .windows_llvm import BOOTSTRAP_ROOT, integrated_options, windows_llvm_source
from .windows_runtime import install_runtime

BACKENDS = {
    "cuda": ("WITH_CUDA_BACKEND", "cuda"),
    "hip": ("WITH_ROCM_BACKEND", "hip"),
    "opencl": ("WITH_OPENCL_BACKEND", "ocl"),
    "level-zero": ("WITH_LEVEL_ZERO_BACKEND", "ze"),
    "metal": ("WITH_METAL_BACKEND", "metal"),
    "vulkan": ("WITH_VULKAN_BACKEND", "vk"),
}
SUPPORTED = {
    "windows": {"cuda", "hip", "opencl"},
    "linux": {"cuda", "hip", "opencl", "level-zero", "vulkan"},
    "macos": {"metal"},
}
HINTS = {
    "cuda": "Install a compatible NVIDIA driver and CUDA Toolkit. Set --cuda-root to the Toolkit (not the driver). The LLVM build needs NVPTX, and CUDA supplies nvvm/libdevice.",
    "hip": "Install ROCm/HIP, compatible GPU drivers and device bitcode. Set --rocm-root. For generic JIT, check LLVM major against ROCm's LLVM and verify AMDGPU support.",
    "opencl": "Install OpenCL development files and the matching vendor ICD. Generic execution needs a compatible SPIR-V/USM device and AdaptiveCpp's SPIR-V translator.",
    "level-zero": "Install the Level Zero loader/development package, GPU driver and SPIR-V translator. Confirm they are supported by this AdaptiveCpp checkout.",
    "metal": "Use supported Apple Silicon and macOS, Xcode tools and Apple's metal-cpp headers. Set --metal-include for source builds.",
    "vulkan": "Use a compatible Vulkan SDK and driver, SPIR-V headers/tools and the compiler dependencies of this AdaptiveCpp revision.",
}
ACPP_HINT = ("Check the output above and the AdaptiveCpp installation guide. "
             "For an existing build use --acpp-prefix PATH. For a source build use "
             "--rebuild-acpp and select compatible LLVM and vendor SDKs.")
PACKAGE_FILES = ("AdaptiveCppConfig.cmake", "adaptivecpp-config.cmake")


@dataclass(frozen=True)
class AdaptiveCpp:
    prefix: Path
    config_dir: Path
    compiler: str
    targets: str
    env: dict[str, str]
    cuda_root: Path | None = None
    rocm_root: Path | None = None

    def definitions(self):
        return [
            definition("AdaptiveCpp_DIR:PATH", self.config_dir),
            definition("ACPP_TARGETS", self.targets),
            definition("ACPP_CLANG:FILEPATH", self.compiler),
        ]


def package_dir(location):
    directories = [location, location / "cmake", location / "share" / "AdaptiveCpp" / "cmake",
                   location / "share" / "AdaptiveCpp", location / "share" / "cmake" / "AdaptiveCpp"]
    for libdir in ("lib", "lib64"):
        lib = location / libdir
        directories.append(lib / "cmake" / "AdaptiveCpp")
        directories.extend(item / "cmake" / "AdaptiveCpp" for item in sorted(lib.glob("*")) if item.is_dir())
    return next((directory for directory in directories
                 if any((directory / config).is_file() for config in PACKAGE_FILES)), None)


def prefix_of(config_dir):
    return next((path for path in (config_dir, *config_dir.parents)
                 if (path / "bin" / ("acpp-info.exe" if HOST == "windows" else "acpp-info")).is_file()),
                None)


def candidates(args, env):
    if args.acpp_prefix:
        return [root_path(args.acpp_prefix)]
    locations = [env.get("AdaptiveCpp_DIR") or env.get("ADAPTIVECPP_DIR"), env.get("ACPP_ROOT"),
                 *args.prefix_path]
    if executable := shutil.which("acpp-info", path=env.get("PATH", "")):
        locations.append(str(Path(executable).resolve().parent.parent))
    locations.extend(env.get("CMAKE_PREFIX_PATH", "").split(os.pathsep))
    if conda := env.get("CONDA_PREFIX"):
        locations.append(conda)
        if HOST == "windows":
            locations.append(Path(conda) / "Library")
    locations += [ROOT / "external" / "AdaptiveCpp" / f"install-{HOST}"]
    if HOST != "windows":
        locations += [ROOT / "external" / "AdaptiveCpp" / "install", "/usr/local", "/usr"]
    if HOST == "macos":
        locations += ["/opt/homebrew/opt/adaptivecpp", "/opt/homebrew"]
    return list(dict.fromkeys(root_path(location) for location in locations if location))


def runtime_environment(prefix, env, *, cuda=None):
    env = cuda_environment(env, cuda)
    variable = {"windows": "PATH", "linux": "LD_LIBRARY_PATH", "macos": "DYLD_LIBRARY_PATH"}[HOST]
    paths = ([prefix / "bin", prefix / "bin" / "hipSYCL",
              *([cuda / "bin"] if cuda else []), Path(sys.executable).parent]
             if HOST == "windows" else
             [prefix / "lib", prefix / "lib" / "hipSYCL", prefix / "lib64", prefix / "lib64" / "hipSYCL"])
    prepend_paths(env, variable, paths)
    if HOST != "windows":
        env["PATH"] = str(prefix / "bin") + os.pathsep + env.get("PATH", "")
    return env


def backend_definitions(args, backends, source):
    files = [source / "CMakeLists.txt", source / "src" / "runtime" / "CMakeLists.txt"]
    text = "\n".join(path.read_text(encoding="utf-8", errors="replace")
                     for path in files if path.is_file())
    # Auto leaves other SDKs to AdaptiveCpp. Clear flags from earlier profiles.
    possible = {name for name, _ in BACKENDS.values() if re.search(r"\b" + name + r"\b", text)}
    selected = set(backends)
    explicit = selected - {"auto"}
    for backend in explicit:
        if BACKENDS[backend][0] not in possible:
            raise InstallError(f"{source} has no support for {backend} in its CMake configuration. {HINTS[backend]}")
    if "auto" in selected:
        result = [f"-U{name}" for name in sorted(possible)]
        result += [definition(name, False) for backend, (name, _) in BACKENDS.items()
                   if name in possible and backend not in SUPPORTED[HOST]]
    else:
        result = [definition(name, backend in selected) for backend, (name, _) in BACKENDS.items()
                  if name in possible]
    for attribute, variable, sentinel, backend in (
        ("rocm_root", "ROCM_PATH", None, "hip"),
        ("metal_include", "METAL_INCLUDE_DIR", "Metal/Metal.hpp", "metal"),
    ):
        if location := getattr(args, attribute):
            path = root_path(location)
            if not path.is_dir() or (sentinel and not (path / sentinel).is_file()):
                raise InstallError(f"{backend}: missing {path / sentinel if sentinel else path}. {HINTS[backend]}")
            result.append(definition(variable, path))
    return result


def wants_cuda_sdk(args, backends):
    return HOST in {"windows", "linux"} and bool(args.cuda_root or {"cuda", "auto"}.intersection(backends))


def cuda_build_options(args, tools, backends, llvm_version, header):
    if not wants_cuda_sdk(args, backends):
        return tools, [], None
    try:
        root = select_cuda_sdk(tools.env, llvm_version, header, explicit=args.cuda_root)
    except InstallError as error:
        if args.cuda_root or "cuda" in backends:
            raise
        print(f"Skipping the CUDA backend in auto mode.\n{error}", flush=True)
        return tools, [definition("WITH_CUDA_BACKEND", False)], None

    env = cuda_environment(tools.env, root)
    nvcc = cuda_nvcc(root)
    # FindCUDA clears its cached nvcc when the Toolkit root changes.
    env["CUDA_NVCC_EXECUTABLE"] = str(nvcc)
    options = [
        definition("CUDA_TOOLKIT_ROOT_DIR:PATH", root),
        definition("CUDA_NVCC_EXECUTABLE:FILEPATH", nvcc),
        definition("CUDA_DEVICE_LIBS_PATH:PATH", (root / CUDA_LIBDEVICE).parent),
    ]
    return replace(tools, env=env), options, root


def install_acpp(tools, args, source, build, clang, definitions, env, jobs):
    fixed = {
        "CMAKE_INSTALL_PREFIX", "CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE",
        "CMAKE_MAKE_PROGRAM", "CMAKE_TOOLCHAIN_FILE", "ACPP_COMPILER_FEATURE_PROFILE",
        *(name for name, _ in BACKENDS.values()),
        *(item[2:].split("=", 1)[0].split(":", 1)[0] for item in definitions if item.startswith("-D")),
    }
    options = [*definitions, definition("ACPP_COMPILER_FEATURE_PROFILE", "full"),
               *extra_definitions(args.acpp_cmake_arg, fixed)]
    if args.prefix_path:
        if any(item.startswith(("CMAKE_PREFIX_PATH=", "CMAKE_PREFIX_PATH:")) for item in args.acpp_cmake_arg):
            raise InstallError("Use only --prefix-path or the equivalent --acpp-cmake-arg CMAKE_PREFIX_PATH.")
        options.append(definition("CMAKE_PREFIX_PATH",
                                  ";".join(str(root_path(path)) for path in args.prefix_path)))
    configure(tools.cmake, tools.ninja, source, build, "Release", clang, options, env,
              ACPP_HINT, fresh=args.fresh)
    compile_targets(tools.cmake, build, "Release", jobs, ["install"], env, ACPP_HINT)


def rebuild(args, tools, build, backends):
    source = root_path(args.acpp_source or "external/AdaptiveCpp")
    if not (source / "CMakeLists.txt").is_file() and not (args.acpp_source or args.no_submodules):
        init_submodules(tools.env)
    if not (source / "CMakeLists.txt").is_file():
        raise InstallError(f"Missing AdaptiveCpp source under {source}. Check --acpp-source or initialize submodules.")
    prefix = root_path(args.acpp_prefix) if args.acpp_prefix else build / "_deps" / "adaptivecpp-install"
    dependency_build = build / "_deps" / "adaptivecpp-build"
    if prefix in (source, ROOT, build, dependency_build) or prefix.is_relative_to(dependency_build):
        raise InstallError(f"Choose a dedicated AdaptiveCpp installation prefix, got {prefix}.")
    backend_args = backend_definitions(args, backends, source)
    if HOST == "windows":
        if prefix.is_relative_to(BOOTSTRAP_ROOT) or build.is_relative_to(BOOTSTRAP_ROOT):
            raise InstallError(f"Choose build and install directories outside {BOOTSTRAP_ROOT}.")
        # Keep the shared compiler stable while the integrated build uses it.
        with build_lock(BOOTSTRAP_ROOT):
            llvm, llvm_version = windows_llvm_source(args, tools, source)
            tools, cuda_args, cuda = cuda_build_options(
                args, tools, backends, llvm_version, llvm / "clang/include/clang/Basic/Cuda.h"
            )
            integrated_source, integrated_build, clang, definitions, env = integrated_options(
                args, tools, source, prefix, dependency_build, args.jobs, llvm, llvm_version
            )
            install_acpp(tools, args, integrated_source, integrated_build, clang,
                         definitions + backend_args + cuda_args, env, args.jobs)
    else:
        clang, cmake_dir = llvm_tools(args, tools.env, source=source)
        cuda_args, cuda = [], None
        if wants_cuda_sdk(args, backends):
            llvm_version = version(run([clang, "--version"], env=tools.env, capture=True).splitlines()[0])
            header = cmake_dir / "../../../include/clang/Basic/Cuda.h"
            tools, cuda_args, cuda = cuda_build_options(args, tools, backends, llvm_version, header)
        # Integrated LLVM remains an alternative on macOS where the standalone
        # plugin can be unsuitable. The kernel check verifies the actual result.
        definitions = [definition("CMAKE_INSTALL_PREFIX", prefix),
                       definition("LLVM_DIR", cmake_dir),
                       definition("Clang_DIR", cmake_dir.parent / "clang"),
                       definition("CLANG_EXECUTABLE_PATH", clang)]
        install_acpp(tools, args, source, dependency_build, clang,
                     definitions + backend_args + cuda_args, tools.env, args.jobs)
    return prefix, cuda


def init_submodules(env, *paths):
    if not (ROOT / ".gitmodules").is_file() or not (ROOT / ".git").exists():
        raise InstallError("Missing checkout submodule metadata. Apply this ZIP over the repository "
                           "and run git submodule update --init --recursive.")
    git = tool("git", env, "Install Git to initialize repository submodules.")
    run([git, "-C", ROOT, "submodule", "update", "--init", "--recursive", *paths], env=env,
        hint="Check submodule access and local changes. See .gitmodules for upstream URLs.")


def selected_rocm_root(args, tools, build, prefix):
    if args.rocm_root:
        root = root_path(args.rocm_root)
        if not root.is_dir():
            raise InstallError(f"ROCm root not found: {root}. Check --rocm-root.")
        return root
    cache = read_cache(build / "_deps" / "adaptivecpp-build")
    recorded = cache.get("ROCM_PATH") if cache.get("CMAKE_INSTALL_PREFIX") == str(prefix) else None
    locations = [recorded, tools.env.get("ROCM_PATH"), tools.env.get("HIP_PATH"), "/opt/rocm"]
    return next((root_path(path) for path in locations if path and root_path(path).is_dir()), None)


def resolve(args, tools, build, backends, *, allow_build):
    locations = candidates(args, tools.env)
    local = build / "_deps" / "adaptivecpp-install"
    built_cuda = None
    if not args.acpp_prefix:
        locations.insert(0, local)
    if args.rebuild_acpp:
        prefix, built_cuda = rebuild(args, tools, build, backends)
        locations = [prefix]
    elif (allow_build and not args.acpp_prefix
          and not any(package_dir(location) for location in locations)):
        prefix, built_cuda = rebuild(args, tools, build, backends)
        locations = [prefix]
    errors = []
    for location in locations:
        config = package_dir(location)
        if config is None:
            errors.append(f"AdaptiveCpp CMake package not found under {location}")
            continue
        try:
            prefix = prefix_of(config)
            if not prefix:
                raise InstallError(f"{config} exists but its acpp-info executable could not be located.")
            # A CPU-only installation must not acquire a vendor runtime dependency.
            cuda_enabled = (args.cuda_root or "cuda" in backends or (args.onemath and "auto" in backends) or
                            (prefix / "bin" / "hipSYCL" / "rt-backend-cuda.dll").is_file() or
                            any((prefix / lib / "hipSYCL" / "librt-backend-cuda.so").is_file()
                                for lib in ("lib", "lib64")))
            cuda = built_cuda
            if cuda is None and HOST in {"windows", "linux"} and cuda_enabled:
                cuda = cuda_root(prefix, tools.env, explicit=args.cuda_root, build=build)
            env = runtime_environment(prefix, tools.env, cuda=cuda)
            if cuda is not None:
                print(f"CUDA runtime SDK: {cuda}", flush=True)
            bin_clang = prefix / "bin" / ("clang++.exe" if HOST == "windows" else "clang++")
            if args.llvm_prefix and HOST == "windows" and (bin_clang.is_file()):
                # On Windows --llvm-prefix supplies the bootstrap, not the
                # integrated compiler used for SuperNova.
                clang = str(bin_clang)
            elif args.rebuild_acpp and HOST != "windows":
                clang, _ = llvm_tools(args, env)
            elif args.llvm_prefix or args.llvm_version:
                clang, _ = llvm_tools(args, env, installed_prefix=prefix if bin_clang.is_file() else None)
            elif args.cxx:
                clang = host_compiler(args, env)
            elif bin_clang.is_file():
                clang = str(bin_clang)
            else:
                # Use the compiler this installation records when available,
                # then try a matching, separately installed LLVM.
                clang = configured_clang(prefix) or llvm_tools(args, env)[0]
            rocm = None
            if args.onemath and (args.rocm_root or {"hip", "auto"}.intersection(backends)):
                rocm = selected_rocm_root(args, tools, build, prefix)
                if rocm:
                    prepend_paths(env, "LD_LIBRARY_PATH", [rocm / "lib", rocm / "lib64"])
            result = AdaptiveCpp(prefix, config, clang, args.acpp_targets, env, cuda, rocm)
            validate_installed_version(result, args)
            print(f"AdaptiveCpp package: {config}\nAdaptiveCpp compiler: {clang}", flush=True)
            return result
        except InstallError as error:
            errors.append(str(error))
    detail = "\n".join(errors) or "Checked " + ", ".join(map(str, locations))
    raise InstallError(f"No usable AdaptiveCpp installation.\n{detail}\n{ACPP_HINT}")


def configured_clang(prefix):
    for directory in (prefix / "etc" / "AdaptiveCpp", prefix / "share" / "AdaptiveCpp"):
        for filename in ("acpp-core.json", "syclcc.json"):
            config = directory / filename
            if not config.is_file():
                continue
            try:
                clang = json.loads(config.read_text(encoding="utf-8")).get("default-clang")
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(clang, str) and Path(clang).is_file():
                return clang
    return None


def validate_installed_version(acpp, args):
    if args.llvm_version is not None:
        found = version(run([acpp.compiler, "--version"], env=acpp.env, capture=True))
        if found[0] != args.llvm_version:
            raise InstallError(f"Selected Clang {found} disagrees with --llvm-version {args.llvm_version}.")
    # Delegate versioned package selection to CMake so an incompatible
    # AdaptiveCpp package reports its actual version and search location.


def probe(args, tools, acpp, build, backends, *, cpu, gpu, optional_gpu=False, math_auto=False):
    source = ROOT / "install-files" / "BuildTest"
    probe_build = build / "_deps" / "build-test" / "device"
    definitions = acpp.definitions()
    if args.prefix_path:
        definitions.append(definition("CMAKE_PREFIX_PATH",
                                      ";".join(str(root_path(path)) for path in args.prefix_path)))
    definitions.append(definition("SUPERNOVA_MIN_ADAPTIVECPP_VERSION", args.acpp_version or ""))
    cache = read_cache(probe_build)
    previous = cache.get("CMAKE_CXX_COMPILER")
    previous_package = cache.get("AdaptiveCpp_DIR")
    changed = bool(cache and (cache.get("CMAKE_GENERATOR") != "Ninja"
                   or (previous and Path(previous).resolve() != Path(acpp.compiler).resolve())
                   or (previous_package and Path(previous_package).resolve() != acpp.config_dir.resolve())))
    if changed:
        print("Refreshing installer-owned device probe for the selected toolchain.", flush=True)
    configure(tools.cmake, tools.ninja, source, probe_build, "Release", acpp.compiler,
              definitions, acpp.env, ACPP_HINT, fresh=args.fresh or args.rebuild_acpp or changed)
    compile_targets(tools.cmake, probe_build, "Release", args.jobs, ["supernova-device-probe"],
                    acpp.env, ACPP_HINT)
    executable = device_probe_binary(probe_build)
    if HOST == "windows":
        with (
            tempfile.TemporaryDirectory(prefix="runtime-", dir=probe_build) as temporary,
            tempfile.TemporaryDirectory(prefix="sn-jit-") as cache_root,
        ):
            deployed = Path(temporary) / executable.name
            shutil.copy2(executable, deployed)
            install_runtime({
                "SUPERNOVA_ENABLE_ADAPTIVECPP": "ON",
                "AdaptiveCpp_DIR": str(acpp.config_dir),
                "ACPP_TARGETS": acpp.targets,
            }, deployed.parent, cuda=acpp.cuda_root)
            # AdaptiveCpp still writes a CPU kernel DLL in no-population mode.
            # That mode appends a long unique suffix to its name. Use a fresh
            # cache outside the build tree and allow writes only to that cache.
            env = dict(acpp.env, ACPP_APPDB_DIR=cache_root, LOCALAPPDATA=cache_root,
                       ACPP_RT_NO_JIT_CACHE_POPULATION="0")
            if backends == ("cuda",):
                # Exercise the shipped files with the system driver and MSVC
                # runtime, with no CUDA SDK or AdaptiveCpp DLLs on PATH.
                windows = Path(env.get("SYSTEMROOT") or r"C:\Windows")
                env["PATH"] = os.pathsep.join(map(str, (windows / "System32", windows)))
            run_probe(acpp, deployed, backends, env, cpu=cpu, gpu=gpu,
                      optional_gpu=optional_gpu, cwd=deployed.parent)
    else:
        if math_auto:
            backends = available_math_backends(acpp, executable)
        run_probe(acpp, executable, backends, acpp.env, cpu=cpu, gpu=gpu and not math_auto,
                  optional_gpu=optional_gpu)
    return backends


def available_math_backends(acpp, executable):
    available = []
    errors = []
    for backend in ("cuda", "hip"):
        try:
            probe_gpu(acpp, (backend,), executable=executable)
        except InstallError as error:
            errors.append(str(error))
        else:
            available.append(backend)
    if not available:
        raise InstallError("No usable CUDA or HIP device for oneMath GPU BLAS.\n" + "\n".join(errors))
    return tuple(available)


def run_probe(acpp, executable, backends, env, *, cpu, gpu, optional_gpu, cwd=None):
    if cpu:
        hint = ACPP_HINT
        if HOST == "windows":
            hint = ("The AdaptiveCpp OpenMP CPU smoke test failed before the SuperNova build. "
                    "Exit status 3221226505 (0xC0000409) is a Windows fail-fast. "
                    "For more runtime detail, set ACPP_DEBUG_LEVEL=3 and rerun with --check "
                    "using the existing AdaptiveCpp installation.\n" + hint)
        run([executable, "cpu"], env=dict(env, ACPP_VISIBILITY_MASK="omp"),
            timeout=90, hint=hint, cwd=cwd)
    if gpu or optional_gpu:
        try:
            probe_gpu(acpp, backends or ("auto",), executable=executable, env=env, cwd=cwd)
        except InstallError as error:
            if gpu:
                raise
            print(f"GPU check did not pass. AdaptiveCpp CPU remains available.\n{error}",
                  file=sys.stderr, flush=True)


def probe_gpu(acpp, backends, *, executable, env=None, cwd=None):
    base_env = acpp.env if env is None else env
    for backend in backends:
        env = base_env.copy()
        # Explicit requests verify that a matching backend executes the
        # kernel. Auto honors the caller's visibility policy.
        if backend != "auto":
            env["ACPP_VISIBILITY_MASK"] = f"omp;{BACKENDS[backend][1]}"
        hint = HINTS.get(backend, "Check acpp-info -l, GPU driver/SDK, backend build options "
                                 "and ACPP_VISIBILITY_MASK. Choose --backend NAME for a targeted check.")
        if backend == "cuda" and HOST == "windows":
            plugin = acpp.prefix / "bin" / "hipSYCL" / "rt-backend-cuda.dll"
            if not plugin.is_file():
                raise InstallError(f"CUDA backend plugin missing: {plugin}. "
                                   "Select a CUDA-enabled installation or rebuild AdaptiveCpp with --backend cuda.")
            hint += (f"\nCUDA plugin: {plugin}\nCUDA runtime SDK: {acpp.cuda_root or 'not resolved'}"
                     "\nWindows error 126 indicates a DLL load failure. Inspect the CUDA plugin with "
                     "llvm-readobj --coff-imports or dumpbin /DEPENDENTS. Check the selected "
                     "Toolkit's cudart DLL and the Microsoft Visual C++ x64 runtime. "
                     "A different --cuda-root must provide the DLL version imported by this plugin.")
        run([executable, "gpu"], env=env, timeout=90, hint=hint, cwd=cwd)



def device_probe_binary(directory):
    return directory / ("supernova-device-probe.exe" if HOST == "windows" else "supernova-device-probe")
