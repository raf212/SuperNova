"""Dependency requirements and Windows BLAS development-file discovery.

Python runs the installer. CMake and Ninja build the core and its dependencies.
AdaptiveCpp supplies SYCL execution and the Windows integrated Clang compiler.
OpenBLAS supplies CPU BLAS. The selected CUDA Toolkit supplies cuBLAS on NVIDIA
GPUs. Users install both vendor math libraries before running this installer.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .common import InstallError, root_path, run, tool

MIN_PYTHON = (3, 11)
MIN_CMAKE = (3, 24, 0)
MIN_WINDOWS_MATH_CMAKE = (3, 25, 0)
WINDOWS_MATH_BACKENDS = ("openblas", "cublas")
VCPKG_TRIPLET = "x64-windows"
OPENBLAS_HEADERS = ("cblas.h", "openblas_config.h")
OPENBLAS_IMPORT_LIBS = ("openblas.lib", "libopenblas.lib")
OPENBLAS_DLL = re.compile(r"(?:lib)?openblas.*\.dll", re.IGNORECASE)

# BLAS backends map to the AdaptiveCpp devices required by their probes.
MATH_BACKENDS = {"openblas": "omp", "cublas": "cuda", "rocblas": "hip"}
WINDOWS_CUBLAS_FILES = ("include/cublas_v2.h", "lib/x64/cublas.lib",
                        "lib/x64/cudart.lib", "lib/x64/cuda.lib")
WINDOWS_TOOLCHAIN_TOOLS = ("cl.exe", "link.exe", "mt.exe")

ADAPTIVECPP_BACKENDS = {
    "cuda": ("WITH_CUDA_BACKEND", "cuda"),
    "hip": ("WITH_ROCM_BACKEND", "hip"),
    "opencl": ("WITH_OPENCL_BACKEND", "ocl"),
    "level-zero": ("WITH_LEVEL_ZERO_BACKEND", "ze"),
    "metal": ("WITH_METAL_BACKEND", "metal"),
    "vulkan": ("WITH_VULKAN_BACKEND", "vk"),
}
ADAPTIVECPP_SUPPORTED = {
    "windows": {"cuda", "hip", "opencl"},
    "linux": {"cuda", "hip", "opencl", "level-zero", "vulkan"},
    "macos": {"metal"},
}

CUDA_LIBDEVICE = "nvvm/libdevice/libdevice.10.bc"

# Clang's Cuda.h declares both limits. Use these release values when the
# selected installation does not ship the Clang development header.
CLANG_CUDA_LIMITS = {
    15: ((11, 5), (11, 5)),
    16: ((11, 5), (11, 8)),
    17: ((11, 8), (12, 1)),
    18: ((12, 3), (12, 3)),
    19: ((12, 3), (12, 5)),
    20: ((12, 3), (12, 8)),
    21: ((12, 3), (12, 8)),
}

OPENBLAS_PROBE = """#include <cstdio>
#include <cstring>
#include <openblas_config.h>
#include <cblas.h>
static_assert(sizeof(blasint) == 4, "OpenBLAS must use LP64 integers");
int main() {
    const char* config = openblas_get_config();
    if (!config || std::strstr(config, "USE64BITINT")) return 2;
    std::puts(config);
    float a = 1, c = 0;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                1, 1, 1, 1, &a, 1, &a, 1, 0, &c, 1);
    return c != 1;
}
"""


@dataclass(frozen=True)
class WindowsOpenBLAS:
    provider: str
    include: Path
    library: Path
    config: str
    runtime: tuple[Path, ...]


def system_runtime_environment(env):
    """Exercise app-local DLLs and the installed Windows system runtimes."""
    windows = Path(env.get("SYSTEMROOT") or r"C:\Windows")
    return dict(env, PATH=os.pathsep.join(map(str, (windows / "System32", windows))))


def dll_imports(binary, env):
    dumpbin = tool("dumpbin.exe", env, "Install the Visual Studio x64 C++ Build Tools.")
    output = run([dumpbin, "/nologo", "/dependents", binary], env=env, capture=True, timeout=30)
    return tuple(dict.fromkeys(re.findall(r"^\s+([^\s/\\:]+\.dll)[ \t]*\r?$",
                                          output, re.IGNORECASE | re.MULTILINE)))


def windows_dll_closure(binaries, directories, env):
    """Collect imports from selected package directories only.

    The isolated execution probe resolves any remaining imports through
    Windows itself. The NVIDIA driver always comes from the installed driver.
    """
    files = {}
    for directory in dict.fromkeys(directories):
        for path in sorted(directory.glob("*.dll")):
            name = path.name.lower()
            if path.is_file() and name != "nvcuda.dll":
                files.setdefault(name, path)
    closure = {}
    pending = list(binaries)
    inspected = set()
    while pending:
        binary = pending.pop()
        if binary in inspected:
            continue
        inspected.add(binary)
        for name in dll_imports(binary, env):
            if path := files.get(name.lower()):
                closure[path.name.lower()] = path
                pending.append(path)
    return tuple(closure.values())


def windows_openblas_prefixes(args, env):
    if env.get("OPENBLAS_DIR"):
        root = root_path(env["OPENBLAS_DIR"])
        yield "OPENBLAS_DIR", root, True
        return
    for hint in args.prefix_path:
        root = root_path(hint)
        for prefix in (root, root / "Library"):
            if any((prefix / "lib" / name).is_file() for name in OPENBLAS_IMPORT_LIBS):
                yield "--prefix-path", prefix, True
                return
    if conda := env.get("CONDA_PREFIX"):
        yield "Conda", root_path(conda) / "Library", False
    roots = []
    if vcpkg := env.get("VCPKG_ROOT"):
        roots.append(root_path(vcpkg.strip('"')))
    if executable := shutil.which("vcpkg.exe", path=env.get("PATH", "")):
        path = Path(executable).absolute()
        roots.extend((path.parent, path.resolve().parent))
    for root in dict.fromkeys(roots):
        yield "vcpkg", root / "installed" / VCPKG_TRIPLET, False


def windows_openblas(args, acpp, build, overrides):
    include_override = overrides.get("OPENBLAS_INCLUDE")
    library_override = overrides.get("OPENBLAS_LIBRARY")
    if (include_override is None) != (library_override is None) or (
            include_override is not None and not (include_override and library_override)):
        raise InstallError("Set both OPENBLAS_INCLUDE and OPENBLAS_LIBRARY to select custom Windows OpenBLAS files.")
    candidates = windows_openblas_prefixes(args, acpp.env)
    if library_override:
        candidates = [("explicit CMake paths", root_path(library_override).parent.parent, True)]
    failures = []
    for provider, prefix, strict in candidates:
        headers = prefix / "include"
        includes = (root_path(include_override),) if include_override else (headers, headers / "openblas")
        include = next((path for path in includes if all((path / name).is_file()
                                                       for name in OPENBLAS_HEADERS)), None)
        libraries = (root_path(library_override),) if library_override else tuple(
            prefix / "lib" / name for name in OPENBLAS_IMPORT_LIBS)
        libraries = tuple(path for path in libraries if path.suffix.lower() == ".lib" and path.is_file())
        if not include or not libraries:
            failures.append(f"{provider} ({prefix}): missing matching headers or release .lib.")
        else:
            for library in libraries:
                try:
                    result = probe_windows_openblas(provider, prefix, include, library, acpp, build)
                except (InstallError, OSError) as error:
                    failures.append(f"{provider} ({library}): {error}")
                else:
                    for failure in failures:
                        print(f"OpenBLAS candidate rejected: {failure}", flush=True)
                    print(f"OpenBLAS selected: {provider} ({library})\n{result.config}", flush=True)
                    return result
        if strict:
            raise InstallError("Invalid explicit Windows OpenBLAS selection.\n" + "\n".join(failures))
    conda_hint = ("Install into the active environment with "
                  "'conda install -c conda-forge openblas libopenblas'.")
    vcpkg_hint = (f"Run 'vcpkg install openblas:{VCPKG_TRIPLET}' in classic mode. Set VCPKG_ROOT "
                  "to the vcpkg directory or add vcpkg.exe to PATH, then reopen the shell.")
    hint = (f"{conda_hint} {vcpkg_hint}"
            if acpp.env.get("CONDA_PREFIX") else
            f"{vcpkg_hint} You can also activate a Conda environment and install OpenBLAS there.")
    raise InstallError("\n".join(["No compatible Windows x64 LP64 OpenBLAS development installation.",
                                  *failures, hint, "See external/onemath.md."]))


def probe_windows_openblas(provider, prefix, include, library, acpp, build):
    with tempfile.TemporaryDirectory(prefix="sn-openblas-", dir=build) as temporary:
        folder = Path(temporary)
        source = folder / "openblas.cpp"
        source.write_text(OPENBLAS_PROBE, encoding="utf-8")
        executable = folder / "openblas-check.exe"
        run([acpp.compiler, "-std=c++20", "-I", include, source, library, "-o", executable],
            env=acpp.env, capture=True, timeout=60)
        # Require the library's actual DLL in this provider's bin directory.
        # The isolated executable cannot fall back to a different provider's PATH.
        imports = [name for name in dll_imports(executable, acpp.env) if OPENBLAS_DLL.fullmatch(name)]
        runtime = windows_dll_closure([executable], [prefix / "bin", library.parent], acpp.env)
        if not imports or not {name.lower() for name in imports}.issubset(
                path.name.lower() for path in runtime):
            raise InstallError("The OpenBLAS import library must have a matching DLL in the selected prefix.")
        for path in runtime:
            shutil.copy2(path, folder / path.name)
        config = run([executable], env=system_runtime_environment(acpp.env), cwd=folder,
                     capture=True, timeout=30).strip()
    return WindowsOpenBLAS(provider, include, library, config, runtime)


def windows_acpp_metadata(prefix):
    for directory in ("etc", "share"):
        metadata = prefix / directory / "AdaptiveCpp" / "acpp-core.json"
        if metadata.is_file():
            try:
                record = json.loads(metadata.read_text(encoding="utf-8"))
                release = ".".join(str(record[f"version-{part}"]) for part in ("major", "minor", "patch"))
                if re.fullmatch(r"\d+\.\d+\.\d+", release):
                    return release, metadata
            except (OSError, ValueError, TypeError, KeyError):
                pass
            break
    raise InstallError(f"Could not determine the installed AdaptiveCpp release from acpp-core.json under {prefix}.")


def check_windows_acpp_version(prefix, minimum):
    release, _ = windows_acpp_metadata(prefix)
    installed = tuple(map(int, release.split("."))) + (0,)
    requested = tuple(map(int, (minimum + ".0.0.0").split(".")[:4]))
    if installed < requested:
        raise InstallError(f"AdaptiveCpp {release} is older than requested {minimum}.")
