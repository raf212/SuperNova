"""Resolve the CUDA SDK used by a toolchain and construct child-process paths."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
from pathlib import Path

from .common import HOST, InstallError, read_cache, root_path, run


CUDA_RUNTIME_NAME = re.compile(r"cudart64_\d+\.dll", re.IGNORECASE)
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


def cuda_install_locations(env):
    if HOST == "windows":
        program_files = (env.get("PROGRAMW6432"), env.get("PROGRAMFILES", r"C:\Program Files"))
        return [(Path(path) / "NVIDIA GPU Computing Toolkit" / "CUDA", "v[0-9]*")
                for path in dict.fromkeys(program_files) if path]
    return [(Path(parent), pattern) for parent in ("/usr/local", "/opt")
            for pattern in ("cuda", "cuda-[0-9]*")]


def cuda_nvcc(root):
    return root / "bin" / ("nvcc.exe" if HOST == "windows" else "nvcc")


def cuda_candidates(env):
    roots = []
    variables = ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT", "CUDAToolkit_ROOT", "CUDA_BIN_PATH"]
    if HOST == "windows":
        env = {key.upper(): value for key, value in env.items()}
        variables = [key.upper() for key in variables]
        variables.extend(sorted(key for key in env if re.fullmatch(r"CUDA_PATH_V\d+_\d+", key)))
    for key in variables:
        if value := env.get(key):
            path = root_path(value.strip('"'))
            roots.append(path.parent if path.name.lower() in {"bin", "bin64"} else path)
    for entry in env.get("PATH", "").split(os.pathsep):
        if entry:
            nvcc = Path(entry.strip('"')) / cuda_nvcc(Path()).name
            if nvcc.is_file():
                roots.extend((nvcc.parent.parent, nvcc.resolve().parent.parent))
    locations = cuda_install_locations(env)
    for parent, pattern in locations:
        roots.extend(sorted(parent.glob(pattern), reverse=True,
                            key=lambda path: tuple(map(int, re.findall(r"\d+", path.name)))))
    return list(dict.fromkeys(root_path(root) for root in roots)), locations


def clang_cuda_limits(llvm_version, header):
    try:
        content = header.read_text(encoding="utf-8")
    except OSError:
        content = ""
    limits = re.search(r"\bFULLY_SUPPORTED\s*=\s*CUDA_(\d+).*?"
                       r"\bPARTIALLY_SUPPORTED\s*=\s*CUDA_(\d+)", content, re.DOTALL)
    if limits:
        return tuple(divmod(int(value), 10) for value in limits.groups())
    if llvm_version[0] in CLANG_CUDA_LIMITS:
        return CLANG_CUDA_LIMITS[llvm_version[0]]
    raise InstallError(f"Cannot determine CUDA support for Clang {version_label(llvm_version)}. "
                       f"Install matching Clang development headers. Checked {header}.")


def version_label(parts):
    return ".".join(map(str, parts))


def cuda_sdk_version(root, env):
    nvcc = cuda_nvcc(root)
    required = [nvcc, root / CUDA_LIBDEVICE]
    required.extend(root / "include" / name for name in ("cuda.h", "cuda_runtime.h", "device_functions.h"))
    if HOST == "windows":
        required.extend(root / "lib" / "x64" / name for name in ("cuda.lib", "cudart.lib"))
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if HOST == "linux" and not any((root / directory / "libcudart.so").is_file()
                                   for directory in ("lib64", "lib")):
        missing.append("lib64/libcudart.so or lib/libcudart.so")
    if missing:
        raise InstallError("missing " + ", ".join(missing))
    output = run([nvcc, "--version"], capture=True, env=cuda_environment(env, root), timeout=10)
    release = re.search(r"\brelease\s+(\d+)\.(\d+)", output)
    if not release:
        raise InstallError(f"could not read the CUDA version from {nvcc} --version")
    sdk = tuple(map(int, release.groups()))
    cuda_header = (root / "include" / "cuda.h").read_text(encoding="utf-8", errors="replace")
    header_version = re.search(r"^\s*#\s*define\s+CUDA_VERSION\s+(\d+)", cuda_header, re.MULTILINE)
    if header_version:
        major, minor = divmod(int(header_version[1]), 1000)
        if (major, minor // 10) != sdk:
            raise InstallError(f"nvcc reports CUDA {version_label(sdk)}, but cuda.h reports "
                               f"CUDA {major}.{minor // 10}")
    build = re.search(rf"\bV{sdk[0]}\.{sdk[1]}\.(\d+)\b", output)
    return (*sdk, int(build[1]) if build else 0)


def select_cuda_sdk(env, llvm_version, header, *, explicit=None):
    full, maximum = clang_cuda_limits(llvm_version, header)
    clang = version_label(llvm_version)
    maximum_label = version_label(maximum)
    if explicit:
        roots, locations = [root_path(explicit)], []
    else:
        roots, locations = cuda_candidates(env)
    rejected = []
    usable = []
    for root in roots:
        try:
            sdk = cuda_sdk_version(root, env)
            if sdk[:2] > maximum:
                raise InstallError(f"CUDA {version_label(sdk)} exceeds Clang {clang}'s CUDA {maximum_label} limit")
            usable.append((sdk, root))
        except (InstallError, OSError) as error:
            rejected.append(f"  {root}: {error}")
    if usable:
        sdk, root = max(usable, key=lambda candidate: candidate[0])
        print(f"CUDA Toolkit {version_label(sdk)}: {root} "
              f"(Clang {clang}, CUDA limit {maximum_label})", flush=True)
        if sdk[:2] > full:
            print(f"WARNING: Clang {clang} marks CUDA {version_label(sdk)} as partially supported. "
                  f"Use --cuda-root with CUDA {version_label(full)} for full Clang support.", flush=True)
        return root

    message = [f"No usable CUDA development Toolkit for Clang {clang} (CUDA up to {maximum_label})."]
    if explicit:
        message.append("Checked the Toolkit supplied by --cuda-root.")
    else:
        places = ", ".join(str(parent / pattern) for parent, pattern in locations)
        message.append(f"Searched CUDA environment variables, nvcc on PATH, and {places}.")
    message.extend(rejected)
    target = "for Windows" if HOST == "windows" else "for Linux"
    if HOST == "linux" and (env.get("WSL_DISTRO_NAME") or env.get("WSL_INTEROP")
                            or "microsoft" in platform.release().lower()):
        target = "inside this WSL distribution (install the Toolkit package; use the Windows NVIDIA driver)"
    message.append(f"Install the NVIDIA CUDA {version_label(full)} development Toolkit {target}, "
                   "or pass --cuda-root to a complete compatible installation.")
    raise InstallError("\n".join(message))


def configured_cuda_root(prefix):
    """AdaptiveCpp records the build SDK in its installed compiler config."""
    for directory in (prefix / "etc" / "AdaptiveCpp", prefix / "share" / "AdaptiveCpp"):
        for filename in ("acpp-core.json", "syclcc.json"):
            try:
                value = json.loads((directory / filename).read_text(encoding="utf-8"))
                root = value.get("default-cuda-path")
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(root, str) and root and not root.endswith("-NOTFOUND"):
                return root
    return None


def cached_cuda_root(prefix, build=None):
    """Recover SDK selection from a matching installer-managed source build."""
    candidates = [prefix.parent / "adaptivecpp-build"]
    if build is not None:
        candidates.append(build / "_deps" / "adaptivecpp-build")
    for parent in dict.fromkeys(candidates):
        for directory in (parent / "integrated", parent):
            cache = read_cache(directory)
            destination = cache.get("CMAKE_INSTALL_PREFIX")
            if not destination or root_path(destination) != prefix.resolve():
                continue
            if cache.get("WITH_CUDA_BACKEND", "").upper() not in {"ON", "TRUE", "1", "YES"}:
                continue
            value = cache.get("CUDA_TOOLKIT_ROOT_DIR")
            if value and not value.endswith("-NOTFOUND"):
                return value
    return None


def cuda_root(prefix, env, *, explicit=None, build=None):
    """Prefer the SDK used to build this package, not an unrelated newer SDK."""
    if explicit:
        root = root_path(explicit)
        if not (root / "bin").is_dir():
            raise InstallError(f"CUDA Toolkit bin directory is missing: {root / 'bin'}. Check --cuda-root.")
        return root
    recorded = (configured_cuda_root(prefix) or cached_cuda_root(prefix, build)) if prefix else None
    if recorded:
        root = root_path(recorded)
        if (root / "bin").is_dir():
            return root
        # Do not silently substitute a different Toolkit for a recorded one.
        print(f"WARNING: AdaptiveCpp's recorded CUDA Toolkit is unavailable: {root}. "
              "Use --cuda-root to select its compatible runtime SDK.", flush=True)
        return None
    candidates, _ = cuda_candidates(env)
    return next((root for root in candidates if (root / "bin").is_dir()), None)


def prepend_paths(env, variable, paths):
    """Use existing directories only, retaining the caller's other search paths."""
    entries = [str(path) for path in paths if path.is_dir()]
    entries += [item for item in env.get(variable, "").split(os.pathsep) if item]
    seen = set()
    unique = []
    for item in entries:
        key = os.path.normcase(os.path.normpath(item))
        if key not in seen:
            unique.append(item)
            seen.add(key)
    if unique:
        env[variable] = os.pathsep.join(unique)


def cuda_environment(env, root):
    result = env.copy()
    if root is not None:
        result["CUDA_PATH"] = str(root)
        result["CUDA_HOME"] = str(root)
        result["CUDATOOLKIT_ROOT" if HOST == "windows" else "CUDAToolkit_ROOT"] = str(root)
        prepend_paths(result, "PATH", [root / "bin"])
        if HOST == "linux":
            # Never include lib/stubs: the real NVIDIA driver must be loaded.
            prepend_paths(result, "LD_LIBRARY_PATH", [root / "lib64", root / "lib"])
    return result


def cuda_runtime_dlls(root):
    """Only the CUDA runtime DLL; never copy the NVIDIA driver or the whole SDK."""
    if root is None:
        return {}
    return {path.name: path for path in sorted((root / "bin").glob("*.dll"))
            if CUDA_RUNTIME_NAME.fullmatch(path.name) and path.is_file()}


def check_windows_cuda_driver():
    """Check the operating system's driver independently of the Toolkit."""
    # LOAD_LIBRARY_SEARCH_SYSTEM32 prevents a Toolkit directory from
    # substituting a DLL for the installed NVIDIA driver.
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)
    except OSError as error:
        raise InstallError(f"Windows could not load the NVIDIA driver nvcuda.dll from System32: {error}. "
                           "Install or repair the NVIDIA driver and reboot.") from error

    def check(status, operation):
        if status == 0:
            return
        name = ctypes.c_char_p()
        label = (name.value.decode("ascii", errors="replace")
                 if driver.cuGetErrorName(status, ctypes.byref(name)) == 0 and name.value
                 else "CUDA driver error")
        raise InstallError(f"NVIDIA driver {operation} failed: {label} ({status}). "
                           "Check nvidia-smi and the installed NVIDIA driver.")

    check(driver.cuInit(0), "initialization")
    count = ctypes.c_int()
    check(driver.cuDeviceGetCount(ctypes.byref(count)), "device enumeration")
    if count.value < 1:
        raise InstallError("The NVIDIA driver initialized but reported no CUDA devices. Check nvidia-smi.")
