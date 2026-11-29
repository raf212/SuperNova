"""Resolve the CUDA SDK used by a toolchain and construct child-process paths."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from .common import HOST, InstallError, read_cache, root_path


CUDA_RUNTIME_NAME = re.compile(r"cudart64_\d+\.dll", re.IGNORECASE)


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
    value = env.get("CUDA_PATH") or env.get("CUDA_HOME")
    if value and (root_path(value) / "bin").is_dir():
        return root_path(value)
    nvcc = shutil.which("nvcc.exe" if HOST == "windows" else "nvcc", path=env.get("PATH", ""))
    if nvcc:
        return Path(nvcc).resolve().parent.parent
    return None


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


def validate_cuda_sdk(root):
    required = ["bin/nvcc.exe" if HOST == "windows" else "bin/nvcc",
                "include/cuda.h", "include/cuda_runtime.h", "nvvm/libdevice/libdevice.10.bc"]
    if HOST == "windows":
        required += ["lib/x64/cuda.lib", "lib/x64/cudart.lib"]
    missing = [root / name for name in required if not (root / name).is_file()]
    if missing:
        raise InstallError("CUDA development files missing before source build:\n  "
                           + "\n  ".join(map(str, missing))
                           + "\nInstall the CUDA development Toolkit or correct --cuda-root.")
