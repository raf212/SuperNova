"""Deploy AdaptiveCpp DLLs using the runtime's backend plugin layout."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from .common import InstallError

MANIFEST = ".SuperNovaBind-runtime.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_if_changed(source, destination):
    if destination.is_file() and sha256(source) == sha256(destination):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}-", dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def runtime_files(config):
    from .adaptivecpp import prefix_of

    prefix = prefix_of(Path(config)) if config else None
    if prefix is None:
        raise InstallError(f"Cannot locate the Windows AdaptiveCpp runtime for AdaptiveCpp_DIR={config!r}.")
    bin_dir = prefix / "bin"
    # A shared distribution prefix can contain DLLs from unrelated packages.
    # GPU vendor DLLs remain part of the SDK/driver installation.
    runtime_names = ("acpp", "hipsycl", "llvm", "libomp", "omp", "clang", "libiomp")
    libraries = {path.name: path for path in sorted(bin_dir.glob("*.dll"))
                 if path.name.lower().startswith(runtime_names)}
    if not any(name.lower().startswith(("acpp", "hipsycl")) for name in libraries):
        raise InstallError(f"No AdaptiveCpp runtime DLL found in {bin_dir}. Reinstall AdaptiveCpp.")
    plugins = bin_dir / "hipSYCL"
    libraries.update({path.relative_to(bin_dir).as_posix(): path
                      for path in sorted(plugins.rglob("*.dll"))})
    return libraries


def install_runtime(cache, destination):
    adaptive = cache.get("SUPERNOVA_ENABLE_ADAPTIVECPP", "").upper() in {"ON", "TRUE", "YES", "1"}
    sources = runtime_files(cache.get("AdaptiveCpp_DIR")) if adaptive else {}
    manifest = destination / MANIFEST
    if not sources and not manifest.exists():
        return
    tracked = {}
    if manifest.is_file():
        try:
            tracked = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(tracked, dict) or any(
                not isinstance(digest, str) or Path(name).is_absolute() or
                Path(name).drive or ".." in Path(name).parts or
                Path(name).suffix.lower() != ".dll" for name, digest in tracked.items()
            ):
                raise ValueError("expected relative DLL paths and checksums")
        except (OSError, ValueError) as error:
            raise InstallError(f"Cannot read {manifest}: {error}") from error

    # Check collisions before deploying anything.
    tracked_casefolded = {name.lower(): digest for name, digest in tracked.items()}
    updated = {}
    for relative, source in sources.items():
        target = destination / relative
        original = tracked_casefolded.get(relative.lower())
        digest = sha256(source)
        if target.is_file():
            existing = sha256(target)
            if existing != digest and original != existing:
                raise InstallError(f"Refusing to replace a DLL owned by another installation: {target}. "
                                   "Use a separate build directory or Python environment.")
            if existing == digest and original is None:
                continue
        updated[relative] = digest

    for relative, source in sources.items():
        if relative in updated:
            copy_if_changed(source, destination / relative)
    source_names = {name.lower() for name in sources}
    for relative, digest in tracked.items():
        target = destination / relative
        if relative.lower() not in source_names and target.is_file() and sha256(target) == digest:
            target.unlink()
    fd, name = tempfile.mkstemp(prefix=".supernova-runtime-", dir=destination)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(updated, stream, indent=2, sort_keys=True)
        temporary.replace(manifest)
    finally:
        temporary.unlink(missing_ok=True)
    if sources:
        print(f"AdaptiveCpp runtime: checked {len(sources)} DLL(s) under {destination}", flush=True)
