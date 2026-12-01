"""Deploy Windows DLLs and AdaptiveCpp JIT resources with ownership tracking."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from .common import InstallError, root_path
from .cuda_runtime import cuda_root, cuda_runtime_dlls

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


def jit_files(prefix, cuda, *, cuda_enabled):
    """Mirror the upstream generic deployment layout, not the SDK layout.

    On Windows the loaded common DLL determines the runtime root.
    Its adjacent hipSYCL directory must contain the bitcode and tools.
    """
    result = {}
    roots = (prefix / "bin" / "hipSYCL", prefix / "lib" / "hipSYCL")

    def locate(relative, candidates, *, required=True):
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            if required:
                raise InstallError("Missing AdaptiveCpp JIT resource: " + relative +
                                   ". Checked: " + ", ".join(map(str, candidates)) +
                                   ". Repair the selected toolchain installation.")
            return
        result[relative] = source

    bitcode_names = {"libkernel-sscp-host-full.bc",
                     "libkernel-sscp-host-fast-full.bc"}
    if cuda_enabled:
        bitcode_names.add("libkernel-sscp-ptx-full.bc")
    # Preserve other installed backends' complete bitcode libraries too.
    for root in roots:
        bitcode_names.update(path.name for path in (root / "bitcode").glob("libkernel-sscp-*-full.bc"))
    for name in sorted(bitcode_names):
        locate(f"hipSYCL/bitcode/{name}", [root / "bitcode" / name for root in roots])

    for name in ("opt.exe", "llc.exe", "lld-link.exe"):
        candidates = [root / "ext" / "llvm" / "bin" / name for root in roots]
        candidates.append(prefix / "bin" / name)
        # LLVM's multi-call lld executable selects its COFF driver by argv[0].
        if name == "lld-link.exe":
            candidates.append(prefix / "bin" / "lld.exe")
        locate(f"hipSYCL/ext/llvm/bin/{name}", candidates)

    # Present in newer revisions; older versions use a different host link flow.
    name = "acpp-sscp-host-c-runtime-import.lib"
    locate(f"hipSYCL/{name}", [root / name for root in roots], required=False)
    if cuda_enabled:
        candidates = [root / "ext" / "bitcode" / "ptx" / "libdevice.10.bc" for root in roots]
        if cuda is not None:
            candidates.insert(0, cuda / "nvvm" / "libdevice" / "libdevice.10.bc")
        locate("hipSYCL/ext/bitcode/ptx/libdevice.10.bc", candidates)
    return result


def runtime_files(config, *, cuda=None, generic=False):
    from .adaptivecpp import prefix_of

    prefix = prefix_of(Path(config)) if config else None
    if prefix is None:
        raise InstallError(f"Cannot locate the Windows AdaptiveCpp runtime for AdaptiveCpp_DIR={config!r}.")
    bin_dir = prefix / "bin"
    # A shared distribution prefix can contain DLLs from unrelated packages.
    # Vendor drivers remain system-installed; only the selected CUDA runtime
    # is copied locally when the CUDA plugin exists.
    runtime_names = ("acpp", "hipsycl", "llvm", "libomp", "omp", "clang", "libiomp")
    libraries = {path.name: path for path in sorted(bin_dir.glob("*.dll"))
                 if path.name.lower().startswith(runtime_names)}
    if not any(name.lower().startswith(("acpp", "hipsycl")) for name in libraries):
        raise InstallError(f"No AdaptiveCpp runtime DLL found in {bin_dir}. Reinstall AdaptiveCpp.")
    plugins = bin_dir / "hipSYCL"
    libraries.update({path.relative_to(bin_dir).as_posix(): path
                      for path in sorted(plugins.rglob("*.dll"))
                      if path.name.lower() != "nvcuda.dll"})
    cuda_enabled = (plugins / "rt-backend-cuda.dll").is_file()
    selected = None
    if cuda_enabled:
        selected = Path(cuda) if cuda is not None else cuda_root(prefix, os.environ)
        libraries.update(cuda_runtime_dlls(selected))
    if generic:
        libraries.update(jit_files(prefix, selected, cuda_enabled=cuda_enabled))
    return libraries


def valid_runtime_path(name):
    path = Path(name)
    normalized = path.as_posix().lower()
    if path.suffix.lower() == ".dll":
        return True  # backwards-compatible with existing manifests
    if normalized.startswith("hipsycl/bitcode/"):
        return path.suffix.lower() == ".bc" and len(path.parts) == 3
    return normalized in {
        "hipsycl/ext/llvm/bin/opt.exe",
        "hipsycl/ext/llvm/bin/llc.exe",
        "hipsycl/ext/llvm/bin/lld-link.exe",
        "hipsycl/ext/bitcode/ptx/libdevice.10.bc",
        "hipsycl/acpp-sscp-host-c-runtime-import.lib",
    }


def installed_math_runtime(build, cache):
    """Recover the installer-verified DLL set for --install-bindings-only."""
    if cache.get("SUPERNOVA_ENABLE_ONEMATH", "").upper() not in {"ON", "TRUE", "YES", "1"}:
        return {}
    manifest = build / "_deps" / "dependency-manifest.json"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if (root_path(data["oneMath_package"]) != root_path(cache["oneMath_DIR"])
                or set(data["oneMath"]["backends"]) != set(cache["SUPERNOVA_ONEMATH_BACKENDS"].split(";"))):
            raise ValueError("package or backends differ from CMake cache")
        sources = {}
        for name, entry in data["windows_runtime"].items():
            path = Path(entry["path"])
            if (path.name != name or path.suffix.lower() != ".dll"
                    or not path.is_absolute() or sha256(path) != entry["sha256"]):
                raise ValueError(f"runtime DLL has changed: {path}")
            sources[name] = path
        if "onemath.dll" not in {name.lower() for name in sources}:
            raise ValueError("missing dispatcher")
        return sources
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as error:
        raise InstallError(f"Cannot reuse Windows oneMath runtime from {manifest}: {error}. "
                           "Rerun the oneMath binding build with the original profile.") from error


def install_runtime(cache, destination, *, cuda=None, math_runtime=None):
    adaptive = cache.get("SUPERNOVA_ENABLE_ADAPTIVECPP", "").upper() in {"ON", "TRUE", "YES", "1"}
    generic = "generic" in cache.get("ACPP_TARGETS", "").split(";")
    sources = runtime_files(cache.get("AdaptiveCpp_DIR"), cuda=cuda, generic=generic) if adaptive else {}
    existing_names = {name.lower(): name for name in sources}
    for name, source in (math_runtime or {}).items():
        if existing := existing_names.get(name.lower()):
            if sha256(source) != sha256(sources[existing]):
                raise InstallError(f"Selected runtime dependencies provide conflicting DLLs named {name}: "
                                   f"{sources[existing]} and {source}.")
        else:
            sources[name] = source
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
                not valid_runtime_path(name) for name, digest in tracked.items()
            ):
                raise ValueError("expected relative runtime resource paths and checksums")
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
                raise InstallError(f"Refusing to replace a runtime file owned by another installation: {target}. "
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
        print(f"Windows runtime: checked {len(sources)} file(s) under {destination}", flush=True)
