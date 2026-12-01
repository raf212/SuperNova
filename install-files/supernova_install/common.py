"""Repository paths, subprocess diagnostics and CMake primitives."""

from __future__ import annotations

import os
import platform
import re
import shlex
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLATFORMS = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}
HOST = PLATFORMS.get(platform.system(), platform.system().lower())
CONFIGS = ("Release", "Debug", "RelWithDebInfo", "MinSizeRel")


class InstallError(RuntimeError):
    pass


def root_path(path: str | Path, root: Path = ROOT) -> Path:
    return (root / Path(path).expanduser()).resolve()


def build_path(path: str | Path | None, host: str = HOST, root: Path = ROOT) -> Path:
    return root_path(path or f"build-supernova-{host}", root)


def run(command, *, env=None, capture=False, hint="", timeout=None, encoding=None, cwd=None):
    command = [os.fspath(arg) for arg in command]
    display = subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
    print(f"> {display}", flush=True)
    try:
        result = subprocess.run(command, env=env, cwd=cwd, text=True, encoding=encoding, errors="replace",
                                stdout=subprocess.PIPE if capture else None,
                                stderr=subprocess.STDOUT if capture else None,
                                timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise InstallError(f"{display}\n{error}\n{hint}".rstrip()) from error
    if result.returncode:
        output = (result.stdout or "").strip()
        message = f"Command exited with status {result.returncode}: {display}"
        raise InstallError("\n".join(part for part in (message, output, hint) if part))
    return result.stdout or ""


def tool(name, env, hint):
    executable = shutil.which(name, path=env.get("PATH", ""))
    if not executable:
        raise InstallError(f"{name} was not found on PATH. {hint}")
    return executable


def version(output):
    match = re.search(r"\b(\d+)\.(\d+)(?:\.(\d+))?", output)
    if not match:
        raise InstallError(f"Could not read a version from {output.strip()!r}")
    return tuple(int(piece or 0) for piece in match.groups())


def read_cache(build):
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        return {}
    values = {}
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("//", "#")):
            continue
        key_type, equals, value = line.partition("=")
        if equals and ":" in key_type:
            values[key_type.split(":", 1)[0]] = value
    return values


def definition(name, value):
    if isinstance(value, bool):
        value = "ON" if value else "OFF"
    return f"-D{name}={value}"


def extra_definitions(items, reserved):
    definitions = {}
    for item in items:
        key_type, equals, value = item.partition("=")
        key = key_type.split(":", 1)[0]
        if not equals or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
            raise InstallError(f"Expected NAME=VALUE or NAME:TYPE=VALUE, got {item!r}.")
        if key in reserved or key in definitions:
            raise InstallError(f"CMake variable {key} is already set. Use its installer option if available.")
        definitions[key] = definition(key_type, value)
    return list(definitions.values())


def configure(cmake, ninja, source, build, config, compiler, args, env, hint, *, fresh=False):
    if not (source / "CMakeLists.txt").is_file():
        raise InstallError(f"Missing CMake source: {source / 'CMakeLists.txt'}")
    if source.resolve() == build.resolve():
        raise InstallError(f"Choose a build directory outside the source directory: {source}")
    cache = read_cache(build)
    previous_source = cache.get("CMAKE_HOME_DIRECTORY")
    if previous_source and Path(previous_source).resolve() != source.resolve():
        raise InstallError(f"{build} belongs to {previous_source}. Choose a different build directory.")
    previous_compiler = cache.get("CMAKE_CXX_COMPILER")
    if cache and not fresh and (
        cache.get("CMAKE_GENERATOR") != "Ninja" or
        (previous_compiler and Path(previous_compiler).resolve() != Path(compiler).resolve())
    ):
        raise InstallError(f"{build} was configured with {cache.get('CMAKE_GENERATOR')} and "
                           f"{previous_compiler}. Requested Ninja and {compiler}. "
                           "Choose another build directory or use --fresh.")
    # Clang can make CMake prefer llvm-mt.exe even when that bootstrap tool
    # lacks libxml2. Use the SDK manifest tool from the activated MSVC
    # environment unless the caller explicitly selects a different tool.
    if HOST == "windows" and not any(
        arg.startswith(("-DCMAKE_MT=", "-DCMAKE_MT:")) for arg in args
    ):
        mt = tool("mt.exe", env, "Install the Windows SDK with Visual Studio C++ Build Tools.")
        print(f"Windows manifest tool: {mt}", flush=True)
        args = [*args, definition("CMAKE_MT:FILEPATH", mt)]
    run([cmake, *(["--fresh"] if fresh else []), "-S", source, "-B", build,
         "-G", "Ninja", definition("CMAKE_MAKE_PROGRAM", ninja),
         definition("CMAKE_BUILD_TYPE", config), definition("CMAKE_CXX_COMPILER", compiler),
         *args], env=env, hint=hint)


def compile_targets(cmake, build, config, jobs, targets, env, hint):
    run([cmake, "--build", build, "--config", config, "--parallel", str(jobs),
         "--target", *targets], env=env, hint=hint)


@contextmanager
def build_lock(directory):
    """Prevent simultaneous installer processes using the same CMake tree."""
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".supernova-install.lock"
    # The persistent lock file has no state. The OS releases its lock when
    # this process exits, including on crash or interruption.
    with lock_path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if stream.seek(0, os.SEEK_END) == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)

            def acquire():
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire()
        except OSError as error:
            raise InstallError(f"Cannot lock {directory}: {error}. "
                               "Check for another installer using this directory.") from error
        yield
