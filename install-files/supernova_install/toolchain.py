"""Discover host tools, activate MSVC, and resolve compatible LLVM/Clang."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .common import HOST, InstallError, root_path, run, tool, version

WINDOWS_HELP = ("Install Visual Studio Build Tools with Desktop development with C++, "
                "MSVC x64/x86 tools, and the Windows SDK. Open x64 Native Tools "
                "Command Prompt, activate your Python environment, then rerun.")
LLVM_HELP = ("Install an official matching LLVM/Clang release with LLVM and Clang CMake "
             "development files and OpenMP. Use --llvm-prefix PATH or --llvm-version N. "
             "See docs-source/MenualBuild.md for platform commands.")


@dataclass(frozen=True)
class Tools:
    cmake: str
    ninja: str
    env: dict[str, str]


def windows_environment(env):
    required_tools = ("cl.exe", "link.exe", "mt.exe")
    correct_arch = env.get("VSCMD_ARG_TGT_ARCH", "x64").lower() in {"amd64", "x64"}
    tools_found = all(shutil.which(name, path=env.get("PATH", "")) for name in required_tools)
    if correct_arch and tools_found and env.get("INCLUDE") and env.get("LIB"):
        return env
    installer = Path(env.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer"
    vswhere = installer / "vswhere.exe"
    if not vswhere.is_file():
        raise InstallError(f"MSVC development environment is missing and {vswhere} was not found. {WINDOWS_HELP}")
    output = run([vswhere, "-latest", "-products", "*", "-requires",
                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                  "-format", "json", "-utf8"], capture=True, env=env, encoding="utf-8", hint=WINDOWS_HELP)
    try:
        installations = json.loads(output)
        vcvars = Path(installations[0]["installationPath"]) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    except (IndexError, KeyError, ValueError) as error:
        raise InstallError(f"No x64 Visual Studio C++ toolchain was found. {WINDOWS_HELP}") from error
    if not vcvars.is_file():
        raise InstallError(f"Missing {vcvars}. {WINDOWS_HELP}")
    # Expand the path via an environment variable so cmd does not parse its
    # special characters as command syntax. Keep the active CPython explicit.
    env["SUPERNOVA_VCVARS"] = str(vcvars)
    cmd = env.get("COMSPEC", "cmd.exe")
    with tempfile.TemporaryDirectory(prefix="supernova-vcvars-") as temporary:
        batch = Path(temporary) / "activate.cmd"
        batch.write_text('@call "%SUPERNOVA_VCVARS%" >nul\n'
                         '@if errorlevel 1 exit /b %errorlevel%\n@set\n',
                         encoding="ascii")
        env["SUPERNOVA_VCVARS_WRAPPER"] = f'"{batch}"'
        output = run([cmd, "/d", "/u", "/c", "%SUPERNOVA_VCVARS_WRAPPER%"],
                     capture=True, env=env, encoding="utf-16-le", hint=WINDOWS_HELP)
    activated = {k.upper(): v for line in output.splitlines()
                 if "=" in line and not line.startswith("=")
                 for k, v in [line.split("=", 1)]}
    activated.pop("SUPERNOVA_VCVARS", None)
    activated.pop("SUPERNOVA_VCVARS_WRAPPER", None)
    for name in required_tools:
        tool(name, activated, WINDOWS_HELP)
    if not activated.get("INCLUDE") or not activated.get("LIB"):
        raise InstallError(WINDOWS_HELP)
    return activated


def discover_tools():
    env = os.environ.copy()
    if HOST == "windows":
        env = windows_environment(env)
    cmake = tool("cmake", env, "Install CMake 3.24 or newer. For LLVM source builds, try CMake 3.31 first.")
    ninja = tool("ninja", env, "Install Ninja, for example python -m pip install ninja.")
    cmake_version = version(run([cmake, "--version"], env=env, capture=True))
    if cmake_version < (3, 24, 0):
        raise InstallError(f"CMake {'.'.join(map(str, cmake_version))} is too old. Install CMake >= 3.24.")
    return Tools(cmake, ninja, env)


def compiler_path(name, env):
    path = Path(name).expanduser()
    if path.is_absolute() or path.parent != Path(".") or name.startswith("."):
        candidate = path.absolute()
        if candidate.is_file():
            return str(candidate)
        raise InstallError(f"C++ compiler was not found at {candidate}. Check --cxx.")
    return tool(name, env, WINDOWS_HELP if HOST == "windows" else
                "Install a C++20 compiler and standard library, or provide --cxx PATH.")


def host_compiler(args, env):
    default = {"windows": "cl.exe", "macos": "clang++", "linux": "c++"}[HOST]
    requested = args.cxx or env.get("CXX") or default
    return compiler_path(requested, env)


def llvm_bounds(source):
    # The checked-out AdaptiveCpp revision is authoritative where it declares
    # a range. The fallback reflects the snapshot's legacy Linux installer.
    text = (source / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace") if source else ""
    minimum = re.search(r"LLVM_VERSION_MAJOR\}?\s+LESS\s+(\d+)", text)
    maximum = re.search(r"LLVM_VERSION_MAJOR\}?\s+GREATER\s+(\d+)", text)
    return int(minimum[1]) if minimum else 15, int(maximum[1]) if maximum else 21


def validate_llvm(found, source, expected=None):
    low, high = llvm_bounds(source)
    if HOST == "windows":
        low = max(low, 18)
    major, minor, _ = found
    label = ".".join(map(str, found))
    if expected is not None and major != expected:
        raise InstallError(f"Found LLVM {label}, requested LLVM {expected}. {LLVM_HELP}")
    if not low <= major <= high or (major >= 18 and minor == 0):
        raise InstallError(f"LLVM {label} is incompatible with this AdaptiveCpp source build. "
                           f"Use an official release in major range {low}–{high}. {LLVM_HELP}")


def llvm_tools(args, env, *, source=None, installed_prefix=None):
    prefix = root_path(args.llvm_prefix) if args.llvm_prefix else installed_prefix
    major = args.llvm_version
    suffix = ".exe" if HOST == "windows" else ""
    name = f"llvm-config{suffix}"
    paths = [prefix / "bin" / name] if prefix else []
    if not prefix:
        names = [f"llvm-config-{major}", name] if major else [name, "llvm-config-18"]
        if major is None:
            _, high = llvm_bounds(source)
            names.extend(f"llvm-config-{number}" for number in range(high, 14, -1) if number != 18)
        paths.extend(Path(path) for candidate in names
                     if (path := shutil.which(candidate, path=env.get("PATH", ""))))
    failures = []
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        try:
            found = version(run([path, "--version"], capture=True, env=env))
            if source is not None:
                validate_llvm(found, source, major)
            elif major is not None and found[0] != major:
                raise InstallError(f"{path} reports LLVM {found[0]}, expected {major}.")
            bindir = Path(run([path, "--bindir"], env=env, capture=True).strip())
            clang = compiler_path(args.cxx, env) if args.cxx else str(bindir / f"clang++{suffix}")
            if not Path(clang).is_file():
                # Relocated toolchains can retain their original --bindir.
                clang = str(path.parent / f"clang++{suffix}")
            if not Path(clang).is_file():
                raise InstallError(f"Clang is missing for {path}. Expected {clang}.")
            clang_output = run([clang, "--version"], env=env, capture=True)
            if "Apple clang" in clang_output or not re.search(r"clang version", clang_output, re.I):
                raise InstallError(f"{clang} is not official LLVM Clang. {LLVM_HELP}")
            clang_version = version(clang_output.splitlines()[0])
            if clang_version[:2] != found[:2]:
                raise InstallError(f"LLVM/Clang mismatch: {path} {found}, {clang} {clang_version}.")
            cmake_dir = None
            if source is not None:
                cmake_dir = Path(run([path, "--cmakedir"], env=env, capture=True).strip())
                for config in (cmake_dir / "LLVMConfig.cmake",
                               cmake_dir.parent / "clang" / "ClangConfig.cmake"):
                    if not config.is_file():
                        raise InstallError(f"Missing LLVM/Clang development file: {config}")
            return clang, cmake_dir
        except InstallError as error:
            failures.append(str(error))
    checked = ", ".join(map(str, paths)) or "PATH"
    raise InstallError(f"No suitable LLVM/Clang toolchain. Checked {checked}.\n"
                       + "\n".join(failures + [LLVM_HELP]))
