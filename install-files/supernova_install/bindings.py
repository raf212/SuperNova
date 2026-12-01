#!/usr/bin/env python3
"""Validate, install and import-check the native binding for one CPython ABI."""

import argparse
import importlib.machinery
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

from .common import InstallError, build_lock, read_cache, run
from .windows_runtime import copy_if_changed, install_runtime, installed_math_runtime

MODULE = "SuperNovaBind"


def fail(message):
    raise InstallError(message)


def cmake_cache(build_dir):
    values = read_cache(build_dir)
    if not values:
        fail(f"Not a configured CMake build directory (missing {build_dir / 'CMakeCache.txt'}).")
    return values


def normalized_executable(path):
    # Avoid resolving symlinks: two virtual environments may share one underlying
    # Python binary but have distinct site-packages directories.
    return os.path.normcase(os.path.normpath(os.path.abspath(os.fspath(path))))


def validate_cache(cache, no_build):
    if cache.get("SUPERNOVA_BUILD_PYTHON", "").upper() not in ("ON", "TRUE", "1", "YES"):
        fail("This build has SUPERNOVA_BUILD_PYTHON=OFF (or unset). Reconfigure "
             "SuperNova with -DSUPERNOVA_BUILD_PYTHON=ON, then try again.")

    # CMake FindPython stores this when Python was selected during configuration.
    # Using the wrong env may load an incompatible extension or DLLs.
    configured_python = (cache.get("Python_EXECUTABLE") or
                         cache.get("Python3_EXECUTABLE") or cache.get("_Python_EXECUTABLE"))
    if configured_python and normalized_executable(configured_python) != normalized_executable(sys.executable):
        fail("The build was configured for a different Python:\n"
             f"  CMake:   {configured_python}\n"
             f"  Current: {sys.executable}\n"
             "Reconfigure this build with -DPython_EXECUTABLE=<this environment's Python>. "
             "Do not just copy a different environment's extension.")

    if not no_build and not shutil.which("cmake"):
        fail("CMake is not on PATH. Install CMake, or use --no-build to install "
             "a previously compiled extension.")


def choose_module(build_dir, cache, explicit_path):
    valid_names = {MODULE + suffix for suffix in importlib.machinery.EXTENSION_SUFFIXES}
    preferred_name = MODULE + (sysconfig.get_config_var("EXT_SUFFIX") or "")

    if explicit_path is not None:
        candidate = explicit_path.expanduser().absolute()
        if not candidate.is_file():
            fail(f"Extension file does not exist: {candidate}")
        if candidate.name not in valid_names:
            fail(f"'{candidate.name}' is not a compatible extension filename for "
                 f"Python {sys.version_info.major}.{sys.version_info.minor}.\n"
                 f"Expected one of: {', '.join(sorted(valid_names))}")
        return candidate

    cmake_source = cache.get("CMAKE_HOME_DIRECTORY")
    if not cmake_source:
        fail("CMAKE_HOME_DIRECTORY is missing from CMakeCache.txt. "
             "Use --module with the full path to the compiled extension.")

    output = cache.get("SUPERNOVA_PYTHON_OUTPUT_DIR")
    if output:
        path = Path(output)
        matches = [p for p in path.glob(MODULE + "*") if p.is_file() and p.name in valid_names]
        if len(matches) != 1:
            fail(f"Expected one matching {MODULE} in {path}, found {len(matches)}. "
                 "Build the target or pass --module PATH.")
        return matches[0]

    # Support build directories produced by the previous installer.
    repository = Path(cmake_source).expanduser().absolute().parent
    matches = ([p for p in repository.iterdir() if p.is_file() and p.name in valid_names]
               if repository.is_dir() else [])

    if not matches:
        # Fallback for a user-customized build or CMake output directory.
        matches = [p for p in build_dir.rglob(MODULE + "*")
                   if p.is_file() and p.name in valid_names]

    if not matches:
        fail(f"No {MODULE} extension matching this Python ABI was found.\n"
             f"Searched: {repository} and {build_dir}\n"
             f"Expected names: {', '.join(sorted(valid_names))}\n"
             "Build with SUPERNOVA_BUILD_PYTHON=ON, or use --module PATH.")

    # Prefer the fully ABI-tagged extension, and do not guess between ambiguous
    # outputs such as multiple configuration directories.
    matches.sort(key=lambda p: (p.name != preferred_name, str(p)))
    if len(matches) > 1 and (matches[0].name != preferred_name or
                             matches[1].name == preferred_name):
        fail("Multiple eligible extensions found; choose one using --module:\n  "
             + "\n  ".join(str(p) for p in matches))
    return matches[0]


def environment_site_packages():
    destination = Path(sysconfig.get_path("platlib")).absolute()
    prefix = Path(sys.prefix).absolute()
    try:
        within_environment = os.path.commonpath((str(destination), str(prefix))) == str(prefix)
    except ValueError:
        within_environment = False
    if not within_environment:
        fail(f"Refusing to install outside the active interpreter prefix:\n"
             f"  Interpreter: {sys.executable}\n"
             f"  Prefix:      {prefix}\n"
             f"  Destination: {destination}")
    if not destination.is_dir():
        fail(f"This Python environment's site-packages directory does not exist: {destination}")
    externally_managed = Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED"
    if sys.prefix == sys.base_prefix and externally_managed.is_file():
        fail(f"Python is externally managed ({externally_managed}). "
             "Activate a virtual environment or Conda environment and rerun.")
    if not os.access(destination, os.W_OK):
        fail(f"Python site-packages is not writable: {destination}. Activate a writable environment.")
    return destination


def verify_import(target, *, staged=False, env=None):
    # -I excludes the current working directory and PYTHONPATH, making sure
    # imports really resolve from this environment rather than the repo root.
    check = (
        "import importlib, pathlib, sys; "
        + ("sys.path.insert(0, str(pathlib.Path(sys.argv[1]).parent)); " if staged else "")
        + f"m = importlib.import_module('{MODULE}'); "
        "actual = pathlib.Path(m.__file__).resolve(); "
        "expected = pathlib.Path(sys.argv[1]).resolve(); "
        "assert actual == expected, f'Loaded {actual}, expected {expected}'; "
        "print('[VERIFIED] import SuperNovaBind ->', actual)"
    )
    try:
        subprocess.run([sys.executable, "-I", "-c", check, str(target)], check=True, env=env)
    except subprocess.CalledProcessError as error:
        fail("Native import verification failed. This may "
             "indicate an ABI mismatch, a missing transitive DLL, or an unavailable "
             "native runtime (for example AdaptiveCpp, LLVM, OpenMP, or the "
             "Microsoft C++ runtime). On Windows, inspect the .pyd using "
             "dumpbin /DEPENDENTS or llvm-objdump -p to identify its imports.\n"
             f"Installed path: {target}\n"
             f"Verification exit code: {error.returncode}")


def install_binding(build_dir, *, no_build=True, config="Release", module=None, no_verify=False,
                    env=None, cuda=None, math_runtime=None):
    if sys.implementation.name != "cpython":
        fail("SuperNovaBind requires CPython.")
    cache = cmake_cache(build_dir)
    validate_cache(cache, no_build)
    destination = environment_site_packages()
    if not no_build:
        run(["cmake", "--build", build_dir, "--target", MODULE, "--config", config],
            env=env, hint="Check the CMake build output or use --no-build for an existing extension.")
    source = choose_module(build_dir, cache, module)
    if os.name == "nt":
        if math_runtime is None:
            math_runtime = installed_math_runtime(build_dir, cache)
        install_runtime(cache, source.parent, cuda=cuda, math_runtime=math_runtime)
    if not no_verify:
        verify_import(source, staged=True, env=env)
    with build_lock(destination):
        if os.name == "nt" and destination != source.parent:
            install_runtime(cache, destination, cuda=cuda, math_runtime=math_runtime)
        target = copy_if_changed(source, destination / source.name)
        if not no_verify:
            verify_import(target, env=env)
    print(f"SuperNovaBind installed for {sys.executable}: {target}", flush=True)
    return target


def entry_point():
    parser = argparse.ArgumentParser(description="Build or install SuperNovaBind from an existing CMake directory.")
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--no-build", action="store_true", help="Use an existing compiled extension")
    parser.add_argument("--config", default="Release")
    parser.add_argument("--module", type=Path, help="Explicit extension path")
    parser.add_argument("--no-verify", action="store_true", help="Skip import checks")
    args = parser.parse_args()
    try:
        install_binding(args.build_dir.expanduser().absolute(), no_build=args.no_build,
                        module=args.module, config=args.config, no_verify=args.no_verify)
    except (InstallError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0
