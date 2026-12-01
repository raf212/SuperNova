"""Configure SuperNova independently of how its dependencies were obtained."""

from __future__ import annotations

import importlib.machinery
import struct
import sys
import sysconfig
from pathlib import Path

from .adaptivecpp import ACPP_HINT, init_submodules
from .bindings import MODULE, install_binding, validate_cache, verify_import
from .common import (HOST, ROOT, InstallError, compile_targets, configure, definition, extra_definitions,
                     read_cache, root_path, run, tool)
from .windows_runtime import install_runtime

BUILD_HINT = ("Read the first compiler/linker diagnostic above. For C++ issues check "
              "the compiler and standard library. For Python check the active CPython, "
              "development files and pybind11. See docs-source/MenualBuild.md.")
CLI_HEADERS = ("GHGFTestKit.hpp", "DenseMutation.hpp")


def ensure_usecase(args, env):
    usecase = ROOT / "external" / "UseCase"
    missing = [usecase / name for name in CLI_HEADERS if not (usecase / name).is_file()]
    if missing and not (args.no_submodules or args.check):
        init_submodules(env)
        missing = [path for path in missing if not path.is_file()]
    if missing:
        raise InstallError("The CLI requires missing UseCase files:\n  "
                           + "\n  ".join(map(str, missing))
                           + "\nRun git submodule update --init --recursive. "
                           "Build just the extension with --python-bindings, or the library with --core-only.")


def python_definitions(args, env):
    if sys.implementation.name != "cpython":
        raise InstallError(f"SuperNovaBind requires CPython, found {sys.implementation.name}.")
    print(f"Binding interpreter: {sys.executable} ({sys.version.split()[0]})", flush=True)
    if struct.calcsize("P") != 8 or (HOST == "windows" and sysconfig.get_platform() != "win-amd64"):
        raise InstallError(f"Unsupported binding architecture {sysconfig.get_platform()}. "
                           "Use 64-bit CPython matching the native compiler (x64 on Windows).")
    include = Path(sysconfig.get_path("include"))
    platinclude = Path(sysconfig.get_path("platinclude") or include)
    missing = [include / "Python.h"] if not (include / "Python.h").is_file() else []
    if not any((path / "pyconfig.h").is_file() for path in (include, platinclude)):
        missing.append(platinclude / "pyconfig.h")
    if missing:
        raise InstallError(f"CPython development files missing: {', '.join(map(str, missing))}. "
                           f"Install development files for Python {sys.version_info.major}.{sys.version_info.minor} "
                           "or recreate the Conda/venv with a complete CPython installation.")
    result = {"Python_EXECUTABLE:FILEPATH": sys.executable, "Python_INCLUDE_DIR:PATH": include}
    if HOST == "windows":
        abi = getattr(sys, "abiflags", "")
        if sysconfig.get_config_var("Py_GIL_DISABLED") and "t" not in abi:
            abi += "t"
        name = f"python{sys.version_info.major}{sys.version_info.minor}{abi}.lib"
        libdir = sysconfig.get_config_var("LIBDIR")
        directories = [Path(sys.base_prefix) / "libs", Path(sys.prefix) / "libs"]
        if libdir:
            directories.insert(0, Path(libdir))
        library = next((path / name for path in directories if (path / name).is_file()), None)
        if library is None:
            checked = ", ".join(str(path / name) for path in directories)
            raise InstallError(f"Missing CPython import library. Checked {checked}. Repair the selected x64 CPython.")
        result["Python_LIBRARY:FILEPATH"] = library
    if args.pybind11_source:
        source = root_path(args.pybind11_source)
        if not (source / "CMakeLists.txt").is_file():
            raise InstallError(f"No pybind11 source CMakeLists.txt at {source}. Check --pybind11-source.")
        result["PYBIND11_DIR:PATH"] = source
    else:
        result["PYBIND11_DIR:PATH"] = ""
        # Ask this exact interpreter before relying on CMake prefix search.
        import importlib.util

        if importlib.util.find_spec("pybind11") is not None:
            directory = run([sys.executable, "-m", "pybind11", "--cmakedir"],
                            capture=True, env=env, hint="Repair pybind11 in the active environment.").strip()
            result["pybind11_DIR:PATH"] = directory
    return result


def cli_entry(build):
    return build / ("SuperNova.exe" if HOST == "windows" else "SuperNova")


def build_project(args, tools, directory, compiler, acpp, math, *, cli, bindings, python_args):
    env = math.env if math else acpp.env if acpp else tools.env
    if cli:
        ensure_usecase(args, env)
    if args.run_tests:
        ctest = tool("ctest", env, "Install CTest with CMake and add it to PATH.")
    binding_output = directory / "python" / args.config
    options = {
        "SUPERNOVA_ENABLE_ADAPTIVECPP": bool(acpp),
        "SUPERNOVA_ENABLE_ONEMATH": bool(math),
        "SUPERNOVA_BUILD_CLI": cli,
        "SUPERNOVA_BUILD_PYTHON": bindings,
        "SUPERNOVA_BUILD_TESTS": args.build_tests,
        "SUPERNOVA_FETCH_BOOST": not args.no_fetch_boost,
        "SUPERNOVA_FETCH_PYBIND11": bindings and args.fetch_pybind11,
        "SUPERNOVA_REQUIRED_PACKAGES": ";".join(args.require_package),
    }
    if math:
        options.update(math.definitions())
        if HOST == "windows":
            options["SUPERNOVA_ADAPTIVECPP_PREFIX:PATH"] = acpp.prefix
    # Optional dependencies can expose native CMake options without coupling
    # their discovery/build to a particular CLI preset.
    if args.prefix_path:
        options["CMAKE_PREFIX_PATH"] = ";".join(str(root_path(path)) for path in args.prefix_path)
    if bindings:
        options["SUPERNOVA_PYTHON_OUTPUT_DIR:PATH"] = binding_output
        options.update(python_args)
    # Reset the installer default when switching an existing tree back to CPU.
    if acpp or not any(arg.split("=", 1)[0].split(":", 1)[0] == "SUPERNOVA_ENABLE_IPO"
                       for arg in args.cmake_arg):
        options["SUPERNOVA_ENABLE_IPO"] = not acpp
    extra = extra_definitions(args.cmake_arg, {
        *(key.split(":", 1)[0] for key in options),
        "oneMath_DIR", "SUPERNOVA_ONEMATH_BACKENDS", "AdaptiveCpp_DIR", "ACPP_TARGETS", "ACPP_CLANG", "CMAKE_CXX_COMPILER",
        "CMAKE_MAKE_PROGRAM", "CMAKE_BUILD_TYPE", "CMAKE_EXPORT_COMPILE_COMMANDS",
        "CMAKE_TOOLCHAIN_FILE", "Python_EXECUTABLE", "Python_INCLUDE_DIR", "Python_LIBRARY",
        "SUPERNOVA_PYTHON_OUTPUT_DIR",
    })
    cmake_args = [definition(key, value) for key, value in options.items()]
    if acpp:
        cmake_args += acpp.definitions()
    cmake_args += extra
    package_hint = (" Verify the installed package version and add its installation prefix "
                    "with --prefix-path." if args.require_package else "")
    fresh = args.fresh or bool(acpp and args.rebuild_acpp)
    if HOST == "linux" and not (fresh or acpp or args.cxx or env.get("CXX")):
        cache = read_cache(directory)
        previous = cache.get("CMAKE_CXX_COMPILER")
        if (cache.get("CMAKE_GENERATOR") == "Ninja"
                and cache.get("SUPERNOVA_ENABLE_ADAPTIVECPP", "OFF") == "OFF"
                and previous and Path(previous) != Path(compiler)):
            print(f"Refreshing CMake cache for the automatically selected compiler: "
                  f"{previous} -> {compiler}", flush=True)
            fresh = True
    configure(tools.cmake, tools.ninja, ROOT / "core", directory, args.config,
              compiler, cmake_args, env, BUILD_HINT + (f" {ACPP_HINT}" if acpp else "") + package_hint,
              fresh=fresh)
    if not args.no_intellisense:
        editor = ROOT / "install-files" / "IntelliSenseCompDB.py"
        command = [sys.executable, editor, directory]
        if acpp:
            command += ["--clang", acpp.compiler]
        try:
            run(command, env=env)
        except InstallError as error:
            print(f"WARNING: Editor database generation failed. {error}", file=sys.stderr)

    if args.check:
        print("Configuration checks passed. SuperNova targets were not built.", flush=True)
        return
    targets = (["SuperNova"] if cli else []) + ([MODULE] if bindings else [])
    if args.build_tests:
        targets.append("SuperNovaTests")
    compile_targets(tools.cmake, directory, args.config, args.jobs, targets or ["build_core"], env, BUILD_HINT)
    cache = read_cache(directory)
    math_runtime = math.runtime if math else {}
    if HOST == "windows" and (cli or args.build_tests):
        install_runtime(cache, directory, cuda=acpp.cuda_root if acpp else None, math_runtime=math_runtime)
    if cli:
        executable = cli_entry(directory)
        if not executable.is_file():
            raise InstallError(f"Build reported success but {executable} is missing.")
        print(f"SuperNova CLI: {executable}", flush=True)
    if bindings:
        validate_cache(cache, True)
        suffix = sysconfig.get_config_var("EXT_SUFFIX") or importlib.machinery.EXTENSION_SUFFIXES[0]
        module = binding_output / (MODULE + suffix)
        if not module.is_file():
            raise InstallError(f"Build reported success but {module} is missing. "
                               "Check the configured Python and output path.")
        if args.stage_bindings:
            if HOST == "windows":
                install_runtime(cache, module.parent, cuda=acpp.cuda_root if acpp else None, math_runtime=math_runtime)
            verify_import(module, staged=True, env=env)
            print(f"Staged SuperNovaBind: {module}", flush=True)
        else:
            install_binding(directory, config=args.config, module=module, env=env,
                            cuda=acpp.cuda_root if acpp else None, math_runtime=math_runtime)
    if args.run_tests:
        command = [ctest, "--test-dir", directory, "-C", args.config,
                   "--output-on-failure", "--no-tests=error", "-L", "^supernova-unit$"]
        if args.test_prefix is not None:
            command += ["-R", f"^{args.test_prefix}"]
        run(command, env=env, hint="List registered suites with ctest --test-dir BUILD_DIRECTORY -N.")
