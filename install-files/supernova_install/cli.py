"""Parse installer requests and run the selected build stages."""

from __future__ import annotations

import argparse
import os
import re
import sys

from . import adaptivecpp, project
from .bindings import environment_site_packages, install_binding
from .cuda_runtime import check_windows_cuda_driver
from .common import CONFIGS, HOST, ROOT, InstallError, build_lock, build_path, root_path
from .toolchain import discover_tools, host_compiler


def positive(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive integer") from None
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser_for_install():
    parser = argparse.ArgumentParser(description="Build SuperNova from its checkout.",
                                     allow_abbrev=False)
    parser.add_argument("directory", nargs="?", help="Build directory (relative to repository root)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--just_supernova", "--just_supenova", "--just-supernova",
                      action="store_true", help="Build SuperNova using native CPU or an existing AdaptiveCpp")
    mode.add_argument("--auto_all", "--auto-all", action="store_true",
                      help="Require SYCL CPU, a working GPU, CLI and Python bindings")
    mode.add_argument("--auto_any", "--auto-any", action="store_true",
                      help="Try installed AdaptiveCpp CPU/GPU, fall back to native CPU")
    mode.add_argument("--install-bindings-only", action="store_true",
                      help="Install an existing extension without running CMake")
    parser.add_argument("--cpu_acpp", "--cpu-acpp", action="store_true", help="Require AdaptiveCpp CPU execution")
    parser.add_argument("--gpu_acpp", "--gpu-acpp", action="store_true", help="Require AdaptiveCpp GPU execution")
    parser.add_argument("--python_bindings", "--python-bindings", action="store_true",
                        help="Build and install bindings. By itself this builds no CLI")
    parser.add_argument("--stage-bindings", action="store_true", help="Keep bindings in the build directory")
    parser.add_argument("--with-cli", action="store_true", help="Build the CLI alongside bindings or tests")
    parser.add_argument("--core-only", action="store_true", help="Build the C++ library without the CLI or bindings")
    parser.add_argument("--module", help="Existing extension path for --install-bindings-only")
    parser.add_argument("--check", action="store_true", help="Configure SuperNova and test existing dependencies without building SuperNova")
    parser.add_argument("--jobs", type=positive, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--config", choices=CONFIGS, default="Release")
    parser.add_argument("--fresh", action="store_true", help="Reset the CMake cache while retaining the build directory")
    parser.add_argument("--cxx", help="C++ compiler executable or path")
    parser.add_argument("--cmake-arg", action="append", default=[], metavar="NAME=VALUE",
                        help="Additional CMake definition for SuperNova (repeatable)")
    parser.add_argument("--prefix-path", action="append", default=[], metavar="PATH",
                        help="Add a dependency prefix for SuperNova, AdaptiveCpp and the device check (repeatable)")
    parser.add_argument("--require-package", action="append", default=[], metavar="PACKAGE=VERSION",
                        help="Check an installed CMake package and minimum version (repeatable)")
    parser.add_argument("--no-intellisense", action="store_true", help="Skip the editor database")
    parser.add_argument("--no-submodules", action="store_true", help="Use the sources already available")
    parser.add_argument("--pybind11-source", help="Use a local pybind11 source checkout")
    parser.add_argument("--fetch-pybind11", action="store_true", help="Allow CMake to download the snapshot's pybind11 pin")

    tests = parser.add_argument_group("C++ tests")
    tests.add_argument("--build-tests", action="store_true", help="Build the C++ correctness suites")
    tests.add_argument("--run-tests", action="store_true", help="Build and run all C++ correctness suites")
    tests.add_argument("--test-prefix", metavar="PREFIX",
                       help="Build and run suites whose names start with PREFIX (case-sensitive)")
    tests.add_argument("--no-fetch-boost", action="store_true",
                       help="Use local Boost headers only, without downloading")

    acpp = parser.add_argument_group("AdaptiveCpp")
    acpp.add_argument("--custom_acpp", "--custom-acpp", help="Use this existing prefix or CMake config directory")
    acpp.add_argument("--acpp-prefix", help="AdaptiveCpp prefix (source build destination with --rebuild-acpp)")
    acpp.add_argument("--acpp-version", help="Minimum installed AdaptiveCpp package version")
    acpp.add_argument("--acpp-targets", default="generic", help="AdaptiveCpp compilation targets")
    acpp.add_argument("--acpp-source", help="Alternative AdaptiveCpp source checkout to build")
    acpp.add_argument("--rebuild-acpp", action="store_true", help="Configure, build and install AdaptiveCpp from source")
    acpp.add_argument("--backend", choices=("auto", *adaptivecpp.BACKENDS), action="append", default=[],
                      help="Require a GPU backend (repeatable, auto by default for GPU modes)")
    acpp.add_argument("--llvm-version", type=positive, help="Required LLVM/Clang major")
    acpp.add_argument("--llvm-prefix", help="LLVM prefix. On Windows source builds this selects the bootstrap compiler")
    acpp.add_argument("--rebuild-llvm-bootstrap", action="store_true",
                      help="Refresh and rebuild the installer-managed Windows LLVM bootstrap")
    acpp.add_argument("--llvm-source", help="LLVM monorepo checkout for a Windows source build")
    acpp.add_argument("--llvm-tag", help="Official llvmorg-X.Y.Z tag for a Windows source build")
    acpp.add_argument("--cuda-root", help="CUDA Toolkit prefix for a source build or existing CUDA runtime")
    acpp.add_argument("--rocm-root", help="ROCm/HIP prefix for an AdaptiveCpp source build")
    acpp.add_argument("--metal-include", help="Directory containing Metal/Metal.hpp for a source build")
    acpp.add_argument("--acpp-cmake-arg", action="append", default=[], metavar="NAME=VALUE",
                      help="Additional CMake definition for an AdaptiveCpp source build (repeatable)")
    return parser


def normalized_argv(argv):
    # Support --custom_acpp:PATH as well as the standard space and '=' forms.
    return [f"--custom_acpp={arg.partition(':')[2]}"
            if arg.startswith(("--custom_acpp:", "--custom-acpp:")) else arg for arg in argv]


def validate(args, parser):
    if HOST not in adaptivecpp.SUPPORTED:
        parser.error(f"Unsupported platform: {HOST}")
    if args.custom_acpp:
        if args.acpp_prefix or args.rebuild_acpp:
            parser.error("--custom_acpp selects an existing install. Use --acpp-prefix PATH --rebuild-acpp to build to a prefix.")
        args.acpp_prefix = args.custom_acpp
        args.cpu_acpp = True
    if args.core_only and (args.with_cli or args.python_bindings or args.auto_all):
        parser.error("--core-only conflicts with a CLI or bindings request")
    if args.stage_bindings and not (args.python_bindings or args.auto_all):
        parser.error("--stage-bindings requires --python_bindings or --auto_all")
    if args.test_prefix is not None:
        if not re.fullmatch(r"[A-Za-z0-9_]+", args.test_prefix):
            parser.error("--test-prefix expects a nonempty suite prefix using letters, digits or underscores")
        args.run_tests = True
    if args.run_tests and args.check:
        parser.error("--run-tests and --test-prefix cannot be used with --check")
    args.build_tests = args.build_tests or args.run_tests
    if args.no_fetch_boost and not args.build_tests:
        parser.error("--no-fetch-boost requires --build-tests, --run-tests or --test-prefix")
    if args.module and not args.install_bindings_only:
        parser.error("--module requires --install-bindings-only")
    if args.install_bindings_only and any((
        args.python_bindings, args.with_cli, args.cpu_acpp, args.gpu_acpp, args.rebuild_acpp,
        args.acpp_prefix, args.check, args.core_only, args.backend, args.cmake_arg, args.fresh,
        args.require_package, args.cuda_root, args.build_tests,
    )):
        parser.error("--install-bindings-only accepts an existing build directory and optional --module")
    for spec in args.require_package:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=\d+(\.\d+){0,3}", spec):
            parser.error("--require-package expects Package=Version")
    if HOST == "windows" and args.llvm_prefix and not args.rebuild_acpp:
        parser.error("--llvm-prefix selects the Windows bootstrap toolchain with --rebuild-acpp")
    if args.rebuild_llvm_bootstrap and (HOST != "windows" or not args.rebuild_acpp or args.llvm_prefix):
        parser.error("--rebuild-llvm-bootstrap requires --rebuild-acpp on Windows without --llvm-prefix")
    if args.rebuild_acpp and (args.just_supernova or args.check):
        parser.error("--rebuild-acpp conflicts with --just_supernova and --check")
    if args.llvm_tag and not re.fullmatch(r"llvmorg-\d+\.\d+\.\d+", args.llvm_tag):
        parser.error("--llvm-tag must use the official llvmorg-X.Y.Z form")
    if args.acpp_version and not re.fullmatch(r"\d+(\.\d+){0,3}", args.acpp_version):
        parser.error("--acpp-version must be a numeric CMake version")
    if args.acpp_source or args.acpp_cmake_arg or args.rocm_root or args.metal_include:
        if not args.rebuild_acpp:
            parser.error("AdaptiveCpp source/SDK overrides require --rebuild-acpp")
    if args.cuda_root and HOST not in {"windows", "linux"}:
        parser.error("--cuda-root is supported on Windows and Linux")
    if (args.llvm_source or args.llvm_tag) and (HOST != "windows" or not args.rebuild_acpp):
        parser.error("--llvm-source and --llvm-tag apply to --rebuild-acpp on Windows")
    if "auto" in args.backend and len(set(args.backend)) > 1:
        parser.error("--backend auto cannot be mixed with explicit GPU backends")
    for backend in set(args.backend) - {"auto"}:
        if backend not in adaptivecpp.SUPPORTED[HOST]:
            parser.error(f"Backend {backend} is outside this installer's {HOST} pipeline")
    if args.backend:
        args.gpu_acpp = True


def select_adaptivecpp(args, tools, directory):
    requested = any((args.cpu_acpp, args.gpu_acpp, args.auto_all, args.rebuild_acpp,
                     args.acpp_prefix, args.llvm_prefix, args.llvm_version, args.acpp_version, args.cuda_root,
                     args.acpp_targets != "generic"))
    if not (requested or args.auto_any):
        return None
    requires_cpu = args.cpu_acpp or args.auto_all or not args.gpu_acpp
    requires_gpu = args.gpu_acpp or args.auto_all
    # With no requested backend, discover supported SDKs for GPU profiles and
    # explicitly turn GPU builds off for a source CPU profile.
    backends = tuple(dict.fromkeys(args.backend)) or (("auto",) if requires_gpu else ())
    allow_build = requested and not (args.check or args.just_supernova or args.acpp_prefix)
    try:
        if HOST == "windows" and "cuda" in backends:
            check_windows_cuda_driver()
        acpp = adaptivecpp.resolve(args, tools, directory, backends, allow_build=allow_build)
        adaptivecpp.probe(args, tools, acpp, directory, backends, cpu=requires_cpu, gpu=requires_gpu,
                          optional_gpu=args.auto_any and not requires_gpu)
    except InstallError as error:
        if requested:
            raise
        print(f"AdaptiveCpp unavailable. Selecting native CPU.\n{error}", file=sys.stderr, flush=True)
        return None
    return acpp


def run_install(args):
    directory = build_path(args.directory)
    if directory == ROOT or directory == ROOT / "core":
        raise InstallError(f"Use a dedicated build directory. Got {directory}.")
    if args.install_bindings_only:
        if not directory.is_dir():
            raise InstallError(f"Build directory does not exist: {directory}. Build the bindings first.")
        with build_lock(directory):
            install_binding(directory, module=root_path(args.module) if args.module else None)
        return
    with build_lock(directory):
        configure_install(args, directory)


def configure_install(args, directory):
    bindings = args.python_bindings or args.auto_all
    if args.build_tests:
        cli = args.with_cli or args.auto_all
    else:
        cli = not args.core_only and (
            not bindings or args.with_cli or args.just_supernova or args.cpu_acpp or args.gpu_acpp
            or args.auto_all or args.auto_any or args.acpp_prefix or args.rebuild_acpp
        )
    targets = (["SuperNova CLI"] if cli else []) + (["SuperNovaBind"] if bindings else [])
    if args.build_tests:
        targets.append("SuperNovaTests")
    print(f"Platform: {HOST}\nBuild directory: {directory}\n"
          f"Targets: {', '.join(targets or ['C++ core'])}", flush=True)
    tools = discover_tools()
    python_args = {}
    if bindings:
        python_args = project.python_definitions(args, tools.env)
        if not (args.stage_bindings or args.check):
            environment_site_packages()
    acpp = select_adaptivecpp(args, tools, directory)
    compiler = acpp.compiler if acpp else host_compiler(args, tools.env)
    print(f"Compiler: {compiler}\nMode: {'AdaptiveCpp' if acpp else 'native CPU'}", flush=True)
    project.build_project(args, tools, directory, compiler, acpp, cli=cli,
                          bindings=bindings, python_args=python_args)


def main(argv=None):
    if sys.version_info < (3, 11):
        print("ERROR: The installer requires Python 3.11 or newer.", file=sys.stderr)
        return 1
    parser = parser_for_install()
    args = parser.parse_args(normalized_argv(sys.argv[1:] if argv is None else argv))
    validate(args, parser)
    # Running with no explicit mode is the documented auto-any preset. A plain
    # binding request uses native CPU and only the binding target.
    if not any((args.just_supernova, args.auto_all, args.install_bindings_only, args.cpu_acpp,
                args.gpu_acpp, args.python_bindings, args.core_only, args.rebuild_acpp, args.build_tests,
                args.acpp_prefix, args.llvm_version, args.llvm_prefix, args.acpp_version, args.cuda_root,
                args.acpp_targets != "generic")):
        args.auto_any = True
    try:
        run_install(args)
    except (InstallError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Build interrupted. Rerun the same command to resume.", file=sys.stderr)
        return 130
    return 0
