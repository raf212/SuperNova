"""Parse installer requests and run the selected build stages."""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass

from . import adaptivecpp, onemath, project
from .bindings import environment_site_packages, install_binding
from .cuda_runtime import check_windows_cuda_driver
from .dependencies import MIN_PYTHON, WINDOWS_MATH_BACKENDS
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
    mode.add_argument("--just-supernova",
                      action="store_true", help="Build SuperNova using native CPU or an existing AdaptiveCpp")
    mode.add_argument("--auto-all", action="store_true",
                      help="Require SYCL CPU, a working GPU, CLI and Python bindings")
    mode.add_argument("--auto-any", action="store_true",
                      help="Try installed AdaptiveCpp CPU/GPU, fall back to native CPU")
    mode.add_argument("--install-bindings-only", action="store_true",
                      help="Install an existing extension without running CMake")
    parser.add_argument("--cpu-acpp", action="store_true", help="Require AdaptiveCpp CPU execution")
    parser.add_argument("--gpu-acpp", action="store_true", help="Require AdaptiveCpp GPU execution")
    parser.add_argument("--python-bindings", action="store_true",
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
    acpp.add_argument("--cuda-root", help="Override the automatically discovered CUDA Toolkit prefix")
    acpp.add_argument("--rocm-root", help="ROCm/HIP prefix for an AdaptiveCpp source build or oneMath rocBLAS")
    acpp.add_argument("--metal-include", help="Directory containing Metal/Metal.hpp for a source build")
    acpp.add_argument("--acpp-cmake-arg", action="append", default=[], metavar="NAME=VALUE",
                      help="Additional CMake definition for an AdaptiveCpp source build (repeatable)")
    math = parser.add_argument_group("oneMath BLAS")
    math.add_argument("--onemath", action="store_true", help="Enable oneMath BLAS")
    math.add_argument("--rebuild-onemath", action="store_true",
                      help="Build oneMath from source even if a compatible installation exists")
    math.add_argument("--onemath-prefix", help="Existing oneMath prefix or explicit rebuild destination")
    math.add_argument("--onemath-source", help="Alternative oneMath source checkout")
    math.add_argument("--onemath-backend", choices=onemath.BACKENDS, action="append", default=[],
                      help="Select BLAS backends explicitly (repeatable)")
    math.add_argument("--onemath-cmake-arg", action="append", default=[], metavar="NAME=VALUE",
                      help="Additional oneMath source-build CMake definition (repeatable)")
    return parser


def validate(args, parser):
    if HOST not in adaptivecpp.SUPPORTED:
        parser.error(f"Unsupported platform: {HOST}")
    math_options = (args.rebuild_onemath, args.onemath_prefix, args.onemath_source,
                    args.onemath_backend, args.onemath_cmake_arg)
    args.onemath = args.onemath or any(math_options)
    if HOST == "windows" and set(args.onemath_backend) - set(WINDOWS_MATH_BACKENDS):
        parser.error("Windows oneMath supports OpenBLAS on CPU and cuBLAS on NVIDIA GPUs.")
    if args.rebuild_onemath and (args.check or args.just_supernova):
        parser.error("--rebuild-onemath conflicts with --check and --just-supernova")
    if args.onemath_prefix and (args.onemath_source or args.onemath_cmake_arg) and not args.rebuild_onemath:
        parser.error("Source options with an explicit --onemath-prefix require --rebuild-onemath.")
    if args.core_only and (args.with_cli or args.python_bindings or args.auto_all):
        parser.error("--core-only conflicts with a CLI or bindings request")
    if args.stage_bindings and not (args.python_bindings or args.auto_all):
        parser.error("--stage-bindings requires --python-bindings or --auto-all")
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
        args.require_package, args.cuda_root, args.build_tests, args.onemath,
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
        parser.error("--rebuild-acpp conflicts with --just-supernova and --check")
    if args.llvm_tag and not re.fullmatch(r"llvmorg-\d+\.\d+\.\d+", args.llvm_tag):
        parser.error("--llvm-tag must use the official llvmorg-X.Y.Z form")
    if args.acpp_version and not re.fullmatch(r"\d+(\.\d+){0,3}", args.acpp_version):
        parser.error("--acpp-version must be a numeric CMake version")
    if args.acpp_source or args.acpp_cmake_arg or args.metal_include or (args.rocm_root and not args.onemath):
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


@dataclass(frozen=True)
class InstallPlan:
    cli: bool
    bindings: bool
    required_acpp: bool
    optional_acpp: bool
    cpu: bool
    gpu: bool
    backends: tuple[str, ...]
    math_backends: tuple[str, ...]


def plan_install(args, parser):
    math_backends = tuple(name for name in onemath.BACKENDS if name in args.onemath_backend)
    math_devices = tuple(onemath.BACKENDS[name] for name in math_backends)
    math_gpu = tuple(device for device in math_devices if device != "omp")
    selected = tuple(dict.fromkeys(args.backend))
    gpu = bool(args.gpu_acpp or args.auto_all or selected or math_gpu)
    cpu = args.cpu_acpp or args.auto_all or not gpu or "omp" in math_devices
    backends = selected or math_gpu or (("auto",) if gpu else ())
    if args.onemath:
        if "auto" in backends and math_gpu:
            backends = math_gpu
        if HOST == "windows":
            if backends == ("auto",):
                backends = ("cuda",)
            if set(backends) - {"cuda"}:
                parser.error("Windows oneMath GPU execution requires the CUDA backend.")
        unsupported = set(backends) - {"auto", "cuda", "hip"}
        if unsupported:
            parser.error("No oneMath BLAS adapter for " + ", ".join(sorted(unsupported))
                         + ". Select CPU OpenBLAS, CUDA cuBLAS or HIP rocBLAS.")
        if math_backends and (("omp" in math_devices) != cpu or
                              set(math_gpu) != set(backends)):
            parser.error("--onemath-backend selections must cover the requested CPU/GPU devices. "
                         "Use openblas for CPU, cublas for CUDA and rocblas for HIP.")
        if any(backend not in adaptivecpp.SUPPORTED[HOST] for backend in math_gpu):
            parser.error("The selected oneMath GPU backend has no AdaptiveCpp execution path on this OS.")
        if HOST == "macos" and gpu:
            parser.error("No oneMath BLAS adapter is configured for Metal. Use OpenBLAS on CPU.")
    required_acpp = any((args.cpu_acpp, gpu, args.rebuild_acpp, args.onemath, args.acpp_prefix,
                         args.llvm_prefix, args.llvm_version, args.acpp_version, args.cuda_root,
                         args.acpp_targets != "generic"))
    bindings = args.python_bindings or args.auto_all
    implicit_auto = not any((required_acpp, args.just_supernova, args.install_bindings_only,
                            bindings, args.core_only, args.build_tests))
    optional_acpp = args.auto_any or implicit_auto
    if args.build_tests:
        cli = args.with_cli or args.auto_all
    else:
        cli = not args.core_only and (
            not bindings or args.with_cli or args.just_supernova or args.cpu_acpp or gpu
            or optional_acpp or args.acpp_prefix or args.rebuild_acpp
        )
    return InstallPlan(cli, bindings, required_acpp, optional_acpp, cpu, gpu, backends, math_backends)


def select_adaptivecpp(args, plan, tools, directory):
    if not (plan.required_acpp or plan.optional_acpp):
        return None, ()
    backends = plan.backends
    allow_build = plan.required_acpp and not (args.check or args.just_supernova or args.acpp_prefix)
    try:
        if HOST == "windows" and "cuda" in backends:
            check_windows_cuda_driver()
        acpp = adaptivecpp.resolve(args, tools, directory, backends, allow_build=allow_build)
        backends = adaptivecpp.probe(args, tools, acpp, directory, backends, cpu=plan.cpu, gpu=plan.gpu,
                                     optional_gpu=plan.optional_acpp and not plan.gpu and not args.onemath,
                                     math_auto=args.onemath and backends == ("auto",))
    except InstallError as error:
        if plan.required_acpp:
            raise
        print(f"AdaptiveCpp unavailable. Selecting native CPU.\n{error}", file=sys.stderr, flush=True)
        return None, ()
    return acpp, backends


def run_install(args, plan):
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
        configure_install(args, plan, directory)


def configure_install(args, plan, directory):
    cli, bindings = plan.cli, plan.bindings
    targets = (["SuperNova CLI"] if cli else []) + (["SuperNovaBind"] if bindings else [])
    if args.build_tests:
        targets.append("SuperNovaTests")
    print(f"Platform: {HOST}\nBuild directory: {directory}\n"
          f"Targets: {', '.join(targets or ['C++ core'])}", flush=True)
    tools = discover_tools(windows_math=HOST == "windows" and args.onemath)
    python_args = {}
    if bindings:
        python_args = project.python_definitions(args, tools.env)
        if not (args.stage_bindings or args.check):
            environment_site_packages()
    if args.onemath:
        onemath.warn_unverified_platform()
    acpp, backends = select_adaptivecpp(args, plan, tools, directory)
    math = onemath.resolve(args, plan, tools, directory, acpp, backends) if args.onemath else None
    compiler = acpp.compiler if acpp else host_compiler(args, tools.env)
    print(f"Compiler: {compiler}\nMode: {'AdaptiveCpp' if acpp else 'native CPU'}", flush=True)
    project.build_project(args, tools, directory, compiler, acpp, math, cli=cli,
                          bindings=bindings, python_args=python_args)


def main(argv=None):
    if sys.version_info < MIN_PYTHON:
        print("ERROR: The installer requires Python 3.11 or newer.", file=sys.stderr)
        return 1
    parser = parser_for_install()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    validate(args, parser)
    plan = plan_install(args, parser)
    try:
        run_install(args, plan)
    except (InstallError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Build interrupted. Rerun the same command to resume.", file=sys.stderr)
        return 130
    return 0
