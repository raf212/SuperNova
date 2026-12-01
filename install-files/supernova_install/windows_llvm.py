"""Build a bootstrap compiler and prepare Windows integrated LLVM and AdaptiveCpp."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from .common import ROOT, InstallError, compile_targets, configure, definition, root_path, run, tool, version
from .toolchain import WINDOWS_HELP, llvm_tools, validate_llvm

BOOTSTRAP_ROOT = ROOT / "external" / "llvm-bootstrap"


def bootstrap_clang(args, tools, llvm, llvm_version, dependency_build, jobs):
    legacy = dependency_build / "bootstrap-install"
    legacy_build = dependency_build / "bootstrap"
    # Keep existing integrated CMake trees on their original bootstrap path.
    # New trees share a checkout-local bootstrap outside the project build.
    release = ".".join(map(str, llvm_version))
    source_key = hashlib.sha256(os.fsencode(os.path.normcase(llvm))).hexdigest()[:12]
    cache = BOOTSTRAP_ROOT / f"{release}-{source_key}"
    if legacy.is_dir() or legacy_build.is_dir():
        prefix, build = legacy, legacy_build
    else:
        prefix, build = cache / "install", cache / "build"
    clang = prefix / "bin" / "clang-cl.exe"
    linker_names = ("lld-link.exe", "lld.exe")
    pending = build / ".bootstrap-install-incomplete"

    def usable():
        if not clang.is_file() or not any((clang.parent / name).is_file() for name in linker_names):
            return False
        try:
            return version(run([clang, "--version"], env=tools.env, capture=True)) == llvm_version
        except InstallError:
            return False

    force = args.rebuild_llvm_bootstrap
    if not force and not pending.exists() and usable():
        print(f"Reusing LLVM bootstrap: {prefix}", flush=True)
        return clang

    print(f"{'Rebuilding' if force else 'Preparing'} LLVM bootstrap: {prefix}", flush=True)
    msvc = tool("cl.exe", tools.env, WINDOWS_HELP)
    bootstrap = [
        definition("CMAKE_INSTALL_PREFIX", prefix),
        definition("CMAKE_C_COMPILER", msvc),
        definition("LLVM_ENABLE_PROJECTS", "clang;lld"),
        definition("LLVM_TARGETS_TO_BUILD", "X86"),
        definition("LLVM_PARALLEL_LINK_JOBS", 2),
        definition("LLVM_ENABLE_ASSERTIONS", False),
    ]
    build.mkdir(parents=True, exist_ok=True)
    pending.touch()
    configure(tools.cmake, tools.ninja, llvm / "llvm", build, "Release", msvc, bootstrap,
              tools.env, WINDOWS_HELP, fresh=force)
    compile_targets(tools.cmake, build, "Release", jobs, ["install"], tools.env, WINDOWS_HELP)
    if not usable():
        raise InstallError(f"LLVM bootstrap at {prefix} is incomplete or fails its version check. {WINDOWS_HELP}")
    pending.unlink()
    return clang


def windows_llvm_source(args, tools, source):
    llvm = root_path(args.llvm_source or "external/llvm-project")
    if not (llvm / "llvm" / "CMakeLists.txt").is_file():
        if args.llvm_source or (llvm.exists() and any(llvm.iterdir())):
            raise InstallError(f"Missing LLVM source: {llvm / 'llvm' / 'CMakeLists.txt'}. "
                               "Pass the LLVM monorepo directory via --llvm-source.")
        tag = args.llvm_tag or "llvmorg-20.1.8"
        validate_llvm(version(tag), source, args.llvm_version)
        git = tool("git", tools.env, "Install Git for LLVM source checkout.")
        llvm.parent.mkdir(parents=True, exist_ok=True)
        run([git, "clone", "--depth", "1", "--branch", tag,
             "https://github.com/llvm/llvm-project.git", llvm], env=tools.env,
            hint="Verify GitHub access and choose an official LLVM tag.")
    elif args.llvm_tag:
        git = tool("git", tools.env, "Install Git to verify --llvm-tag.")
        head = run([git, "-C", llvm, "rev-parse", "HEAD"], env=tools.env, capture=True).strip()
        tag = run([git, "-C", llvm, "rev-parse", f"{args.llvm_tag}^{{commit}}"],
                  env=tools.env, capture=True, hint="Use a checkout at the requested tag.").strip()
        if head != tag:
            raise InstallError(f"LLVM source {llvm} is at {head}, expected {args.llvm_tag} ({tag}). "
                               "Select a matching --llvm-source checkout.")
    version_file = llvm / "cmake" / "Modules" / "LLVMVersion.cmake"
    if not version_file.is_file():
        version_file = llvm / "llvm" / "CMakeLists.txt"
    content = version_file.read_text(encoding="utf-8", errors="replace")
    components = [re.search(rf"set\(LLVM_VERSION_{part}\s+(\d+)", content)
                  for part in ("MAJOR", "MINOR", "PATCH")]
    if not all(components):
        raise InstallError(f"Cannot determine LLVM release from {version_file}. Use an official release checkout.")
    llvm_version = tuple(int(item[1]) for item in components)
    validate_llvm(llvm_version, source, args.llvm_version)
    if args.llvm_tag and llvm_version != version(args.llvm_tag):
        raise InstallError(f"{version_file} disagrees with requested LLVM tag {args.llvm_tag}.")
    return llvm, llvm_version


def integrated_options(args, tools, source, prefix, build, jobs, llvm, llvm_version):
    if args.llvm_prefix:
        clang, _ = llvm_tools(args, tools.env, source=source)
        bootstrap_cl = Path(clang).parent / "clang-cl.exe"
    else:
        bootstrap_cl = bootstrap_clang(args, tools, llvm, llvm_version, build, jobs)
    if not bootstrap_cl.is_file():
        raise InstallError(f"Missing LLVM bootstrap {bootstrap_cl}. {WINDOWS_HELP}")
    env = tools.env.copy()
    env["PATH"] = str(bootstrap_cl.parent) + os.pathsep + env["PATH"]
    integrated = [
        definition("CMAKE_INSTALL_PREFIX", prefix),
        definition("CMAKE_C_COMPILER", bootstrap_cl),
        definition("LLVM_ENABLE_PROJECTS", "clang;lld;openmp"),
        definition("LLVM_TARGETS_TO_BUILD", "X86;NVPTX;AMDGPU"),
        definition("LLVM_PARALLEL_LINK_JOBS", 2),
        definition("LLVM_BUILD_LLVM_DYLIB", False),
        definition("LLVM_LINK_LLVM_DYLIB", False),
        definition("LLVM_EXTERNAL_PROJECTS", "AdaptiveCpp"),
        definition("LLVM_EXTERNAL_ADAPTIVECPP_SOURCE_DIR", source),
        definition("LLVM_ADAPTIVECPP_LINK_INTO_TOOLS", True),
    ]
    source_cmake = (source / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    if "target_link_libraries(AdaptiveCpp PUBLIC LLVMPasses)" not in source_cmake:
        integrated.append(definition("CMAKE_PROJECT_LLVM_INCLUDE",
                                     ROOT / "install-files" / "windows-llvmPasses.cmake"))
    return llvm / "llvm", build / "integrated", bootstrap_cl, integrated, env
