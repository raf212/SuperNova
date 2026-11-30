# SuperNova installer — argument reference

[Home](../readme.md) · [Core builds](../core/readme.md) · [Tests](../core/tests/readme.md) · [Bindings](../core/bindings/readme.md) · [Editor](../.vscode/readme.md)

Use this guide to choose installer flags, check a configuration and read build errors. For platform packages see the [dependency reference](dependencies.md). For a first build start at the [root README](../readme.md).

## 1. Command structure

```text
python install-supernova.py [options] [directory]
```

- `directory` is optional. Relative paths are resolved from the repository root; absolute paths are also accepted. Defaults: `build-supernova-windows`, `build-supernova-linux`, `build-supernova-macos`.
- Flags select features; options such as `--jobs 8` take a value. Repeatable options can appear more than once. Put quotes around paths with spaces.
- Use one line on any OS. For multiline commands, PowerShell uses a trailing backtick (`` ` ``), Bash/Zsh a trailing backslash (`\`); no spaces after the continuation character.

The installer uses Python's standard library to coordinate CMake and Ninja. It normally initializes missing submodules when needed, checks dependencies, selects a compiler, configures CMake, generates the editor database and builds selected targets. It does not install GPU drivers or vendor SDKs.

With no explicit feature or toolchain selection, the installer uses `--auto-any`. It tries an existing AdaptiveCpp installation; GPU failure may still leave AdaptiveCpp CPU available, and CPU/toolchain failure can fall back to native CPU. An explicit device request must pass. If no package exists, a requested AdaptiveCpp profile may build one unless `--check`, `--just-supernova` or an explicit prefix prevents that. An existing unsuitable package is not automatically repaired.

A plain `--python-bindings` builds only the extension; a plain test request builds the test executable. When tests are requested, the CLI is included only with `--with-cli` or `--auto-all`. Otherwise a device request combined with bindings normally includes the CLI. `--core-only` excludes the CLI and bindings.

## 2. Complete argument reference

### Primary presets and target selection

| Option | Meaning |
| --- | --- |
| `--just-supernova` | Native CPU by default; explicit existing AdaptiveCpp selections are allowed, but no source rebuild. |
| `--auto-any` | Try installed AdaptiveCpp, allowing native CPU fallback. |
| `--auto-all` | Require AdaptiveCpp CPU and GPU; build CLI and install bindings. |
| `--core-only` | Build only the core library (tests can also be requested). |

`--just-supernova`, `--auto-any`, `--auto-all` and `--install-bindings-only` are mutually exclusive. Target selection is separate from backend selection.

### General build options

| Option | Meaning |
| --- | --- |
| `"directory"` | Build folder, relative to repository root or absolute. Quote spaces. |
| `--check` | Check existing dependencies, compile and run requested probes, and configure SuperNova. |
| `--jobs N` | Maximum parallel build jobs; default at most 4. |
| `--config Release\|Debug\|RelWithDebInfo\|MinSizeRel` | Build type; default Release. Dependencies build in Release. |
| `--fresh` | Reset CMake's cache, retaining the build folder. |
| `--cxx PATH` | Select a compiler executable or path. Overrides `CXX` and native auto-selection. AdaptiveCpp toolchain selection follows its own options below. |
| `--cmake-arg NAME=VALUE` | Extra SuperNova CMake option; repeat as needed. |
| `--prefix-path PATH` | Extra CMake package search prefix; repeat as needed. |
| `--require-package Package=Version` | Verify an installed CMake package and minimum version. Does not link it. |
| `--no-intellisense` | Skip editor database generation. |
| `--no-submodules` | Do not automatically initialize Git submodules. |
| `--help` | Print all supported arguments. |

### C++ test options

| Option | Meaning |
| --- | --- |
| `--build-tests` | Enable and compile `SuperNovaTests`; see the [testing guide](../core/tests/readme.md). |
| `--run-tests` | Build and run all C++ correctness suites. |
| `--test-prefix PREFIX` | Build and run suites whose names start with this case-sensitive prefix. |
| `--no-fetch-boost` | Use local Boost headers and fail if they are missing. |

### AdaptiveCpp options

| Option | Meaning |
| --- | --- |
| `--cpu-acpp` | Require a successful SYCL CPU kernel. |
| `--gpu-acpp` | Require a successful SYCL GPU kernel. |
| `--backend NAME` | Select GPU backend; implies `--gpu-acpp`. Repeat for multiple explicit backends. |
| `--acpp-prefix PATH` | Existing install prefix or CMake package directory; install destination when rebuilding. |
| `--acpp-version VERSION` | Minimum installed package version, e.g. `25.10.0`. |
| `--acpp-targets TARGETS` | Compilation flow; default `generic`. Quote semicolon-separated targets. |
| `--rebuild-acpp` | Configure/build/install AdaptiveCpp from source. |
| `--acpp-source PATH` | Alternate AdaptiveCpp source checkout for a rebuild. |
| `--llvm-version N` | Require the selected LLVM major. |
| `--llvm-prefix PATH` | LLVM install prefix (Windows: bootstrap compiler prefix during rebuild). |
| `--llvm-source PATH` | LLVM monorepo checkout for Windows rebuilds. |
| `--llvm-tag llvmorg-X.Y.Z` | Official LLVM source release tag for Windows rebuilds. |
| `--rebuild-llvm-bootstrap` | Force rebuilding the managed Windows bootstrap. |
| `--cuda-root PATH` | CUDA Toolkit prefix for a source build or existing runtime/check. |
| `--rocm-root PATH` | ROCm/HIP SDK prefix for an AdaptiveCpp source build or oneMath rocBLAS. |
| `--metal-include PATH` | Directory containing `Metal/Metal.hpp` for a source build. |
| `--acpp-cmake-arg NAME=VALUE` | Extra AdaptiveCpp source-build setting; repeat as needed. |

### Python extension options

| Option | Meaning |
| --- | --- |
| `--python-bindings` | Build and install `SuperNovaBind` for the active CPython. |
| `--with-cli` | Include the CLI alongside bindings or tests. |
| `--stage-bindings` | Build and import-check bindings without installing into site-packages. |
| `--install-bindings-only` | Install an existing built extension without compiling. |
| `--module PATH` | Select the extension file with `--install-bindings-only`. |
| `--pybind11-source PATH` | Use a local pybind11 source checkout. |
| `--fetch-pybind11` | Permit CMake to fetch the pinned pybind11 version. |

Installer options use hyphens. Replace old underscore spellings in shell scripts, including
`--just_supenova`, which becomes `--just-supernova`. Replace the former `--custom_acpp PATH`
with `--cpu-acpp --acpp-prefix PATH`. Python, CMake and Boost.Test retain their own naming conventions.

### oneMath BLAS options

| Option | Meaning |
| --- | --- |
| `--onemath` | Enable optional BLAS. Selects OpenBLAS on CPU by default. |
| `--rebuild-onemath` | Force a oneMath source build. Implies `--onemath`. |
| `--onemath-prefix PATH` | Reuse an installed package, or set a source-build destination with `--rebuild-onemath`. |
| `--onemath-source PATH` | Use another oneMath source checkout. |
| `--onemath-backend NAME` | Select `openblas`, `cublas` or `rocblas`. Repeat for multiple devices. |
| `--onemath-cmake-arg NAME=VALUE` | Extra oneMath source-build setting. Repeat as needed. |

Each oneMath option enables BLAS. An explicit `--onemath-backend` can select its corresponding device. If you also specify device options, cover every requested device. Source overrides with an explicit `--onemath-prefix` require `--rebuild-onemath`. Native Windows reports oneMath as pending before tool discovery. See the [oneMath guide](../external/onemath.md) for adapter mapping, package prerequisites, build profiles and loader diagnostics.

## 3. Important options explained

### Verify an installation

```bash
python install-supernova.py --just-supernova --core-only --check native-check
python install-supernova.py --cpu-acpp --backend cuda --check gpu-build-linux
python install-supernova.py --build-tests --check test-build
```

The native check configures CMake and tests the compiler and its standard library. For an existing GPU or oneMath build, run its original profile again with `--check`, keeping its build folder, compiler, package prefixes and backend flags. Remove dependency rebuild flags from the check command. Use the same environment and Python interpreter as the original build.

| Check stage | Successful output or result |
| --- | --- |
| Native core | The compiler checks pass and CMake writes local build files. |
| AdaptiveCpp | Each requested device prints a successful kernel result. |
| oneMath | Each requested adapter reports `[ PASS ] oneMath GEMM`. See [oneMath checks](../external/onemath.md#build-and-check-with-the-installer). |
| Tests or Python configuration | CMake locates the enabled headers or Python development files. Run CTest or the isolated import after compiling. |
| Installer | `Configuration checks passed. SuperNova targets were not built.` |

`--check` can compile lightweight probes, fetch enabled header dependencies and generate the editor database. It skips main targets and AdaptiveCpp or oneMath source builds. Use a build command first when the requested dependencies are missing. `--run-tests`, `--test-prefix`, `--rebuild-acpp` and `--rebuild-onemath` conflict with `--check`. `--just-supernova` also conflicts with both rebuild flags. See [what each probe proves](BuildTest/readme.md).

### Package paths, cache and rebuilds

**`--acpp-prefix` vs `--acpp-source`.** A prefix contains an already-installed package (libraries, `acpp-info`, CMake configuration). A source folder contains AdaptiveCpp's `CMakeLists.txt`. With `--rebuild-acpp`, the prefix becomes the destination; otherwise it selects the installed package. The default destination is `<build>/_deps/adaptivecpp-install`. Do not delete that directory if you want to reuse the compiler.

**`--llvm-version`, `--llvm-prefix`, `--llvm-tag`.** On Linux/macOS, choose an official LLVM/Clang release with matching development libraries. The source checkout determines the supported range (fallback 15–21; Windows source builds require at least 18). On Windows the default missing-source checkout is `llvmorg-20.1.8`. Existing LLVM source is checked against your requested major/tag, not silently replaced. The Windows bootstrap is reused when valid; new managed bootstraps live in `external/llvm-bootstrap`, and existing integrated builds may still use their legacy bootstrap inside `_deps`. Use `--llvm-prefix` only with `--rebuild-acpp` on Windows to supply a suitable bootstrap, not to select the final installed compiler. Force a managed bootstrap refresh only with `--rebuild-acpp --rebuild-llvm-bootstrap` and no `--llvm-prefix`.

**CUDA discovery on Windows and Linux/WSL.** A source build with `--backend cuda` checks CUDA environment variables, `nvcc` on `PATH`, and standard install folders. On Windows it checks `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*` or the equivalent location under Program Files. On Linux/WSL it checks `/usr/local/cuda`, `/usr/local/cuda-*`, and the equivalent paths under `/opt`. It uses the newest complete Toolkit within the selected Clang's CUDA limit and warns if Clang marks that version as partially supported. The log shows the selected version and path. An explicit `--cuda-root PATH` checks only that Toolkit. If a CUDA source build cannot find a usable Toolkit, the error lists any candidates it rejected and what to install. With `--backend auto`, discovery can continue with other GPU backends.

In WSL, `nvidia-smi` reports driver capabilities. A working installation still needs the Linux CUDA developer Toolkit inside the WSL distribution. If `nvcc` is missing from your shell's `PATH`, try `/usr/local/cuda/bin/nvcc --version`. The installer can find that executable directly.

**SDK overrides and reuse.** When reusing AdaptiveCpp, the installer prefers its recorded CUDA Toolkit or matching build cache. `--cuda-root` is accepted with an existing toolchain, including `--check`, and points to the Toolkit that supplies the package's compatible runtime. `--rocm-root` also applies to oneMath rocBLAS when reusing AdaptiveCpp. Metal overrides, `--acpp-source` and `--acpp-cmake-arg` require `--rebuild-acpp`.

**Native compiler selection.** The installer honors `--cxx` first, then the `CXX` environment variable. On Linux/WSL it otherwise selects the highest GCC 12+ C++ driver on `PATH`, with `c++` as the fallback if it finds no eligible GCC. Windows uses MSVC 19.30+ by default. See the [compiler setup and retry commands](dependencies.md#common-tools).

**`--fresh` and `--jobs`.** A cache contains CMake's remembered paths and options. A reset does not deliberately delete `_deps`. An internal device probe refreshes when its compiler/package changes. On Linux/WSL, a different automatically selected compiler refreshes the native Ninja build cache. For an explicit compiler change, use `--fresh` or a new build directory. Build jobs are compiler concurrency, not GPU threads; LLVM compilation can consume substantial RAM and disk space. Start with 4–8 if memory is limited.

**`--acpp-cmake-arg` vs `--cmake-arg`.** The first configures AdaptiveCpp and its integrated LLVM source build; the second configures SuperNova. For example, `--acpp-cmake-arg "CMAKE_MT:FILEPATH=C:/path/to/mt.exe"` selects the Windows manifest tool for the integrated build, while `--cmake-arg SUPERNOVA_ENABLE_NUMA=OFF` changes SuperNova. Do not override variables owned by the installer through these escape hatches. Use `--prefix-path` for package prefixes.

**`--python-bindings`.** Uses the interpreter running the installer, not whichever Python CMake happens to find. Install matching CPython headers and pybind11 first. `--stage-bindings` requires a binding request; `--core-only` cannot be combined with bindings or `--with-cli`. Use `--install-bindings-only` with the same Python and build directory, optionally `--module`; do not add build or SDK flags to this install-only command.

## 4. Examples of argument composition

These examples demonstrate the argument syntax. For complete device-specific setup, use the [core build guide](../core/readme.md), not this reference.

| Command suffix (after `python install-supernova.py`) | Why use it |
| --- | --- |
| `--just-supernova --jobs 8 native-build` | Control parallel compilation and name the build. |
| `--core-only --config Debug debug-build` | Create a separate debug library. |
| `--just-supernova --core-only --check dependency-check` | Configure without compiling the main library. |
| `--just-supernova --core-only --fresh native-build` | Reset a project's CMake cache, changing the requested target to the library. |
| `--just-supernova --core-only --cmake-arg SUPERNOVA_ENABLE_NUMA=OFF native-build` | Pass a core-specific CMake setting. |
| `--core-only --check --require-package Boost=1.74 --prefix-path /actual/dependency/prefix dependency-check` | Check an installed CMake package (replace the example prefix). Not the test header installation mechanism. |
| `--help` | Read the live argument list. |

For a Windows source-build example see [Windows CPU + CUDA](../core/readme.md#windows-cpu--cuda-source-build). Compare vendors and SDKs in the [GPU SDK and driver matrix](dependencies.md#gpu-sdk-and-driver-matrix). For test filtering, staging bindings and editor-only configuration, follow their respective guides above.

## 5. Troubleshooting installer orchestration

| Symptom | First action |
| --- | --- |
| Missing CMake, Ninja or compiler | Follow [prerequisites](../readme.md#1-install-the-prerequisites). |
| `command not found` on a flag | Correct shell continuation syntax or use a single line. |
| Unrecognized flag | Run `--help`; `-acpp` is not a valid flag. |
| Unsupported compiler or C++20 atomic check failure | Follow the [platform compiler setup](dependencies.md#common-tools). Check the compiler path and the failed probe in the CMake log. |
| Compiler/cache mismatch | Use a new build directory, or `--fresh` with the desired configuration. |
| Missing oneMath package or failed GEMM | Check the adapter, development files and runtime in the [oneMath guide](../external/onemath.md#troubleshoot-onemath). |
| Missing UseCase headers | Initialize submodules; use `--core-only` when you do not need the CLI. |
| Device probe or runtime failure | See [core diagnostics](../core/readme.md#verify-and-troubleshoot-adaptivecpp). |
| Import failure | See [binding troubleshooting](../core/bindings/readme.md#troubleshooting). |
| Missing editor headers | See [editor troubleshooting](../.vscode/readme.md#troubleshooting). |

Keep the full configure/build log. Find the first failing command and diagnostic, then read the platform, compiler and selected SDK or package prefix printed above it. The final Ninja error usually reports only that a task failed. PowerShell supports `2>&1 | Tee-Object -FilePath supernova-build.log`; Bash supports `2>&1 | tee supernova-build.log` (use `set -o pipefail` to retain failure status).

For the installer revision that introduced oneMath, 1,932 existing Windows command combinations matched the previous command plans. All six oneMath options stopped before tool discovery on the Windows planning path. Native Windows runtime results require a Windows build and device check.

## 6. Maintaining the installer

| Component | Responsibility |
| --- | --- |
| Root `install-supernova.py` | Forward commands to the installer package. |
| `supernova_install/cli.py` | Parse flags, validate combinations, select stages. |
| `supernova_install/common.py` | Paths, subprocesses, CMake commands, cache checks and locks. |
| `supernova_install/toolchain.py` | Find tools, activate MSVC, verify LLVM/Clang. |
| `supernova_install/cuda_runtime.py` | Find CUDA SDK and set runtime paths. |
| `supernova_install/adaptivecpp.py` | Discover/build AdaptiveCpp, compile and execute device probes. |
| `supernova_install/windows_llvm.py` | Prepare/reuse bootstrap and configure integrated LLVM. |
| `supernova_install/onemath.py` | Discover, build, reuse and verify the BLAS package. |
| [`BuildTest/`](BuildTest/readme.md) | AdaptiveCpp device probe and oneMath GEMM probe. |
| `onemath-package.cmake` | Shared import for the pinned oneMath CMake export. |
| `require-packages.cmake` | Optional versioned package checks. |
| `adaptivecpp-launcher.cmake`, `windows-llvmPasses.cmake` | Fix launcher path quoting and static LLVM link compatibility. |
| `supernova_install/project.py` | Configure and build SuperNova targets. |
| `supernova_install/bindings.py` | Find ABI-matched module, install and verify imports. |
| `supernova_install/windows_runtime.py` | Deploy DLLs, plugins and JIT resources safely. |
| `IntelliSenseCompDB.py` | Generate editor database. |


When applying this update as a ZIP overlay, remove the old `install-files/probe/` and
`install-files/probe-onemath/` directories after moving any local edits you want to keep.
The installer now uses `install-files/BuildTest/`. Existing build directories can retain
their old probe caches without affecting the new layout.
