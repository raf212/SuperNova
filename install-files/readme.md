# SuperNova installer

Extract the ZIP into the root of your existing SuperNova checkout, so it adds the installer and updates the matching CMake and documentation files. Run these commands from that checkout root. Use Python 3.11 or newer, CMake 3.24 or newer, Ninja, and the C++ tools for your platform. The installer uses the Python standard library. See [the manual build guide](../docs-source/MenualBuild.md) for prerequisite installation and troubleshooting.

## First build

```text
python install-supernova.py --just_supernova
```

This builds the CLI using native CPU support. It is a good first check on a machine without AdaptiveCpp. The CLI also needs the UseCase submodule, which the installer initializes when needed. The same Python command works in Windows, Linux, WSL, and macOS terminals.

| Platform | Default build folder | Run the CLI |
| --- | --- | --- |
| Windows PowerShell | `build-acpp-windows` | `.\build-acpp-windows\SuperNova.exe` |
| Linux or WSL | `build-acpp-linux` | `./build-acpp-linux/SuperNova` |
| macOS | `build-acpp-macos` | `./build-acpp-macos/SuperNova` |

The defaults apply to native and AdaptiveCpp builds. Use separate directory names when keeping different toolchains, device profiles, Python environments, or build configurations.

## Choose what to build

| Command | Behavior |
| --- | --- |
| `python install-supernova.py` or `python install-supernova.py --auto_any` | Build the CLI. Try a local or installed AdaptiveCpp package, probe its CPU and GPU, and continue with AdaptiveCpp CPU if only its CPU passes. If AdaptiveCpp CPU cannot be used, select the native CPU build. |
| `python install-supernova.py --just_supernova "x"` | Build only SuperNova in `x`, using native CPU by default. Add an existing `--acpp-prefix` or a CPU/GPU request to use an installed AdaptiveCpp. The spelling `--just_supenova` is also accepted. |
| `python install-supernova.py --auto_all` | Require a passing AdaptiveCpp CPU and at least one passing GPU, then build the CLI and install Python bindings. If none is installed, the installer tries building AdaptiveCpp from source. Use `--backend NAME` to require a particular GPU backend. |
| `python install-supernova.py --cpu_acpp` | Verify an AdaptiveCpp CPU kernel and build the CLI. The default compilation flow is `generic`. A prebuilt OpenMP-only AdaptiveCpp installation can use `--acpp-targets omp.library-only`. |
| `python install-supernova.py --gpu_acpp --backend cuda "gpu build"` | Require CUDA GPU execution and build the CLI in `gpu build`. Use `--check` first to check an existing toolchain and configure SuperNova. |
| `python install-supernova.py --python_bindings "python build"` | Build only `SuperNovaBind` and its position-independent core, then install it into the interpreter that launched the script. |
| `python install-supernova.py --python_bindings --with-cli` | Build and install bindings and build the CLI, using native CPU. |
| `python install-supernova.py --cpu_acpp --gpu_acpp --python_bindings` | Require both AdaptiveCpp CPU and a GPU, build the CLI, and install bindings. |
| `python install-supernova.py --custom_acpp="/path/to/acpp" --llvm-version 20 --python_bindings "sycl build"` | Use an explicit existing AdaptiveCpp prefix, require a CPU kernel, and build the CLI and bindings. Add `--gpu_acpp --backend cuda` to also require CUDA. |
| `python install-supernova.py --install-bindings-only "python build"` | Install and verify the already-built extension from that build directory. This step runs without CMake. Use the same Python environment that configured the build. |
| `python install-supernova.py --core-only "library build"` | Build the C++ library target. Useful when working without the UseCase submodule. |

Use the quoted form `--custom_acpp="A:/tools/AdaptiveCpp"` for a Windows path or `--custom_acpp="/opt/acpp"` on Linux. `--custom_acpp "PATH"` and `--custom_acpp:"PATH"` also work. A CMake package directory such as `.../lib/cmake/AdaptiveCpp` can be supplied for an existing install.

## Custom options

| Option | What it controls |
| --- | --- |
| Positional `"x"` | Directory for the build and its CMake cache. Relative paths start at the checkout root. Absolute paths and spaces work. |
| `--check` | Configure SuperNova and test any selected installed AdaptiveCpp. This compiles the small SYCL probe when applicable, without building AdaptiveCpp or the main targets. |
| `--jobs N`, `--config Release\|Debug\|RelWithDebInfo\|MinSizeRel` | Parallel build jobs and CMake build configuration. Defaults to at most four jobs and Release. LLVM bootstrap and dependencies use Release. |
| `--fresh` | Ask CMake to reset its cache for the selected build. Choose a new directory for unrelated toolchains or sources. |
| `--cxx PATH` | Choose a C++ compiler on PATH or by path. AdaptiveCpp generally needs the Clang it was built with. |
| `--acpp-prefix PATH`, `--custom_acpp PATH` | Select the existing AdaptiveCpp install. With `--rebuild-acpp`, `--acpp-prefix` is the installation destination. `--custom_acpp` selects an existing install and enables the CPU check. |
| `--acpp-version VERSION` | Require at least this AdaptiveCpp CMake package version, for example `25.10.0`. The checkout's package version file decides compatibility. |
| `--acpp-targets TARGETS` | Set `ACPP_TARGETS`, default `generic`. Quote values containing semicolons. Use a compilation flow supported by the installed package and requested devices. |
| `--backend NAME` | Require a GPU kernel on a backend. Repeat to require each listed backend. `auto` checks for any GPU and follows your existing visibility settings. |
| `--rebuild-acpp` | Build the pinned AdaptiveCpp source or an explicit checkout. With no GPU request, build its CPU profile. Without a custom prefix, install under `x/_deps/adaptivecpp-install`. |
| `--acpp-source PATH` | Choose an AdaptiveCpp source checkout when using `--rebuild-acpp`. |
| `--llvm-version N`, `--llvm-prefix PATH` | Select a matching LLVM/Clang major or prefix. On Windows source builds the prefix supplies the bootstrap tools. |
| `--llvm-source PATH`, `--llvm-tag llvmorg-X.Y.Z` | Use an existing LLVM monorepo checkout or select an official LLVM tag for the Windows source build. If the checkout is missing, the default tag is `llvmorg-20.1.8`. Existing checkouts are verified when a tag is given. |
| `--cuda-root PATH` | Select the CUDA SDK for a source build, or its runtime search path for an existing install (including `--check`). On reuse this does not recompile the CUDA backend or change the SDK baked into it. |
| `--rocm-root PATH`, `--metal-include PATH` | Locate the vendor SDK or metal-cpp headers with `--rebuild-acpp`. |
| `--require-package Package=Version` | Check an installed CMake package without enabling or linking it. For example, add `--require-package oneMath=0.10` to a `--check` run when preparing a oneMath build. |
| `--prefix-path PATH` | Add a dependency install prefix to CMake's search path. Repeat for multiple prefixes. |
| `--cmake-arg NAME=VALUE` | Set an extra SuperNova CMake cache variable, for example `--cmake-arg SUPERNOVA_ENABLE_NUMA=OFF`. Repeat as needed. |
| `--acpp-cmake-arg NAME=VALUE` | Set an extra AdaptiveCpp source-build CMake variable. Useful for SDK paths and backend-specific settings. |
| `--pybind11-source PATH`, `--fetch-pybind11` | Select a local pybind11 checkout or allow CMake to download the checkout's pinned pybind11. The installer also checks the active Python's installed pybind11. |
| `--stage-bindings` | Build and import-check the extension in the build directory while leaving Python's site-packages untouched. |
| `--module PATH` | Specify the extension file for `--install-bindings-only`. |
| `--no-intellisense`, `--no-submodules` | Skip editor database generation or recursive Git submodule initialization, respectively. |
| `--help` | Show the available options. |

| GPU backend | Where to try it | What to prepare |
| --- | --- | --- |
| `cuda` | Windows, Linux, WSL | NVIDIA driver, CUDA Toolkit, and AdaptiveCpp LLVM with NVPTX enabled. |
| `hip` | Linux, supported native Windows combinations | Supported ROCm/HIP toolkit and driver. For generic JIT, check the AdaptiveCpp revision's LLVM compatibility with ROCm. |
| `opencl` | Linux and supported Windows combinations | OpenCL SDK, matching ICD/driver, and device support for AdaptiveCpp's SPIR-V/USM flow. |
| `level-zero` | Linux when the AdaptiveCpp revision offers it | Level Zero loader and GPU driver, compatible SPIR-V translator. |
| `vulkan` | Linux with a supporting AdaptiveCpp revision | Experimental. Check SDK, driver and SPIR-V tooling requirements for that revision. |
| `metal` | macOS on supported Apple hardware | Experimental. Use a Metal-enabled AdaptiveCpp build and Apple's metal-cpp headers for source builds. |

A passing kernel confirms that AdaptiveCpp can dispatch on the selected device. It does not certify every SuperNova numerical kernel or the device's support for coherent CPU↔GPU atomics. For the snapshot's dedicated descriptor-bank test, run the built CLI with `--gpu-banks`.

### IntelliSense and clangd

```text
python install-files/IntelliSenseCompDB.py
python install-files/IntelliSenseCompDB.py "x"
python install-files/IntelliSenseCompDB.py "x" --no-activate
```

The editor command reads the same directory default and positional path as the installer. It reads CMake's real `compile_commands.json`, creates editor entries including the project's header-owned `.tpp` files, and writes under `.vscode`. By default it also refreshes `.vscode/compile_commands.json`. On Windows, MSVC commands require a Clang editor driver found through the selected AdaptiveCpp package, PATH, or `--clang PATH`.

## Updating the installer

| Component | Responsibility |
| --- | --- |
| Root `install-supernova.py` | Forward the command to the installer package. |
| `supernova_install/cli.py` | Parse presets, validate combinations, and run the selected stages. |
| `supernova_install/common.py` | Paths, subprocess and CMake invocation, cache checks, and build directory locks. |
| `supernova_install/toolchain.py` | Locate CMake and Ninja, activate Visual Studio, and check matching LLVM and Clang versions and development files. |
| `supernova_install/cuda_runtime.py` | Resolve the selected CUDA Toolkit and construct child-process search paths. |
| `supernova_install/adaptivecpp.py` and `windows_llvm.py` | Discover or build AdaptiveCpp and its SDK configuration. Bootstrap and link LLVM on Windows. |
| `probe/` | Build and run a small CPU or GPU SYCL kernel before the full build. |
| `require-packages.cmake` | Run optional versioned checks for installed CMake packages. |
| `adaptivecpp-launcher.cmake`, `windows-llvmPasses.cmake` | Handle quoting for older AdaptiveCpp launchers and the Windows static-LLVM link workaround without editing upstream source. |
| `supernova_install/project.py` | Map installer requests to the existing CMake targets and options. Add explicit SuperNova build options here if needed. |
| `supernova_install/bindings.py`, `windows_runtime.py` | Select the ABI-matched module, deploy runtime DLLs and plugins on Windows, install the extension, and verify imports. |
| `IntelliSenseCompDB.py` | Generate editor compile commands independently of building. |

Keep the dependency version requirements in `core/CMakeLists.txt` when adding oneMath or Boost.Test. Use versioned `find_package(... REQUIRED)` checks when the feature is enabled, with the appropriate imported targets and actionable errors. The Python installer already forwards dependency prefixes and feature options. That also gives future CI and wheel builds the same CMake checks.

For oneMath, pin a release and qualify the **specific BLAS backend** with the same SYCL toolchain and runtime that SuperNova uses. Start from [oneMath's AdaptiveCpp build instructions](https://uxlfoundation.github.io/oneMath/building_the_project_with_adaptivecpp.html) and the upstream platform matrix. For Boost.Test, register the future test targets with CTest in CMake. A typical integration uses `find_package(Boost <minimum> REQUIRED COMPONENTS unit_test_framework)` and `Boost::unit_test_framework`. This snapshot has no oneMath or Boost.Test targets. Use `--require-package` and `--prefix-path` to validate an installed package while preparing its integration.

For a future native wheel, use a build backend that drives CMake, such as scikit-build-core, and stage the `SuperNovaPython` component into the wheel. Have the backend configure the exact CPython, then build and stage the extension in its isolated build. A wheel job needs platform-specific runtime bundling, dependency and license review, and a clean-environment import test. The installer entry point can remain a source-checkout tool. Run `cmake --install x --config Release --component SuperNovaPython --prefix staging` today to stage the extension itself.

When changing a component, test at least the native CLI, bindings in a fresh environment, custom paths with spaces, missing dependency diagnostics, and an AdaptiveCpp device check. Run Windows and macOS jobs on their native runners.
