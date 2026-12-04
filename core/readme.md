# SuperNova C++ core

[Home](../readme.md) · [Installer arguments](../install-files/readme.md) · [Tests](tests/readme.md) · [Python bindings](bindings/readme.md)

The core is a C++20 library containing APC/Fabric storage, model metadata, GHGF and compute/runtime infrastructure. AdaptiveCpp is optional; native CPU builds require no SYCL toolchain. The CLI is a separate executable which currently runs the external DenseMutation test kit. It is not the Boost.Test executable.

## Contents

[Build profiles](#choose-a-build-profile) · [CMake targets](#cmake-targets-and-configuration) · [Direct native CMake](#native-cpu-using-cmake-directly)

## CMake layout

Configure the project with `cmake -S core` or run `install-supernova.py` from the repository root. [`core/CMakeLists.txt`](CMakeLists.txt) orders configuration, dependencies, and targets.

| To update | File |
| --- | --- |
| Public build switches and their defaults | [`cmake/ProjectOptions.cmake`](cmake/ProjectOptions.cmake) |
| Compiler minimums, C++ standard, and build configuration defaults | [`cmake/Toolchain.cmake`](cmake/Toolchain.cmake) |
| Package discovery and AdaptiveCpp target setup | [`cmake/Dependencies.cmake`](cmake/Dependencies.cmake) |
| Compiler frontend detection, warnings, optimization, and IPO | [`cmake/CompilePolicy.cmake`](cmake/CompilePolicy.cmake) |
| Source discovery, core library, and Python PIC variant | [`src/CoreTargets.cmake`](src/CoreTargets.cmake) |
| Optional native training target | [`src/Models/ModelIR/Runtime/DenseTraining.cmake`](src/Models/ModelIR/Runtime/DenseTraining.cmake) |
| Native executable and Python extension | [`cmake/Cli.cmake`](cmake/Cli.cmake) and [`bindings/CMakeLists.txt`](bindings/CMakeLists.txt) |
| Configure-time atomics probe and C++ correctness suites | [`install-files/BuildTest`](../install-files/BuildTest/readme.md) and [`tests/CMakeLists.txt`](tests/CMakeLists.txt) |

The core and CLI use included target files so their libraries, executables, and object files stay at the paths used by the installer and editor tooling. The Python binding and correctness suites use their existing CMake subdirectories. Their entry points are `SuperNovaBind` and `SuperNovaTests`. The convenience targets are `build_core` and `build_python_module`.

Files under `core/src/Models/ModelIR/Runtime/DenseTraining/` belong to the optional training library. When integrating the training blueprint, put the implementation there and add its Python binding sources to the bindings CMake file if needed. The feature depends on AdaptiveCpp and oneMath BLAS. This branch reports a configuration error if native training is enabled before the implementation sources are present.

## Choose a build profile

Install the [common prerequisites](../readme.md#1-install-the-prerequisites) first. All commands run from the repository root. Select a new folder when changing compilers or operating systems.

Use the [root quick start](../readme.md#3-your-first-build) for the native library and CLI. The [installer reference](../install-files/readme.md#primary-presets-and-target-selection) covers optional AdaptiveCpp fallback and target selection.

Add `--core-only` to an explicit device profile when you need only the library. Device flags are requirements for the installer probe, not permanent runtime device-selection flags. The default compilation flow is `generic`. A compatible OpenMP-only package may instead support `omp.library-only`.

The CLI is located in the chosen build folder as `SuperNova.exe` on Windows or `SuperNova` on Unix. For its CPU/GPU verification modes, see [tests](tests/readme.md#legacy-cli-and-gpu-checks). For extension builds, see [bindings](bindings/readme.md).

## Optional oneMath BLAS

Follow the [oneMath guide](../external/onemath.md) for vendor packages, installer profiles, manual CMake linkage and GEMM checks. The [core CMake options](#cmake-targets-and-configuration) list the feature toggle.

## AdaptiveCpp execution

See the [AdaptiveCpp guide](../external/AdaptiveCpp.md) for toolchain installation, backend selection, device checks and runtime diagnostics.

## Native CPU using CMake directly

In Windows use the x64 developer shell, then activate the intended Python environment if needed. In Linux or macOS use your normal terminal. Direct CMake builds choose the shell’s default compiler unless you pass `-DCMAKE_CXX_COMPILER=...`. On Linux/WSL, add `-DCMAKE_CXX_COMPILER=/usr/bin/g++-12` to the configure command if GCC 12 is installed alongside an older default.

```text
cmake -S core -B manual-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DSUPERNOVA_ENABLE_ADAPTIVECPP=OFF -DSUPERNOVA_BUILD_CLI=ON -DSUPERNOVA_BUILD_PYTHON=OFF
cmake --build manual-native --target SuperNova --parallel 4
```

| Argument | Meaning |
| --- | --- |
| `-S core` | CMake source directory containing `CMakeLists.txt`. |
| `-B manual-native` | Build folder, separate from source. |
| `-G Ninja` | Generate build instructions for Ninja. |
| `-D...=...` | Set a CMake option or path. |
| `--target SuperNova` | Build the CLI and its required library. |
| `--parallel 4` | Allow up to four build jobs. |

Run on Windows:

```powershell
& ".\manual-native\SuperNova.exe"
```

Run on Linux/WSL/macOS:

```bash
./manual-native/SuperNova
```

To build just the library, use another folder:

```text
cmake -S core -B manual-library -G Ninja -DCMAKE_BUILD_TYPE=Release -DSUPERNOVA_ENABLE_ADAPTIVECPP=OFF -DSUPERNOVA_BUILD_CLI=OFF -DSUPERNOVA_BUILD_PYTHON=OFF
cmake --build manual-library --target build_core --parallel 4
```

Optional native settings: `-DCMAKE_CXX_COMPILER=/path/to/compiler` on a new build, `-DSUPERNOVA_ENABLE_NUMA=OFF` to disable optional NUMA support, `-DSUPERNOVA_ENABLE_IPO=OFF` to disable interprocedural optimization, or `-DCMAKE_BUILD_TYPE=Debug` for debugging. Keep different compilers/configurations in different folders.

## CMake targets and configuration

| Target | Purpose |
| --- | --- |
| `atomiccim_core`, `SuperNova::Core` | Native static library and its CMake alias. |
| `build_core` | Convenience target for the library. |
| `SuperNova` | Optional CLI. |
| `atomiccim_core_pic`, `SuperNovaBind` | Optional PIC library and native extension; see [bindings](bindings/readme.md). |
| `SuperNovaTests` | Optional correctness executable; see [tests](tests/readme.md). |

| CMake option | Purpose / default in CMake |
| --- | --- |
| `SUPERNOVA_ENABLE_ADAPTIVECPP` | SYCL compilation, OFF. |
| `SUPERNOVA_ENABLE_ONEMATH` | Optional BLAS dispatcher linkage, OFF. |
| `SUPERNOVA_BUILD_CLI` | CLI, ON. |
| `SUPERNOVA_ENABLE_IPO` | Supported Release optimization, ON; installer normally disables it for AdaptiveCpp. |
| `SUPERNOVA_ENABLE_NUMA` | Optional libnuma when available, ON. |
| `SUPERNOVA_NATIVE_CPU` | CPU-native tuning, OFF. |
| `SUPERNOVA_MSVC_AVX2` | Explicit AVX2 for MSVC-style frontends, OFF. |
| `SUPERNOVA_FAST_FP` | Relaxed FP semantics, OFF. |
| `SUPERNOVA_WARNINGS_AS_ERRORS` | Treat warnings as errors, OFF. |

Use `cmake -LAH -N library-build` to inspect the cache. Pass core-specific options through `--cmake-arg NAME=VALUE` when using the installer. For direct AdaptiveCpp CMake builds, see [manual toolchain guide](../docs-source/MenualBuild.md#7-build-supernova-with-the-installed-adaptivecpp).
