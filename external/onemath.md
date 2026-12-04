# Install oneMath BLAS for SuperNova

[Start here](../readme.md) · [AdaptiveCpp setup](AdaptiveCpp.md) · [Common tools](../install-files/dependencies.md) · [Installer options](../install-files/readme.md#onemath-blas-options) · [Dependency probes](../install-files/BuildTest/readme.md)

The installer uses the pinned `external/oneMath` source and the same AdaptiveCpp compiler and target flow as the core. It builds shared BLAS libraries using the dedicated OpenBLAS adapter for CPU, cuBLAS for CUDA and rocBLAS for HIP on Linux. OpenBLAS uses the LP64 integer interface. The earlier Netlib/ATLAS trial encountered a CBLAS linkage error. The automatic profile disables Netlib, MKL, generic BLAS, examples and oneMath's own functional tests.

## Compatibility record

| Environment | Status |
| --- | --- |
| Ubuntu 22.04 x86-64 under WSL2, Clang 18.1.8, AdaptiveCpp 25.10.0 with `generic`, OpenBLAS 0.3.20 pthread, CUDA Toolkit 12.1 and RTX 3080 | The supplied manual trial passed CPU OpenBLAS and GPU cuBLAS GEMM. |
| Debian 13 x86-64, Clang 19.1.7, OpenBLAS 0.3.29 pthread | The automated CPU build and GEMM passed. |
| Ubuntu 24.04 and 26.04, other Linux versions and architectures | The installer warns and attempts the build. Use an LLVM version and SDK supported by the selected AdaptiveCpp revision. |
| AMD Linux or WSL | rocBLAS configuration follows upstream. ROCm 6.4 and 7.x are candidates where the AMD OS, driver and GPU matrices permit them. Hardware execution needs validation. |
| Intel GPU | AdaptiveCpp OpenCL and Level Zero can run supported SYCL kernels. This oneMath profile has no Intel GPU BLAS adapter. Intel CPUs can use OpenBLAS. |
| macOS | OpenBLAS CPU build is experimental. Use a compatible AdaptiveCpp and LLVM toolchain. Metal BLAS is pending. |
| Native Windows | The manual OpenBLAS + cuBLAS build has recorded passing GEMM tests. The automatic path uses the same Windows adapter and needs native Windows validation. See the [Windows 11 record](../docs-source/verified-os/windows-11/Windows-11.md). |

The [dependency reference](../install-files/dependencies.md#source-revisions) records the repository's source revisions. Consult the [upstream oneMath AdaptiveCpp guide](https://uxlfoundation.github.io/oneMath/building_the_project_with_adaptivecpp.html) when changing them.

## Ubuntu and WSL setup

Complete the [common tool setup](../install-files/dependencies.md#common-tools) and [AdaptiveCpp prerequisites](AdaptiveCpp.md#adaptivecpp-prerequisites). On Ubuntu, install the OpenBLAS development package for CPU BLAS.

```bash
sudo apt update
sudo apt install libopenblas-pthread-dev
git submodule update --init --recursive
```

Choose an [matching LLVM/Clang toolchain](AdaptiveCpp.md#adaptivecpp-prerequisites) before running
the installer. In WSL, the NVIDIA driver runs on Windows and the Linux Toolkit goes inside
the WSL distribution. For the CUDA 12.1 trial, the Toolkit package is `cuda-toolkit-12-1`
from the configured NVIDIA repository. Check `nvcc --version` as well as `nvidia-smi`.
The latter reports driver capabilities. For AMD, use the matching ROCm development SDK and
`rocblas-dev` from AMD's repository. For macOS CPU try `brew install openblas` using a
working AdaptiveCpp package and compatible LLVM.

## Select a BLAS adapter

| Device profile | Selected adapter |
| --- | --- |
| No GPU requested | OpenBLAS |
| `--backend cuda` | cuBLAS |
| `--backend hip` | rocBLAS on Linux |
| GPU request plus `--cpu-acpp` | The GPU adapter plus OpenBLAS |
| `--backend auto` or `--gpu-acpp` | CUDA on Windows. CUDA and HIP on Linux, subject to the device probe. |
| OpenCL, Level Zero, Vulkan or Metal | No adapter for those GPU targets in this BLAS profile |

To name the adapters directly, repeat `--onemath-backend`. For CPU + CUDA use `--onemath-backend openblas --onemath-backend cublas`. With explicit device flags, the adapter list must cover all requested devices. See the [argument reference](../install-files/readme.md#onemath-blas-options) for combinations and overrides.

## Build and check with the installer

Run these commands from the repository root. For Windows, see the [Windows commands](#install-on-windows). For the first WSL build, use a checkout on the Linux filesystem. The two LLVM 18 examples below use the recorded Ubuntu toolchain. Substitute the installed compatible major for another setup.

```bash
# CPU only
python3 install-supernova.py --onemath --cpu-acpp --llvm-version 18 cpu-blas-build

# CPU and NVIDIA, using the Toolkit selected by AdaptiveCpp
python3 install-supernova.py --onemath --cpu-acpp --backend cuda --llvm-version 18 cuda-blas-build

# Reuse and run the probes without compiling SuperNova
python3 install-supernova.py --onemath --cpu-acpp --backend cuda --llvm-version 18 --check cuda-blas-build

# AMD example, with a compatible existing AdaptiveCpp package
python3 install-supernova.py --onemath --backend hip --rocm-root /opt/rocm \
    --acpp-prefix /path/to/adaptivecpp-install hip-blas-build
```

Look for a successful device kernel and `[ PASS ] oneMath GEMM` for each selected adapter. Keep the build directory and dependency prefixes when checking from a new shell. The installer check compiles and runs probes using an existing package. See [check semantics](../install-files/readme.md#verify-an-installation).

On macOS, after installing OpenBLAS and preparing a compatible AdaptiveCpp CPU package, try `python3 install-supernova.py --onemath --cpu-acpp --acpp-prefix /path/to/adaptivecpp-install mac-blas-build`.

Use `--rebuild-acpp` if the existing AdaptiveCpp package needs a different SDK or GPU
backend. Use `--rebuild-onemath` to rebuild BLAS from source. For bindings, add
`--python-bindings --stage-bindings` to build and verify without installing into CPython.

## Install on Windows

Requirements are Windows x64, CMake 3.25+, [MSVC x64 Build Tools and a Windows SDK](../install-files/dependencies.md#windows-x64), including `dumpbin.exe`, and the [integrated AdaptiveCpp toolchain](AdaptiveCpp.md#windows-x64). A CUDA profile also requires an NVIDIA driver and the CUDA Toolkit used by AdaptiveCpp. CUDA supplies cuBLAS. Install OpenBLAS separately for any profile that includes CPU math.

### Install OpenBLAS

Choose one provider. The Python installer discovers development files in an existing installation.

**Conda-forge.** Activate the environment you use to run SuperNova and install:

```powershell
conda install -c conda-forge openblas libopenblas
```

**vcpkg.** Use a bootstrapped vcpkg checkout in classic mode. From a directory without a vcpkg manifest, run:

```powershell
vcpkg install openblas:x64-windows
```

If PowerShell cannot find vcpkg, run the checkout's `vcpkg.exe` directly and set `VCPKG_ROOT` to the directory containing it. For the current shell, for example:

```powershell
$env:VCPKG_ROOT = 'C:\dev\vcpkg'
& "$env:VCPKG_ROOT\vcpkg.exe" install openblas:x64-windows
```

If you set a persistent user variable or update your user PATH, open a fresh terminal. See [vcpkg setup](https://learn.microsoft.com/en-us/vcpkg/get_started/get-started-vcpkg). Conda is optional for the vcpkg route.

### Build and verify on Windows

Run from the SuperNova root. Use separate build directories when trying different profiles or toolchains.

| Profile | Command |
| --- | --- |
| OpenBLAS CPU | `python install-supernova.py --onemath win-openblas` |
| cuBLAS GPU | `python install-supernova.py --onemath --gpu-acpp win-cublas` |
| OpenBLAS and cuBLAS | `python install-supernova.py --onemath --cpu-acpp --gpu-acpp` |
| Force a combined rebuild | `python install-supernova.py --rebuild-onemath --cpu-acpp --gpu-acpp` |
| Verify a combined build | `python install-supernova.py --onemath --cpu-acpp --gpu-acpp --check` |

If the requested build directory already contains AdaptiveCpp, the installer uses it. To share a separately installed toolchain, give its installed prefix with `--acpp-prefix`. A package with the wrong device backend needs a new toolchain or `--rebuild-acpp`. For CPU-only builds on a machine without CUDA, use a CPU-only AdaptiveCpp toolchain. Start with `--onemath --cpu-acpp` or the OpenBLAS-only row above. For CUDA-only math no OpenBLAS package is needed.

For the combined profile, look for both SYCL device passes and two `[ PASS ] oneMath GEMM` results. Check the selected OpenBLAS provider in the output. The Windows probe runs from a temporary directory containing only the selected application-local dependencies and the system DLL search paths. The NVIDIA driver and system C++ redistributable come from Windows.

### Windows discovery and overrides

The installer first honors an explicit `OPENBLAS_INCLUDE` and `OPENBLAS_LIBRARY` pair supplied with `--onemath-cmake-arg`, or `OPENBLAS_DIR` pointing to an installed OpenBLAS prefix. A `--prefix-path` that contains an OpenBLAS import library also selects that installation. For custom file paths, keep matching DLLs in the prefix's `bin` or in the import library directory. An unusable explicit selection produces an error.

Otherwise, the installer checks the active `CONDA_PREFIX/Library`, then the classic `installed/x64-windows` tree under `VCPKG_ROOT` or beside `vcpkg.exe` on PATH. The candidate needs both headers, a release `.lib` and matching DLLs. The installer checks the LP64 interface and runs a CBLAS multiply in a clean process before using the provider. If Conda fails these checks, vcpkg is tried. Use `OPENBLAS_DIR` for a manifest-mode or nonstandard vcpkg installation.

A managed package is rebuilt when its dependency identity changes, including when switching providers. `--check` and `--just-supernova` require a compatible existing package. To use an externally built package, select it with `--onemath-prefix` and keep the original OpenBLAS prefix and CUDA SDK available. With manual packages, choose the OpenBLAS provider used for the original link.

Runtime deployment includes the dispatcher, selected BLAS adapters and their matched DLL dependencies. The build record at `_deps/dependency-manifest.json` lists their original paths, hashes and verification results. Windows builds place these files next to the CLI, C++ tests or Python extension as applicable. Keep the AdaptiveCpp JIT resources together with the deployed DLLs. For manual CMake work or adapter changes, see the [Windows adapter guide](oneMath/supernova-windows/README.md).

## Custom paths and runtime loading

On Linux and macOS, use `--prefix-path` to point at a custom OpenBLAS prefix. For unusual layouts, pass
`--onemath-cmake-arg OPENBLAS_INCLUDE:PATH=/path/to/include` and
`--onemath-cmake-arg OPENBLAS_LIBRARY:FILEPATH=/path/to/libopenblas.so`. The preflight
compiles and runs a CBLAS call to check the integer ABI and library. Use
`--onemath-prefix` to reuse a oneMath package already built for the same AdaptiveCpp compiler,
target flow and adapters.

On the pinned oneMath revision, the installed package configuration can attempt DPC++
discovery. The core and GEMM probe both import the AdaptiveCpp export via
`onemath-package.cmake`. Installer-managed builds record loader paths in their shared
libraries and run GEMM without the installer setting the loader path. Keep the dependency
prefixes in place. If you supply an existing external package, it may need a loader
configuration provided by that package. Inspect it with `ldd` on Linux or `otool -L`
on macOS. CUDA driver stubs do not belong in runtime search paths. The generic CPU JIT
can emit a `LoopSplitterInlining` diagnostic for `cblas_sgemm`. Use the GEMM exit status
and printed values to verify that the call resolved and ran.

The build directory contains `_deps/onemath-build`, `_deps/onemath-install` and separate
CMake caches in `_deps/build-test/`. The `_deps/dependency-manifest.json` file records
the last successful math verification, with the selected paths, source identity, backend
profile and GEMM results. Existing dependency stages reuse the same AdaptiveCpp installation.

## Recorded installer verification

| Check | Result |
| --- | --- |
| Debian 13 x86-64, Clang 19.1.7, pinned AdaptiveCpp with `generic`, pinned oneMath and OpenBLAS 0.3.29 pthread | Both dependencies built from source. The device and rectangular GEMM probes passed with the mathematical probe running without `LD_LIBRARY_PATH`. |
| oneMath-enabled Linux CLI | The CPU DenseMutation runner passed all five checks. |
| Linux oneMath and Python | The staged `SuperNovaBind` extension imported from a separate process with the loader path cleared. |
| Reuse, cleanup and failure paths | `--fresh --check` reused the managed oneMath package. Switching the same build directory to native CPU removed oneMath from the core compiler commands. An explicit package passed, and missing packages and adapters produced dependency errors. |

See the [Ubuntu 22.04 record](../docs-source/verified-os/ubuntu-22.04-wsl-x86_64/Ubuntu22.04.md) for the supplied WSL experiments and the [Windows 11 record](../docs-source/verified-os/windows-11/Windows-11.md) for the manual Windows tests. AMD and macOS numerical execution still need validation.

On a fresh WSL checkout, validate the native core, CPU OpenBLAS and CPU plus CUDA profiles
in that order. Repeat the CUDA command with `--check` and confirm it reuses the package.
Run the executable and import the extension from a new shell. Keep the dependency manifest
with the build log and the output of `git submodule status --recursive`.

## Troubleshoot oneMath

| Symptom | What to check |
| --- | --- |
| No compatible installer-managed package in `--check` | Confirm the original build folder, compiler, SDK and backend flags. Run the same profile without `--check` to build a missing package, or supply an existing compatible `--onemath-prefix`. |
| OpenBLAS development files or CBLAS check fail | Install both headers and library from the same LP64 OpenBLAS package. Check the custom paths with the options above. |
| cuBLAS files are missing | In the Toolkit selected by AdaptiveCpp, look for `nvcc`, `cublas_v2.h` and the import/shared libraries (Windows `lib/x64/cublas.lib`, Linux `libcublas.so`). A working `nvidia-smi` verifies driver access. |
| HIP or rocBLAS CMake package is missing | Check that the matching HIP and rocBLAS development packages are installed under the SDK root selected by `--rocm-root`. |
| Export lacks the requested adapter | Check that the installed package was built for AdaptiveCpp and includes the requested shared adapters. Select that package or rerun the source build with the intended device flags. |
| GEMM fails or cannot load a library | Read the device name and first error, then inspect the installed adapter with `dumpbin /DEPENDENTS`, `ldd` or `otool -L`. Confirm the runtime comes from the SDK and package selected by the installer. Rerun the [GEMM probe](../install-files/BuildTest/readme.md) with the same device mask. |
| Ubuntu/macOS version warning | Continue to the actual compiler, package and GEMM checks. Use the [compatibility record](#compatibility-record) to distinguish a verified host from an experimental path. |

## Manual oneMath build on Linux

Use this route if you already installed AdaptiveCpp and want to inspect the CMake build. The example uses the Ubuntu pthread OpenBLAS package layout. Set the real compiler and installed AdaptiveCpp prefix before configuring. The CMake option names match the pinned fork.

```bash
ACPP="$PWD/build-supernova-linux/_deps/adaptivecpp-install"
CLANG="$(llvm-config-18 --bindir)/clang++"
MATH_BUILD="$PWD/manual-tools/onemath-build"
MATH_INSTALL="$PWD/manual-tools/onemath-install"
MULTIARCH="$(cc -print-multiarch)"
OPENBLAS_INCLUDE="/usr/include/$MULTIARCH/openblas-pthread"
OPENBLAS_LIBRARY="/usr/lib/$MULTIARCH/openblas-pthread/libopenblas.so"

cmake -S external/oneMath -B "$MATH_BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CLANG" \
    -DCMAKE_PREFIX_PATH="$ACPP" -DCMAKE_INSTALL_PREFIX="$MATH_INSTALL" \
    -DONEMATH_SYCL_IMPLEMENTATION=adaptivecpp -DACPP_TARGETS=generic \
    -DBUILD_SHARED_LIBS=ON -DTARGET_DOMAINS=blas \
    -DENABLE_OPENBLAS_BACKEND=ON -DENABLE_CUBLAS_BACKEND=OFF -DENABLE_ROCBLAS_BACKEND=OFF \
    -DENABLE_NETLIB_BACKEND=OFF -DENABLE_GENERIC_BLAS_BACKEND=OFF \
    -DENABLE_MKLCPU_BACKEND=OFF -DENABLE_MKLGPU_BACKEND=OFF \
    -DBUILD_FUNCTIONAL_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DOPENBLAS_INCLUDE="$OPENBLAS_INCLUDE" -DOPENBLAS_LIBRARY="$OPENBLAS_LIBRARY"
cmake --build "$MATH_BUILD" --parallel 8
cmake --install "$MATH_BUILD"
```

For the CPU + CUDA profile, use a CUDA-enabled AdaptiveCpp built with the same compiler. Use a separate build and install directory, set `ENABLE_CUBLAS_BACKEND=ON`, and add `-DCUDA_TOOLKIT_ROOT_DIR=/path/to/cuda` for the same Toolkit. Keep OpenBLAS enabled for the CPU adapter. If the loader needs help finding the manual package, use a shell scoped to this build and prepend the real library directories.

```bash
export LD_LIBRARY_PATH="$MATH_INSTALL/lib:$ACPP/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# For CUDA only, add the real Toolkit runtime directory.
# export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
```

CUDA driver stubs belong outside runtime search paths. Older source revisions may use CMake's legacy `FindCUDA` module. If CMake reports a CMP0146 error, check the [policy documentation](https://cmake.org/cmake/help/latest/policy/CMP0146.html) and try the documented build with CMake 3.31.

Validate the package through the installer. Use the same `ACPP`, `CLANG` and `MATH_INSTALL` values from above.

```bash
python3 install-supernova.py --onemath-prefix "$MATH_INSTALL" --acpp-prefix "$ACPP" \
    --cxx "$CLANG" --cpu-acpp --core-only --check manual-math-check
```

Add `--backend cuda` and the matching `--cuda-root` when verifying the CPU + CUDA package. See [the probe guide](../install-files/BuildTest/readme.md) to rerun a compiled probe.

### Link the installed package with direct CMake

Start with the [manual core configuration for AdaptiveCpp](../docs-source/MenualBuild.md#7-build-supernova-with-the-installed-adaptivecpp). Enable `SUPERNOVA_ENABLE_ONEMATH` along with `SUPERNOVA_ENABLE_ADAPTIVECPP`. Point `oneMath_DIR` at the installed directory containing `oneMathTargets.cmake`. Optionally set `SUPERNOVA_ONEMATH_BACKENDS` to a quoted CMake list such as `"openblas;cublas"` to require both exported adapters. The core and PIC core link the dispatcher privately. GEMM verification is a separate probe.

```bash
cmake -S core -B manual-onemath-core -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CLANG" \
    -DAdaptiveCpp_DIR="$ACPP/lib/cmake/AdaptiveCpp" -DACPP_TARGETS=generic \
    -DSUPERNOVA_ENABLE_ADAPTIVECPP=ON -DSUPERNOVA_ENABLE_ONEMATH=ON \
    -DSUPERNOVA_ENABLE_IPO=OFF -DSUPERNOVA_BUILD_CLI=OFF \
    -DoneMath_DIR="$MATH_INSTALL/lib/cmake/oneMath" -DSUPERNOVA_ONEMATH_BACKENDS=openblas
cmake --build manual-onemath-core --target build_core --parallel 8
```

Use the actual package directories if your layout uses `lib64` or a multiarch path.


On Windows, use the [manual AdaptiveCpp core configuration](../docs-source/MenualBuild.md#windows-powershell), then append `@mathArgs` to that CMake configure invocation.

```powershell
$mathArgs = @(
    '-DSUPERNOVA_ENABLE_ONEMATH=ON'
    "-DoneMath_DIR=$mathInstall\lib\cmake\oneMath"
    "-DSUPERNOVA_ADAPTIVECPP_PREFIX=$acpp"
    '-DSUPERNOVA_ONEMATH_BACKENDS=openblas;cublas'
)
```

Set `$mathInstall` to the installed package root and choose the backend list for that package. For direct builds, add the matching package and vendor DLL directories to the application environment. The installer normally handles this deployment.
