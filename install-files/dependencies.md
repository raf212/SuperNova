# SuperNova dependency reference

[Start here](../readme.md) · [Installer flags and checks](readme.md) · [Core builds](../core/readme.md) · [oneMath installation](../external/onemath.md)

Install the common tools, then add the prerequisites for the parts you plan to build.
The installer can build repository dependencies and fetch enabled headers. Install
system development packages, SDKs and drivers through their platform tools.

## Dependency paths

| Feature | Build-time dependencies | Runtime dependencies |
| --- | --- | --- |
| Native SuperNova | C++20 compiler and standard library, CMake. The Python installer uses Python 3.11+ and CMake 3.24+ with Ninja. | Threads, compiler runtime and libatomic or libnuma when selected by CMake. |
| SuperNova CLI | `external/UseCase` headers from the pinned submodule. | The native core and the selected device runtime. |
| AdaptiveCpp | Matching official LLVM and Clang development files, OpenMP, checkout-specific prerequisites and the chosen device SDK. | AdaptiveCpp runtime and device plugin, OpenMP for CPU, compatible driver and vendor runtime for GPU. |
| oneMath CPU | AdaptiveCpp and LP64 OpenBLAS development files. | oneMath dispatcher, OpenBLAS adapter and OpenBLAS shared library. |
| oneMath NVIDIA | AdaptiveCpp CUDA path and the same CUDA Toolkit with cuBLAS headers and shared libraries. | CUDA and cuBLAS runtime libraries plus the NVIDIA driver. |
| oneMath AMD | AdaptiveCpp HIP path, HIP development SDK and rocBLAS development files. | HIP runtime, rocBLAS runtime and a compatible AMD driver and GPU. |
| Python bindings | CPython headers and pybind11. | Matching CPython and the selected native dependencies. |
| C++ correctness tests | Boost.Test headers and CTest. | Same runtime dependencies as the selected core build. |
| Python integration | Python 3.11+, Torch 2.7+, NumPy 1.26+ and the separately built native extension. Editable packaging declares CMake 3.24+. | The same Python environment containing Torch, NumPy and `SuperNovaBind`. |

## Common tools

| Tool | Required for |
| --- | --- |
| Git | A checkout and its pinned submodules. |
| Python 3.11+ | Running the installer. Use the same 64-bit CPython for the installer and extension when building bindings. |
| CMake 3.24+ and Ninja | The automatic installer. CMake 3.31 is a useful starting point for older LLVM source releases. |
| GCC 12+ with matching libstdc++ | Default native compiler on Linux/WSL when available. |
| MSVC 19.30+ (Visual Studio 2022, v143 toolset or newer) | Default native compiler on Windows x64. Install the C++ workload and a Windows SDK. |
| C++20 compiler and standard library | Every toolchain must supply `std::atomic_ref`, atomic wait/notify, `std::atomic<std::shared_ptr<T>>` and wide atomics. CMake checks whether it also needs `libatomic`. |
| `libnuma` development files | Optional Linux NUMA support. CMake enables it when both the header and library are available. |

### Windows (x64)

Install [Visual Studio 2022 or newer, or the corresponding Build Tools](https://visualstudio.microsoft.com/downloads/) with **Desktop development with C++**, MSVC x64/x86 tools (v143 or newer), and a Windows 10/11 SDK. Install [Git](https://git-scm.com/downloads) and [Python](https://www.python.org/downloads/) or Conda. In PowerShell:

```powershell
winget install -e --id Kitware.CMake
winget install -e --id Ninja-build.Ninja
```

If the installer finds an older MSVC or cannot detect the toolchain, open the x64 Developer PowerShell or x64 Native Tools Command Prompt for the updated installation. Activate your Python environment, go to the SuperNova checkout, and run:

```powershell
python install-supernova.py --just-supernova --cxx cl.exe --fresh
```

### Linux / WSL (Ubuntu or Debian example)

```bash
sudo apt update
sudo apt install build-essential git cmake ninja-build python3 python3-venv
```
Only if you get any error mentioning ``gcc vesion mismatch`` then install any ``gcc version >= 12``
```bash
sudo apt install gcc-12 g++-12
```

If your distribution already supplies GCC 13 or newer, use its matching G++ package. If Python or CMake is older than the versions in the common tools table, use a newer supported package or a Conda environment. Some toolchains also need `libatomic`. The `libnuma-dev` package is optional.

From the checkout, run:

```bash
python install-supernova.py --just-supernova
```

Installing `g++-12` can leave `/usr/bin/c++` pointing to GCC 11. The native installer looks for the highest GCC 12 or newer on `PATH`, including versioned names such as `g++-12`. When it selects a different executable for an existing native Ninja build, it refreshes that build’s CMake cache. The `Compiler:` line shows the executable it selected.

If you previously exported `CXX` to pin GCC 11, run `unset CXX` before rerunning the plain command. To pin a compiler or use one outside `PATH`, pass its full path. Use `--fresh` when changing a pinned compiler in an existing build directory.

```bash
python install-supernova.py --just-supernova --cxx /usr/bin/g++-12 --fresh
```

When GCC 11 reports `std::atomic requires a trivially copyable type` for `std::shared_ptr`, switch to GCC 12 or newer with its matching libstdc++. The atomic shared pointer specialization is part of the standard library and is separate from `std::atomic_ref`.

### macOS

```bash
xcode-select --install
brew install git cmake ninja python
```

The second command assumes [Homebrew](https://brew.sh/) is installed. The selected Apple Clang or custom compiler and its standard library must pass the same C++20 atomic checks. AdaptiveCpp requires additional tools (see below).

### Optional Python environment

If you use Conda, create a dedicated environment first (one time):

```bash
conda create -n SuperNova python=3.12
conda activate SuperNova
```

Python 3.12 is an example; the installer needs 3.11 or newer. You can also use a normal Python virtual environment. A standard Python environment is sufficient for the native CPU CLI build.


If you prefer to install CMake or Ninja in your active Python environment:

```bash
python -m pip install 'cmake>=3.24' ninja
```

Use `python3` instead of `python` on Unix if that is the executable name. Use the same interpreter throughout, especially when building bindings.

## AdaptiveCpp prerequisites

AdaptiveCpp provides SYCL execution on different devices. Install the driver and development SDK for your hardware first; SuperNova does not install GPU drivers or vendor SDKs.

- **Linux/WSL:** install matching official LLVM/Clang development packages and OpenMP. The installer does not build LLVM from source. Example for LLVM 18 on a distro that provides it:
1. Try to install using apt it will fail in ubuntu 22.04 if so follow from step 2
  ```bash
  sudo apt install clang-18 llvm-18 llvm-18-dev libclang-18-dev libomp-18-dev lld-18 libboost-dev libboost-test-dev
  ```
``Warning: if step 1 succeeds Do not continue. ``<br>
``FOR- Ubuntu-22.04 or where direct package manager dosent provide LLVM``<br>

1. Install Prerequisits
```bash
sudo apt update
sudo apt install wget lsb-release software-properties-common gnupg ca-certificates
```
2. Select LLVM version change ``LLVM_VERSION=your_required_version``
```bash
LLVM_VERSION=18

wget -O /tmp/llvm.sh https://apt.llvm.org/llvm.sh
chmod +x /tmp/llvm.sh
sudo /tmp/llvm.sh "$LLVM_VERSION"
```
3. Install LLVM
```bash
sudo apt install \
    clang-${LLVM_VERSION} \
    llvm-${LLVM_VERSION} \
    llvm-${LLVM_VERSION}-dev \
    libclang-${LLVM_VERSION}-dev \
    libomp-${LLVM_VERSION}-dev \
    lld-${LLVM_VERSION} \
    libboost-dev \
    libboost-test-dev
```
4. Optionally verify
```bash
llvm-config-${LLVM_VERSION} --version
clang++-${LLVM_VERSION} --version
llvm-config-${LLVM_VERSION} --targets-built
llvm-config-${LLVM_VERSION} --cmakedir
```

- **Windows:** the automatic source build uses a bootstrap compiler and an integrated LLVM/AdaptiveCpp build. LLVM 20.1.8 is the default source tag when no checkout exists. if needed different LLVM version check [menual build](../docs-source/MenualBuild.md)

- **macOS:** use a compatible official LLVM and OpenMP for standalone AdaptiveCpp, or an integrated build for the generic JIT. Metal GPU support is conditional on hardware, OS and AdaptiveCpp revision.

For an AdaptiveCpp source build, also install the Boost development components required by its revision (Boost.Test for its own tests); this is separate from [SuperNova’s optional Boost.Test suite](../core/tests/readme.md). On Windows/macOS consult the upstream prerequisites.

The installer reads the supported LLVM range from the AdaptiveCpp checkout when the source declares it. The fallback is LLVM 15–21 and the Windows source-build minimum is LLVM 18. For LLVM 18 or newer the installer also requires a nonzero minor version. Use matching official LLVM and Clang releases, including development headers and libraries. Verify the exact SDK pairing in the [AdaptiveCpp installation guide](https://adaptivecpp.github.io/AdaptiveCpp/installing/).

### GPU SDK and driver matrix

These are the backends accepted by the current installer, not a guarantee of support on every GPU. See the [upstream requirements](https://adaptivecpp.github.io/AdaptiveCpp/installing/) for the exact AdaptiveCpp revision and compiler/SDK pairing.

| Backend | Where to try | Requirements / path selection |
| --- | --- | --- |
| `cuda` | Windows, Linux, WSL | NVIDIA driver, CUDA Toolkit, LLVM NVPTX. Optional `--cuda-root PATH`. |
| `hip` | Linux, supported native Windows setups | ROCm/HIP SDK, AMDGPU, supported driver and device bitcode; `--rocm-root PATH`. |
| `opencl` | Linux, supported Windows setups | OpenCL headers, loader, vendor ICD, SPIR-V translator and USM; `--prefix-path PATH` or explicit `OpenCL_INCLUDE_DIR` / `OpenCL_LIBRARY`. |
| `level-zero` | Linux | Level Zero loader/headers, Intel GPU driver, matching SPIR-V translator; use `--prefix-path`. |
| `vulkan` | Linux | Experimental, compatible Vulkan SDK/driver and SPIR-V tools. |
| `metal` | macOS | Experimental, supported Apple hardware/OS and metal-cpp headers; `--metal-include PATH`. |
| `auto` | Supported OS | Ask AdaptiveCpp to discover available SDKs/devices; respects existing visibility settings. |

Select OpenMP CPU execution with `--cpu-acpp`. Rebuilding with an explicit GPU backend disables other GPU backends detected in the selected source. The [installer reference](readme.md#adaptivecpp-options) documents backend flags and target selection.

Typical Toolkit locations are `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.3`, `/usr/local/cuda`, `/opt/rocm`, and the Windows `HIP_PATH` environment variable. For Intel use the SDK's actual headers and loader/library paths (there is no `--intel-root` flag); the runtime driver is a separate installation. Do not add NVIDIA driver stubs to `LD_LIBRARY_PATH`. WSL uses the Windows NVIDIA driver with a Linux CUDA Toolkit; see [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/).

## Feature-specific dependencies

| Feature | Package details and install steps |
| --- | --- |
| CLI | Initialize `external/UseCase`. See the [core profiles](../core/readme.md#choose-a-build-profile). |
| BLAS | Use the [oneMath guide](../external/onemath.md) for the exact adapter packages, platform status and build commands. |
| Bindings | Match CPython development headers and import libraries to the active interpreter. The optional source fetch pins pybind11 v3.0.1. See [binding prerequisites](../core/bindings/readme.md#prerequisites). |
| C++ tests | The test configuration uses the pinned Boost 1.88.0 source archive and shares the extracted headers across builds. See the [offline and online setup](../core/tests/readme.md#boost-headers). |
| PyTorch integration | Install the package prerequisites in the interpreter used by the extension. See [Python integration setup](../integrations/readme.md#1-prepare-the-environment). |
| VS Code | Install clangd or the Microsoft C/C++ extension on the host configuring your build. See [editor setup](../.vscode/readme.md). |

## Source revisions

```bash
git submodule update --init --recursive
git submodule status --recursive
```

The checked-out revisions and enabled CMake options govern the requirements for a new
build. To diagnose missing packages, follow the [installer check](readme.md#verify-an-installation)
and match the first error to the corresponding component guide.

- [GCC 12 libstdc++ feature support](https://gcc.gnu.org/onlinedocs/gcc-12.1.0/libstdc%2B%2B/manual/manual/status.html)
- [MSVC compiler and toolset versions](https://learn.microsoft.com/en-us/cpp/overview/compiler-versions)
- [AdaptiveCpp prerequisites and compatibility](https://adaptivecpp.github.io/AdaptiveCpp/installing/)
- [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)
- [AMD ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)
- [AMD ROCm on WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/wsl/wsl_compatibility.html)
- [Intel graphics compute runtime](https://github.com/intel/compute-runtime)
