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
| [AdaptiveCpp](../external/AdaptiveCpp.md) | Matching official LLVM and Clang development files, OpenMP, checkout-specific prerequisites and the chosen device SDK. | AdaptiveCpp runtime and device plugin, OpenMP for CPU, compatible driver and vendor runtime for GPU. |
| [oneMath CPU](../external/onemath.md) | AdaptiveCpp and LP64 OpenBLAS development files. | oneMath dispatcher, OpenBLAS adapter and OpenBLAS shared library. |
| oneMath NVIDIA | AdaptiveCpp CUDA path and the same CUDA Toolkit with cuBLAS headers and shared libraries. | CUDA and cuBLAS runtime libraries plus the NVIDIA driver. |
| oneMath AMD | AdaptiveCpp HIP path, HIP development SDK and rocBLAS development files. | HIP runtime, rocBLAS runtime and a compatible AMD driver and GPU. |
| [Python bindings](../core/bindings/readme.md#prerequisites) | CPython headers and pybind11. | Matching CPython and the selected native dependencies. |
| [C++ correctness tests](../core/tests/readme.md#boost-headers) | Boost.Test headers and CTest. | Same runtime dependencies as the selected core build. |
| [Python integration](../integrations/readme.md#1-prepare-the-environment) | Python 3.11+, Torch 2.7+, NumPy 1.26+ and the separately built native extension. The optional developer extra declares CMake 3.25+ and Ninja. | The same Python environment containing Torch, NumPy and `SuperNovaBind`. |

## Common tools

| Tool | Required for |
| --- | --- |
| Git | A checkout and its pinned submodules. |
| Python 3.11+ | Running the installer. Use the same 64-bit CPython for the installer and extension when building bindings. |
| CMake 3.24+ and Ninja | The automatic installer. Windows oneMath requires CMake 3.25+. CMake 3.31 is a useful starting point for older LLVM source releases. |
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

Return to the [root quick start](../readme.md#3-your-first-build) when the common tools are installed.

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

The second command assumes [Homebrew](https://brew.sh/) is installed. The selected Apple Clang or custom compiler and its standard library must pass the same C++20 atomic checks. See the [AdaptiveCpp guide](../external/AdaptiveCpp.md) for its additional tools.

### Optional Python environment

If you use Conda, create a dedicated environment first (one time):

```bash
conda create -n SuperNova python=3.12
conda activate SuperNova
```

Python 3.12 is an example; the installer needs 3.11 or newer. You can also use a normal Python virtual environment. A standard Python environment is sufficient for the native CPU CLI build.


If you prefer to install CMake or Ninja in your active Python environment:

```bash
python -m pip install 'cmake>=3.25' ninja
```

Use `python3` instead of `python` on Unix if that is the executable name. Use the same interpreter throughout, especially when building bindings.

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
