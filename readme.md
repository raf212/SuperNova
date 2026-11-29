<p align="center">
  <img src="./docs-source/SuperNova.png" alt="SuperNova Logo" width="650" />
</p>

# SuperNova

SuperNova is being designed as a **model-agnostic, learning-rule-agnostic, structurally mutable computational library**. Its foundation is a concurrently mutable directed acyclic graph (DAG) with CSR-like sparse computation, originally developed for Generalized Hierarchical Gaussian Filters (GHGF).

The long-term goal is to unify PyTorch-compatible dense modeling, fast backpropagation, memory-local predictive coding, Bayesian inference and continual structural learning through vendor-agnostic heterogeneous execution using AdaptiveCpp and optional numerical libraries. These are development objectives, not a claim that all learning systems or hybrid configurations are implemented today.

## Start here

The native C++20 core can be built without a GPU, AdaptiveCpp, Boost.Test or PyTorch. Begin with a native CPU build, then enable only the components you need.

## 1. Install the prerequisites

| Tool | Why you need it |
| --- | --- |
| Git | Download SuperNova and its submodules. |
| Python 3.11+ | Run the automatic installer. Conda or a virtual environment is recommended. |
| CMake 3.24+ | Configure the C++ build. CMake 3.31 is a useful starting point for older LLVM releases. |
| Ninja | Run the build. Required by the automatic installer. |
| C++20 compiler and standard library | Compile the C++ core, including atomic operations. |

Install the platform tools below **before** running the installer. Choose either the OS package manager or a Python/Conda package for Ninja and CMake; you do not need duplicate installations. The tools must be on your `PATH`.

### Windows (x64)

Install [Visual Studio or Build Tools](https://visualstudio.microsoft.com/downloads/) with **Desktop development with C++**, MSVC x64/x86 tools and a Windows 10/11 SDK. Install [Git](https://git-scm.com/downloads) and [Python](https://www.python.org/downloads/) or Conda. In PowerShell:

```powershell
winget install -e --id Kitware.CMake
winget install -e --id Ninja-build.Ninja
```

If MSVC is not detected automatically, open an x64 Developer PowerShell or x64 Native Tools Command Prompt and activate your Python environment again.

### Linux / WSL (Ubuntu or Debian example)

```bash
sudo apt update
sudo apt install build-essential git cmake ninja-build python3 python3-venv
```

Use a recent GCC or Clang and matching C++20 standard library. If your distro supplies Python or CMake older than the required versions, use a newer supported package or Conda environment. Some toolchains also need `libatomic`; `libnuma-dev` is optional. Other Linux distributions use equivalent packages.

### macOS

```bash
xcode-select --install
brew install git cmake ninja python
```

The second command assumes [Homebrew](https://brew.sh/) is installed. Apple Clang and its SDK are sufficient for a compatible native CPU build. AdaptiveCpp requires additional tools (see below).

### Optional Python environment

If you use Conda, create a dedicated environment first (one time):

```bash
conda create -n SuperNova python=3.12
conda activate SuperNova
```

Python 3.12 is an example; the installer needs 3.11 or newer. You can also use a normal Python virtual environment. Neither Conda nor PyTorch is required for a native CPU CLI build.


If you prefer to install CMake or Ninja in your active Python environment:

```bash
python -m pip install 'cmake>=3.24' ninja
```

Use `python3` instead of `python` on Unix if that is the executable name. Use the same interpreter throughout, especially when building bindings.

For accelerator builds, see the [additional AdaptiveCpp prerequisites](core/readme.md#adaptivecpp-prerequisites). Python extension prerequisites belong in the [bindings guide](core/bindings/readme.md).

## 2. Download and check the tools

```bash
git clone --recurse-submodules https://github.com/raf212/SuperNova.git
cd SuperNova
python --version
cmake --version
ninja --version
```

For an existing clone, run `git submodule update --init --recursive` when required. A source-only ZIP may omit external submodules; apply it to a complete checkout. All examples in this documentation run from the repository root unless stated otherwise. Use `python3` if that is your Python executable on Unix.

## 3. Your first build

Choose one command:

```bash
python install-supernova.py --core-only native-library
```

Builds the C++ library alone, the simplest way to verify the compiler. No executable is produced.

```bash
python install-supernova.py --just_supernova
```

Builds the native CPU CLI and core. The CLI needs the `external/UseCase` submodule and currently runs the DenseMutation demonstration/test runner.

| OS | Run the default CLI |
| --- | --- |
| Windows PowerShell | `& ".\build-supernova-windows\SuperNova.exe"` |
| Linux / WSL | `./build-supernova-linux/SuperNova` |
| macOS | `./build-supernova-macos/SuperNova` |

A custom build directory can be supplied at the end of an installer command. Keep different toolchains in separate directories.

## 4. Where to go next

| I want to… | Read |
| --- | --- |
| Understand every installer argument | [Installer reference](install-files/readme.md) |
| Build the C++ core, with or without GPU acceleration | [Core build guide](core/readme.md) |
| Install, run or write C++ tests | [C++ testing guide](core/tests/readme.md) |
| Fix VS Code, clangd or missing includes | [Editor guide](.vscode/readme.md) |
| Build or install the native Python extension | [Bindings guide](core/bindings/readme.md) |
| Use PyTorch with SuperNova | [Python integration guide](integrations/readme.md) |
| Build AdaptiveCpp and LLVM manually | [Advanced manual toolchain guide](docs-source/MenualBuild.md) |

## 5. Documentation convention

Each guide owns one subject. The root README is the entry point, not the complete manual. Keep command syntax in the installer reference, practical workflows in their component guides, and advanced manual toolchain commands in the manual guide. Update the owning guide whenever an argument, target, dependency or API changes; link to it from other documents instead of copying instructions.
