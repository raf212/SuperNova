<p align="center">
  <img
    src="./docs-source/SuperNova.png"
    alt="SuperNova Logo"
    width="650"
  />
</p>


<h4 align="center"><i>
SuperNova is being designed as a model-agnostic, learning-rule-agnostic, structurally mutable computational library.Built upon a concurrently mutable directed acyclic graph (DAG) with CSR-like sparse computation, originally designed for Generalized Hierarchical Gaussian Filter's (GHGF).The ultimate objective is to unify PyTorch compatible dense modeling with fast memory local predictive coding, Bayesian inference, and continual structural learning through vendor agnostic heterogeneous device execution using AdaptiveCpp.
</i></h4>

The project is under development. You can build its native C++ core without a GPU or PyTorch. Some planned integrations are not yet implemented.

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

### Optional Python environment and packages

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

## 2. Download and check the tools

```bash
git clone --recurse-submodules https://github.com/raf212/SuperNova.git
cd SuperNova
git submodule update --init --recursive
python --version
cmake --version
ninja --version
```

Run all installer commands below from this repository root. If you received a source-only ZIP, apply it to a complete Git checkout; the CLI requires the `external/UseCase` submodule.

## 3. Your first build (no GPU needed)

```bash
python install-supernova.py --just_supernova
```

This builds the native CPU executable, without AdaptiveCpp. On Linux/macOS, `python3 install-supernova.py --just_supernova` is equivalent when `python3` is your active interpreter.

| OS | Run SuperNova in your terminal |
| --- | --- |
| Windows PowerShell | `& ".\build-acpp-windows\SuperNova.exe"` |
| Linux / WSL | `./build-acpp-linux/SuperNova` |
| macOS | `./build-acpp-macos/SuperNova` |

The folder name `build-acpp-*` is only a default name; it does not mean AdaptiveCpp was enabled. Add a folder name at the end of a command, e.g. `native-build`, to keep different builds separate.

## 4. Choose an installation mode

| Example (add after `python install-supernova.py`) | What it does |
| --- | --- |
| `--just_supernova native-build` | Native CPU CLI. Best first build. |
| `--auto_any auto-build` | Try installed AdaptiveCpp; fall back to native CPU if needed. Same as no options. |
| `--cpu_acpp cpu-build` | Require a working AdaptiveCpp CPU kernel. |
| `--gpu_acpp --backend cuda gpu-build` | Require a working NVIDIA GPU kernel. |
| `--cpu_acpp --gpu_acpp --backend cuda sycl-build` | Require both OpenMP CPU and CUDA GPU. |
| `--python_bindings bindings-build` | Build/install the native Python module (CPU by default). |
| `--auto_all full-build` | Require CPU + GPU AdaptiveCpp, CLI and Python bindings. |
| `--core-only library-build` | Build just the C++ library. |

`--check` tests an existing toolchain and configures the project without building the main targets. `--rebuild-acpp` builds AdaptiveCpp from source; on Windows this includes the integrated LLVM toolchain. Do not combine those two options. Explicit device modes may build AdaptiveCpp if no installed package is found. To force a different backend in an existing CPU-only installation, rebuild it or select another installation.

## 5. Prepare AdaptiveCpp (optional CPU/GPU support)

AdaptiveCpp provides SYCL execution on different devices. Install the driver and development SDK for your hardware first; SuperNova does not install GPU drivers or vendor SDKs.

- **Windows:** the automatic source build uses a bootstrap compiler and an integrated LLVM/AdaptiveCpp build. LLVM 20.1.8 is the default source tag when no checkout exists.
- **Linux/WSL:** install matching official LLVM/Clang development packages and OpenMP. The installer does not build LLVM from source. Example for LLVM 18 on a distro that provides it:

  ```bash
  sudo apt install clang-18 llvm-18 llvm-18-dev libclang-18-dev libomp-18-dev lld-18 libboost-dev libboost-test-dev
  ```

- **macOS:** use a compatible official LLVM and OpenMP for standalone AdaptiveCpp, or an integrated build for the generic JIT. Metal GPU support is conditional on hardware, OS and AdaptiveCpp revision.

For an AdaptiveCpp source build, also install the Boost development components required by its revision (Boost.Test for its own tests); this is separate from SuperNova’s future Boost.Test integration. On Windows/macOS consult the upstream prerequisites.

The installer checks the supported LLVM range against the AdaptiveCpp source; its fallback is 15–21 (18–21 for Windows source builds). Choose an official release, not an LLVM development snapshot. LLVM 18 on Linux and 20.1.8 on Windows are examples, not requirements for every GPU. Check the [AdaptiveCpp compatibility table](https://adaptivecpp.github.io/AdaptiveCpp/installing/) for your exact revision and SDK. Do not mix LLVM headers, libraries or Clang from different releases.

| Hardware / backend | Install first | SDK path example |
| --- | --- | --- |
| CPU / OpenMP | Matching LLVM + OpenMP | `--llvm-prefix /usr/lib/llvm-18` (Linux) |
| NVIDIA / `cuda` | [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads), driver, LLVM NVPTX | `--cuda-root "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.3"` or `--cuda-root /usr/local/cuda` |
| AMD / `hip` | [ROCm or Windows HIP SDK](https://rocm.docs.amd.com/), supported driver, compatible LLVM AMDGPU | `--rocm-root /opt/rocm` or `--rocm-root "$env:HIP_PATH"` (PowerShell, if set) |
| Intel / `opencl` | OpenCL headers/loader, vendor ICD/driver, compatible SPIR-V translator and USM | `--prefix-path /opt/opencl` (example SDK prefix) or `--acpp-cmake-arg "OpenCL_INCLUDE_DIR=..."` and `OpenCL_LIBRARY=...` |
| Intel / `level-zero` | [Level Zero loader/headers](https://github.com/oneapi-src/level-zero), [Intel GPU runtime](https://github.com/intel/compute-runtime), SPIR-V translator | `--prefix-path /opt/level-zero` (example; Linux installer only) |
| Apple / `metal` | Apple Silicon, supported macOS, Xcode, [metal-cpp](https://developer.apple.com/metal/cpp/), compatible AdaptiveCpp/LLVM | `--metal-include /path/to/metal-cpp` (contains `Metal/Metal.hpp`) |

Paths are examples: replace them with real installations. Vulkan is another experimental Linux option; see the installer reference. Installing a driver or SDK does not guarantee a working SYCL device. For WSL2 NVIDIA, install the Linux Toolkit **without a Linux NVIDIA driver**; the Windows driver supplies GPU access ([WSL instructions](https://docs.nvidia.com/cuda/wsl-user-guide/)). Do not reuse Windows binaries in WSL or binaries built for a different Linux distribution.

### Windows: first OpenMP + CUDA source build

This example uses CUDA 12.3 and LLVM 20.1.8. Change paths and versions to match your machine. `CMAKE_MT` is optional; only include the override when the Manifest Tool needs an explicit path.

```powershell
python install-supernova.py `
    --rebuild-acpp `
    --cpu_acpp `
    --gpu_acpp `
    --backend cuda `
    --jobs 18 `
    --llvm-version 20 `
    --cuda-root "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3" `
    --acpp-cmake-arg "CMAKE_MT:FILEPATH=C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\mt.exe" `
    "build-acpp-windows"
```

### Linux / WSL: first OpenMP + CUDA source build

```bash
python3 install-supernova.py \
    --rebuild-acpp --cpu_acpp --gpu_acpp --backend cuda \
    --jobs 8 --llvm-version 18 --cuda-root /usr/local/cuda \
    gpu-build-linux
```

| Part | Meaning |
| --- | --- |
| `--rebuild-acpp` | Configure, compile and install AdaptiveCpp before building SuperNova. |
| `--cpu_acpp --gpu_acpp` | Require both CPU and GPU kernel tests to pass. |
| `--backend cuda` | Select NVIDIA's CUDA backend. |
| `--jobs 18` | Allow up to 18 build jobs. Reduce to 4–8 if RAM is limited. |
| `--llvm-version 20` | Require LLVM major 20 (18 in the Linux example). |
| `--cuda-root` | Point to the installed Toolkit, not the GPU driver. |
| `--acpp-cmake-arg` | Send an extra setting to the AdaptiveCpp build; here it selects Microsoft's `mt.exe`. |
| Final folder name | Where to store the build and its dependencies. |

PowerShell uses a backtick for line continuation; Bash/Zsh use a backslash. Do not put spaces after these continuation characters. A single-line command works too.

### Reuse a working installation

For a normal incremental rebuild, a cache reset, or a configuration check, use one of these commands (Windows example; change the folder for Linux/macOS and use `python3` if needed):

```powershell
python install-supernova.py --cpu_acpp --gpu_acpp --backend cuda --jobs 18 "build-acpp-windows"
python install-supernova.py --fresh --cpu_acpp --gpu_acpp --backend cuda --jobs 18 "build-acpp-windows"
python install-supernova.py --check --cpu_acpp --gpu_acpp --backend cuda --jobs 18 "build-acpp-windows"
```

The first reuses the build, the second resets CMake's cache, and the third only checks and configures (it can compile a small device test). `-acpp` is not a supported flag. Use `--cpu_acpp` and/or `--gpu_acpp` instead.


After the first successful source build, omit `--rebuild-acpp`. For example, in Windows PowerShell:

```powershell
python install-supernova.py --check --cpu_acpp --gpu_acpp --backend cuda --llvm-version 20 --acpp-prefix ".\build-acpp-windows\_deps\adaptivecpp-install" --cuda-root "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3" build-acpp-windows
```

Remove `--check` to build the main targets. Keep `_deps` intact: it contains the installed compiler. If CMake reports a different compiler, use a separate project build directory or `--fresh` (cache reset, not a dependency rebuild). See the [installer reference](install-files/readme.md) for AMD, Intel, CPU and more examples.

Run `& ".\build-acpp-windows\SuperNova.exe" --gpu-banks` (Windows) or `./gpu-build-linux/SuperNova --gpu-banks` (Linux, adjust the path). A passing installer kernel is a smoke test, not proof of every GPU feature; a skipped GPU-bank test is not a pass.

## 6. Python integration (optional)

Activate your intended 64-bit CPython environment. On Linux install the matching Python development headers if they are missing. Then:
```bash
python -m pip install --upgrade pip
python -m pip install -e "./integrations[dev]"
python install-supernova.py --python_bindings bindings-build
```
The editable install brings in PyTorch, NumPy, CMake and development tools; it does **not** build the native extension. Select a PyTorch distribution suitable for your device if needed. Add `--with-cli` to build the executable alongside bindings.

## 7. More help

- [Installer command reference and troubleshooting](install-files/readme.md): all flags, common commands, reuse and editor configuration.
- [Full manual build](docs-source/MenualBuild.md): direct Git, CMake, compiler and shell commands without the Python installer.
- [AdaptiveCpp documentation](https://adaptivecpp.github.io/AdaptiveCpp/): backend and compiler compatibility.

The root Python entry point replaces the old OS-specific installation scripts. Use `python install-supernova.py --help` to see the available options.
