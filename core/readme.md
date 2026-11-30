# SuperNova core — build and device guide

[Home](../readme.md) · [Installer arguments](../install-files/readme.md) · [Tests](tests/readme.md) · [Python bindings](bindings/readme.md)

The core is a C++20 library containing APC/Fabric storage, model metadata, GHGF and compute/runtime infrastructure. AdaptiveCpp is optional; native CPU builds require no SYCL toolchain. The CLI is a separate executable which currently runs the external DenseMutation test kit. It is not the Boost.Test executable.

## Contents

[Build profiles](#choose-a-build-profile) · [AdaptiveCpp prerequisites](#adaptivecpp-prerequisites) · [Backend matrix](#backend-matrix) · [Platform build commands](#build-adaptivecpp-and-supernova) · [Device diagnostics](#verify-and-troubleshoot-adaptivecpp) · [Direct CMake](#native-cpu-using-cmake-directly) · [CMake targets](#cmake-targets-and-configuration)

## Choose a build profile

Install the [common prerequisites](../readme.md#1-install-the-prerequisites) first. All commands run from the repository root. Select a new folder when changing compilers or operating systems.

| Profile | Installer command |
| --- | --- |
| Native library only | `python install-supernova.py --core-only library-build` |
| Native CLI | `python install-supernova.py --just_supernova native-build` |
| Try existing AdaptiveCpp with fallback | `python install-supernova.py --auto_any auto-build` |
| Require AdaptiveCpp CPU | `python install-supernova.py --cpu_acpp cpu-acpp-build` |
| Require AdaptiveCpp GPU | `python install-supernova.py --gpu_acpp gpu-acpp-build` |
| Require CPU and GPU | `python install-supernova.py --cpu_acpp --gpu_acpp sycl-build` |

Add `--core-only` to an explicit device profile when you need only the library. Device flags are requirements for the installer probe, not permanent runtime device-selection flags. The default compilation flow is `generic`. A compatible OpenMP-only package may instead support `omp.library-only`.

The CLI is located in the chosen build folder as `SuperNova.exe` on Windows or `SuperNova` on Unix. For its CPU/GPU verification modes, see [tests](tests/readme.md#legacy-cli-and-gpu-checks). For extension builds, see [bindings](bindings/readme.md).

## AdaptiveCpp prerequisites

AdaptiveCpp provides SYCL execution on different devices. Install the driver and development SDK for your hardware first; SuperNova does not install GPU drivers or vendor SDKs.

- **Windows:** the automatic source build uses a bootstrap compiler and an integrated LLVM/AdaptiveCpp build. LLVM 20.1.8 is the default source tag when no checkout exists.
- **Linux/WSL:** install matching official LLVM/Clang development packages and OpenMP. The installer does not build LLVM from source. Example for LLVM 18 on a distro that provides it:

  ```bash
  sudo apt install clang-18 llvm-18 llvm-18-dev libclang-18-dev libomp-18-dev lld-18 libboost-dev libboost-test-dev
  ```

- **macOS:** use a compatible official LLVM and OpenMP for standalone AdaptiveCpp, or an integrated build for the generic JIT. Metal GPU support is conditional on hardware, OS and AdaptiveCpp revision.

For an AdaptiveCpp source build, also install the Boost development components required by its revision (Boost.Test for its own tests); this is separate from [SuperNova’s optional Boost.Test suite](tests/readme.md). On Windows/macOS consult the upstream prerequisites.

The installer checks the supported LLVM range against the AdaptiveCpp source; its fallback is 15–21 (18–21 for Windows source builds). Choose an official release, not an LLVM development snapshot. LLVM 18 on Linux and 20.1.8 on Windows are examples, not requirements for every GPU. Check the [AdaptiveCpp compatibility table](https://adaptivecpp.github.io/AdaptiveCpp/installing/) for your exact revision and SDK. Do not mix LLVM headers, libraries or Clang from different releases.

## Backend matrix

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

OpenMP is the CPU backend; use `--cpu_acpp`, not `--backend omp`. Explicit GPU profiles turn off other detected GPU backend flags when rebuilding. `--backend auto` cannot be mixed with explicit names. For an OpenMP-only prebuilt package that lacks generic compiler support, try `--cpu_acpp --acpp-targets omp.library-only` if supported by that package.

Typical Toolkit locations are `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.3`, `/usr/local/cuda`, `/opt/rocm`, and the Windows `HIP_PATH` environment variable. For Intel use the SDK's actual headers and loader/library paths (there is no `--intel-root` flag); the runtime driver is a separate installation. Do not add NVIDIA driver stubs to `LD_LIBRARY_PATH`. WSL uses the Windows NVIDIA driver with a Linux CUDA Toolkit; see [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/).

## Build AdaptiveCpp and SuperNova

The following commands use examples of compatible toolchains and SDK locations, not universal guarantees. Explicit backend profiles require actual working devices. Use separate directories for CPU-only and GPU builds.

### AdaptiveCpp CPU from source

```bash
python3 install-supernova.py --rebuild-acpp --cpu_acpp --llvm-version 18 --jobs 8 cpu-build-linux
```

Install the LLVM 18 development packages first. For Windows use `python`, `--llvm-version 20` and `cpu-build-windows`; the installer prepares integrated LLVM. No GPU SDK is needed for this CPU profile.

### Windows CPU + CUDA source build

```powershell
python install-supernova.py `
    --rebuild-acpp `
    --cpu_acpp `
    --gpu_acpp `
    --backend cuda `
    --jobs 18 `
    --llvm-version 20 `
    "build-supernova-windows" `
    2>&1 | Tee-Object -FilePath ".\supernova-build.log"
```

The backticks continue PowerShell lines. `Tee-Object` saves a log while showing output. CUDA discovery includes the standard Windows Toolkit directory. To choose a particular SDK, add `--cuda-root "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"` with your actual path. If you need to select a manifest tool explicitly, use `--acpp-cmake-arg "CMAKE_MT:FILEPATH=C:/path/to/mt.exe"`. The first Windows build prepares an integrated LLVM compiler. Rerun incrementally if interrupted.

### Check and reuse an existing Windows toolchain

For an existing working toolchain in the default Windows folder, the short forms are:

```powershell
python install-supernova.py --cpu_acpp --gpu_acpp --backend cuda --jobs 18 "build-supernova-windows"
python install-supernova.py --fresh --cpu_acpp --gpu_acpp --backend cuda --jobs 18 "build-supernova-windows"
python install-supernova.py --check --cpu_acpp --gpu_acpp --backend cuda --jobs 18 "build-supernova-windows"
```

Use one command at a time. The first builds incrementally; the second resets the CMake configuration; the third checks dependencies and compiles only the small device probe if needed. `-acpp` is not a valid flag. If several AdaptiveCpp installations exist, use the explicit selection below.

```powershell
$acpp = "$PWD\build-supernova-windows\_deps\adaptivecpp-install"
$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"
python install-supernova.py --check --cpu_acpp --gpu_acpp --backend cuda --llvm-version 20 --acpp-prefix "$acpp" --cuda-root "$cuda" build-supernova-windows
```

Look for `SYCL cpu kernel passed` and `SYCL gpu kernel passed`. Remove `--check` to build. If using a new project folder, keep the original `$acpp` path. Add `--fresh` only if a CMake cache mismatch requires it. Do not use `--rebuild-acpp` for this task.

### Linux / WSL CPU + CUDA

```bash
python3 install-supernova.py \
    --rebuild-acpp --cpu_acpp --gpu_acpp --backend cuda \
    --llvm-version 18 --jobs 8 gpu-build-linux
```

Bash and Zsh use backslashes for command continuation. The installer also finds Toolkits under `/usr/local` when `nvcc` is absent from the shell's `PATH`. See [CUDA discovery](../install-files/readme.md#3-important-options-explained) for the locations checked and how to select a specific version.

### AMD GPU with ROCm on Linux

```bash
python3 install-supernova.py --rebuild-acpp --cpu_acpp --gpu_acpp --backend hip --llvm-version 18 --rocm-root /opt/rocm --jobs 8 hip-build-linux
```

LLVM 18 here is an example; replace it with the major compatible with your ROCm version and AdaptiveCpp. If the build needs an explicit bitcode directory, add `--acpp-cmake-arg "ROCM_DEVICE_LIBS_PATH=/opt/rocm/amdgcn/bitcode"` after verifying the directory. On supported Windows HIP SDK combinations, use PowerShell `--rocm-root "$env:HIP_PATH"` (if set) and a compatible Windows LLVM tag/major. Follow the vendor's runtime DLL setup; the installer does not bundle arbitrary ROCm DLLs.

### Intel GPU via OpenCL or Level Zero

```bash
python3 install-supernova.py --rebuild-acpp --cpu_acpp --gpu_acpp --backend opencl --llvm-version 18 --jobs 8 opencl-build-linux
python3 install-supernova.py --rebuild-acpp --cpu_acpp --gpu_acpp --backend level-zero --llvm-version 18 --jobs 8 ze-build-linux
```

Choose one command. Install a compatible SPIR-V translator and the vendor driver/loader first. When the SDK is not found automatically, add `--prefix-path /actual/sdk/prefix`. For OpenCL, you can also add `--acpp-cmake-arg "OpenCL_INCLUDE_DIR=/actual/include" --acpp-cmake-arg "OpenCL_LIBRARY=/actual/lib/libOpenCL.so"` (use the real `.lib` on Windows). A prefix alone does not install drivers. Level Zero is a Linux installer option. Upstream support depends on the revision.

### macOS AdaptiveCpp

```bash
python3 install-supernova.py --cpu_acpp --acpp-prefix /actual/acpp/prefix mac-sycl-build
```

For a compatible standalone source build, use `--rebuild-acpp --cpu_acpp --llvm-prefix /actual/llvm/prefix` instead of the existing AdaptiveCpp prefix. If generic JIT fails, use the upstream integrated LLVM build (see [manual guide](../docs-source/MenualBuild.md)). For Metal, add `--gpu_acpp --backend metal` to the reuse command, or `--metal-include /actual/metal-cpp` to an appropriate source build. Hardware and OS support must be verified.

### Reuse a working installation on any supported OS

Supply the real installed prefix (not the source tree) using `--acpp-prefix PATH` together with the required device flags. Use `--check` before building to verify the selected toolchain. A separate SuperNova build directory can share that installed package. See [prefix and source semantics](../install-files/readme.md#3-important-options-explained).

If your existing package lacks a backend, requesting it does not repair the package automatically. Use `--rebuild-acpp` or choose another installed package. Use the [manual toolchain guide](../docs-source/MenualBuild.md) if you want to configure LLVM and AdaptiveCpp directly.

## Verify and troubleshoot AdaptiveCpp

On Windows, the automatic installer deploys runtime DLLs/plugins, the selected CUDA runtime DLL, generic JIT bitcode and LLVM tools. It tracks ownership/checksums; the Windows device probe uses a temporary deployment and fresh cache. CUDA checks use a restricted PATH to validate deployment. Keep the complete installed toolchain and matching SDK. Other vendor runtimes may need separate setup.

### Inspect installed devices and runtime plugins

AdaptiveCpp provides `acpp-info`, a small executable that lists the runtime backends and devices available on your machine. You do not need to rebuild SuperNova to use it. Run the following commands from the repository root after activating your Python environment.

The examples use the default build folders. If you used a custom folder such as `gpu-build-linux`, change the path accordingly. If you used `--acpp-prefix` or reused an older installation, use that actual AdaptiveCpp installation prefix instead. The installer prints the selected AdaptiveCpp package path during configuration. A native CPU-only build does not require AdaptiveCpp.

#### Windows (PowerShell)

First, select the installed AdaptiveCpp toolchain:

```powershell
$acpp = "$PWD\build-supernova-windows\_deps\adaptivecpp-install"
$env:Path = "$acpp\bin;$env:Path"
```

If your CUDA backend needs the SDK on PATH, also add the `bin` directory of the Toolkit used to build AdaptiveCpp. Replace the example version with your installed version:

```powershell
$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"
$env:Path = "$cuda\bin;$env:Path"
```

List all available devices, then display their detailed capabilities:

```powershell
Remove-Item Env:ACPP_VISIBILITY_MASK -ErrorAction SilentlyContinue
& "$acpp\bin\acpp-info.exe" -l
& "$acpp\bin\acpp-info.exe"
```

List the installed binaries, runtime backend DLLs and LLVM compilation targets:

```powershell
Get-ChildItem "$acpp\bin" -File | Select-Object Name, Length
Get-ChildItem "$acpp\bin\hipSYCL" -Filter "*rt-backend*.dll"
& "$acpp\bin\llvm-config.exe" --targets-built
& "$acpp\bin\clang++.exe" --version
```

The last two commands assume the installed package includes integrated LLVM. For more detailed backend-loading diagnostics:

```powershell
$env:ACPP_DEBUG_LEVEL = "4"
& "$acpp\bin\acpp-info.exe" -l
Remove-Item Env:ACPP_DEBUG_LEVEL -ErrorAction SilentlyContinue
```

#### Linux / WSL (Bash)

Select the installed AdaptiveCpp toolchain and make its runtime libraries available in the current terminal:

```bash
acpp="$PWD/build-supernova-linux/_deps/adaptivecpp-install"
export PATH="$acpp/bin:$PATH"
export LD_LIBRARY_PATH="$acpp/lib:$acpp/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

If necessary, add the library directory of the matching vendor SDK to `LD_LIBRARY_PATH`. For CUDA this is commonly `/usr/local/cuda/lib64`. Never add the CUDA driver `stubs` directory to the runtime library path.

List all available devices and their detailed capabilities:

```bash
unset ACPP_VISIBILITY_MASK
"$acpp/bin/acpp-info" -l
"$acpp/bin/acpp-info"
```

List installed binaries, backend libraries and compiler information:

```bash
ls -lh "$acpp/bin"
find "$acpp" -name '*rt-backend*'
"$acpp/bin/acpp" --acpp-version
llvm-config-18 --version
llvm-config-18 --targets-built
```

LLVM 18 is an example. Use the LLVM version selected when building AdaptiveCpp. Linux normally uses system LLVM, so `llvm-config` may not be present inside the AdaptiveCpp installation prefix.

For detailed backend-loading diagnostics:

```bash
ACPP_DEBUG_LEVEL=4 "$acpp/bin/acpp-info" -l
```

#### Check a specific backend

A visibility mask restricts which backends AdaptiveCpp exposes to the application. This is useful when several backends are installed or when diagnosing GPU discovery.

| Backend | Visibility mask |
| --- | --- |
| OpenMP (CPU) | `omp` |
| CUDA (NVIDIA GPU) | `cuda` |
| HIP (AMD GPU) | `hip` |
| OpenCL | `ocl` |
| Level Zero | `ze` |
| Vulkan | `vk` |
| Metal | `metal` |

These names depend on the installed AdaptiveCpp revision and backend support. The host backend may remain visible when an accelerator backend is selected. Setting a mask does not install or enable a missing backend.

Windows example (CUDA):

```powershell
$env:ACPP_VISIBILITY_MASK = "cuda"
& "$acpp\bin\acpp-info.exe" -l
Remove-Item Env:ACPP_VISIBILITY_MASK -ErrorAction SilentlyContinue
```

Linux / WSL example (CUDA):

```bash
ACPP_VISIBILITY_MASK=cuda "$acpp/bin/acpp-info" -l
```

Replace `cuda` with `omp` to isolate CPU execution. The Bash example sets the mask for that command only.

#### Understand the results

A working CPU + CUDA installation should list both an AdaptiveCpp OpenMP host device and an NVIDIA GPU. For example, an RTX 3080 system may show:

```text
=================Backend information===================
Loaded backend 0: OpenMP
  Found device: AdaptiveCpp OpenMP host device
Loaded backend 1: CUDA
  Found device: NVIDIA GeForce RTX 3080
```

This is an illustrative listing; backend numbering, device names and output format can vary.

| What you see | What it means |
| --- | --- |
| Only OpenMP | Only the host backend is visible. Check installed GPU plugins, visibility masks and runtime dependencies. |
| CUDA plugin missing | AdaptiveCpp was not installed with that runtime backend, or its installation is incomplete. |
| CUDA plugin exists but no NVIDIA GPU appears | Check plugin loading, driver, runtime libraries and visibility settings. |
| `NVPTX` in LLVM targets | LLVM can generate NVIDIA device code; this alone does not prove that the CUDA runtime backend is installed. |
| GPU appears in `acpp-info` | AdaptiveCpp can discover the device, but actual kernel execution still needs to be tested. |

For NVIDIA devices, `nvidia-smi` checks driver-level GPU detection and `nvcc --version` checks the CUDA Toolkit compiler. The CUDA version shown by `nvidia-smi` is not the installed Toolkit version.

### Check real execution

Use the `--check` examples above to compile/run the small SYCL probe for the requested devices. A successful kernel does not establish device-USM, coherent atomics or end-to-end DenseMutation correctness. Run the [legacy CLI GPU check](tests/readme.md#legacy-cli-and-gpu-checks) for that additional validation.

| Symptom | First action |
| --- | --- |
| `GLIBCXX_3.4.32 not found` | Inspect `ldd` on the AdaptiveCpp compiler plugin; update the supported system runtime or rebuild for this distro. Never overwrite system libraries manually. |
| `-acpp-sscp` unknown | Check the earlier compiler-plugin load error first. |
| `nvidia-smi` sees GPU but AdaptiveCpp does not | Verify `nvcc --version`, SDK headers/device bitcode, CUDA plugin, NVPTX and visibility mask. |
| Windows error 126 | Inspect transitive DLLs with `dumpbin /DEPENDENTS` or `llvm-readobj --coff-imports`; check actual runtime paths. |
| `libkernel-sscp-ptx-full.bc` missing | Keep the complete installed JIT resources and tools; rerun the correct deployment. |
| Exit `3221226505` / `0xC0000409` | Windows fail-fast; enable `ACPP_DEBUG_LEVEL=3` and rerun the device probe. Not a unique diagnosis. |
| Atomic configure check fails | Verify the C++20 standard library and, on Linux, `libatomic` when required. |
| GPU listed but test fails | Inspect kernel errors and USM capabilities; device enumeration alone is not sufficient. |

## Native CPU using CMake directly

In Windows use the x64 developer shell, then activate the intended Python environment if needed. In Linux or macOS use your normal terminal.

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
| `SUPERNOVA_BUILD_CLI` | CLI, ON. |
| `SUPERNOVA_ENABLE_IPO` | Supported Release optimization, ON; installer normally disables it for AdaptiveCpp. |
| `SUPERNOVA_ENABLE_NUMA` | Optional libnuma when available, ON. |
| `SUPERNOVA_NATIVE_CPU` | CPU-native tuning, OFF. |
| `SUPERNOVA_MSVC_AVX2` | Explicit AVX2 for MSVC-style frontends, OFF. |
| `SUPERNOVA_FAST_FP` | Relaxed FP semantics, OFF. |
| `SUPERNOVA_WARNINGS_AS_ERRORS` | Treat warnings as errors, OFF. |

Use `cmake -LAH -N library-build` to inspect the cache. Pass core-specific options through `--cmake-arg NAME=VALUE` when using the installer. For direct AdaptiveCpp CMake builds, see [manual toolchain guide](../docs-source/MenualBuild.md#7-build-supernova-with-the-installed-adaptivecpp). For future oneMath integration, consult [oneMath with AdaptiveCpp](https://uxlfoundation.github.io/oneMath/building_the_project_with_adaptivecpp.html); oneMath is not integrated into the current CMake targets.
