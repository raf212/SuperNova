# AdaptiveCpp in SuperNova

[Home](../readme.md) · [Common prerequisites](../install-files/dependencies.md) · [Installer flags](../install-files/readme.md#adaptivecpp-options) · [oneMath](onemath.md) · [Device probes](../install-files/BuildTest/readme.md)

AdaptiveCpp supplies optional SYCL execution. The `generic` flow embeds device IR and compiles it for the selected device at runtime. A compatible OpenMP-only package can use `omp.library-only`. Requirements for the core itself are in the [core build guide](../core/readme.md).

## AdaptiveCpp prerequisites

AdaptiveCpp provides SYCL execution on different devices. Install the driver and development SDK for your hardware first; SuperNova does not install GPU drivers or vendor SDKs.

### Linux and WSL

Install matching official LLVM and Clang development packages and OpenMP. The installer uses the system LLVM on Linux. Try your distribution packages first.

```bash
sudo apt install clang-18 llvm-18 llvm-18-dev libclang-18-dev libomp-18-dev lld-18 libboost-dev libboost-test-dev
```

If your distribution lacks those packages, as on a stock Ubuntu 22.04 setup, use the official LLVM APT repository.

1. Install the repository setup tools.
```bash
sudo apt update
sudo apt install wget lsb-release software-properties-common gnupg ca-certificates
```
2. Choose a supported LLVM major and configure the LLVM APT repository.
```bash
LLVM_VERSION=18

wget -O /tmp/llvm.sh https://apt.llvm.org/llvm.sh
chmod +x /tmp/llvm.sh
sudo /tmp/llvm.sh "$LLVM_VERSION"
```
3. Install the matching development tools.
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
4. Confirm the compiler, LLVM targets and CMake package.
```bash
llvm-config-${LLVM_VERSION} --version
clang++-${LLVM_VERSION} --version
llvm-config-${LLVM_VERSION} --targets-built
llvm-config-${LLVM_VERSION} --cmakedir
```

### Windows x64

Use the [x64 MSVC toolchain](../install-files/dependencies.md#windows-x64). The Windows source build prepares a bootstrap compiler and then integrates AdaptiveCpp into LLVM. Allow disk space and RAM for both builds. To reproduce the compiler setup with CMake, see [the manual Windows build](#build-integrated-llvm-and-adaptivecpp-on-windows).

### macOS

 use a compatible official LLVM and OpenMP for standalone AdaptiveCpp, or an integrated build for the generic JIT. Metal GPU support is conditional on hardware, OS and AdaptiveCpp revision.

For an AdaptiveCpp source build, also install the Boost development components required by its revision (Boost.Test for its own tests); this is separate from [SuperNova’s optional Boost.Test suite](../core/tests/readme.md). On Windows/macOS consult the upstream prerequisites.

The installer reads the supported LLVM range from the AdaptiveCpp checkout when the source declares it. The fallback is LLVM 15–21 and the Windows source-build minimum is LLVM 18. For LLVM 18 or newer the installer also requires a nonzero minor version. Use matching official LLVM and Clang releases, including development headers and libraries. Verify the exact SDK pairing in the [AdaptiveCpp installation guide](https://adaptivecpp.github.io/AdaptiveCpp/installing/).

## GPU SDK and driver matrix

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

Select OpenMP CPU execution with `--cpu-acpp`. Rebuilding with an explicit GPU backend disables other GPU backends detected in the selected source. The [installer reference](../install-files/readme.md#adaptivecpp-options) documents backend flags and target selection.

Typical Toolkit locations are `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.3`, `/usr/local/cuda`, `/opt/rocm`, and the Windows `HIP_PATH` environment variable. For Intel use the SDK's actual headers and loader/library paths (there is no `--intel-root` flag); the runtime driver is a separate installation. Do not add NVIDIA driver stubs to `LD_LIBRARY_PATH`.

### Choose LLVM and Clang

On Linux and macOS, choose matching official LLVM and Clang development packages. On Windows the default missing-source checkout is `llvmorg-20.1.8`. Existing LLVM source is checked against your requested major/tag, not silently replaced. The Windows bootstrap is reused when valid; new managed bootstraps live in `external/llvm-bootstrap`, and existing integrated builds may still use their legacy bootstrap inside `_deps`. Use `--llvm-prefix` only with `--rebuild-acpp` on Windows to supply a suitable bootstrap, not to select the final installed compiler. Force a managed bootstrap refresh only with `--rebuild-acpp --rebuild-llvm-bootstrap` and no `--llvm-prefix`.

### CUDA Toolkit discovery

A source build with `--backend cuda` checks CUDA environment variables, `nvcc` on `PATH`, and standard install folders. On Windows it checks `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*` or the equivalent location under Program Files. On Linux/WSL it checks `/usr/local/cuda`, `/usr/local/cuda-*`, and the equivalent paths under `/opt`. It uses the newest complete Toolkit within the selected Clang's CUDA limit and warns if Clang marks that version as partially supported. The log shows the selected version and path. An explicit `--cuda-root PATH` checks only that Toolkit. If a CUDA source build cannot find a usable Toolkit, the error lists any candidates it rejected and what to install. With `--backend auto`, discovery can continue with other GPU backends.

In WSL, `nvidia-smi` reports driver capabilities. A working installation still needs the Linux CUDA developer Toolkit inside the WSL distribution. If `nvcc` is missing from your shell's `PATH`, try `/usr/local/cuda/bin/nvcc --version`. The installer can find that executable directly.

### SDK overrides and reuse

When reusing AdaptiveCpp, the installer prefers its recorded CUDA Toolkit or matching build cache. `--cuda-root` is accepted with an existing toolchain, including `--check`, and points to the Toolkit that supplies the package's compatible runtime. `--rocm-root` also applies to oneMath rocBLAS when reusing AdaptiveCpp. Metal overrides, `--acpp-source` and `--acpp-cmake-arg` require `--rebuild-acpp`.

## Build AdaptiveCpp and SuperNova

The following commands use examples of compatible toolchains and SDK locations, not universal guarantees. Explicit backend profiles require actual working devices. Use separate directories for CPU-only and GPU builds.

### AdaptiveCpp CPU from source

```bash
python3 install-supernova.py --rebuild-acpp --cpu-acpp --llvm-version 18 --jobs 8 cpu-build-linux
```

Install the LLVM 18 development packages first. For Windows use `python`, `--llvm-version 20` and `cpu-build-windows`; the installer prepares integrated LLVM. No GPU SDK is needed for this CPU profile.

### Windows CPU + CUDA source build

```powershell
python install-supernova.py `
    --rebuild-acpp `
    --cpu-acpp `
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
python install-supernova.py --cpu-acpp --backend cuda --jobs 18 "build-supernova-windows"
python install-supernova.py --fresh --cpu-acpp --backend cuda --jobs 18 "build-supernova-windows"
python install-supernova.py --check --cpu-acpp --backend cuda --jobs 18 "build-supernova-windows"
```

Use one command at a time. The first builds incrementally; the second resets the CMake configuration; the third checks dependencies and compiles only the small device probe if needed. `-acpp` is not a valid flag. If several AdaptiveCpp installations exist, use the explicit selection below.

```powershell
$acpp = "$PWD\build-supernova-windows\_deps\adaptivecpp-install"
$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"
python install-supernova.py --check --cpu-acpp --backend cuda --llvm-version 20 --acpp-prefix "$acpp" --cuda-root "$cuda" build-supernova-windows
```

Look for `SYCL cpu kernel passed` and `SYCL gpu kernel passed`. Remove `--check` to build. If using a new project folder, keep the original `$acpp` path. Add `--fresh` only if a CMake cache mismatch requires it. Do not use `--rebuild-acpp` for this task.

### Linux / WSL CPU + CUDA

```bash
python3 install-supernova.py \
    --rebuild-acpp --cpu-acpp --backend cuda \
    --llvm-version 18 --jobs 8 gpu-build-linux
```

Bash and Zsh use backslashes for command continuation. The installer also finds Toolkits under `/usr/local` when `nvcc` is absent from the shell's `PATH`. See [CUDA discovery](#cuda-toolkit-discovery) for the locations checked and how to select a specific version.

### AMD GPU with ROCm on Linux

```bash
python3 install-supernova.py --rebuild-acpp --cpu-acpp --backend hip --llvm-version 18 --rocm-root /opt/rocm --jobs 8 hip-build-linux
```

LLVM 18 here is an example; replace it with the major compatible with your ROCm version and AdaptiveCpp. If the build needs an explicit bitcode directory, add `--acpp-cmake-arg "ROCM_DEVICE_LIBS_PATH=/opt/rocm/amdgcn/bitcode"` after verifying the directory. On supported Windows HIP SDK combinations, use PowerShell `--rocm-root "$env:HIP_PATH"` (if set) and a compatible Windows LLVM tag/major. Follow the vendor's runtime DLL setup; the installer does not bundle arbitrary ROCm DLLs.

### Intel GPU via OpenCL or Level Zero

```bash
python3 install-supernova.py --rebuild-acpp --cpu-acpp --backend opencl --llvm-version 18 --jobs 8 opencl-build-linux
python3 install-supernova.py --rebuild-acpp --cpu-acpp --backend level-zero --llvm-version 18 --jobs 8 ze-build-linux
```

Choose one command. Install a compatible SPIR-V translator and the vendor driver/loader first. When the SDK is not found automatically, add `--prefix-path /actual/sdk/prefix`. For OpenCL, you can also add `--acpp-cmake-arg "OpenCL_INCLUDE_DIR=/actual/include" --acpp-cmake-arg "OpenCL_LIBRARY=/actual/lib/libOpenCL.so"` (use the real `.lib` on Windows). A prefix alone does not install drivers. Level Zero is a Linux installer option. Upstream support depends on the revision.

### macOS AdaptiveCpp

```bash
python3 install-supernova.py --cpu-acpp --acpp-prefix /actual/acpp/prefix mac-sycl-build
```

For a compatible standalone source build, use `--rebuild-acpp --cpu-acpp --llvm-prefix /actual/llvm/prefix` instead of the existing AdaptiveCpp prefix. If generic JIT fails, use the upstream integrated LLVM build (see [manual guide](#manual-adaptivecpp-builds)). For Metal, add `--backend metal` to the reuse command, or `--metal-include /actual/metal-cpp` to an appropriate source build. Hardware and OS support must be verified.

### Reuse a working installation on any supported OS

Supply the real installed prefix (not the source tree) using `--acpp-prefix PATH` together with the required device flags. Use `--check` before building to verify the selected toolchain. A separate SuperNova build directory can share that installed package. See [prefix and source semantics](../install-files/readme.md#3-important-options-explained).

If your existing package lacks a backend, requesting it does not repair the package automatically. Use `--rebuild-acpp` or choose another installed package. Use the [manual toolchain guide](#manual-adaptivecpp-builds) if you want to configure LLVM and AdaptiveCpp directly.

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

Use the `--check` examples above to compile/run the small SYCL probe for the requested devices. A successful kernel does not establish device-USM, coherent atomics or end-to-end DenseMutation correctness. Run the [legacy CLI GPU check](../core/tests/readme.md#legacy-cli-and-gpu-checks) for that additional validation.

| Symptom | First action |
| --- | --- |
| `GLIBCXX_3.4.32 not found` | Inspect `ldd` on the AdaptiveCpp compiler plugin; update the supported system runtime or rebuild for this distro. Never overwrite system libraries manually. |
| `-acpp-sscp` unknown | Check the earlier compiler-plugin load error first. |
| `nvidia-smi` sees GPU but AdaptiveCpp does not | Verify `nvcc --version`, SDK headers/device bitcode, CUDA plugin, NVPTX and visibility mask. |
| Windows error 126 | Inspect transitive DLLs with `dumpbin /DEPENDENTS` or `llvm-readobj --coff-imports`; check actual runtime paths. |
| `libkernel-sscp-ptx-full.bc` missing | Keep the complete installed JIT resources and tools; rerun the correct deployment. |
| Exit `3221226505` / `0xC0000409` | Windows fail-fast; enable `ACPP_DEBUG_LEVEL=3` and rerun the device probe. Not a unique diagnosis. |
| Atomic configure check fails | Check the selected C++20 standard library and the failed CMake probe. See the [compiler requirements and retry commands](../install-files/dependencies.md#common-tools). |
| GPU listed but test fails | Inspect kernel errors and USM capabilities; device enumeration alone is not sufficient. |

## Manual AdaptiveCpp builds

AdaptiveCpp's `generic` flow compiles device IR into the application, then creates device-specific kernels at runtime. You need the matching compiler, runtime, plugins and JIT resources, not just a driver.

The [SDK matrix](#gpu-sdk-and-driver-matrix) lists the supported profiles and prerequisites. The [official AdaptiveCpp build instructions](https://adaptivecpp.github.io/AdaptiveCpp/installing/) cover revision-specific SDK options.

An installed toolchain can go directly to [manual SuperNova configuration](../docs-source/MenualBuild.md#7-build-supernova-with-the-installed-adaptivecpp).

SDKs: [CUDA](https://developer.nvidia.com/cuda-downloads), [ROCm](https://rocm.docs.amd.com/), [Intel GPU runtime](https://github.com/intel/compute-runtime), [Level Zero](https://github.com/oneapi-src/level-zero), [metal-cpp](https://developer.apple.com/metal/cpp/). On WSL, follow [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/): install the Linux Toolkit in WSL, not a Linux display driver. The Windows host provides GPU driver support. Windows and Linux binaries are not interchangeable.

### Build AdaptiveCpp with system LLVM on Linux and WSL

Install the matching development packages from the [Linux and WSL prerequisites](#linux-and-wsl). Check the installed tools before configuring:

```bash
llvm-config-18 --version
clang++-18 --version
llvm-config-18 --targets-built
```

The following builds OpenMP + CUDA. For CPU only, set `WITH_CUDA_BACKEND=OFF`, remove the CUDA options and use separate build/install folders. For another GPU choose the options below instead. `CUDA_PATH` must be a real Toolkit prefix; do not use the driver's reported CUDA version as proof of Toolkit installation.

```bash
ROOT="$PWD"
LLVM="$(llvm-config-18 --prefix)"
ACPP="$ROOT/manual-tools/acpp-linux"
CUDA=/usr/local/cuda
nvcc --version
ls "$CUDA/nvvm/libdevice/libdevice.10.bc"

cmake -S external/AdaptiveCpp -B manual-tools/acpp-linux-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ACPP" \
    -DCMAKE_C_COMPILER="$LLVM/bin/clang" -DCMAKE_CXX_COMPILER="$LLVM/bin/clang++" \
    -DLLVM_DIR="$(llvm-config-18 --cmakedir)" -DClang_DIR="$LLVM/lib/cmake/clang" \
    -DCLANG_EXECUTABLE_PATH="$LLVM/bin/clang++" \
    -DACPP_COMPILER_FEATURE_PROFILE=full \
    -DWITH_CUDA_BACKEND=ON -DWITH_ROCM_BACKEND=OFF \
    -DWITH_OPENCL_BACKEND=OFF -DWITH_LEVEL_ZERO_BACKEND=OFF \
    -DCUDA_TOOLKIT_ROOT_DIR="$CUDA" -DCUDA_DEVICE_LIBS_PATH="$CUDA/nvvm/libdevice"
cmake --build manual-tools/acpp-linux-build --target install --parallel 8
```

If the revision provides Vulkan, set `-DWITH_VULKAN_BACKEND=OFF` as well for this specific profile. Ignore an unused optional OFF flag only after confirming it is not needed. Inspect the CMake output to verify the required backend really was enabled. You must run the install target; the build tree alone is not an installed package.

#### Other Linux GPU profiles

Use the same configure command with a new `-B` and `CMAKE_INSTALL_PREFIX`, remove the CUDA path arguments, change `WITH_CUDA_BACKEND` to `OFF`, and replace the relevant OFF flag with ON:

| Hardware | Additional arguments |
| --- | --- |
| AMD ROCm | `-DWITH_ROCM_BACKEND=ON -DROCM_PATH=/opt/rocm` (actual path); use `-DROCM_DEVICE_LIBS_PATH=/opt/rocm/amdgcn/bitcode` if required by the revision. |
| Intel OpenCL | `-DWITH_OPENCL_BACKEND=ON -DCMAKE_PREFIX_PATH=/actual/opencl/sdk`; or pass `-DOpenCL_INCLUDE_DIR=/actual/include -DOpenCL_LIBRARY=/actual/lib/libOpenCL.so`. |
| Intel Level Zero | `-DWITH_LEVEL_ZERO_BACKEND=ON -DCMAKE_PREFIX_PATH=/actual/level-zero/sdk`; install matching SPIR-V translator and loader first. |
| Vulkan | `-DWITH_VULKAN_BACKEND=ON` plus the compatible SDK/translator discovery options in the revision's upstream documentation. |

The `/actual/...` values are placeholders, not commands to run unchanged. For Intel, use the [upstream installation guide](https://adaptivecpp.github.io/AdaptiveCpp/installing/) sections for SPIR-V/OpenCL and Level Zero to locate translator and loader dependencies; merely installing oneAPI does not prove AdaptiveCpp can use the GPU. A CMake prefix adds a package search location; it does not install anything. On AMD, install the supported device libraries and verify `rocminfo` where available. Configure and install the modified profile, then use its installed prefix to [configure SuperNova](../docs-source/MenualBuild.md#7-build-supernova-with-the-installed-adaptivecpp).

### Build integrated LLVM and AdaptiveCpp on Windows

For the generic flow, build AdaptiveCpp into LLVM rather than assuming a standalone Clang plugin will work on Windows. The following two-stage build reproduces the important settings in this SuperNova snapshot. It requires significant disk space and RAM. Reuse an existing working integrated prefix whenever possible. Do not mix MSVC x86 and x64 tools.

Open **x64 Developer PowerShell for Visual Studio**. Check:

```powershell
Get-Command cl.exe, link.exe, mt.exe, cmake, ninja, git
$root = (Get-Location).Path
$llvm = "$root\external\llvm-project"
$src = "$root\external\AdaptiveCpp"
$bootstrap = "$root\manual-tools\llvm-bootstrap"
$acpp = "$root\manual-tools\acpp-windows"
$jobs = 6
```

If LLVM source is absent, download the release used in the current installer:

```powershell
if (-not (Test-Path "$llvm\llvm\CMakeLists.txt")) {
    git clone --depth 1 --branch llvmorg-20.1.8 https://github.com/llvm/llvm-project.git "$llvm"
}
```

If an LLVM checkout is already present, check `git -C "$llvm" describe --tags --exact-match` and select a matching release checkout instead of overwriting your source.

#### Stage A build the bootstrap Clang with MSVC

```powershell
cmake -S "$llvm\llvm" -B "$root\manual-tools\bootstrap-build" -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_INSTALL_PREFIX=$bootstrap" `
    -DCMAKE_C_COMPILER=cl.exe -DCMAKE_CXX_COMPILER=cl.exe `
    "-DLLVM_ENABLE_PROJECTS=clang;lld" -DLLVM_TARGETS_TO_BUILD=X86 `
    -DLLVM_PARALLEL_LINK_JOBS=2 -DLLVM_ENABLE_ASSERTIONS=OFF
cmake --build "$root\manual-tools\bootstrap-build" --target install --parallel $jobs
& "$bootstrap\bin\clang-cl.exe" --version
$env:Path = "$bootstrap\bin;$env:Path"
```

#### Stage B build the final integrated toolchain

This example uses CUDA 12.3 (replace with your compatible installed Toolkit). For CPU only remove the CUDA SDK arguments, set `WITH_CUDA_BACKEND=OFF` and use separate build/install paths. The `CMAKE_MT` setting is optional; if needed supply the actual SDK manifest tool path.

```powershell
$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"
$env:CUDA_PATH = $cuda
$env:Path = "$cuda\bin;$env:Path"
& "$cuda\bin\nvcc.exe" --version
Test-Path "$cuda\nvvm\libdevice\libdevice.10.bc"
$mt = (Get-Command mt.exe -ErrorAction Stop).Source
```

For older AdaptiveCpp revisions with unresolved LLVM Passes symbols, the snapshot's compatibility adjustment links `LLVMPasses` to the `AdaptiveCpp` target. You can reproduce it independently of `install-files` using this small CMake file in your manual tools directory:

```powershell
$passes = "$root\manual-tools\llvm-passes.cmake"
@'
function(link_acpp_passes)
    if(TARGET AdaptiveCpp AND TARGET LLVMPasses)
        cmake_policy(SET CMP0079 NEW)
        target_link_libraries(AdaptiveCpp PUBLIC LLVMPasses)
    endif()
endfunction()
if(WIN32 AND LLVM_ADAPTIVECPP_LINK_INTO_TOOLS)
    cmake_language(DEFER CALL link_acpp_passes)
endif()
'@ | Set-Content -Encoding ascii $passes
$compat = @()
if (-not (Select-String -Path "$src\CMakeLists.txt" -Pattern 'target_link_libraries(AdaptiveCpp PUBLIC LLVMPasses)' -SimpleMatch -Quiet)) {
    $compat = @("-DCMAKE_PROJECT_LLVM_INCLUDE=$passes")
}
```

Configure and install:

```powershell
cmake -S "$llvm\llvm" -B "$root\manual-tools\integrated-build" -G Ninja `
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$acpp" `
    "-DCMAKE_C_COMPILER=$bootstrap\bin\clang-cl.exe" `
    "-DCMAKE_CXX_COMPILER=$bootstrap\bin\clang-cl.exe" `
    "-DLLVM_ENABLE_PROJECTS=clang;lld;openmp" `
    "-DLLVM_TARGETS_TO_BUILD=X86;NVPTX;AMDGPU" `
    -DLLVM_PARALLEL_LINK_JOBS=2 -DLLVM_BUILD_LLVM_DYLIB=OFF -DLLVM_LINK_LLVM_DYLIB=OFF `
    -DLLVM_EXTERNAL_PROJECTS=AdaptiveCpp "-DLLVM_EXTERNAL_ADAPTIVECPP_SOURCE_DIR=$src" `
    -DLLVM_ADAPTIVECPP_LINK_INTO_TOOLS=ON -DACPP_COMPILER_FEATURE_PROFILE=full `
    -DWITH_CUDA_BACKEND=ON -DWITH_ROCM_BACKEND=OFF -DWITH_OPENCL_BACKEND=OFF `
    "-DCUDA_TOOLKIT_ROOT_DIR=$cuda" "-DCUDA_DEVICE_LIBS_PATH=$cuda\nvvm\libdevice" `
    "-DCMAKE_MT:FILEPATH=$mt" @compat
cmake --build "$root\manual-tools\integrated-build" --target install --parallel $jobs
```

Check the integrated prefix:

```powershell
$env:Path = "$acpp\bin;$acpp\bin\hipSYCL;$cuda\bin;$env:Path"
& "$acpp\bin\clang++.exe" --version
& "$acpp\bin\llvm-config.exe" --targets-built
Get-ChildItem "$acpp\bin\hipSYCL" -Filter "rt-backend-*.dll"
& "$acpp\bin\acpp-info.exe" -l
```

You should see NVPTX in LLVM targets and the CUDA plugin when building for NVIDIA. For AMD or Intel, use the respective HIP SDK or OpenCL development stack, change the corresponding backend flag to ON, disable CUDA if unused and supply the SDK paths from section 3 (on Windows use an OpenCL `.lib` import library). These profiles depend on the revision, driver and compiler combination; the Windows CUDA example is not a certification of every other backend. Level Zero is not part of this snapshot's Windows pipeline.

If `cmake --install <build> --config Release` is sufficient to restore installed artifacts, use it instead of rebuilding. Preserve the compiled bootstrap and integrated trees. Do not run a new source clone on each build.

### Build AdaptiveCpp on macOS

For native CPU, see the [direct CMake guide](../core/readme.md#native-cpu-using-cmake-directly). For AdaptiveCpp, install Xcode Command Line Tools, compatible LLVM/Clang and OpenMP, plus Boost if required by the revision. For example, with Homebrew and an available matching LLVM formula:

```bash
brew install llvm@20 libomp boost
LLVM="$(brew --prefix llvm@20)"
ACPP="$PWD/manual-tools/acpp-macos"
cmake -S external/AdaptiveCpp -B manual-tools/acpp-macos-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ACPP" \
    -DCMAKE_C_COMPILER="$LLVM/bin/clang" -DCMAKE_CXX_COMPILER="$LLVM/bin/clang++" \
    -DLLVM_DIR="$LLVM/lib/cmake/llvm" -DClang_DIR="$LLVM/lib/cmake/clang" \
    -DCLANG_EXECUTABLE_PATH="$LLVM/bin/clang++" -DACPP_COMPILER_FEATURE_PROFILE=full \
    -DCMAKE_PREFIX_PATH="$(brew --prefix libomp)" \
    -DWITH_CUDA_BACKEND=OFF -DWITH_ROCM_BACKEND=OFF -DWITH_OPENCL_BACKEND=OFF \
    -DWITH_LEVEL_ZERO_BACKEND=OFF -DWITH_METAL_BACKEND=OFF
cmake --build manual-tools/acpp-macos-build --target install --parallel 4
```

A standalone LLVM plugin may not support the generic JIT on your configuration. For a more reliable integrated build, follow the [upstream two-stage macOS instructions](https://adaptivecpp.github.io/AdaptiveCpp/installing/#using-a-2-stage-build-mac). Here is a direct example (Apple Silicon, LLVM 20.1.8; Intel Mac users change `AArch64` to `X86` for CPU only). Use a CMake version appropriate to this LLVM build, e.g. 3.31.x.

```bash
ROOT="$PWD"
ACPP="$ROOT/manual-tools/acpp-macos-integrated"
if [ ! -f external/llvm-project/llvm/CMakeLists.txt ]; then
    git clone --depth 1 --branch llvmorg-20.1.8 https://github.com/llvm/llvm-project.git external/llvm-project
fi
cmake -S external/llvm-project/llvm -B manual-tools/mac-llvm-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ACPP" \
    -DLLVM_TARGETS_TO_BUILD=AArch64 '-DLLVM_ENABLE_PROJECTS=clang;lld' \
    -DLLVM_ENABLE_RUNTIMES=compiler-rt -DLLVM_PARALLEL_LINK_JOBS=2 \
    -DLLVM_BUILD_LLVM_DYLIB=ON -DLLVM_LINK_LLVM_DYLIB=ON \
    -DCLANG_ENABLE_BOOTSTRAP=ON \
    '-DCLANG_BOOTSTRAP_PASSTHROUGH=CMAKE_INSTALL_PREFIX;LLVM_TARGETS_TO_BUILD;LLVM_PARALLEL_LINK_JOBS;LLVM_BUILD_LLVM_DYLIB;LLVM_LINK_LLVM_DYLIB' \
    '-DBOOTSTRAP_LLVM_ENABLE_PROJECTS=clang;lld;openmp' \
    -DBOOTSTRAP_LLVM_EXTERNAL_PROJECTS=AdaptiveCpp \
    -DBOOTSTRAP_LLVM_EXTERNAL_ADAPTIVECPP_SOURCE_DIR="$ROOT/external/AdaptiveCpp" \
    -DBOOTSTRAP_LLVM_ADAPTIVECPP_LINK_INTO_TOOLS=ON \
    -DBOOTSTRAP_WITH_OPENCL_BACKEND=OFF -DBOOTSTRAP_WITH_METAL_BACKEND=OFF
cmake --build manual-tools/mac-llvm-build --target stage2-install --parallel 4
```

For experimental Metal, follow [AdaptiveCpp's Metal requirements](https://adaptivecpp.github.io/AdaptiveCpp/install-metal/), currently tested upstream on Apple Silicon with macOS 26. Download metal-cpp, use `-DBOOTSTRAP_WITH_METAL_BACKEND=ON -DBOOTSTRAP_METAL_INCLUDE_DIR=/actual/metal-cpp` in the integrated command instead of the Metal OFF flag, or the equivalent options without `BOOTSTRAP_` in a standalone build. Use separate directories for the Metal profile. Confirm `Metal/Metal.hpp` exists. Do not assume other Apple hardware/OS combinations work. The installed integrated Clang is `$ACPP/bin/clang++`; for the standalone build use `$LLVM/bin/clang++`.


See the recorded [Windows](../docs-source/verified-os/windows-11/Windows-11.md) and [Ubuntu WSL](../docs-source/verified-os/ubuntu-22.04-wsl-x86_64/Ubuntu22.04.md) experiments for exact host configurations.
