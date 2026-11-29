# SuperNova: manual build guide

This guide builds SuperNova directly with Git, CMake and Ninja. You do not need to run `install-supernova.py` or any Python script in `install-files/`. Python is still needed by AdaptiveCpp's compiler driver and for Python bindings. The existing `core/CMakeLists.txt` may automatically include its optional launcher compatibility helper; keep the repository files in place.

Start with the native CPU build. If you want SYCL CPU/GPU execution, follow the AdaptiveCpp section for your OS, then build SuperNova against that installation. Python bindings are optional.

## 1. Prepare your machine

| Platform | Required tools |
| --- | --- |
| Windows x64 | Git, CMake, Ninja, Visual Studio / Build Tools with Desktop development with C++, MSVC x64 and Windows SDK. Use an x64 Developer PowerShell. |
| Linux / WSL | Git, CMake, Ninja, recent GCC or Clang with C++20 standard library, development tools. |
| macOS | Git, CMake, Ninja, Xcode Command Line Tools (Apple Clang). |
| AdaptiveCpp | In addition, Python 3, compatible LLVM/Clang, OpenMP and any development SDK required by the backend. Check the pinned revision's requirements. |
| Python bindings | 64-bit CPython 3.11+, matching development headers/libraries and compatible pybind11. |

Use CMake 3.24+ for these commands (the native core declares 3.14, but dependencies can need newer versions). CMake 3.31 is a useful starting point for older LLVM builds. Ninja can be installed through the OS, pip or Conda. It must be on PATH. See the [root README](../readme.md#1-install-the-prerequisites) for installation commands. The C++ standard library must support `std::atomic_ref` and atomic wait/notify; on Linux, wide atomic operations may require `libatomic`.

```bash
git clone --recurse-submodules https://github.com/raf212/SuperNova.git
cd SuperNova
git submodule update --init --recursive
cmake --version
ninja --version
```

The CLI uses `external/UseCase`; building the core library or Python bindings alone does not require those CLI test headers. A source-only ZIP is not a replacement for the Git checkout. Run every command from the repository root unless stated otherwise.

**Shell syntax:** PowerShell continues lines with a backtick; Bash/Zsh use `\`. Do not leave spaces after those characters. Quotes around paths with spaces are required. When a command fails, stop and fix it before moving on.

## 2. Native CPU build (all three OSes)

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

## 3. Choose an AdaptiveCpp toolchain (optional)

AdaptiveCpp's `generic` flow compiles device IR into the application, then creates device-specific kernels at runtime. You need the matching compiler, runtime, plugins and JIT resources, not just a driver.

The version of AdaptiveCpp checked out in `external/AdaptiveCpp` determines the LLVM range and supported CMake options. See its own `doc/installing.md` and [upstream instructions](https://adaptivecpp.github.io/AdaptiveCpp/installing/). Use official LLVM releases, not development snapshots or arbitrary vendor LLVM forks. The SuperNova installer fallback range is 15–21 (Windows minimum 18), but the actual upstream revision may differ. The examples below use LLVM 18 on Linux and 20.1.8 on Windows/macOS; change the version only after checking compatibility with the SDK. For HIP generic execution, LLVM must not be newer than the supported ROCm LLVM. Use a matching SPIR-V translator for Intel backends.

| Backend | SDK/driver required | CMake build options (if supported by the checked-out revision) |
| --- | --- | --- |
| OpenMP CPU | OpenMP development/runtime | Full compiler profile; GPU backends OFF. |
| NVIDIA CUDA | NVIDIA driver, CUDA Toolkit, NVPTX LLVM target | `WITH_CUDA_BACKEND=ON`, `CUDA_TOOLKIT_ROOT_DIR`, `CUDA_DEVICE_LIBS_PATH` |
| AMD HIP | Supported ROCm/HIP SDK, driver, AMDGPU target and device libraries | `WITH_ROCM_BACKEND=ON`, `ROCM_PATH` |
| Intel OpenCL | OpenCL loader/headers, ICD, driver, compatible SPIR-V/USM device | `WITH_OPENCL_BACKEND=ON`, `OpenCL_INCLUDE_DIR`, `OpenCL_LIBRARY` if needed |
| Intel Level Zero | Level Zero headers/loader, driver, SPIR-V translator | `WITH_LEVEL_ZERO_BACKEND=ON`, `CMAKE_PREFIX_PATH` if needed |
| Apple Metal | Apple Silicon, supported macOS and metal-cpp | `WITH_METAL_BACKEND=ON`, `METAL_INCLUDE_DIR` |
| Vulkan | Compatible Vulkan driver/SDK and SPIR-V tools | `WITH_VULKAN_BACKEND=ON` (experimental) |

The supported paths are Windows CPU/CUDA and qualified HIP/OpenCL combinations, Linux CPU/CUDA/HIP/OpenCL/Level Zero and experimental Vulkan, and macOS CPU/experimental Metal. Availability is not a guarantee: check the actual revision, OS and hardware. You can skip building AdaptiveCpp if you already have a compatible installed package; proceed to section 7 with its real prefix and compiler.

SDKs: [CUDA](https://developer.nvidia.com/cuda-downloads), [ROCm](https://rocm.docs.amd.com/), [Intel GPU runtime](https://github.com/intel/compute-runtime), [Level Zero](https://github.com/oneapi-src/level-zero), [metal-cpp](https://developer.apple.com/metal/cpp/). On WSL, follow [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/): install the Linux Toolkit in WSL, not a Linux display driver. The Windows host provides GPU driver support. Windows and Linux binaries are not interchangeable.

## 4. Linux / WSL: build AdaptiveCpp using system LLVM

Example for Ubuntu/Debian with LLVM 18 packages available:

```bash
sudo apt update
sudo apt install clang-18 llvm-18 llvm-18-dev libclang-18-dev libomp-18-dev lld-18 libboost-dev libboost-test-dev
```

Use your distro packages or [apt.llvm.org](https://apt.llvm.org/) for a compatible official LLVM release. Install further Boost components if the chosen AdaptiveCpp revision asks for them. Verify:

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

### Other Linux GPU profiles

Use the same configure command with a new `-B` and `CMAKE_INSTALL_PREFIX`, remove the CUDA path arguments, change `WITH_CUDA_BACKEND` to `OFF`, and replace the relevant OFF flag with ON:

| Hardware | Additional arguments |
| --- | --- |
| AMD ROCm | `-DWITH_ROCM_BACKEND=ON -DROCM_PATH=/opt/rocm` (actual path); use `-DROCM_DEVICE_LIBS_PATH=/opt/rocm/amdgcn/bitcode` if required by the revision. |
| Intel OpenCL | `-DWITH_OPENCL_BACKEND=ON -DCMAKE_PREFIX_PATH=/actual/opencl/sdk`; or pass `-DOpenCL_INCLUDE_DIR=/actual/include -DOpenCL_LIBRARY=/actual/lib/libOpenCL.so`. |
| Intel Level Zero | `-DWITH_LEVEL_ZERO_BACKEND=ON -DCMAKE_PREFIX_PATH=/actual/level-zero/sdk`; install matching SPIR-V translator and loader first. |
| Vulkan | `-DWITH_VULKAN_BACKEND=ON` plus the compatible SDK/translator discovery options in the revision's upstream documentation. |

The `/actual/...` values are placeholders, not commands to run unchanged. For Intel, use the [upstream installation guide](https://adaptivecpp.github.io/AdaptiveCpp/installing/) sections for SPIR-V/OpenCL and Level Zero to locate translator and loader dependencies; merely installing oneAPI does not prove AdaptiveCpp can use the GPU. A CMake prefix adds a package search location; it does not install anything. On AMD, install the supported device libraries and verify `rocminfo` where available. Configure and install the modified profile, then use its actual prefix in section 7.

## 5. Windows x64: build integrated LLVM + AdaptiveCpp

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

### Stage A: build the bootstrap Clang with MSVC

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

### Stage B: build the final integrated toolchain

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

## 6. macOS: CPU and optional Metal

For native CPU, section 2 is enough. For AdaptiveCpp, install Xcode Command Line Tools, compatible LLVM/Clang and OpenMP, plus Boost if required by the revision. For example, with Homebrew and an available matching LLVM formula:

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

## 7. Build SuperNova with the installed AdaptiveCpp

Use the compiler from the integrated toolchain, or the exact matching LLVM used for the standalone build. `AdaptiveCpp_DIR` is the directory containing `adaptivecpp-config.cmake` or `AdaptiveCppConfig.cmake`. If your distro uses `lib64` or a multiarch directory, substitute that path.

### Windows PowerShell

Use the variables from section 5 (or assign the real existing prefix). Keep the vendor runtime on PATH. Do not copy only DLLs beside the executable: this relocates AdaptiveCpp without its JIT resources.

```powershell
$env:Path = "$acpp\bin;$acpp\bin\hipSYCL;$cuda\bin;$env:Path"
cmake -S core -B manual-sycl-windows -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_CXX_COMPILER=$acpp\bin\clang++.exe" `
    "-DAdaptiveCpp_DIR=$acpp\lib\cmake\AdaptiveCpp" `
    "-DACPP_CLANG=$acpp\bin\clang++.exe" -DACPP_TARGETS=generic `
    -DSUPERNOVA_ENABLE_ADAPTIVECPP=ON -DSUPERNOVA_ENABLE_IPO=OFF `
    -DSUPERNOVA_BUILD_CLI=ON -DSUPERNOVA_BUILD_PYTHON=OFF
cmake --build manual-sycl-windows --target SuperNova --parallel 6
& ".\manual-sycl-windows\SuperNova.exe"
& ".\manual-sycl-windows\SuperNova.exe" --gpu-banks
```

For CPU-only AdaptiveCpp omit the CUDA PATH entry. For other GPUs substitute the required vendor runtime directories. Keep the complete installed AdaptiveCpp prefix available. Use a new clean application folder if you previously copied a different runtime into it. DLLs in the application directory may take priority over PATH. For a portable deployment use the [upstream deployment instructions](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/develop/doc/deployment.md) from the matching revision; a generic Windows deployment also needs bitcode, JIT tools and vendor resources in the prescribed layout. Do not copy the NVIDIA driver DLL. This manual route intentionally uses the installed runtime, not an application-local deployment script.

### Linux / WSL / macOS

Set `ACPP` to the correct installed prefix, and `CLANG` to the matching compiler. Example for the Linux standalone build:

```bash
ACPP="$PWD/manual-tools/acpp-linux"
CLANG="$(llvm-config-18 --bindir)/clang++"
export PATH="$ACPP/bin:$PATH"
export LD_LIBRARY_PATH="$ACPP/lib:$ACPP/lib/hipSYCL:$ACPP/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# CUDA only: adjust to the actual SDK. Do not add driver stub libraries.
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
"$ACPP/bin/acpp-info" -l
```

For macOS set `CLANG="$ACPP/bin/clang++"` for the integrated build, or `CLANG="$LLVM/bin/clang++"` for the standalone build, and use the `ACPP` prefix from section 6 and set `DYLD_LIBRARY_PATH` instead if loader diagnostics require it. macOS may restrict that environment variable for protected processes; correct install names/RPATHs are preferred. For HIP add the actual SDK runtime library directory as needed. Do not add unrelated LLVM versions to your loader paths.

```bash
cmake -S core -B manual-sycl-unix -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$CLANG" -DAdaptiveCpp_DIR="$ACPP/lib/cmake/AdaptiveCpp" \
    -DACPP_CLANG="$CLANG" -DACPP_TARGETS=generic \
    -DSUPERNOVA_ENABLE_ADAPTIVECPP=ON -DSUPERNOVA_ENABLE_IPO=OFF \
    -DSUPERNOVA_BUILD_CLI=ON -DSUPERNOVA_BUILD_PYTHON=OFF
cmake --build manual-sycl-unix --target SuperNova --parallel 8
./manual-sycl-unix/SuperNova
./manual-sycl-unix/SuperNova --gpu-banks
```

For a compatible OpenMP-only library-flow installation, use `-DACPP_TARGETS=omp.library-only` with its supported host compiler. The generic examples above require the full compiler profile.

### Verify actual device execution

`acpp-info -l` lists devices but does not prove kernels run. The CLI's GPU-bank test exercises device memory and descriptor operations. A skipped test (exit 77) is not a GPU pass. For an independent small SYCL check, create `manual-tools/sycl-check.cpp` with this code (create the folder first if using an existing installation):

```cpp
#include <sycl/sycl.hpp>
#include <iostream>
#include <exception>
#include <string_view>
int main(int argc, char** argv) {
    try {
        const bool gpu = argc > 1 && std::string_view(argv[1]) == "gpu";
        sycl::queue q = gpu ? sycl::queue{sycl::gpu_selector_v}
                            : sycl::queue{sycl::cpu_selector_v};
        int value = 0;
        {
            sycl::buffer<int, 1> b(&value, sycl::range<1>{1});
            q.submit([&](sycl::handler& h) {
                auto out = b.get_access<sycl::access::mode::write>(h);
                h.single_task<class ManualCheck>([=] { out[0] = 42; });
            });
            q.wait_and_throw();
        }
        std::cout << q.get_device().get_info<sycl::info::device::name>()
                  << ": " << value << '\n';
        return value == 42 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
```

Compile/run with the selected AdaptiveCpp driver from section 5 or 7:

```powershell
& "$acpp\bin\acpp.exe" --acpp-targets=generic -std=c++20 manual-tools/sycl-check.cpp -o manual-tools/sycl-check.exe
& ".\manual-tools\sycl-check.exe" cpu
& ".\manual-tools\sycl-check.exe" gpu
```

```bash
"$ACPP/bin/acpp" --acpp-targets=generic -std=c++20 manual-tools/sycl-check.cpp -o manual-tools/sycl-check
./manual-tools/sycl-check cpu
./manual-tools/sycl-check gpu
```

The printed value should be 42 on the intended device. This buffer-based smoke test is not a complete USM or coherent atomics test. Check `acpp-info -l` with no visibility mask first. To isolate OpenMP use `$env:ACPP_VISIBILITY_MASK = "omp"` in PowerShell or `ACPP_VISIBILITY_MASK=omp ./manual-sycl-unix/SuperNova` in Bash; to expose CUDA use `omp;cuda` (quote the semicolon). The runtime may still expose a CPU; a visibility mask is not a guarantee that the application selects a GPU. Remove the variable when done (`Remove-Item Env:ACPP_VISIBILITY_MASK -ErrorAction SilentlyContinue` or `unset ACPP_VISIBILITY_MASK`).

## 8. Build Python bindings manually

Activate your intended 64-bit CPython. On Linux install matching `python3-dev` or the version-specific package if needed. Conda typically supplies its own headers. Install a pybind11 version compatible with your CPython.

```text
python -m pip install pybind11
```

Windows PowerShell:

```powershell
$py = python -c "import sys; print(sys.executable)"
$pybind = python -m pybind11 --cmakedir
$out = "$PWD\manual-bindings\python\Release"
cmake -S core -B manual-bindings -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DSUPERNOVA_BUILD_CLI=OFF -DSUPERNOVA_BUILD_PYTHON=ON `
    -DSUPERNOVA_ENABLE_ADAPTIVECPP=OFF "-DPython_EXECUTABLE=$py" `
    "-Dpybind11_DIR=$pybind" "-DSUPERNOVA_PYTHON_OUTPUT_DIR=$out"
cmake --build manual-bindings --target SuperNovaBind --parallel 4
```

Linux/macOS (use `python3` if needed):

```bash
PY="$(python3 -c 'import sys; print(sys.executable)')"
PYBIND="$(python3 -m pybind11 --cmakedir)"
OUT="$PWD/manual-bindings/python/Release"
cmake -S core -B manual-bindings -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSUPERNOVA_BUILD_CLI=OFF -DSUPERNOVA_BUILD_PYTHON=ON \
    -DSUPERNOVA_ENABLE_ADAPTIVECPP=OFF -DPython_EXECUTABLE="$PY" \
    -Dpybind11_DIR="$PYBIND" -DSUPERNOVA_PYTHON_OUTPUT_DIR="$OUT"
cmake --build manual-bindings --target SuperNovaBind --parallel 4
```

The output is a `.pyd` on Windows or an ABI-tagged `.so` on Unix. For AdaptiveCpp bindings, use a separate build/output folder and replace `SUPERNOVA_ENABLE_ADAPTIVECPP=OFF` with the compiler, package, target and IPO options from section 7. For CLI + bindings set `SUPERNOVA_BUILD_CLI=ON` and build both targets (`--target SuperNova SuperNovaBind`).

Test native bindings directly from their output folder using the same Python:

```text
python -I -c "import sys; sys.path.insert(0, 'manual-bindings/python/Release'); import SuperNovaBind; print(SuperNovaBind.__file__)"
```

For Windows SYCL bindings, Python's DLL search differs from ordinary executables. Before importing, retain handles from `os.add_dll_directory()` for the selected AdaptiveCpp `bin`, `bin/hipSYCL` and any required vendor runtime directories. Keep the complete AdaptiveCpp installation visible and do not deploy DLLs alone. Example from the activated Windows environment (adapt the paths and omit CUDA if unused):

```powershell
$env:SN_ACPP_BIN = "$acpp\bin"
$env:SN_CUDA_BIN = "$cuda\bin"
python -I -c "import os,sys; handles=[os.add_dll_directory(p) for p in (os.environ['SN_ACPP_BIN'],os.path.join(os.environ['SN_ACPP_BIN'],'hipSYCL'),os.environ['SN_CUDA_BIN']) if os.path.isdir(p)]; sys.path.insert(0,'manual-bindings/python/Release'); import SuperNovaBind; print(SuperNovaBind.__file__)"
```

To stage the extension without writing into Python's environment:

```text
cmake --install manual-bindings --config Release --component SuperNovaPython --prefix manual-stage
```

To install the **native CPU** extension into your active environment, find its `platlib` location with `python -c "import sysconfig; print(sysconfig.get_path('platlib'))"`, check that it is your intended environment and that it does not contain an unrelated existing module, then run `cmake --install manual-bindings --config Release --component SuperNovaPython --prefix "<printed platlib path>"`. Verify `python -I -c "import SuperNovaBind; print(SuperNovaBind.__file__)"`. For a SYCL extension, staging/installing only the module is not a complete runtime deployment. Keep the matching loader environment (including DLL directory handles on Windows) or use upstream deployment for the full dependencies. Do not blindly overwrite shared DLLs or other environments.

Optional Python-side integration: `python -m pip install -e "./integrations[dev]"`. It installs Python dependencies, not the native extension. A redistributable native wheel is future work.

## Build and run C++ correctness tests directly

If you normally use the Python installer, run `python install-supernova.py --run-tests test-build`. For a CMake-only build, run the following from the root:

```text
cmake -S core -B manual-tests -G Ninja -DSUPERNOVA_BUILD_CLI=OFF -DSUPERNOVA_BUILD_TESTS=ON
cmake --build manual-tests --target SuperNovaTests --parallel 4
ctest --test-dir manual-tests -C Release --output-on-failure --no-tests=error
```

To run the Dense suites only, append `-R "^Dense"` to the CTest command. Add `-DSUPERNOVA_FETCH_BOOST=OFF` to the CMake configure command for offline use. The Boost 1.88.0 headers must already be in `external/boost/boost_1_88_0`. See the [installer test guide](../install-files/readme.md#k-run-c-correctness-tests) for setup and suite names.

## 9. CMake cache, build options and editor support

| CMake variable / target | Purpose |
| --- | --- |
| `SUPERNOVA_ENABLE_ADAPTIVECPP` | Toggle native vs SYCL build. |
| `SUPERNOVA_BUILD_CLI`, `SUPERNOVA_BUILD_PYTHON` | Select executable and/or extension. |
| `SUPERNOVA_ENABLE_IPO` | Enable supported Release link-time optimization (disable for AdaptiveCpp). |
| `SUPERNOVA_ENABLE_NUMA` | Use libnuma if available. |
| `SUPERNOVA_NATIVE_CPU`, `SUPERNOVA_MSVC_AVX2` | Optional CPU tuning; only enable on appropriate hardware. |
| `SUPERNOVA_FAST_FP` | Relax FP semantics (off by default). |
| `SUPERNOVA_WARNINGS_AS_ERRORS` | Treat warnings as errors (off by default). |
| `PYBIND11_DIR`, `SUPERNOVA_FETCH_PYBIND11` | Local pybind11 source or opt-in fetch of pinned v3.0.1. |
| `CMAKE_PREFIX_PATH` | Additional installed CMake dependency prefixes. |
| `SuperNova`, `build_core`, `SuperNovaBind` | Build targets. Bindings target exists only when enabled. |

Use `cmake -LAH -N <build-folder>` to inspect cached options. For a compiler change use a new build directory. CMake 3.24+ supports `cmake --fresh -S core -B <build-folder> ...` with the full configure options; this resets CMake state rather than rebuilding the entire LLVM toolchain. Keep expensive dependency trees separate. Run `cmake --build <build-folder> --parallel 4` to resume incremental builds. `compile_commands.json` is generated by the core project with Ninja; configure clangd/IntelliSense to use it directly. This does not synthesize separate `.tpp` editor entries, but no installer script is needed.

## 10. Troubleshooting

| Problem | What to check |
| --- | --- |
| MSVC, link.exe or mt.exe missing | Install the C++ workload and Windows SDK; open an x64 developer shell. |
| CMake or Ninja not found | Install one version using the OS, pip or Conda and verify PATH. |
| LLVM/Clang mismatch | Check `llvm-config --version`, `--cmakedir`, `clang++ --version`; use the same release and C++ runtime. |
| `GLIBCXX_3.4.32` missing | Use `ldd` on the compiler plugin and rebuild for this distro or update the compatible system runtime. Do not replace system libraries manually. |
| CUDA visible to nvidia-smi but not to AdaptiveCpp | Check `nvcc --version`, `libdevice`, NVPTX target, CUDA plugin and driver. WSL needs the Linux Toolkit. |
| Windows error 126 | A plugin or transitive DLL is missing. Use `dumpbin /DEPENDENTS` or `llvm-readobj --coff-imports`; check PATH and actual loaded runtime. |
| `libkernel-sscp-ptx-full.bc` missing | Keep the full installed prefix, not just copied DLLs. For relocation use upstream deployment with JIT bitcode/tools and vendor resources. |
| GPU listed but test fails | Remove stale device mask, check `ACPP_DEBUG_LEVEL=3` (PowerShell `$env:ACPP_DEBUG_LEVEL="3"`), inspect actual kernel failure and device USM capabilities. |
| Atomic configure check fails | Update the C++20 compiler and standard library; verify `libatomic` on Linux if required. |
| Python import failure | Match interpreter ABI, headers and module; check dependencies with `dumpbin`, `ldd` or `otool -L`. |
| Missing UseCase headers | Initialize submodules recursively, or build only `build_core`/bindings. |
| CMake cannot find installed package | Point `AdaptiveCpp_DIR`/`pybind11_DIR` at the actual config directory; check `CMAKE_PREFIX_PATH`. |

Refer to [oneMath's AdaptiveCpp build instructions](https://uxlfoundation.github.io/oneMath/building_the_project_with_adaptivecpp.html) and the exact revision's platform support before integrating new numerical targets.

The manual commands are examples for supported toolchains, not a guarantee that every OS release or accelerator configuration will compile. Native CPU is the simplest baseline; confirm device enumeration, a real kernel, and the SuperNova tests before relying on a GPU configuration.
