# Build SuperNova directly with CMake

[Home](../readme.md) · [Core build guide](../core/readme.md) · [Installer reference](../install-files/readme.md)

Use this guide to configure SuperNova directly with CMake. Run commands from the repository root. On Windows use an x64 Developer PowerShell.

## 1. Prepare your machine

Follow [common tools](../install-files/dependencies.md#common-tools) and [AdaptiveCpp prerequisites](../external/AdaptiveCpp.md#adaptivecpp-prerequisites). Initialize missing Git submodules recursively. Python is still needed by AdaptiveCpp's compiler driver; a source-only ZIP may omit dependencies.

## 2. Native CPU build (all three OSes)

See [direct native CMake commands](../core/readme.md#native-cpu-using-cmake-directly).

## 7. Build SuperNova with the installed AdaptiveCpp

Use the compiler from the integrated toolchain, or the exact matching LLVM used for the standalone build. `AdaptiveCpp_DIR` is the directory containing `adaptivecpp-config.cmake` or `AdaptiveCppConfig.cmake`. If your distro uses `lib64` or a multiarch directory, substitute that path.

### Windows PowerShell

Set `$acpp` to your installed prefix from the [Windows toolchain build](../external/AdaptiveCpp.md#build-integrated-llvm-and-adaptivecpp-on-windows) and `$cuda` to the matching SDK for a CUDA profile. Keep the vendor runtime on PATH. Do not copy only DLLs beside the executable: this relocates AdaptiveCpp without its JIT resources.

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

For macOS set `CLANG="$ACPP/bin/clang++"` for the integrated build, or `CLANG="$LLVM/bin/clang++"` for the standalone build, and use the `ACPP` prefix from the [macOS toolchain build](../external/AdaptiveCpp.md#build-adaptivecpp-on-macos) and set `DYLD_LIBRARY_PATH` instead if loader diagnostics require it. macOS may restrict that environment variable for protected processes; correct install names/RPATHs are preferred. For HIP add the actual SDK runtime library directory as needed. Do not add unrelated LLVM versions to your loader paths.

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

`acpp-info -l` lists devices. Use the [standalone device probe](../install-files/BuildTest/readme.md#build-a-standalone-device-probe) to run a kernel, then use the [GPU descriptor-bank check](../core/tests/readme.md#legacy-cli-and-gpu-checks) to exercise device memory and descriptor operations. Exit 77 on the GPU-bank check means the test was skipped. For device masks and loader failures see [core diagnostics](../external/AdaptiveCpp.md#verify-and-troubleshoot-adaptivecpp).

## 8. Other manual build workflows

- [Build Python bindings directly](../core/bindings/readme.md#direct-cmake-build).
- [Build and run C++ tests directly](../core/tests/readme.md#direct-cmake-build).
- [Build or link oneMath manually](../external/onemath.md#manual-onemath-build-on-linux).
- [Core CMake options and targets](../core/readme.md#cmake-targets-and-configuration).
- [Generate the editor database](../.vscode/readme.md).
- [Device and runtime troubleshooting](../external/AdaptiveCpp.md#verify-and-troubleshoot-adaptivecpp).

The manual commands are examples, not a guarantee of compatibility for every LLVM, AdaptiveCpp and SDK combination. Verify the actual installed device and kernel before relying on it.
