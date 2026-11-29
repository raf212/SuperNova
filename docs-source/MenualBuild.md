# SuperNova manual build and troubleshooting

The Python installer and these manual commands use the CMake project under `core/`. Start with the [installer command reference](../install-files/readme.md). Paths in the installer are relative to the repository root. Use a separate build directory for each compiler or Python environment you keep.

## 1. Prepare the checkout and tools

```text
git clone --recurse-submodules https://github.com/raf212/SuperNova.git
cd SuperNova
git submodule update --init --recursive
python --version
cmake --version
ninja --version
```

Use Python 3.11 or newer, CMake 3.24 or newer, Ninja, and a C++20 compiler and standard library that support `std::atomic_ref` and atomic wait/notify. Some Linux toolchains also need `libatomic`. SuperNova's CMake check tries linking it when the compiler needs it.

| Platform | Native CPU tools | Additional AdaptiveCpp tools |
| --- | --- | --- |
| Windows x64 | Install Visual Studio Build Tools with **Desktop development with C++**, MSVC x64/x86 tools and a Windows 10/11 SDK. Open **x64 Native Tools Command Prompt** if auto-detection fails. | Reuse a Windows AdaptiveCpp package linked into LLVM or build the integrated toolchain. Install the vendor SDK and driver for GPU use. |
| Linux or WSL | Install a recent GCC and its standard library or a recent Clang with a matching C++20 standard library. Ubuntu/Debian example below. | Use official matching LLVM/Clang, their development files, and OpenMP. Choose the LLVM major supported by the actual AdaptiveCpp revision. |
| macOS | Run `xcode-select --install` for Apple Clang and the SDK. Install Python, Git, CMake and Ninja if needed. | For generic JIT, prefer an integrated LLVM/AdaptiveCpp build following the upstream two-stage macOS instructions. CPU capability and experimental Metal depend on the selected build and OS. |

On Ubuntu/Debian, install the basics using packages appropriate to your release. If the distribution CMake is older than 3.24, install a newer CMake in your virtual environment or from its official distribution.

```bash
sudo apt update
sudo apt install build-essential git cmake ninja-build python3 python3-venv
```

For a Linux AdaptiveCpp source build, this example uses LLVM 18 on a distribution that provides the packages. Install the equivalent for your selected LLVM major. Use your distribution's official LLVM packages or [apt.llvm.org](https://apt.llvm.org/) when needed.

```bash
sudo apt install clang-18 llvm-18 llvm-18-dev libclang-18-dev libomp-18-dev lld-18
```

Install `python3-dev` or the version-specific development package matching your Python for bindings. `libnuma-dev` is optional on Linux. A Python distribution such as Conda can supply its own headers. Install vendor drivers and SDKs separately. See [AdaptiveCpp's installation guide](https://adaptivecpp.github.io/AdaptiveCpp/installing/) for the precise requirements of each compilation flow and backend.

## 2. Build native CPU with CMake

From the repository root, with Ninja available:

```text
cmake -S core -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DSUPERNOVA_ENABLE_ADAPTIVECPP=OFF
cmake --build build-native --target SuperNova --parallel 4
python install-files/IntelliSenseCompDB.py build-native
```

Run `.\build-native\SuperNova.exe` in PowerShell or `./build-native/SuperNova` in a Unix shell. To build only the C++ library, configure with `-DSUPERNOVA_BUILD_CLI=OFF` and build the `build_core` target.

## 3. Build with an existing AdaptiveCpp installation

Use the Clang that matches the AdaptiveCpp package. Replace the placeholders with absolute paths. `AdaptiveCpp_DIR` points at the directory containing `adaptivecpp-config.cmake` or `AdaptiveCppConfig.cmake`.

```text
cmake -S core -B build-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="<matching-clang++>" -DAdaptiveCpp_DIR="<prefix>/lib/cmake/AdaptiveCpp" -DSUPERNOVA_ENABLE_ADAPTIVECPP=ON -DACPP_TARGETS=generic -DSUPERNOVA_ENABLE_IPO=OFF
cmake --build build-sycl --target SuperNova --parallel 4
python install-files/IntelliSenseCompDB.py build-sycl
```

The installer can also configure and verify the package before a build:

```text
python install-supernova.py --cpu_acpp --gpu_acpp --backend cuda --acpp-prefix "<prefix>" --check build-sycl-check
```

Use `acpp-info -l` from the AdaptiveCpp prefix to list available devices. For a manual Windows build, make the selected AdaptiveCpp `bin` and vendor runtime DLL directories visible on PATH. The Python installer places the dependent AdaptiveCpp DLLs beside the executable and preserves the `hipSYCL` plugin folder. Keep the AdaptiveCpp installation available for its files and vendor runtime dependencies. On Linux and macOS, use the loader's diagnostics to check the executable's library search paths if it fails to start.

To select only the OpenMP CPU backend in a terminal, set `ACPP_VISIBILITY_MASK=omp`. In PowerShell use `$env:ACPP_VISIBILITY_MASK = "omp"`. Remove an old mask before checking GPU enumeration.

### Build AdaptiveCpp from source

Choose a separate build directory. The installer uses the checkout's pinned AdaptiveCpp source, or the explicit source you choose. It passes its backend requirements through to AdaptiveCpp's CMake and fails if the expected device cannot execute the probe.

```text
python install-supernova.py --cpu_acpp --rebuild-acpp --llvm-version 18 build-sycl-cpu
python install-supernova.py --gpu_acpp --backend cuda --rebuild-acpp --cuda-root "<cuda-toolkit>" build-sycl-cuda
```

On Linux and macOS, source builds use a compatible installed LLVM and Clang. Use `--llvm-prefix` for a nondefault install. On macOS, reuse the upstream integrated build via `--acpp-prefix` if the standalone toolchain cannot run the generic probe.

On native Windows, omit `--llvm-version 18` to use the default LLVM 20.1.8 checkout if no LLVM source is present. To request LLVM 18, select a matching source with `--llvm-source` or specify a compatible official `--llvm-tag`. The installer uses MSVC for the bootstrap and builds integrated LLVM/AdaptiveCpp with Clang. Use `--llvm-prefix` to reuse suitable bootstrap tools. A full build can take substantial time and disk space. CMake 3.31 is a good starting point for an older LLVM/AdaptiveCpp checkout. If CMake 4 reports removed policy compatibility, use a CMake recommended for the selected upstream release.

## 4. Build or install only Python bindings

Create and activate a virtual environment or Conda environment first. Then install pybind11 into that exact Python. For a new CPython release, use a recent pybind11 that supports its ABI.

```text
python -m pip install pybind11
python install-supernova.py --python_bindings bindings-build
python -I -c "import SuperNovaBind; print(SuperNovaBind.__file__)"
```

For a manual build, print the interpreter and CMake package directory first:

```text
python -c "import sys; print(sys.executable)"
python -m pybind11 --cmakedir
cmake -S core -B bindings-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSUPERNOVA_BUILD_CLI=OFF -DSUPERNOVA_BUILD_PYTHON=ON -DPython_EXECUTABLE="<active-python>" -Dpybind11_DIR="<pybind11-cmakedir>" -DSUPERNOVA_PYTHON_OUTPUT_DIR="<absolute-build-path>/python/Release"
cmake --build bindings-build --target SuperNovaBind --parallel 4
python install-supernova.py --install-bindings-only bindings-build
```

For an AdaptiveCpp binding, add the same AdaptiveCpp configure arguments from step 3. If you only need to stage the native artifact for packaging, run `cmake --install bindings-build --config Release --component SuperNovaPython --prefix staging`. The Python integration's existing pip project is separate from this native artifact. See the [packaging notes](../install-files/readme.md#updating-the-installer) for the future native wheel path.

## 5. Read the failure and fix the component it names

| Symptom | What to check |
| --- | --- |
| MSVC, `link.exe`, or `mt.exe` missing | Install the C++ workload and Windows SDK. Open an x64 Native Tools shell and reactivate the intended Python. Confirm you did not open an x86 developer shell. |
| Clang missing or version mismatch | Use `--llvm-prefix` or `--llvm-version`. On Linux check `llvm-config --version` and `clang++ --version` from the same prefix. On macOS use official LLVM for standalone AdaptiveCpp source builds. |
| CMake cannot find LLVM, Clang, or OpenMP | Install the development packages matching the compiler version. Inspect the exact path or package named in the error. |
| CUDA is visible to `nvidia-smi`, but the probe fails | `nvidia-smi` reports driver support. Check the Toolkit with `nvcc --version` and check `nvvm/libdevice`. Verify that the AdaptiveCpp package contains a CUDA backend and uses LLVM with NVPTX. Rebuild with `--backend cuda` and `--cuda-root` when SDK discovery is wrong. On WSL, check the Windows host's WSL GPU driver and the Toolkit inside WSL. |
| GPU SDK was found but no GPU kernel passed | Run `acpp-info -l` from the same prefix. Check visibility masks, the driver, platform/runtime libraries, and the specific backend hint printed by the installer. |
| Atomic C++ probe fails | Read the CMake configure diagnostics under `CMakeFiles`. Update the compiler and its C++20 standard library. On Linux verify the toolchain's `libatomic` when wide atomics need it. |
| CPython headers, import library, or pybind11 missing | Activate the intended environment. Repair or install its matching development files and run `python -m pip install --upgrade pybind11`. Reconfigure with the same interpreter or use another CMake build directory. |
| Import fails after building | Read the Python import error. On Windows run `dumpbin /DEPENDENTS` on the `.pyd` and check the C++ runtime/vendor DLLs. On Linux use `ldd` or `readelf -d`. On macOS use `otool -L`. |
| CMake cache points to another checkout, compiler or generator | Use another build directory. `--fresh` can reset CMake for a compiler or generator change within the same checkout. |
| Missing UseCase headers | Run `git submodule update --init --recursive` from the checkout. The standalone core and bindings can be built independently of the CLI tests. |
| Missing editor database | Configure with Ninja and `CMAKE_EXPORT_COMPILE_COMMANDS=ON`. Give IntelliSense the same positional directory used for the build. |
