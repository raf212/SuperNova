# SuperNova installer: command reference

New to SuperNova? Start with the [root README](../readme.md) for the tools you need and your first build. If you prefer to configure everything yourself, use the [manual guide](../docs-source/MenualBuild.md).

Run the commands from the repository root. Activate your Python environment first. The installer needs Python 3.11+, CMake 3.24+, Ninja and a working C++20 compiler. Use `python3` instead of `python` on Unix if necessary. Ninja can come from your OS, pip or Conda; only one executable on PATH is needed.

## 1. Quick start

```bash
python install-supernova.py --just_supernova
```

This builds SuperNova for native CPU execution, without AdaptiveCpp. The CLI needs the `external/UseCase` submodule. The installer normally initializes missing submodules, but a complete Git checkout is required.

| Platform | Default build folder | Run the CLI |
| --- | --- | --- |
| Windows PowerShell | `build-supernova-windows` | `& ".\build-supernova-windows\SuperNova.exe"` |
| Linux / WSL | `build-supernova-linux` | `./build-supernova-linux/SuperNova` |
| macOS | `build-supernova-macos` | `./build-supernova-macos/SuperNova` |

The default folder name is the same for native and AdaptiveCpp builds. Add a different folder name at the end to keep builds for different compilers, devices, operating systems or Python environments separate.

## 2. Choose what to build

Every example in this table starts with `python install-supernova.py`.

| Arguments | What you get |
| --- | --- |
| No arguments / `--auto_any` | CLI; try installed AdaptiveCpp, fall back to native CPU if needed. |
| `--just_supernova native-build` | Native CPU CLI, or CLI with an explicitly selected existing AdaptiveCpp. |
| `--auto_all full-build` | Require AdaptiveCpp CPU and GPU; build CLI and install bindings. |
| `--cpu_acpp cpu-build` | CLI with a required AdaptiveCpp CPU test. |
| `--gpu_acpp --backend cuda gpu-build` | CLI with a required CUDA GPU test. |
| `--cpu_acpp --gpu_acpp sycl-build` | Require both CPU and a GPU. |
| `--python_bindings bindings-build` | Build and install only the native Python extension and its PIC core. Native CPU by default. |
| `--python_bindings --with-cli` | Native bindings and CLI. |
| `--cpu_acpp --gpu_acpp --python_bindings` | SYCL CPU/GPU, CLI and bindings. |
| `--custom_acpp="/opt/acpp" --llvm-version 20 --python_bindings sycl-build` | Existing AdaptiveCpp, required CPU check, CLI and bindings. |
| `--install-bindings-only bindings-build` | Install the already-built module; no CMake build. |
| `--core-only library-build` | C++ static library, no CLI or bindings. |
| `--run-tests test-build` | Native CPU core and all C++ correctness suites. |

`--auto_any` tries a local or installed package, checks its CPU and optionally GPU, and can continue with AdaptiveCpp CPU when the GPU check fails. If CPU fails, it falls back to native CPU. Explicit device requests are stricter: a required test must pass. When no package is found, an explicit AdaptiveCpp request can build from source unless `--check`, `--just_supernova` or an explicit existing prefix prevents that. An installed but unsuitable package is not automatically repaired; select a working package or use `--rebuild-acpp`.

## 3. All options

### Build and target options

| Option | Meaning |
| --- | --- |
| `"directory"` | Build folder, relative to repository root or absolute. Quote spaces. |
| `--check` | Check existing dependencies, compile/run the SYCL probe if needed, configure only. |
| `--jobs N` | Maximum parallel build jobs; default at most 4. |
| `--config Release\|Debug\|RelWithDebInfo\|MinSizeRel` | Build type; default Release. Dependencies build in Release. |
| `--fresh` | Reset CMake's cache, retaining the build folder. |
| `--cxx PATH` | Select a C++ compiler; must match AdaptiveCpp when enabled. |
| `--cmake-arg NAME=VALUE` | Extra SuperNova CMake option; repeat as needed. |
| `--prefix-path PATH` | Extra CMake package search prefix; repeat as needed. |
| `--require-package Package=Version` | Verify an installed CMake package and minimum version. Does not link it. |
| `--no-intellisense` | Skip editor database generation. |
| `--no-submodules` | Do not automatically initialize Git submodules. |
| `--help` | Print all supported arguments. |

### C++ test options

| Option | Meaning |
| --- | --- |
| `--build-tests` | Compile `SuperNovaTests`. |
| `--run-tests` | Build and run all C++ correctness suites. |
| `--test-prefix PREFIX` | Build and run suites whose names start with this case-sensitive prefix. |
| `--no-fetch-boost` | Use local Boost headers and fail if they are missing. |

### AdaptiveCpp options

| Option | Meaning |
| --- | --- |
| `--cpu_acpp` | Require a successful SYCL CPU kernel. |
| `--gpu_acpp` | Require a successful SYCL GPU kernel. |
| `--backend NAME` | Select GPU backend; implies `--gpu_acpp`. Repeat for multiple explicit backends. |
| `--acpp-prefix PATH` | Existing install prefix or CMake package directory; install destination when rebuilding. |
| `--custom_acpp PATH` | Existing prefix and required CPU check. |
| `--acpp-version VERSION` | Minimum installed package version, e.g. `25.10.0`. |
| `--acpp-targets TARGETS` | Compilation flow; default `generic`. Quote semicolon-separated targets. |
| `--rebuild-acpp` | Configure/build/install AdaptiveCpp from source. |
| `--acpp-source PATH` | Alternate AdaptiveCpp source checkout for a rebuild. |
| `--llvm-version N` | Require the selected LLVM major. |
| `--llvm-prefix PATH` | LLVM install prefix (Windows: bootstrap compiler prefix during rebuild). |
| `--llvm-source PATH` | LLVM monorepo checkout for Windows rebuilds. |
| `--llvm-tag llvmorg-X.Y.Z` | Official LLVM source release tag for Windows rebuilds. |
| `--rebuild-llvm-bootstrap` | Force rebuilding the managed Windows bootstrap. |
| `--cuda-root PATH` | CUDA Toolkit prefix for a source build or existing runtime/check. |
| `--rocm-root PATH` | ROCm/HIP SDK prefix for a source build. |
| `--metal-include PATH` | Directory containing `Metal/Metal.hpp` for a source build. |
| `--acpp-cmake-arg NAME=VALUE` | Extra AdaptiveCpp source-build setting; repeat as needed. |

### Python extension options

| Option | Meaning |
| --- | --- |
| `--python_bindings` | Build and install `SuperNovaBind` for the active CPython. |
| `--with-cli` | Include the CLI alongside bindings or tests. |
| `--stage-bindings` | Build and import-check bindings without installing into site-packages. |
| `--install-bindings-only` | Install an existing built extension without compiling. |
| `--module PATH` | Select the extension file with `--install-bindings-only`. |
| `--pybind11-source PATH` | Use a local pybind11 source checkout. |
| `--fetch-pybind11` | Permit CMake to fetch the pinned pybind11 version. |

The CLI accepts hyphenated aliases for the main underscore flags (e.g. `--cpu-acpp`, `--python-bindings`, `--auto-all`); the legacy typo `--just_supenova` is also accepted. `--custom_acpp="PATH"`, `--custom_acpp "PATH"` and `--custom_acpp:"PATH"` work. Do not combine `--custom_acpp` and `--acpp-prefix`.

## 4. Important options explained

**`--check` vs `--rebuild-acpp`.** A check may compile a small device test but does not compile the main targets or build AdaptiveCpp from source. A rebuild configures and installs AdaptiveCpp, checks it, then builds the requested SuperNova targets. They cannot be combined. `--just_supernova` also cannot be combined with `--rebuild-acpp`.

**`--acpp-prefix` vs `--acpp-source`.** A prefix contains an already-installed package (libraries, `acpp-info`, CMake configuration). A source folder contains AdaptiveCpp's `CMakeLists.txt`. With `--rebuild-acpp`, the prefix becomes the destination; otherwise it selects the installed package. The default destination is `<build>/_deps/adaptivecpp-install`. Do not delete that directory if you want to reuse the compiler.

**`--llvm-version`, `--llvm-prefix`, `--llvm-tag`.** On Linux/macOS, choose an official LLVM/Clang release with matching development libraries. The source checkout determines the supported range (fallback 15–21; Windows source builds require at least 18). On Windows the default missing-source checkout is `llvmorg-20.1.8`. Existing LLVM source is checked against your requested major/tag, not silently replaced. The Windows bootstrap is reused when valid; new managed bootstraps live in `external/llvm-bootstrap`, and existing integrated builds may still use their legacy bootstrap inside `_deps`. Use `--llvm-prefix` only with `--rebuild-acpp` on Windows to supply a suitable bootstrap, not to select the final installed compiler. Force a managed bootstrap refresh only with `--rebuild-acpp --rebuild-llvm-bootstrap` and no `--llvm-prefix`.

**`--cuda-root`, `--rocm-root`, `--metal-include`.** These point to development SDKs, not driver installers. `--cuda-root` is also accepted with an existing toolchain, including `--check`; it sets runtime search paths, not the compiled backend or its SDK ABI. ROCm and Metal overrides, `--acpp-source` and `--acpp-cmake-arg` require `--rebuild-acpp`. If no CUDA path is supplied, the installer tries the selected toolchain's recorded SDK, matching CMake cache, environment and `nvcc`. Use the same compatible SDK as the source build.

**`--fresh` and `--jobs`.** A cache contains CMake's remembered paths and options. A reset does not deliberately delete `_deps`. An internal device probe refreshes when its compiler/package changes. A different main compiler may require `--fresh` or a new build directory. Build jobs are compiler concurrency, not GPU threads; LLVM compilation can consume substantial RAM and disk space. Start with 4–8 if memory is limited.

**`--acpp-cmake-arg` vs `--cmake-arg`.** The first configures AdaptiveCpp and its integrated LLVM source build; the second configures SuperNova. For example, `--acpp-cmake-arg "CMAKE_MT:FILEPATH=C:/path/to/mt.exe"` selects the Windows manifest tool for the integrated build, while `--cmake-arg SUPERNOVA_ENABLE_NUMA=OFF` changes SuperNova. Do not override variables owned by the installer through these escape hatches. Use `--prefix-path` for package prefixes.

**`--python_bindings`.** Uses the interpreter running the installer, not whichever Python CMake happens to find. Install matching CPython headers and pybind11 first. `--stage-bindings` requires a binding request; `--core-only` cannot be combined with bindings or `--with-cli`. Use `--install-bindings-only` with the same Python and build directory, optionally `--module`; do not add build or SDK flags to this install-only command.

## 5. Backends and SDK paths

These are the backends accepted by the current installer, not a guarantee of support on every GPU. See the [upstream requirements](https://adaptivecpp.github.io/AdaptiveCpp/installing/) for the exact AdaptiveCpp revision and compiler/SDK pairing.

| Backend | Where to try | Requirements / path selection |
| --- | --- | --- |
| `cuda` | Windows, Linux, WSL | NVIDIA driver, CUDA Toolkit, LLVM NVPTX; `--cuda-root PATH`. |
| `hip` | Linux, supported native Windows setups | ROCm/HIP SDK, AMDGPU, supported driver and device bitcode; `--rocm-root PATH`. |
| `opencl` | Linux, supported Windows setups | OpenCL headers, loader, vendor ICD, SPIR-V translator and USM; `--prefix-path PATH` or explicit `OpenCL_INCLUDE_DIR` / `OpenCL_LIBRARY`. |
| `level-zero` | Linux | Level Zero loader/headers, Intel GPU driver, matching SPIR-V translator; use `--prefix-path`. |
| `vulkan` | Linux | Experimental, compatible Vulkan SDK/driver and SPIR-V tools. |
| `metal` | macOS | Experimental, supported Apple hardware/OS and metal-cpp headers; `--metal-include PATH`. |
| `auto` | Supported OS | Ask AdaptiveCpp to discover available SDKs/devices; respects existing visibility settings. |

OpenMP is the CPU backend; use `--cpu_acpp`, not `--backend omp`. Explicit GPU profiles turn off other detected GPU backend flags when rebuilding. `--backend auto` cannot be mixed with explicit names. For an OpenMP-only prebuilt package that lacks generic compiler support, try `--cpu_acpp --acpp-targets omp.library-only` if supported by that package.

Typical Toolkit locations are `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.3`, `/usr/local/cuda`, `/opt/rocm`, and the Windows `HIP_PATH` environment variable. For Intel use the SDK's actual headers and loader/library paths (there is no `--intel-root` flag); the runtime driver is a separate installation. Do not add NVIDIA driver stubs to `LD_LIBRARY_PATH`. WSL uses the Windows NVIDIA driver with a Linux CUDA Toolkit; see [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/).

## 6. Common commands (copy and adapt)

### A. Native CPU or library only

```bash
python install-supernova.py --just_supernova --jobs 8 native-build
python install-supernova.py --core-only library-build
```

The first builds the CLI and its C++ library. The second avoids the CLI and its UseCase submodule dependency.

### B. AdaptiveCpp CPU from source on Linux

```bash
python3 install-supernova.py --rebuild-acpp --cpu_acpp --llvm-version 18 --jobs 8 cpu-build-linux
```

Install the LLVM 18 development packages first. For Windows use `python`, `--llvm-version 20` and `cpu-build-windows`; the installer prepares integrated LLVM. No GPU SDK is needed for this CPU profile.

### C. Windows CPU + CUDA source build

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
    "build-supernova-windows" `
    2>&1 | Tee-Object -FilePath ".\supernova-build.log"
```

Use the actual SDK and manifest tool paths. The backticks continue PowerShell lines; `Tee-Object` saves a log while showing output and is not an installer argument. The `CMAKE_MT` override is optional. LLVM source preparation, bootstrap reuse/build, integrated build, device checks and SuperNova compilation happen in that order. The first build is expensive; rerun incrementally if interrupted.

### D. Check and reuse the Windows build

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

### E. Linux / WSL CPU + CUDA

```bash
python3 install-supernova.py \
    --rebuild-acpp --cpu_acpp --gpu_acpp --backend cuda \
    --llvm-version 18 --cuda-root /usr/local/cuda --jobs 8 gpu-build-linux
```

Bash/Zsh use backslash, not PowerShell backtick. Confirm `nvcc --version` and the Toolkit path in WSL itself.

### F. AMD GPU with ROCm on Linux

```bash
python3 install-supernova.py --rebuild-acpp --cpu_acpp --gpu_acpp --backend hip --llvm-version 18 --rocm-root /opt/rocm --jobs 8 hip-build-linux
```

LLVM 18 here is an example; replace it with the major compatible with your ROCm version and AdaptiveCpp. If the build needs an explicit bitcode directory, add `--acpp-cmake-arg "ROCM_DEVICE_LIBS_PATH=/opt/rocm/amdgcn/bitcode"` after verifying the directory. On supported Windows HIP SDK combinations, use PowerShell `--rocm-root "$env:HIP_PATH"` (if set) and a compatible Windows LLVM tag/major. Follow the vendor's runtime DLL setup; the installer does not bundle arbitrary ROCm DLLs.

### G. Intel GPU via OpenCL or Level Zero

```bash
python3 install-supernova.py --rebuild-acpp --cpu_acpp --gpu_acpp --backend opencl --llvm-version 18 --jobs 8 opencl-build-linux
python3 install-supernova.py --rebuild-acpp --cpu_acpp --gpu_acpp --backend level-zero --llvm-version 18 --jobs 8 ze-build-linux
```

Choose one command. Install a compatible SPIR-V translator and the vendor driver/loader first. When the SDK is not found automatically, add `--prefix-path /actual/sdk/prefix`. For OpenCL, you can also add `--acpp-cmake-arg "OpenCL_INCLUDE_DIR=/actual/include" --acpp-cmake-arg "OpenCL_LIBRARY=/actual/lib/libOpenCL.so"` (use the real `.lib` on Windows). A prefix alone does not install drivers. Level Zero is a Linux installer option. Upstream support depends on the revision.

### H. macOS AdaptiveCpp

```bash
python3 install-supernova.py --cpu_acpp --acpp-prefix /actual/acpp/prefix mac-sycl-build
```

For a compatible standalone source build, use `--rebuild-acpp --cpu_acpp --llvm-prefix /actual/llvm/prefix` instead of the existing AdaptiveCpp prefix. If generic JIT fails, use the upstream integrated LLVM build (see [manual guide](../docs-source/MenualBuild.md)). For Metal, add `--gpu_acpp --backend metal` to the reuse command, or `--metal-include /actual/metal-cpp` to an appropriate source build. Hardware and OS support must be verified.

### I. Python bindings: build, stage or install

```bash
python -m pip install pybind11
python install-supernova.py --python_bindings bindings-build
python -I -c "import SuperNovaBind; print(SuperNovaBind.__file__)"
```

If you want to keep the extension in the build directory first:

```bash
python install-supernova.py --python_bindings --stage-bindings staged-build
python install-supernova.py --install-bindings-only staged-build
```

Add `--with-cli` for the executable; add explicit CPU/GPU modes and an existing `--acpp-prefix` for SYCL bindings. The editable Python integration (`python -m pip install -e "./integrations[dev]"`) is a separate step and does not compile the native extension.

### J. Check an optional CMake package

```bash
python install-supernova.py --just_supernova --core-only --check --require-package Boost=1.74 --prefix-path /actual/dependency/prefix dependency-check
```

This checks whether CMake can find an installed Boost package of at least that version. The C++ test build below has its own repo-local Boost headers and needs no installed package.

### K. Run C++ correctness tests

Run any of these from the repository root in PowerShell, Bash or Zsh. Use `python3` where required.

```bash
python install-supernova.py --run-tests test-build
python install-supernova.py --test-prefix Dense test-build
python install-supernova.py --test-prefix FabricExecution --no-fetch-boost test-build
```

A test request defaults to native CPU and builds the test executable and core library. Add `--with-cli` if you also want the legacy UseCase executable, or `--python-bindings` if you also want the Python extension. You can request AdaptiveCpp with the usual device flags. These Boost suites exercise host-side correctness even in an AdaptiveCpp build. Use the CLI's `--gpu-banks` command for the dedicated GPU check.

| Suite | What it checks |
| --- | --- |
| `DenseModelIR` | Stored model metadata, legacy decoding, binding ranges and graph references. |
| `DensePass` | Write permissions and resident-region bounds. |
| `FabricExecution` | Read leases, exclusive epochs and recovery from a poisoned gate. |

A prefix matches suite names from the beginning, so `Dense` selects both Dense suites. A prefix that matches nothing fails the command. `--build-tests --check` checks configuration and headers without building the executable.

Boost.Test is compiled into `SuperNovaTests` from headers. On the first test build, CMake downloads the [Boost 1.88.0 release archive](https://archives.boost.io/release/1.88.0/source/), verifies its SHA-256 and extracts the headers and license into `external/boost/boost_1_88_0`. All build directories in the checkout reuse that folder. For an offline setup, transfer and extract that release under `external/boost`. Confirm the path is `external/boost/boost_1_88_0/boost/test/included/unit_test.hpp`, then add `--no-fetch-boost`. The ordinary core, CLI and bindings builds skip this download.

To list or rerun suites without rebuilding:

```bash
ctest --test-dir test-build -N
ctest --test-dir test-build -C Release --output-on-failure --no-tests=error
ctest --test-dir test-build -C Release --output-on-failure --no-tests=error -R "^Dense"
```

To run one Boost case, pass `--run_test=DenseModelIR/ReadsVersionOneMetadata` to `./test-build/SuperNovaTests` (PowerShell executable path `.\test-build\SuperNovaTests.exe`).

## 7. Verify and troubleshoot

Run the CLI from its actual build folder, then run its `--gpu-banks` mode for GPU builds. A passing small SYCL kernel does not prove device USM, coherent atomics or all DenseMutation behavior. Exit code 77 indicates a skipped GPU-bank test, not a passing test.

On Windows the installer deploys AdaptiveCpp runtime DLLs and plugins in their expected layout, the selected CUDA runtime DLL, generic JIT bitcode and LLVM tools. It checks ownership/checksums to avoid overwriting unrelated files. The Windows device probe uses a temporary deployed runtime and fresh cache, and the CUDA-specific probe limits PATH to Windows system folders to test the deployed files. Keep the original toolchain and SDK available; other vendor runtime dependencies may still require their own setup.

| Symptom | First action |
| --- | --- |
| `ninja` not found | Install Ninja through OS, pip or Conda and check `ninja --version`. |
| `command not found` for flags | Use `\` in Bash/Zsh and backticks in PowerShell, or one line. |
| Wrong compiler or package | Read the printed AdaptiveCpp prefix; set `--acpp-prefix` explicitly. |
| CMake cache mismatch | Use `--fresh` or a new project folder, not a full LLVM rebuild. |
| `GLIBCXX_3.4.32 not found` | Match the system C++ runtime or rebuild AdaptiveCpp on that Linux distro. Do not overwrite system libraries. |
| GPU invisible | Check `acpp-info -l`, driver and SDK; remove stale visibility masks. |
| Error 126 on Windows | Check missing/transitive DLLs with `dumpbin /DEPENDENTS` or `llvm-readobj --coff-imports`. |
| Missing `libkernel-sscp-ptx-full.bc` | Re-run deployment using the selected complete toolchain; do not copy just DLLs. |
| Exit `3221226505` / `0xC0000409` | Windows fail-fast: set `$env:ACPP_DEBUG_LEVEL = "3"` and rerun `--check` to diagnose. |
| Import error | Activate the Python used to configure the bindings and check dependent libraries. |

To list devices, run `acpp-info -l` from the chosen prefix with its vendor runtime search paths configured. For CPU isolation set `ACPP_VISIBILITY_MASK=omp` (`$env:ACPP_VISIBILITY_MASK = "omp"` in PowerShell). Remove the mask for full device enumeration. Use the [manual guide](../docs-source/MenualBuild.md) for more checks.

## 8. IntelliSense and clangd

The editor database is machine-local: it contains real compiler, SDK, include,
source and working-directory paths. Do not copy it between Windows and WSL or
between checkouts. The Python generator and workspace settings are portable.

From the repository root, generate a native CPU + Boost.Test editor configuration
without compiling SuperNova (CMake and a C++20 compiler are still required):

```bash
python IntelliSenseCompDB.py editor-build --configure
```

This calls the normal installer in `--build-tests --check` mode, then creates
the active `.vscode/compile_commands.json`. Boost headers are reused or downloaded
by CMake; no Boost binaries are installed. A folder name is relative to the
checkout, even when invoked from another working directory.

For an AdaptiveCpp build, pass installer options after `--`:

```bash
python IntelliSenseCompDB.py editor-acpp --configure -- --cpu_acpp --gpu_acpp
python IntelliSenseCompDB.py editor-cuda --configure -- --gpu_acpp --backend cuda
```

The requested device probes must pass. To reuse an existing installation,
supply `--acpp-prefix PATH` after `--`. Add `--no-fetch-boost` after `--` for
offline configuration with existing Boost headers. Use a new folder if the
compiler changes. For an existing matching build, regenerate without configuring:

```bash
python IntelliSenseCompDB.py editor-build
python IntelliSenseCompDB.py editor-build --no-activate
```

With no directory the tool uses `build-supernova-windows`,
`build-supernova-linux`, or `build-supernova-macos`. The direct script
`install-files/IntelliSenseCompDB.py` accepts the same arguments.
The normal installer also refreshes the database after successful configuration,
including `--check`, unless `--no-intellisense` is supplied.

Each build has a separate editor snapshot under `.vscode/*-intellisense/`,
including the generated `.tpp` preambles. Only the active database is used by
the workspace settings. Switching configurations replaces it, unless
`--no-activate` is supplied. The original CMake database is never changed.
Test commands retain the real Boost include root, test header root and
definitions from CMake. A production-only build intentionally has no test
commands. The generator rejects foreign/stale CMake cache paths instead of
guessing replacements.

Open the repository root in VS Code on the same OS that configured the build.
For WSL, open it using Remote - WSL (`code .` from WSL). The supplied settings
select clangd and disable Microsoft's competing C++ language engine. Install
clangd on that host, then run **clangd: Restart language server** after switching
builds. If you prefer Microsoft's C/C++ extension, disable clangd for the
workspace and change `C_Cpp.intelliSenseEngine` to `default`; its configuration
points to the same active database. A separate Clang executable is optional
for MSVC commands; `--clang PATH` can explicitly select one. Nonstandard
compiler installations may need a local clangd `--query-driver` allowlist for
the exact trusted compiler.

Generated database files and template preambles should not be committed.
`.vscode/.gitignore` ignores new generated files; if these files are already
tracked, remove them from the Git index separately without deleting your
local copies. Keep workspace settings tracked.

## 9. Updating the installer

| Component | Responsibility |
| --- | --- |
| Root `install-supernova.py` | Forward commands to the installer package. |
| `supernova_install/cli.py` | Parse flags, validate combinations, select stages. |
| `supernova_install/common.py` | Paths, subprocesses, CMake commands, cache checks and locks. |
| `supernova_install/toolchain.py` | Find tools, activate MSVC, verify LLVM/Clang. |
| `supernova_install/cuda_runtime.py` | Find CUDA SDK and set runtime paths. |
| `supernova_install/adaptivecpp.py` | Discover/build AdaptiveCpp, compile and execute device probes. |
| `supernova_install/windows_llvm.py` | Prepare/reuse bootstrap and configure integrated LLVM. |
| `probe/` | Small SYCL kernel smoke test. |
| `require-packages.cmake` | Optional versioned package checks. |
| `adaptivecpp-launcher.cmake`, `windows-llvmPasses.cmake` | Fix launcher path quoting and static LLVM link compatibility. |
| `supernova_install/project.py` | Configure and build SuperNova targets. |
| `supernova_install/bindings.py` | Find ABI-matched module, install and verify imports. |
| `supernova_install/windows_runtime.py` | Deploy DLLs, plugins and JIT resources safely. |
| `IntelliSenseCompDB.py` | Generate editor database. |

For a new C++ case, add `BOOST_AUTO_TEST_CASE` to the matching source in `core/tests`. For a new suite, create `SuiteNameTests.cpp` and add `SuiteName` to the CTest suite list in `core/tests/CMakeLists.txt`. Include `<boost/test/unit_test.hpp>` in case files. `TestMain.cpp` includes the framework implementation once.

For future oneMath integration, follow [oneMath's AdaptiveCpp instructions](https://uxlfoundation.github.io/oneMath/building_the_project_with_adaptivecpp.html) and verify each BLAS backend with the actual toolchain.

For future native wheels, a CMake-driving backend such as scikit-build-core can stage the `SuperNovaPython` component. Today `cmake --install x --config Release --component SuperNovaPython --prefix staging` stages the extension, not a complete redistributable wheel. A wheel needs ABI checks, appropriate runtime bundling, license review and a clean-environment import test.

When changing the installer, test native CLI, binding installation in a fresh environment, paths with spaces, missing tools, and actual AdaptiveCpp CPU/GPU execution. Use native Windows/macOS runners and a GPU-equipped test machine where applicable. Run `python -m unittest discover -s install-files/tests -v` if your checkout contains installer regression tests (the supplied source snapshot does not include that directory).

## 10. Check available AdaptiveCpp devices and binaries after installation

AdaptiveCpp provides `acpp-info`, a small executable that lists the runtime backends and devices available on your machine. You do not need to rebuild SuperNova to use it. Run the following commands from the repository root after activating your Python environment.

The examples use the default build folders. If you used a custom folder such as `gpu-build-linux`, change the path accordingly. If you used `--acpp-prefix` or reused an older installation, use that actual AdaptiveCpp installation prefix instead. The installer prints the selected AdaptiveCpp package path during configuration. A native CPU-only build does not require AdaptiveCpp.

### A. Windows (PowerShell)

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

### B. Linux / WSL (Bash)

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

### C. Check a specific backend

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

### D. Understand the results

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

### E. Verify actual SuperNova CPU and GPU execution

After checking device discovery, use the installer to require a working CPU and CUDA kernel. These examples explicitly reuse the AdaptiveCpp prefix selected above; they do not rebuild AdaptiveCpp.

Windows:

```powershell
python install-supernova.py --check --cpu_acpp --gpu_acpp --backend cuda --acpp-prefix "$acpp" build-supernova-windows
& ".\build-supernova-windows\SuperNova.exe" --gpu-banks
& ".\build-supernova-windows\SuperNova.exe"
```

Linux / WSL:

```bash
python3 install-supernova.py --check --cpu_acpp --gpu_acpp --backend cuda --acpp-prefix "$acpp" build-supernova-linux
./build-supernova-linux/SuperNova --gpu-banks
./build-supernova-linux/SuperNova
```

Use the actual project build folder and add `--cuda-root` with the matching SDK path if needed. For a different GPU backend, replace `cuda` with the appropriate installer backend name. For CPU-only verification, omit `--gpu_acpp --backend cuda` and the `--gpu-banks` command.

`--check` does not build or update the SuperNova executable. If the executable is missing or outdated, first run the corresponding installer command without `--check`.

| Check | What a successful result establishes |
| --- | --- |
| Backend plugin listing | Runtime backend files are installed. |
| `acpp-info -l` | AdaptiveCpp loads the backend and discovers devices. |
| Installer `--check` | The requested SYCL CPU/GPU probe compiles and executes. |
| `SuperNova --gpu-banks` | The dedicated SuperNova device-USM and descriptor-bank test passes (exit 0). Exit 77 means skipped. |
| `SuperNova` | The full DenseMutation test suite passes for the selected execution paths. Check the printed `Backend: GPU` or `Backend: CPU` messages to see which path actually ran. |

A detected GPU is not the same as a verified GPU execution path. Run the applicable checks before reporting a backend as working.
