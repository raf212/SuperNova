# SuperNova native Python bindings

[Home](../../readme.md) · [Core builds](../readme.md) · [Installer arguments](../../install-files/readme.md) · [Python integration](../../integrations/readme.md)

`SuperNovaBind` is the compiled pybind11 extension connecting Python to the C++ core. It is distinct from the Python-side PyTorch integration. Building it uses a separate PIC core (`atomiccim_core_pic`) so a normal native library does not need Python or PIC settings.

## Prerequisites

Complete the [common setup](../../readme.md#1-install-the-prerequisites). Activate the intended 64-bit CPython 3.11+ environment before configuring. Matching development headers (`Python.h`, `pyconfig.h`) and Windows Python import library are required; on Linux install the matching `python3-dev` if necessary. Conda typically provides these. Install pybind11:

```bash
python -m pip install pybind11
python -m pybind11 --cmakedir
```

Use `--pybind11-source PATH` for an existing source checkout or `--fetch-pybind11` to permit CMake to acquire its pinned release (v3.0.1 in this snapshot). PyTorch is not required to build the native extension.

## Build and install

```bash
python install-supernova.py --python-bindings bindings-build
python -I -c "import SuperNovaBind; print(SuperNovaBind.__file__)"
```

By itself, this builds native CPU bindings, without the CLI. Add `--with-cli` if needed. To build both CPU and GPU AdaptiveCpp bindings with the CLI, use an existing working toolchain:

```bash
python install-supernova.py --cpu-acpp --backend cuda --python-bindings bindings-cuda
```

For first-time accelerator builds, see [core builds](../readme.md#build-adaptivecpp-and-supernova). `--auto-all` requires both device probes, CLI and bindings. Add `--run-tests` if you also want the [C++ tests](../tests/readme.md). With tests requested, `--with-cli` or `--auto-all` is needed to include the CLI.

## Stage or reinstall without compiling

```bash
python install-supernova.py --python-bindings --stage-bindings staged-build
python install-supernova.py --install-bindings-only staged-build
```

Staging leaves the ABI-specific `.pyd` (Windows) or `.so` (Unix) in `<build>/python/<config>/` and checks the import. Install-only copies an existing matching extension into the active Python environment. `--module PATH` may select a particular compiled file. Keep the same interpreter and matching runtime libraries. To check which interpreter and ABI you are using, run:

```bash
python -c "import sys, sysconfig; print(sys.executable); print(sysconfig.get_config_var('EXT_SUFFIX')); print(sysconfig.get_path('platlib'))"
```

Then verify the installed import from a separate shell with the same environment using the [isolated import command](#build-and-install).

The checkout also contains the compatibility helper `python integrations/InstallSuperNovaBindings.py staged-build --no-build`. Without `--no-build` it can build `SuperNovaBind` in an already configured tree. Its options are positional `build_dir`, `--no-build`, `--config` (default Release), `--module` and `--no-verify` (which skips import validation).

## Binding API and implementation

```text
core/bindings/
├── CMakeLists.txt
├── headers/Bindings.hpp
├── src/Module.cpp
├── src/AdaptivePackedCellContainer/APC.cpp
├── src/NeuromorphicTimeSpace/Fabric.cpp
├── src/Models/ModelIR.cpp
├── src/Models/GHGF.cpp
├── src/SuperNovaComputeManager/Computer.cpp
└── templates/AdaptivePackedCellContainer/RegionCopies.tpp
```

| Python namespace | Responsibility |
| --- | --- |
| `SuperNovaBind.apc` | APC schemas, edges and numerical regions. |
| `SuperNovaBind.fabric` | Fabric allocation and APC creation. |
| `SuperNovaBind.models` | Model metadata, Dense ModelIR, tensor bindings and operator graph. |
| `SuperNovaBind.models.ghgf` | GHGF inference and learning entry points. |
| `SuperNovaBind.compute` | Runtime configuration, computer, checkpoint and transfer information. |

Inspect the exported namespaces with `help(SuperNovaBind.apc)` after `import SuperNovaBind`. Source registration in `src/Module.cpp` and the binding implementations are authoritative; [Python type stubs](../../integrations/typings/SuperNovaBind/) are editor aids and may lag the implementation. For high-level model capture, use the [integration guide](../../integrations/readme.md).

For optional oneMath on Linux or macOS, add `--onemath` to a binding build. Keep the selected native dependency prefixes available at import time. See [oneMath runtime setup](../../external/onemath.md#custom-paths-and-runtime-loading).

## Troubleshooting

| Error | Check |
| --- | --- |
| Cannot find Python development files | Activate the intended complete CPython environment; check headers and import library. |
| pybind11 not found | Install it in that environment, specify its source, or permit the pinned fetch. |
| Different Python in CMake cache | Use a new build or reconfigure with the correct interpreter. Never rename an extension to fake ABI compatibility. |
| Module not found / import loads wrong file | Check `sys.executable` and `SuperNovaBind.__file__`; use the isolated import above. |
| Missing DLL / shared library | Use the matching AdaptiveCpp installation and vendor runtime; inspect dependencies using `dumpbin`, `ldd` or `otool -L`. |
| Permission or DLL ownership conflict | Use a dedicated environment; do not blindly overwrite shared libraries. |

The installer verifies the ABI and import location. Windows deployment tracks runtime files and checksums; an extension alone is not a complete portable GPU distribution.

## Direct CMake build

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

The output is a `.pyd` on Windows or an ABI-tagged `.so` on Unix. For AdaptiveCpp bindings, use a separate build/output folder and replace `SUPERNOVA_ENABLE_ADAPTIVECPP=OFF` with the compiler, package, target and IPO options from the [manual AdaptiveCpp guide](../../docs-source/MenualBuild.md#7-build-supernova-with-the-installed-adaptivecpp). For CLI + bindings set `SUPERNOVA_BUILD_CLI=ON` and build both targets (`--target SuperNova SuperNovaBind`).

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

For Python-side package setup see the [integration guide](../../integrations/readme.md).

## Future distribution

`SUPERNOVA_BUILD_PYTHON` and `SUPERNOVA_FETCH_PYBIND11` default OFF in CMake. `PYBIND11_DIR` selects a local checkout; `SUPERNOVA_PYTHON_OUTPUT_DIR` selects the build output. The CMake install component `SuperNovaPython` stages the native extension, not a redistributable wheel. A future wheel builder (for example scikit-build-core) needs ABI checks, runtime bundling, licensing and clean-environment tests. See [editor setup](../../.vscode/readme.md) for native binding source IntelliSense.
