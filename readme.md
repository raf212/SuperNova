[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE.txt)
<p align="center">
  <img src="./docs-source/SuperNova.png" alt="SuperNova Logo" width="650" />
</p>

# SuperNova

SuperNova is being designed as a **model-agnostic, learning-rule-agnostic, structurally mutable computational library**. Its foundation is a concurrently mutable directed acyclic graph (DAG) with CSR-like sparse computation, originally developed for Generalized Hierarchical Gaussian Filters (GHGF).

The long-term goal is to unify PyTorch-compatible dense modeling, fast backpropagation, memory-local predictive coding, Bayesian inference and continual structural learning through vendor-agnostic heterogeneous execution using AdaptiveCpp and optional numerical libraries. See the [model integration guide](integrations/readme.md#4-current-limitations-and-development) for the execution paths available today.

## 1. Install the prerequisites

For the installer, put **Git, Python 3.11+, CMake 3.24+, Ninja, and a C++20 toolchain** on your PATH. Windows oneMath uses CMake 3.25+. The dependency reference lists platform setup commands for [Windows](install-files/dependencies.md#windows-x64), [Linux and WSL](install-files/dependencies.md#linux--wsl-ubuntu-or-debian-example), and [macOS](install-files/dependencies.md#macos), including how to set up a [Python environment](install-files/dependencies.md#optional-python-environment). The native CPU core is the smallest build profile.

## 2. Download and check the tools

```bash
git clone --recurse-submodules https://github.com/raf212/SuperNova.git
cd SuperNova
python --version
cmake --version
ninja --version
```

From an existing checkout, run `git submodule update --init --recursive` when you need to initialize dependencies. Apply update ZIPs to a checkout. Use `python3` on Unix when your Python executable has that name. Run the guides' commands from the repository root unless a different directory is specified.

## 3. Your first build

| Goal | Command |
| --- | --- |
| Build the native CPU library | `python install-supernova.py --core-only native-library` |
| Build the native CPU library and CLI | `python install-supernova.py --just-supernova` |
| Check native compiler and CMake setup | `python install-supernova.py --just-supernova --core-only --check native-check` |

The library-only command creates a static library. The CLI uses the `external/UseCase` submodule and runs the DenseMutation demo and checks. From the repository root, run the executable in the default build directory for your OS.

| OS | Run the default CLI |
| --- | --- |
| Windows PowerShell | `& ".\build-supernova-windows\SuperNova.exe"` |
| Linux / WSL | `./build-supernova-linux/SuperNova` |
| macOS | `./build-supernova-macos/SuperNova` |

A final folder argument chooses another build directory. Give Windows, WSL and different compilers separate build folders.

### Add an optional feature

| Goal | Start here |
| --- | --- |
| SYCL CPU or GPU execution | [Install and check AdaptiveCpp](external/AdaptiveCpp.md#build-adaptivecpp-and-supernova) |
| CPU OpenBLAS or GPU BLAS | [Install and check oneMath](external/onemath.md) |
| Python extension | [Build and import SuperNovaBind](core/bindings/readme.md#build-and-install) |

## 4. Choose a guide

| I want to… | Read |
| --- | --- |
| Find the packages, SDKs and source revisions for a feature | [Dependency reference](install-files/dependencies.md) |
| Look up installer flags, reuse a build or diagnose a failed setup | [Installer reference](install-files/readme.md) |
| Build the C++ core and configure its targets | [Core build guide](core/readme.md) |
| Install OpenBLAS, cuBLAS or rocBLAS through oneMath | [oneMath guide](external/onemath.md) |
| Run the device or GEMM smoke probe | [Dependency probes](install-files/BuildTest/readme.md) |
| Build, filter or write C++ tests | [C++ testing guide](core/tests/readme.md) |
| Build, stage or import the native extension | [Bindings guide](core/bindings/readme.md) |
| Capture or evaluate a PyTorch model | [Python integration guide](integrations/readme.md) |
| Set up VS Code, clangd or an editor compilation database | [Editor guide](.vscode/readme.md) |
| Configure SuperNova directly with CMake | [Manual CMake guide](docs-source/MenualBuild.md) |
| Review verified platform experiments | [Windows 11](docs-source/verified-os/windows-11/Windows-11.md) · [Ubuntu 22.04](docs-source/verified-os/ubuntu-22.04-wsl-x86_64/Ubuntu22.04.md) |
| Look up storage terms | [Core terminology](docs-source/docs.md) |

For a failed installation, start with [the stage that failed](install-files/readme.md#5-troubleshooting-installer-orchestration). The table there routes toolchain, package, probe, linker and Python errors to the relevant guide.

## License

SuperNova is an independent open-source research project distributed under the Apache License, Version 2.0.

The project may be used, modified and redistributed for academic, personal and commercial purposes, subject to the conditions of the license.

See [LICENSE.txt](LICENSE.txt) for the complete license terms and [NOTICE](NOTICE) for applicable attribution information.

Third-party dependencies remain governed by their respective licenses.

Contributions are welcome. Academic authorship and research attribution are determined separately according to the significance of individual research contributions and the relevant publication guidelines.