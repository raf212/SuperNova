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

## Build SuperNova

Install Python 3.11+, Git, CMake 3.24+, Ninja and a platform C++20 toolchain From the repository root [help](docs-source/MenualBuild.md):

```text
git submodule update --init --recursive
python install-supernova.py --just_supernova
```

Use `--auto_any` to try installed AdaptiveCpp with a native CPU fallback.
Use `--cpu_acpp --gpu_acpp` to require both SYCL CPU and GPU execution.
Use `--python_bindings` to build and install the native extension for the active Python.

| Platform | Default CLI path |
| --- | --- |
| Windows | `build-acpp-windows/SuperNova.exe` |
| Linux or WSL | `build-acpp-linux/SuperNova` |
| macOS | `build-acpp-macos/SuperNova` |

A final positional path selects a custom build directory. The
[IntelliSense generator](install-files/readme.md#intellisense-and-clangd)
accepts the same path.

- [Installer commands and maintenance](install-files/readme.md)
- [Manual build and troubleshooting](docs-source/MenualBuild.md)

The old PowerShell and Bash installers are superseded by the root Python
entry point. Existing AdaptiveCpp installs can be selected with
`--acpp-prefix PATH`.
