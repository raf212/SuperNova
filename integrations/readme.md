# SuperNova Python integrations

[Home](../readme.md) · [Native bindings](../core/bindings/readme.md) · [Editor setup](../.vscode/readme.md)

This directory owns Python-facing model integration. The native `SuperNovaBind` extension exposes C++ storage and execution objects; the Python adapter uses those objects to represent model state and run PyTorch reference execution. They are separate layers and must not be confused with a fully native training backend.

## 1. Prepare the environment

Use the same Python environment as the native extension. First follow the [bindings installation guide](../core/bindings/readme.md#build-and-install). Then install the Python-side dependencies:

```bash
python -m pip install "torch>=2.7" "numpy>=1.26"
python -c "import SuperNovaBind, torch, numpy; print(SuperNovaBind.__file__); print(torch.__version__)"
```

Select an appropriate PyTorch build for your platform from the [PyTorch installation guide](https://pytorch.org/get-started/locally/). The current adapter stores and reconstructs CPU tensors; installing a CUDA-enabled PyTorch package does not turn it into SuperNova GPU-native training.

`pyproject.toml` defines `supernova-runtime` (currently `0.1.0.dev0`), Python 3.11+, Torch 2.7+, NumPy 1.26+ and CMake 3.24+. The optional `dev` extra includes Pyright, pytest, pip-tools, build and pybind11. The editable-install command intended by the project is:

```bash
python -m pip install -e "./integrations[dev]"
```

**Packaging note:** in this snapshot the setuptools search starts inside `integrations/` but includes `integrations*`, while `pytorch/` is directly inside that directory. The native extension is not built by this package, and the package discovery configuration may not install the intended namespace. Until packaging is validated/fixed, execute examples from the repository root (or put the checkout root on Python's module search path). Verify the actual import instead of assuming editable installation works from arbitrary directories.

### Diagnose an import or capture failure

| Symptom | What to check |
| --- | --- |
| `SuperNovaBind` is missing or its DLL fails to load | Verify the interpreter and compiled extension with the [binding troubleshooting guide](../core/bindings/readme.md#troubleshooting). |
| `integrations.pytorch` cannot be imported | Run from the checkout root and check `python -c "import integrations.pytorch.capture as c; print(c.__file__)"`. |
| Capture rejects parameters or buffers | Check dtype, CPU placement, initialization, strided layout and storage sharing in `parameters.py`. |
| PyTorch export fails | Confirm that the example arguments match `forward()`. Pass the model and the same inputs to PyTorch export to isolate graph errors. |

## 2. Responsibilities

| File | What it does |
| --- | --- |
| `pytorch/capture.py` | Export PyTorch topology, compute a fingerprint, optionally lower Linear/ReLU to a Dense operator graph, and coordinate model capture. |
| `pytorch/parameters.py` | Inspect CPU parameters and buffers, pack them into APC regions, create Fabric and describe native tensor bindings. |
| `pytorch/reference.py` | Attach a PyTorch module to native model state and provide explicit state load/store and functional execution. |
| `typings/SuperNovaBind/` | Type stubs for the native module; useful for Pyright, not executable bindings. |
| `InstallSuperNovaBindings.py` | Compatibility entry point; see [binding staging and installation](../core/bindings/readme.md#stage-or-reinstall-without-compiling). |
| `build-bookpy.ipynb` | Development notebook, not a required installation step. |

## 3. Capture and evaluate a model

A minimal intended source-level workflow, to run from the repository root after the import checks above:

```python
import torch
from torch import nn
from integrations.pytorch.capture import capture

module = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
module.eval()
x = torch.randn(3, 4)
dense = capture(module, example_args=(x,))
print(dense.forward(x))
```

This example was checked on Debian 13 with PyTorch 2.7.1 CPU and the staged `SuperNovaBind` extension. `capture_graph(module, example_args, example_kwargs=None)` returns a strict PyTorch `ExportedProgram`. `capture()` optionally exports the graph, constructs native storage, attaches the reference adapter and stores state. Pass `(x,)` for a single positional example input. `chunk_elements` controls packing capacity (default 4096); `segment_pool_path` optionally selects a storage path. The declared `DenseModelLike` protocol is narrower than the returned `DenseModel` implementation, so a static checker may need a type narrowing/cast when calling the concrete reference methods.

### Reference learning and state ownership

`DenseModel.load_state()` reconstructs independent CPU tensors. `forward_with_state(state, *args, **kwargs)` calls `torch.func.functional_call` and permits gradients to flow into the supplied tensors. `store_state(state)` explicitly commits a complete state mapping back into APC regions. There is no automatic write-through from PyTorch into APC storage. Keep the same state tensors for optimizer steps; loading a new state creates different tensor identities. Training modules with buffers must use the explicit state path rather than `forward()`.

The current reference adapter verifies the attached model structure/revision. If structure changes, reattach to a compatible model rather than assuming the old state or optimizer remains valid.

For an explicit reference training step with the example model above:

```python
state = dense.load_state()
optimizer = torch.optim.SGD(
    [tensor for tensor in state.values() if tensor.requires_grad], lr=0.01
)
optimizer.zero_grad()
prediction = dense.forward_with_state(state, x)
loss = nn.functional.mse_loss(prediction, torch.zeros(3, 2))
loss.backward()
optimizer.step()
dense.store_state(state)
```

PyTorch runs the optimizer and backward pass. The native Fabric stores the committed state. The reference SGD step was checked in the same Debian environment as the capture example.

## 4. Current limitations and development

- Capture validates initialized, strided CPU tensors and supported dtypes; it rejects distinct tensors sharing storage. Check `parameters.py` for the actual dtype map and native support before using lower-precision types.
- Export is PyTorch-owned. Native operator metadata lowering covers only a supported Linear/ReLU subset, not arbitrary ATen graphs. Model capture and packing are not proof of native execution coverage.
- The optional native BLAS package can be built with the SuperNova installer. See [oneMath dependencies](../external/onemath.md).
- The reference adapter uses explicit copies and PyTorch autograd. Native oneMath-backed forward/backward execution, automatic optimizer-state migration across mutations and unified GHGF/dense learning are development goals, not established end-to-end capabilities of this adapter.
- Some comments in `capture.py` still describe the reference adapter as unimplemented, although `reference.py` contains `DenseModel`. The actual definitions, not those stale comments, inform this guide.

For type checking, from `integrations/` run `pyright` after installing the developer tools; the configuration uses strict mode and `typings` as its stub path. Keep stubs consistent with the [native binding API](../core/bindings/readme.md#binding-api-and-implementation). For numerical and mutation regression work, add Python tests when the integration test infrastructure is implemented; the [C++ tests](../core/tests/readme.md) are separate.
