# Dependency probes

[Installer arguments](../readme.md) · [All dependencies](../dependencies.md) · [oneMath guide](../../external/onemath.md) · [C++ correctness tests](../../core/tests/readme.md)

The core calls [`CheckAtomics.cmake`](CheckAtomics.cmake) during configuration. It compiles and links [`atomics.cpp`](atomics.cpp) with the selected host compiler and retries with `libatomic` when needed. This check uses the core's CMake cache and works in plain builds without AdaptiveCpp.

The installer uses two small executables from this CMake project.

| Target | Check |
| --- | --- |
| `supernova-device-probe` | Runs a SYCL buffer kernel on the requested AdaptiveCpp CPU or GPU. |
| `supernova-onemath-probe` | Compares a padded FP32 GEMM with a C++ reference. CPU uses buffers and GPU uses device USM with event dependencies. |

Use `--check` with the same installer arguments as the build to configure the core and run
the requested probes. The executables live under `_deps/build-test/device` and
`_deps/build-test/onemath` inside the build directory. The device probe verifies kernel execution. The GEMM probe also checks numerical output and GPU device USM. For SuperNova's host tests and GPU descriptor-bank check see the [C++ testing guide](../../core/tests/readme.md).

To rerun both checks on Linux, use your actual build directory. Use `hip` in place of
`cuda` for the AMD path.

```bash
ACPP_VISIBILITY_MASK=omp  ./build-supernova-linux/_deps/build-test/device/supernova-device-probe cpu
ACPP_VISIBILITY_MASK=omp  ./build-supernova-linux/_deps/build-test/onemath/supernova-onemath-probe --cpu
ACPP_VISIBILITY_MASK=cuda ./build-supernova-linux/_deps/build-test/onemath/supernova-onemath-probe --gpu
```

The GEMM probe reports the device, expected result and actual result. Exit code `0` means
success, `1` means failure and `2` means invalid arguments. On native Windows, rerun
the device and GEMM checks through the installer so it can stage DLLs and the JIT resources.

## Build a standalone device probe

Use this path to diagnose an installed AdaptiveCpp toolchain without configuring the SuperNova core. In Bash, set `ACPP` and `CLANG` to the matching installed package and compiler. Pick the directory that actually contains `adaptivecpp-config.cmake` or `AdaptiveCppConfig.cmake`.

```bash
ACPP=/path/to/adaptivecpp-install
CLANG=/path/to/matching/clang++
cmake -S install-files/BuildTest -B manual-device-probe -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CLANG" \
    -DAdaptiveCpp_DIR="$ACPP/lib/cmake/AdaptiveCpp" -DACPP_CLANG="$CLANG" -DACPP_TARGETS=generic
cmake --build manual-device-probe --target supernova-device-probe --parallel 4
ACPP_VISIBILITY_MASK=omp ./manual-device-probe/supernova-device-probe cpu
ACPP_VISIBILITY_MASK=cuda ./manual-device-probe/supernova-device-probe gpu
```

Run the GPU command for an installed CUDA backend. Substitute the relevant visibility mask for another GPU, or omit that command for CPU-only. On native Windows use [installer verification](../readme.md#verify-an-installation) for DLL deployment. For package, device or runtime failures see [AdaptiveCpp diagnostics](../../external/AdaptiveCpp.md#verify-and-troubleshoot-adaptivecpp). For wrong GEMM results or missing adapters see [oneMath troubleshooting](../../external/onemath.md#troubleshoot-onemath).
