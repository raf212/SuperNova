# SuperNova C++ tests

[Home](../../readme.md) · [Core builds](../readme.md) · [Installer arguments](../../install-files/readme.md) · [Editor setup](../../.vscode/readme.md)

The optional test target uses header-only Boost.Test for C++ assertions and CTest for suite selection and execution. It links `SuperNova::Core`, not the legacy CLI, and does not require the UseCase submodule or compiled Boost libraries.

## Build and run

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

### Boost headers

Boost.Test is compiled into `SuperNovaTests` from headers. On the first test build, CMake downloads the [Boost 1.88.0 release archive](https://archives.boost.io/release/1.88.0/source/), verifies its SHA-256 and extracts the headers and license into `external/boost/boost_1_88_0`. All build directories in the checkout reuse that folder. For an offline setup, transfer and extract that release under `external/boost`. A system Boost installation is not the discovery mechanism for this snapshot. Confirm the path is `external/boost/boost_1_88_0/boost/test/included/unit_test.hpp`, then add `--no-fetch-boost`. The ordinary core, CLI and bindings builds skip this download.

### Rerun suites with CTest

To list or rerun suites without rebuilding:

```bash
ctest --test-dir test-build -N
ctest --test-dir test-build -C Release --output-on-failure --no-tests=error
ctest --test-dir test-build -C Release --output-on-failure --no-tests=error -R "^Dense"
```


### Compile without running

```bash
python install-supernova.py --build-tests test-build
python install-supernova.py --build-tests --check test-build
```

The second command configures only (it may download headers). Do not combine `--check` with `--run-tests` or `--test-prefix`. For an existing compatible AdaptiveCpp install:

```bash
python install-supernova.py --cpu-acpp --backend cuda --run-tests test-build-cuda
```

For an AdaptiveCpp build, the requested [dependency probes](../../install-files/BuildTest/readme.md) run before the tests. For source builds or other backends follow the [core guide](../../external/AdaptiveCpp.md#build-adaptivecpp-and-supernova) and add the test option. The current Boost suites are host-side checks, not GPU training tests.

### Read the output

CTest registers three suites containing ten Boost cases in this snapshot. All three suites passed in the native Debian 13 validation. `ctest --test-dir test-build --verbose` prints successful suite output too; a nonzero result indicates failure. For individual assertions, run the executable directly:

```bash
./test-build/SuperNovaTests --log_level=all
./test-build/SuperNovaTests --run_test=DenseModelIR/ReadsVersionOneMetadata
```

PowerShell: use `& ".\test-build\SuperNovaTests.exe"` with the same options. `--test-prefix` filters CTest suite names, not individual case names; all source files still compile. A prefix with no matching tests is an error.

## Troubleshoot CTest

| Symptom | What to check |
| --- | --- |
| Boost download or missing header error | Check the [pinned Boost layout](#boost-headers). Use `--no-fetch-boost` after placing the headers there. |
| CTest reports zero tests | Verify that `SUPERNOVA_BUILD_TESTS=ON` in that build's CMake cache and use `ctest --test-dir test-build -N`. |
| Test executable is missing | Run `--build-tests` without `--check`, then rerun CTest against the same folder and build configuration. |
| A suite fails | Rerun with `--output-on-failure`. Use the executable's `--run_test=Suite/Case` option for a single case. |
| An AdaptiveCpp probe fails first | Fix the reported device before running the host suites. See [dependency probes](../../install-files/BuildTest/readme.md). |

## Add a test

```text
core/tests/
├── CMakeLists.txt
├── BoostTestHeaders.cmake
├── TestMain.cpp
├── StaticAsserts.hpp
├── Models/ModelIR/
│   ├── DenseModelIRTests.cpp
│   └── DensePassTests.cpp
└── NeuromorphicTimeSpace/FabricExecutionTests.cpp
```

`TestMain.cpp` includes `<boost/test/included/unit_test.hpp>` once to provide `main()`. Other translation units use `<boost/test/unit_test.hpp>`. For a new suite create `SuiteNameTests.cpp` in the relevant subsystem directory, declare `BOOST_AUTO_TEST_SUITE(SuiteName)` and add its full source path to `test_sources` in `CMakeLists.txt`. The CTest name is derived by removing `Tests` from the filename; keep suite and filename aligned.

```cpp
#include <boost/test/unit_test.hpp>

BOOST_AUTO_TEST_SUITE(Example)
BOOST_AUTO_TEST_CASE(ArithmeticExample)
{
    BOOST_TEST(2 + 3 == 5);
}
BOOST_AUTO_TEST_SUITE_END()
```

This is a syntax example, not a new project test. Use `BOOST_REQUIRE` for prerequisites that must hold before continuing, `BOOST_TEST` for assertions, and `BOOST_CHECK_THROW` for rejection paths. Keep compile-time checks in `StaticAsserts.hpp` and benchmarks separate from correctness tests.

## Legacy CLI and GPU checks

Build the CLI using the [core guide](../readme.md). The executable currently calls `DenseMutationKit::RunAll` from UseCase. The commands below assume an existing CLI built in `gpu-build-windows` or `gpu-build-linux` with the intended GPU toolchain:

```powershell
& ".\gpu-build-windows\SuperNova.exe" --gpu-banks
& ".\gpu-build-windows\SuperNova.exe"
```

```bash
./gpu-build-linux/SuperNova --gpu-banks
./gpu-build-linux/SuperNova
```

For CPU-only builds run the CLI without `--gpu-banks`. For the GPU-bank check, exit 0 means pass; exit 77 means skipped (no eligible GPU with device-USM support), not a pass. The full CLI runner prints its selected CPU/GPU paths; do not infer that every test ran on the GPU merely because AdaptiveCpp is enabled. For device discovery and runtime loader errors see [core diagnostics](../../external/AdaptiveCpp.md#verify-and-troubleshoot-adaptivecpp).

## Direct CMake build

```bash
cmake -S core -B manual-tests -G Ninja -DCMAKE_BUILD_TYPE=Release -DSUPERNOVA_BUILD_CLI=OFF -DSUPERNOVA_BUILD_TESTS=ON
cmake --build manual-tests --target SuperNovaTests --parallel 4
ctest --test-dir manual-tests -C Release --output-on-failure --no-tests=error
```

`SUPERNOVA_BUILD_TESTS` defaults OFF. `SUPERNOVA_FETCH_BOOST` defaults ON; set it OFF for offline builds with the pinned headers already extracted. For manual SYCL settings see the [manual toolchain guide](../../docs-source/MenualBuild.md#7-build-supernova-with-the-installed-adaptivecpp). For editor missing-header errors see [editor setup](../../.vscode/readme.md).
