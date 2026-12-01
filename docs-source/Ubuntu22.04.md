## LINUX

### 1. Try to use python installer without installing `CMake`

got error → `ERROR: cmake was not found on PATH. Install CMake 3.24 or newer. For LLVM source builds, try CMake 3.31 first.`

```bash
python install-supernova.py --onemath --cpu-acpp --gpu-acpp
```

**resolve:** install cmake and try note we `didnt init the submodule manually` yet:

1. We ran → `python -m pip install 'cmake>=3.24' ninja`

2. We ran the starting command again
   1. report: We still dont have an `LLVM / clang` thats expected installer for now we will not install llvm yet.
   2. Auto installer ``recursivelu inits submodules``

### 2. Try to Install native library without installing LLVM.
1. First run :
```bash
python install-supernova.py --just-supernova
```
**RESULT** : ``ERROR: c++ was not found on PATH. Install a C++20 compiler and standard library, or provide --cxx PATH.``<br>
**REASON** : We didnt install ``build-essential / ninja ``

### 3. Install c++ build-essential and ninja  and riun the previous command in - 2
1. Runned command
```bash
sudo apt update
sudo apt install build-essential git cmake ninja-build python3 python3-venv

python install-supernova.py --just-supernova
```
**ERROR WE GET**
``Read the first compiler/linker diagnostic above. For C++ issues check the compiler and standard library. For Python check the active CPython, development files and pybind11. See docs-source/MenualBuild.md.``

2. RUNNED :
```bash
python install-supernova.py --core-only
```
**ERROR WE GET**
``Read the first compiler/linker diagnostic above. For C++ issues check the compiler and standard library. For Python check the active CPython, development files and pybind11. See docs-source/MenualBuild.md.``

**REASON**
Our current wsl have GCC-11 and dosent support c++ 20 atomic_ref -> what is a requirement. But thrown error is not specific

### 4. We install GCC 11 on ubuntu and try to run exect commands in - 2 and 3

1. RANNED:
```bash
sudo apt update
sudo apt install gcc-12 g++-12
python install-supernova.py --just-supernova
```
**Resolve**
We updated the install -> to select letest gcc and throw clear error. after that we get return <br>
```
[35/36] Linking CXX executable SuperNova
SuperNova CLI: /mnt/a/PAPER/USE_AND_DEPENDENCIES/UpdateSuperNova/ModelIR-SuperNova/build-supernova-linux/SuperNova
```
**UPDATE**
If gcc < 12 throws clear error next we well check Adaptivecpp installetion

### 5. Try to build the python bindings just on Gcc.
We get the expected pybind error.
**resolve**

```bash
python -m pip install pybind11
python -m pybind11 --cmakedir
```
**UPDATE**
Build succeeds

### 6. Try to run the tests without installing ADaptivecpp

```bash
python install-supernova.py --run-tests
```
**RESULT**
Test runs successfully.

### 7. Try to install ACpp without LLVM

```bash
python install-supernova.py --cpu-acpp
```
We get expected output -> ``Install an official matching LLVM/Clang release with LLVM and Clang CMake development files and OpenMP. Use --llvm-prefix PATH or --llvm-version N. See docs-source/MenualBuild.md for platform commands.``

**RESOLVE**
Install llvm - chek adaptivecpp-support - we are installing LLVM18 we ranned:
```bash
sudo apt install clang-18 llvm-18 llvm-18-dev libclang-18-dev libomp-18-dev lld-18 libboost-dev libboost-test-dev
```
**ERROR**
```bash
E: Package 'clang-18' has no installation candidate
E: Package 'llvm-18' has no installation candidate
E: Unable to locate package llvm-18-dev
E: Unable to locate package libclang-18-dev
E: Unable to locate package libomp-18-dev
E: Package 'lld-18' has no installation candidate
```
**SOLLUTION**
Updated installation guide ??

**UPDATE-01**
We got expect error of not using rebuild tag / not specifying a new directory its trying on the same directory `build-supernova-linux` - Example in my system. <br>
``ERROR: /mnt/a/PAPER/USE_AND_DEPENDENCIES/UpdateSuperNova/ModelIR-SuperNova/build-supernova-linux was configured with Ninja and /usr/bin/g++-12. Requested Ninja and /usr/lib/llvm-18/bin/clang++. Choose another build directory or use --fresh.``

### 7.1 Try to install AdaptiveCpp with rebuild tag same directory
```bash
python install-supernova.py --rebuild-acpp --cpu-acpp
```
If you have multiple llvm installed specify the version
```bash
LLVM_VERSION=18
python install-supernova.py \
    --cpu-acpp \
    --llvm-version "$LLVM_VERSION"
```
**UPDATE**
Adaptivecpp compiles for linux
**CHECK**
We ran the installetion checks for [linux](../external/AdaptiveCpp.md#linux--wsl-bash)
**OUTPUT**
Expected as we just installed for cpu.
``` bash
=================Backend information===================
Loaded backend 0: OpenMP
  Found device: AdaptiveCpp OpenMP host device
=================Backend information===================
Loaded backend 0: OpenMP
  Found device: AdaptiveCpp OpenMP host device

=================Device information===================
***************** Devices for backend OpenMP *****************
```
### 8. Try to impliment oneMath with AdaptiveCpp in same directory
1. Install [OpenBlas](../external/onemath.md#ubuntu-and-wsl-setup)

2. Runned:
```bash
python install-supernova.py --onemath --cpu-acpp
```
**RESULT**
Successfully 

### 9. Try to install AdaptiveCpp with cuda
1. we Installed [cuda-12.3](https://developer.nvidia.com/cuda-12-3-0-download-archive?target_os=Linux&target_arch=x86_64&Distribution=WSL-Ubuntu&target_version=2.0&target_type=deb_local)

2. We ranned
```bash
python install-supernova.py --cpu-acpp --gpu-acpp --backend cuda
```
**ISSUE**
If you didnt  used ``--rebuild-acpp`` then same directory will show error even if you have already installed cuda.

3. We ranned:
```bash
python install-supernova.py --rebuild-acpp --cpu-acpp --gpu-acpp --backend cuda
```
**CHECK**
We ran the installetion checks for [linux](../external/AdaptiveCpp.md#linux--wsl-bash)<br>
**OUTPUT**
```bash
=================Backend information===================
Loaded backend 0: CUDA
  Found device: NVIDIA GeForce RTX 3080
Loaded backend 1: OpenMP
  Found device: AdaptiveCpp OpenMP host device
=================Backend information===================
Loaded backend 0: CUDA
  Found device: NVIDIA GeForce RTX 3080
Loaded backend 1: OpenMP
  Found device: AdaptiveCpp OpenMP host device

=================Device information===================
***************** Devices for backend CUDA *****************
Device 0:
 General device information:
  Name: NVIDIA GeForce RTX 3080
```
### 10. Try to install onemath with cpu and gpu + run the boost test
1. We ranned:
```bash
python install-supernova.py --rebuild-onemath --cpu-acpp --gpu-acpp --backend cuda --run-tests
```
**OUTPUT**
```text
(SuperNova) raf@DESKTOP-V7DU7KB:/mnt/a/PAPER/USE_AND_DEPENDENCIES/UpdateSuperNova/ModelIR-SuperNova$ ./build-supernova-linux/SuperNova --gpu-banks

========== SuperNova DenseMutation tests ==========
Build: AdaptiveCpp enabled (backend selected per session)
[ RUN  ] RunDeviceBanks - GPU descriptor banks
[AdaptiveCpp Warning] kernel_cache: This application run has resulted in new binaries being JIT-compiled. This indicates that the runtime optimization process has not yet reached peak performance. You may want to run the application again until this warning no longer appears to achieve optimal performance.
    Descriptor values: 11, 22, 33 (expected 11, 22, 33)
[ PASS ] RunDeviceBanks (exit 0)
(SuperNova) raf@DESKTOP-V7DU7KB:/mnt/a/PAPER/USE_AND_DEPENDENCIES/UpdateSuperNova/ModelIR-SuperNova$ 
```
**RESULT**
We have resolved and Recorded dependencies for Ubuntu-22.04 might work on highier ubuntu versions but onemath dosent specifies
