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

### 3. We install GCC 11 on ubuntu and try to run exect commands in - 2 and 3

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