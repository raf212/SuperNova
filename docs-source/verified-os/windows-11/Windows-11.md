# Windows 11 verification record

[Windows oneMath installation](../external/onemath.md#install-on-windows) · [AdaptiveCpp setup](../external/AdaptiveCpp.md#windows-x64)

These are the recorded manual recipes. The supplied `windows-onemath-build-vcpkg.log` ends with passing `openblas_cpu_gemm` and `cublas_cuda_gemm` tests. Its consumer configure reports Clang 20.1.8 and AdaptiveCpp 25.10.0. These results cover the PowerShell wrapper used in this record. The Python installer runs a separate deployment check.

### 1. SuperNova Onemath test with Adaptivecpp + LLVM (using conda)
1. Install openblas  on conda.

```powershell
conda install -c conda-forge openblas libopenblas -y
```

2. Try to run

```powershell
$root = (Get-Location).Path
$acpp = "$root\build-supernova-windows\_deps\adaptivecpp-install"

$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3"

$openblas = "$env:CONDA_PREFIX\Library"

$obInclude = "$openblas\include\openblas"

$obLibrary = "$openblas\lib\openblas.lib"

$env:Path = "$acpp\bin;$cuda\bin;$openblas\bin;$env:Path"

$mathRoot = "$root\build-onemath-windows-v3"

& .\external\oneMath\supernova-windows\onemath-win.ps1 `
    -AdaptiveCppPrefix $acpp `
    -CudaRoot $cuda `
    -OpenBlasRoot $openblas `
    -OpenBlasInclude $obInclude `
    -OpenBlasLibrary $obLibrary `
    -BuildRoot $mathRoot `
    -Jobs 18 `
    2>&1 | Tee-Object windows-onemath-build-v3.log

```


**TEST-PATHS**
```powershell
Test-Path "$obInclude\cblas.h"

Test-Path "$obInclude\openblas_config.h"

Test-Path $obLibrary

Test-Path "$cuda\lib\x64\cublas.lib"
```

### 2. SuperNova Onemath test with Adaptivecpp + LLVM (using vcpkg)


1. Install the vcpkg if you dont have it ot just check ``vcpkg --version``   

**install-vcpkg**
Clone and Install 

```powershell
git clone https://github.com/microsoft/vcpkg.git C:\dev\vcpkg

cd C:\dev\vcpkg
.\bootstrap-vcpkg.bat
```

Set environment veriable

```powershell
[Environment]::SetEnvironmentVariable("VCPKG_ROOT", "C:\dev\vcpkg", "User")

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")

if ($userPath -notlike "*C:\dev\vcpkg*") {
    [Environment]::SetEnvironmentVariable(
        "Path",
        "$userPath;C:\dev\vcpkg",
        "User"
    )
}
```
restert powershell<br>

2. Set veriables for installetion
```powershell
$root = (Get-Location).Path

$acpp = "$root\build-supernova-windows\_deps\adaptivecpp-install"

$cuda = $env:CUDA_PATH

$mathRoot = "$root\build-onemath-windows-vcpkg"

# Discover vcpkg
$vcpkgExe = (Get-Command vcpkg.exe -ErrorAction Stop).Source

$vcpkgRoot = if ($env:VCPKG_ROOT) {
    $env:VCPKG_ROOT
} else {
    Split-Path -Parent $vcpkgExe
}

$triplet = "x64-windows"

$openblas = Join-Path $vcpkgRoot "installed\$triplet"

# Verify package installation
$packages = & $vcpkgExe "--vcpkg-root=$vcpkgRoot" list openblas

if ($LASTEXITCODE -ne 0) {
    throw "vcpkg package query failed."
}

if (-not ($packages -match "^openblas:$triplet\s")) {
    throw "Install OpenBLAS using: vcpkg install openblas:$triplet"
}

# Discover headers
$header = Get-ChildItem `
    "$openblas\include" `
    -Recurse `
    -File `
    -Filter "cblas.h" |
    Where-Object {
        Test-Path "$($_.Directory.FullName)\openblas_config.h"
    } |
    Select-Object -First 1

# Discover release import library
$library = Get-ChildItem "$openblas\lib" -File |
    Where-Object {
        $_.Name -in @("openblas.lib", "libopenblas.lib")
    } |
    Select-Object -First 1

if (-not $header -or -not $library) {
    throw "OpenBLAS development files not found."
}

$obInclude = $header.Directory.FullName

$obLibrary = $library.FullName

Write-Host "vcpkg root       : $vcpkgRoot"
Write-Host "OpenBLAS root    : $openblas"
Write-Host "OpenBLAS headers : $obInclude"
Write-Host "OpenBLAS library : $obLibrary"

$packages

$env:Path = "$openblas\bin;$acpp\bin;$cuda\bin;$env:Path"
```

3. Install 
```powershell
& .\external\oneMath\supernova-windows\onemath-win.ps1 `
    -AdaptiveCppPrefix $acpp `
    -CudaRoot $cuda `
    -OpenBlasRoot $openblas `
    -OpenBlasInclude $obInclude `
    -OpenBlasLibrary $obLibrary `
    -BuildRoot $mathRoot `
    -Jobs 18 `
    2>&1 | Tee-Object windows-onemath-build-vcpkg.log
```



