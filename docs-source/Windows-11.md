### SuperNova Onemath test with Adaptivecpp + LLVM 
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