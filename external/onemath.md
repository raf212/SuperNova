# Linux trials

## 1 MEnual build command used for linux ubuntu USING CPU ATLAS + adaptivecpp first trial.
Issue:
    i. atlas fails c function mangling and shoulndnt be used at any cost 
```bash
sudo apt update

sudo apt install -y \
    libblas-dev \
    liblapack-dev \
    libatlas-base-dev

ROOT="$PWD"

ACPP="$ROOT/build-supernova-linux/_deps/adaptivecpp-install"

MATH_BUILD="$ROOT/build-supernova-linux/_deps/onemath-build"

MATH_INSTALL="$ROOT/build-supernova-linux/_deps/onemath-install"

cmake --fresh \
    -S external/oneMath \
    -B "$MATH_BUILD" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$(command -v clang++-18)" \
    -DCMAKE_PREFIX_PATH="$ACPP" \
    -DONEMATH_SYCL_IMPLEMENTATION=adaptivecpp \
    -DACPP_TARGETS=generic \
    -DENABLE_MKLGPU_BACKEND=OFF \
    -DENABLE_MKLCPU_BACKEND=OFF \
    -DENABLE_NETLIB_BACKEND=ON \
    -DENABLE_CUBLAS_BACKEND=ON \
    -DENABLE_ROCBLAS_BACKEND=OFF \
    -DNETLIB_CBLAS_LIBRARY=/usr/lib/x86_64-linux-gnu/libcblas.so \
    -DTARGET_DOMAINS=blas \
    -DBUILD_FUNCTIONAL_TESTS=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DCMAKE_INSTALL_PREFIX="$MATH_INSTALL"

cmake --build "$MATH_BUILD" --parallel 18
cmake --install "$MATH_BUILD"
```

## 2 MEnual build command used for linux ubuntu USING OpenBALAS + adaptivecpp 2nd trial trial.(selected path on linux)
```
sudo apt update

sudo apt install -y libopenblas-pthread-dev

ROOT="$PWD"

ACPP="$ROOT/build-supernova-linux/_deps/adaptivecpp-install"

MATH_BUILD="$ROOT/build-supernova-linux/_deps/onemath-openblas-native-build"

MATH_INSTALL="$ROOT/build-supernova-linux/_deps/onemath-openblas-native-install"

PROBE="$ROOT/build-supernova-linux/_deps/onemath-openblas-native-probe"

OPENBLAS_INCLUDE="/usr/include/x86_64-linux-gnu/openblas-pthread"

OPENBLAS_LIB="/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so"

grep -n 'ENABLE_OPENBLAS_BACKEND' \
    external/oneMath/CMakeLists.txt

cat external/oneMath/src/blas/backends/openblas/CMakeLists.txt

find external/oneMath/cmake -iname '*openblas*'
cmake --fresh \
    -S external/oneMath \
    -B "$MATH_BUILD" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$(command -v clang++-18)" \
    "-DCMAKE_PREFIX_PATH=$ACPP" \
    "-DCMAKE_INCLUDE_PATH=$OPENBLAS_INCLUDE" \
    "-DCMAKE_LIBRARY_PATH=$(dirname "$OPENBLAS_LIB")" \
    -DONEMATH_SYCL_IMPLEMENTATION=adaptivecpp \
    -DACPP_TARGETS=generic \
    -DENABLE_MKLGPU_BACKEND=OFF \
    -DENABLE_MKLCPU_BACKEND=OFF \
    -DENABLE_NETLIB_BACKEND=OFF \
    -DENABLE_OPENBLAS_BACKEND=ON \
    -DENABLE_CUBLAS_BACKEND=ON \
    -DENABLE_ROCBLAS_BACKEND=OFF \
    -DENABLE_GENERIC_BLAS_BACKEND=OFF \
    -DTARGET_DOMAINS=blas \
    -DBUILD_FUNCTIONAL_TESTS=OFF \
    -DBUILD_EXAMPLES=OFF \
    "-DCMAKE_INSTALL_PREFIX=$MATH_INSTALL" \
&& cmake --build "$MATH_BUILD" --parallel 18 \
&& cmake --install "$MATH_BUILD"

ls -lh "$MATH_INSTALL/lib/"libonemath*
ldd "$MATH_INSTALL/lib/libonemath_blas_openblas.so"
grep -Ei 'OPENBLAS|NETLIB|CUBLAS' \
    "$MATH_BUILD/CMakeCache.txt"


export LD_LIBRARY_PATH="$MATH_INSTALL/lib:$ACPP/lib:/usr/local/cuda/lib64"
cmake --fresh \
    -S install-files/probe-onemath \
    -B "$PROBE" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$(command -v clang++-18)" \
    "-DCMAKE_PREFIX_PATH=$ACPP;$MATH_INSTALL" \
    "-DoneMath_DIR=$MATH_INSTALL/lib/cmake/oneMath" \
    -DACPP_TARGETS=generic \
&& cmake --build "$PROBE" --parallel 18

ACPP_APPDB_DIR="$(mktemp -d)" \
ACPP_VISIBILITY_MASK=omp \
    "$PROBE/supernova-onemath-probe" --cpu

echo "Exit code: $?"

ACPP_VISIBILITY_MASK=cuda \
    "$PROBE/supernova-onemath-probe" --gpu

echo "Exit code: $?"
```

