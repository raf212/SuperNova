1. MEnual build command used for linux ubuntu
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