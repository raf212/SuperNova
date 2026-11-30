## WSL/Linux (paths from the November 29 build log)

```bash
ROOT="$PWD"

ACPP="$ROOT/build-supernova-linux/_deps/adaptivecpp-install"

MATH="$ROOT/build-supernova-linux/_deps/onemath-install"

PROBE="$ROOT/build-supernova-linux/_deps/onemath-probe"
ls -l "$MATH/lib/cmake/oneMath"

ls -l "$MATH/lib/"libonemath*

ls -l "$ACPP/lib/"libacpp*
export LD_LIBRARY_PATH="$MATH/lib:$ACPP/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake --fresh \
    -S install-files/probe-onemath \
    -B "$PROBE" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$(command -v clang++-18)" \
    "-DCMAKE_PREFIX_PATH=$ACPP;$MATH" \
    "-DoneMath_DIR=$MATH/lib/cmake/oneMath" \
    -DACPP_TARGETS=generic
cmake --build "$PROBE" --parallel 18
```
