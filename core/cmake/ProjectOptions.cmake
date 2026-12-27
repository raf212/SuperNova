# Public cache options shared by direct CMake builds and the installer.

option(
    SUPERNOVA_BUILD_CLI
    "Build the SuperNova CLI executable when main.cpp exists"
    OFF
)

option(
    SUPERNOVA_BUILD_PYTHON
    "Build the optional pybind11 Python extension"
    OFF
)

option(
    SUPERNOVA_FETCH_PYBIND11
    "Allow CMake to download pybind11 when Python bindings are enabled"
    OFF
)

option(SUPERNOVA_BUILD_TESTS "Build the header-only Boost.Test suites" OFF)
option(SUPERNOVA_FETCH_BOOST "Download pinned Boost headers for tests if absent" ON)

option(
    SUPERNOVA_ENABLE_NUMA
    "Use libnuma when both its header and library are available"
    ON
)

option(
    SUPERNOVA_ENABLE_IPO
    "Enable interprocedural/link-time optimization in Release when supported"
    ON
)

option(
    SUPERNOVA_NATIVE_CPU
    "Use native CPU tuning where the selected compiler has a true native option"
    OFF
)

option(
    SUPERNOVA_MSVC_AVX2
    "Explicitly enable /arch:AVX2 for MSVC-style compiler frontends"
    OFF
)

option(
    SUPERNOVA_FAST_FP
    "Allow relaxed floating-point semantics for speed"
    OFF
)

option(
    SUPERNOVA_WARNINGS_AS_ERRORS
    "Treat compiler warnings as build errors"
    OFF
)

option(
    SUPERNOVA_ENABLE_ADAPTIVECPP
    "Enable AdaptiveCpp/SYCL compilation for SuperNova numerical execution"
    OFF
)

option(SUPERNOVA_ENABLE_DENSE_TRAINING "Build native Dense training with AdaptiveCpp and oneMath BLAS" OFF)

option(SUPERNOVA_ENABLE_ONEMATH "Link the optional oneMath BLAS dispatcher" OFF)
if(SUPERNOVA_ENABLE_DENSE_TRAINING AND NOT SUPERNOVA_ENABLE_ONEMATH)
    message(FATAL_ERROR "Native Dense training requires SUPERNOVA_ENABLE_ONEMATH=ON and AdaptiveCpp. Use the Python reference adapter for direct PyTorch execution.")
endif()
if(SUPERNOVA_ENABLE_ONEMATH)
    if(NOT SUPERNOVA_ENABLE_ADAPTIVECPP)
        message(FATAL_ERROR "This oneMath integration requires SUPERNOVA_ENABLE_ADAPTIVECPP=ON.")
    endif()
endif()

# AdaptiveCpp requires ACPP_TARGETS for its CMake integration. Keep the normal
# SuperNova build independent from AdaptiveCpp, and use the portable generic
# SSCP flow as the default only when AdaptiveCpp is explicitly enabled.
if(SUPERNOVA_ENABLE_ADAPTIVECPP)
    if("${ACPP_TARGETS}" STREQUAL "")
        set(
            ACPP_TARGETS
            "generic"
            CACHE STRING
            "AdaptiveCpp compilation targets" FORCE
        )
    endif()
endif()

# Optional local pybind11 checkout. This path is consulted only when
# SUPERNOVA_BUILD_PYTHON=ON.
set(
    PYBIND11_DIR
    ""
    CACHE PATH
    "Path to a local pybind11 checkout (optional)"
)

# A checkout build keeps its legacy output unless the caller supplies a build-
# local directory. Packaging tools can use the SuperNovaPython install component.
set(SUPERNOVA_PYTHON_OUTPUT_DIR "" CACHE PATH "Output directory for SuperNovaBind")
