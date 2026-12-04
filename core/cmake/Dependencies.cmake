# Discover optional execution libraries and configure their targets.

if(SUPERNOVA_ENABLE_ADAPTIVECPP)
    find_package(AdaptiveCpp CONFIG REQUIRED)
    include("${CMAKE_CURRENT_LIST_DIR}/../../install-files/adaptivecpp-launcher.cmake" OPTIONAL)

    if(NOT COMMAND add_sycl_to_target)
        message(FATAL_ERROR
            "AdaptiveCpp was found, but its CMake integration did not provide "
            "add_sycl_to_target(). Check AdaptiveCpp_DIR and the installation."
        )
    endif()

    message(STATUS "SuperNova: AdaptiveCpp enabled")
    message(STATUS "SuperNova: ACPP_TARGETS = ${ACPP_TARGETS}")
endif()

if(SUPERNOVA_ENABLE_ONEMATH)
    include("${CMAKE_CURRENT_LIST_DIR}/../../install-files/onemath-package.cmake")
    supernova_find_onemath()
    # Discover known BLAS adapters from the installed export. The installer
    # profile describes requested adapters, not every adapter actually present.
    set(SUPERNOVA_ONEMATH_BLAS_ADAPTERS)
    foreach(_backend openblas netlib mklcpu armpl cublas rocblas mklgpu)
        if(TARGET ONEMATH::onemath_blas_${_backend})
            list(APPEND SUPERNOVA_ONEMATH_BLAS_ADAPTERS "${_backend}")
        endif()
    endforeach()
    if(SUPERNOVA_ENABLE_DENSE_TRAINING AND NOT SUPERNOVA_ONEMATH_BLAS_ADAPTERS)
        message(FATAL_ERROR "Native Dense training requires a supported CPU or GPU BLAS adapter in the installed oneMath export.")
    endif()
endif()

# =============================================================================
# Required standard-library / threading capabilities
# =============================================================================

set(SUPERNOVA_REQUIRED_PACKAGES "" CACHE STRING "Additional Package=Version CMake preflight checks")
if(SUPERNOVA_REQUIRED_PACKAGES)
    include("${CMAKE_CURRENT_LIST_DIR}/../../install-files/require-packages.cmake")
    supernova_require_packages()
endif()

find_package(Threads REQUIRED)

set(HAVE_LIBNUMA OFF)

if(SUPERNOVA_ENABLE_NUMA AND UNIX AND NOT APPLE)
    find_path(NUMA_INCLUDE_DIR NAMES numa.h)
    find_library(NUMALIB NAMES numa libnuma)

    if(NUMA_INCLUDE_DIR AND NUMALIB)
        set(HAVE_LIBNUMA ON)
        message(STATUS "SuperNova: libnuma enabled (${NUMALIB})")
    else()
        message(STATUS "SuperNova: libnuma not found; building without NUMA support")
    endif()
else()
    message(STATUS "SuperNova: NUMA support disabled or not applicable on this platform")
endif()

# Apply AdaptiveCpp only to targets that opt into the vectorized execution
# backend. ARGN is the source list that AdaptiveCpp must process.
function(supernova_enable_adaptivecpp TARGET_NAME VISIBILITY)

    if(NOT SUPERNOVA_ENABLE_ADAPTIVECPP)
        return()
    endif()

    if(NOT TARGET ${TARGET_NAME})
        message(FATAL_ERROR
            "SuperNova: AdaptiveCpp requested for missing target '${TARGET_NAME}'."
        )
    endif()

    if(NOT ARGN)
        message(FATAL_ERROR
            "SuperNova: no source files were provided for AdaptiveCpp target "
            "'${TARGET_NAME}'."
        )
    endif()

    add_sycl_to_target(
        TARGET ${TARGET_NAME}
        SOURCES ${ARGN}
    )
    if(COMMAND supernova_quote_sycl_launcher)
        supernova_quote_sycl_launcher("${TARGET_NAME}")
    endif()

    # AdaptiveCpp's compiler launcher is not a C++20 module scanner.
    # These targets use headers/templates, not C++ named modules.
    set_property(TARGET ${TARGET_NAME} PROPERTY CXX_SCAN_FOR_MODULES OFF)

    # VectorizedSuperNova.hpp uses this switch to compile its SYCL backend while
    # ordinary SuperNova builds retain only the scalar implementation.
    target_compile_definitions(
        ${TARGET_NAME}
        ${VISIBILITY}
            SUPERNOVA_ENABLE_ADAPTIVECPP=1
    )

endfunction()
