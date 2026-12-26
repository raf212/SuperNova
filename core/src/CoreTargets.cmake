# Included from core/ so library and object paths stay at the existing locations.
set(SRC_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(HEADERS_DIR "${PROJECT_SOURCE_DIR}/headers")

file(GLOB_RECURSE CORE_SOURCES CONFIGURE_DEPENDS
    "${SRC_DIR}/*.cpp"
    "${SRC_DIR}/*.cc"
    "${SRC_DIR}/*.cxx"
)

# The opt-in trainer links to the core and shares its oneMath GEMM bridge.
set(DENSE_TRAINING_SOURCE_PATTERN "/src/Models/Dense/")
set(DENSE_TRAINING_SOURCES ${CORE_SOURCES})

list(FILTER DENSE_TRAINING_SOURCES INCLUDE REGEX "${DENSE_TRAINING_SOURCE_PATTERN}")
# Execution.cpp includes these private providers in its translation unit.
list(FILTER DENSE_TRAINING_SOURCES EXCLUDE REGEX "/Execution/Providers[.]cpp$")
list(FILTER CORE_SOURCES EXCLUDE REGEX "${DENSE_TRAINING_SOURCE_PATTERN}")


file(GLOB_RECURSE CORE_HEADERS CONFIGURE_DEPENDS
    "${HEADERS_DIR}/*.h"
    "${HEADERS_DIR}/*.hpp"
    "${HEADERS_DIR}/*.hh"
    "${HEADERS_DIR}/*.hxx"
)

# Public umbrella entry points. SuperNova.hpp is already picked up by the glob;
# the extensionless `SuperNova` shim is appended explicitly so IDE generators
# and installation/export tooling can also see it as part of the public surface.
set(SUPERNOVA_UMBRELLA_HEADER "${HEADERS_DIR}/SuperNova")

if(EXISTS "${SUPERNOVA_UMBRELLA_HEADER}")
    list(APPEND CORE_HEADERS "${SUPERNOVA_UMBRELLA_HEADER}")
endif()

if(NOT CORE_SOURCES)
    message(FATAL_ERROR
        "No source files found in ${SRC_DIR} or its subdirectories. "
        "SuperNova expects at least one .cpp/.cc/.cxx source file."
    )
endif()

function(supernova_configure_core_target TARGET_NAME)

    # C++20 is the minimum. A caller may select C++23/26 globally.
    target_compile_features(
        ${TARGET_NAME}
        PUBLIC
            cxx_std_20
    )

    target_include_directories(
        ${TARGET_NAME}
        PUBLIC
            "${HEADERS_DIR}"
    )

    target_link_libraries(
        ${TARGET_NAME}
        PUBLIC
            Threads::Threads
    )

    if(SUPERNOVA_ATOMIC_LIBRARY)
        target_link_libraries(
            ${TARGET_NAME}
            PUBLIC
                "${SUPERNOVA_ATOMIC_LIBRARY}"
        )
    endif()

    if(HAVE_LIBNUMA)
        target_compile_definitions(
            ${TARGET_NAME}
            PRIVATE
                HAVE_LIBNUMA=1
        )

        target_include_directories(
            ${TARGET_NAME}
            PRIVATE
                "${NUMA_INCLUDE_DIR}"
        )

        target_link_libraries(
            ${TARGET_NAME}
            PRIVATE
                "${NUMALIB}"
        )
    endif()

    if(SUPERNOVA_ENABLE_ONEMATH)
        target_link_libraries(${TARGET_NAME} PUBLIC ONEMATH::onemath)
        target_compile_definitions(${TARGET_NAME}
            PUBLIC SN_ONEMATH_ENABLED=1
            PRIVATE SN_ONEMATH_PRIVATE_HEADERS=1
        )
        foreach(_backend IN LISTS SUPERNOVA_ONEMATH_BLAS_ADAPTERS)
            string(TOUPPER "${_backend}" _backend_upper)
            target_compile_definitions(${TARGET_NAME} PUBLIC SN_OB_${_backend_upper}=1)
        endforeach()
        
    endif()

    supernova_optimize_compile(${TARGET_NAME})

endfunction()

# This target is intentionally NON-PIC unless the toolchain itself chooses PIC.
# It is the core linked into the native SuperNova executable and benchmarks.
# Python bindings must not force this target to become position-independent,
# because even a small code-generation difference is undesirable in ns-scale
# microbenchmarks.
# =============================================================================

add_library(
    supernova_core
    STATIC
    ${CORE_SOURCES}
    ${CORE_HEADERS}
)

# Public CMake name for consumers built in the same CMake graph.
# Existing code can continue using `supernova_core`; new consumers can use the
# architecture-oriented target name.
add_library(SuperNova::Core ALIAS supernova_core)

supernova_configure_core_target(supernova_core)
supernova_enable_adaptivecpp(
    supernova_core
    PUBLIC
    ${CORE_SOURCES}
)

# Better IDE organization; harmless for generators that ignore source groups.
source_group(
    TREE "${SRC_DIR}"
    PREFIX "Source Files"
    FILES ${CORE_SOURCES}
)

source_group(
    TREE "${HEADERS_DIR}"
    PREFIX "Header Files"
    FILES ${CORE_HEADERS}
)

# =============================================================================
# Optional PIC core for Python
# =============================================================================
#
# ELF/Mach-O Python extensions normally require position-independent code.
# Build the same core sources a second time only when Python is requested.
# This costs additional BUILD TIME but keeps the native CLI/benchmark core
# free from -fPIC/PIC code generation.
# =============================================================================

if(SUPERNOVA_BUILD_PYTHON)
    add_library(
        supernova_core_pic
        STATIC
        ${CORE_SOURCES}
        ${CORE_HEADERS}
    )

    set_property(
        TARGET supernova_core_pic
        PROPERTY POSITION_INDEPENDENT_CODE ON
    )

    supernova_configure_core_target(supernova_core_pic)
    supernova_enable_adaptivecpp(
        supernova_core_pic
        PUBLIC
        ${CORE_SOURCES}
    )
endif()
