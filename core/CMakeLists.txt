cmake_minimum_required(VERSION 3.14)

project(SuperNova LANGUAGES CXX)

# =============================================================================
# Global language / generator-independent configuration
# =============================================================================

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
    string(CONCAT _SUPERNOVA_TOOLCHAIN_HELP
        "On Ubuntu/WSL or Debian, install a supported C++ compiler:\n"
        "  sudo apt install g++-12\n"
        "If CXX still names an older compiler, run unset CXX. Then retry from the checkout:\n"
        "  python install-supernova.py --just-supernova\n"
        "To select GCC 12 explicitly, run:\n"
        "  python install-supernova.py --just-supernova --cxx /usr/bin/g++-12 --fresh"
    )
elseif(CMAKE_HOST_WIN32)
    string(CONCAT _SUPERNOVA_TOOLCHAIN_HELP
        "Install Visual Studio 2022 Build Tools or newer with Desktop development with C++, "
        "MSVC 19.30+ (v143 or newer), and a Windows SDK.\n"
        "Open the matching x64 Native Tools shell and run from the checkout:\n"
        "  python install-supernova.py --just-supernova --cxx cl.exe --fresh"
    )
else()
    string(CONCAT _SUPERNOVA_TOOLCHAIN_HELP
        "Select a compiler and standard library with the required C++20 support:\n"
        "  python install-supernova.py --just-supernova --cxx /path/to/compiler --fresh"
    )
endif()

if((CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 12) OR
   (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19.30))
    message(FATAL_ERROR
        "SuperNova requires GCC 12+ or MSVC 19.30+ when using those compilers.\n"
        "Selected ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}: ${CMAKE_CXX_COMPILER}\n"
        "${_SUPERNOVA_TOOLCHAIN_HELP}"
    )
endif()

# C++20 is the minimum, not the maximum. A caller may configure with
# -DCMAKE_CXX_STANDARD=23 (or newer) and this file will preserve that choice.
set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ language standard (minimum: 20)")
if(CMAKE_CXX_STANDARD LESS 20)
    message(FATAL_ERROR
        "SuperNova requires C++20 or newer. Remove the lower CMAKE_CXX_STANDARD override "
        "or set -DCMAKE_CXX_STANDARD=20 (installer: --cmake-arg CMAKE_CXX_STANDARD=20)."
    )
endif()

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Single-config generators (Unix Makefiles, Ninja, etc.) use CMAKE_BUILD_TYPE.
# Multi-config generators (Visual Studio, Xcode, Ninja Multi-Config) select the
# configuration at build time, e.g. --config Release.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(
        CMAKE_BUILD_TYPE
        Release
        CACHE STRING
        "Build type for single-config generators"
        FORCE
    )
endif()

message(STATUS "SuperNova: generator = ${CMAKE_GENERATOR}")
message(STATUS "SuperNova: compiler  = ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "SuperNova: C++ standard = C++${CMAKE_CXX_STANDARD}")

# =============================================================================
# Build options
# =============================================================================

option(
    SUPERNOVA_BUILD_CLI
    "Build the SuperNova CLI executable when main.cpp exists"
    ON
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

# =============================================================================
# Paths
# =============================================================================

set(HEADERS_DIR  "${CMAKE_CURRENT_SOURCE_DIR}/headers")
set(SRC_DIR      "${CMAKE_CURRENT_SOURCE_DIR}/src")

# =============================================================================
# Optional AdaptiveCpp / SYCL integration
# =============================================================================

if(SUPERNOVA_ENABLE_ADAPTIVECPP)
    find_package(AdaptiveCpp CONFIG REQUIRED)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../install-files/adaptivecpp-launcher.cmake" OPTIONAL)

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
    include("${CMAKE_CURRENT_SOURCE_DIR}/../install-files/onemath-package.cmake")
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
    include("${CMAKE_CURRENT_SOURCE_DIR}/../install-files/require-packages.cmake")
    supernova_require_packages()
endif()

find_package(Threads REQUIRED)

include(CheckCXXSourceCompiles)

# Some toolchains accept C++20 while shipping an older standard library.
# Probe the atomic APIs and linker support before building the core.
set(_SUPERNOVA_ATOMIC_TEST_SOURCE [[
    #include <atomic>
    #include <cstdint>
    #include <memory>
    #include <type_traits>

    #ifndef __cpp_lib_atomic_wait
    #error "C++20 atomic wait/notify is unavailable"
    #endif

    struct WideAtomicProbe
    {
        std::uint64_t low;
        std::uint64_t high;
    };

    static_assert(
        std::is_trivially_copyable_v<WideAtomicProbe>,
        "Atomic probe type must be trivially copyable."
    );

    std::atomic<WideAtomicProbe> wide{
        WideAtomicProbe{0u, 0u}
    };

    int main(int argc, char**)
    {
        alignas(std::atomic_ref<std::uint64_t>::required_alignment)
        std::uint64_t word = static_cast<std::uint64_t>(argc);

        std::atomic_ref<std::uint64_t> ref(word);
        ref.store(1u, std::memory_order_release);
        const auto value = ref.load(std::memory_order_acquire);

        std::atomic<std::uint32_t> signal{0u};
        signal.store(static_cast<std::uint32_t>(argc), std::memory_order_relaxed);
        signal.wait(0u, std::memory_order_acquire);
        signal.notify_all();

        std::atomic<std::shared_ptr<const std::uint64_t>> published;
        published.store(std::make_shared<const std::uint64_t>(value), std::memory_order_release);
        const auto snapshot = published.load(std::memory_order_acquire);

        // SuperNova also performs atomic operations on wider trivially-copyable
        // control records. On Linux/Clang/GCC these can lower to the compiler
        // runtime helpers __atomic_load/__atomic_store/__atomic_compare_exchange,
        // which are supplied by libatomic on targets where they are not lock-free.
        WideAtomicProbe expected = wide.load(std::memory_order_acquire);
        const WideAtomicProbe desired{
            expected.low + 1u,
            expected.high + static_cast<std::uint64_t>(argc)
        };

        wide.store(desired, std::memory_order_release);
        (void)wide.compare_exchange_strong(
            expected,
            desired,
            std::memory_order_acq_rel,
            std::memory_order_acquire
        );

        return *snapshot == 1u ? 0 : 1;
    }
]])

set(SUPERNOVA_ATOMIC_LIBRARY "")

check_cxx_source_compiles(
    "${_SUPERNOVA_ATOMIC_TEST_SOURCE}"
    SUPERNOVA_CXX20_ATOMICS_WORK_WITHOUT_LIBATOMIC
)

if(NOT SUPERNOVA_CXX20_ATOMICS_WORK_WITHOUT_LIBATOMIC)
    # Do not rely on find_library() here: GCC/Clang often locate libatomic via
    # compiler-specific search directories that are not in CMake's generic
    # find_library() search path. Ask the selected compiler/linker directly.
    set(_SUPERNOVA_SAVED_REQUIRED_LIBRARIES "${CMAKE_REQUIRED_LIBRARIES}")
    set(CMAKE_REQUIRED_LIBRARIES atomic)

    check_cxx_source_compiles(
        "${_SUPERNOVA_ATOMIC_TEST_SOURCE}"
        SUPERNOVA_CXX20_ATOMICS_WORK_WITH_LIBATOMIC
    )

    set(CMAKE_REQUIRED_LIBRARIES "${_SUPERNOVA_SAVED_REQUIRED_LIBRARIES}")
    unset(_SUPERNOVA_SAVED_REQUIRED_LIBRARIES)

    if(SUPERNOVA_CXX20_ATOMICS_WORK_WITH_LIBATOMIC)
        set(SUPERNOVA_ATOMIC_LIBRARY atomic)
        message(STATUS "SuperNova: libatomic enabled")
    else()
        message(FATAL_ERROR
            "SuperNova could not compile or link the required C++20 atomics "
            "(std::atomic_ref, wait/notify, std::atomic<std::shared_ptr<T>>, and wide atomics).\n"
            "Selected ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}: ${CMAKE_CXX_COMPILER}\n"
            "See the failed probe in CMakeFiles/CMakeConfigureLog.yaml (or CMakeFiles/CMakeError.log "
            "on older CMake). If the linker reports missing __atomic_* symbols, check libatomic.\n"
            "${_SUPERNOVA_TOOLCHAIN_HELP}"
        )
    endif()
else()
    message(STATUS "SuperNova: required atomic operations link without libatomic")
endif()

unset(_SUPERNOVA_ATOMIC_TEST_SOURCE)

# =============================================================================
# IPO / LTO support
# =============================================================================

include(CheckIPOSupported)
set(SUPERNOVA_IPO_SUPPORTED OFF)

if(SUPERNOVA_ENABLE_IPO)
    check_ipo_supported(
        RESULT SUPERNOVA_IPO_SUPPORTED
        OUTPUT SUPERNOVA_IPO_ERROR
        LANGUAGES CXX
    )

    if(SUPERNOVA_IPO_SUPPORTED)
        message(STATUS "SuperNova: IPO/LTO available; enabling it for Release targets")
    else()
        message(STATUS
            "SuperNova: IPO/LTO unavailable; continuing without it: "
            "${SUPERNOVA_IPO_ERROR}"
        )
    endif()
endif()

# =============================================================================
# Optional NUMA support
# =============================================================================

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

# =============================================================================
# Sources
# =============================================================================

file(GLOB_RECURSE CORE_SOURCES CONFIGURE_DEPENDS
    "${SRC_DIR}/*.cpp"
    "${SRC_DIR}/*.cc"
    "${SRC_DIR}/*.cxx"
)

# The opt-in trainer links to the core and shares its oneMath GEMM bridge.
set(DENSE_TRAINING_SOURCES ${CORE_SOURCES})
list(FILTER DENSE_TRAINING_SOURCES INCLUDE REGEX "/ModelIR/Runtime/DenseTraining/")
list(FILTER CORE_SOURCES EXCLUDE REGEX "/ModelIR/Runtime/DenseTraining/")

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

# =============================================================================
# Compiler frontend detection
# =============================================================================
#
# IMPORTANT:
#   CMAKE_CXX_SIMULATE_ID describes ABI/platform compatibility, not command-line
#   syntax. On Windows, clang++.exe targets the MSVC ABI and therefore reports
#   CMAKE_CXX_SIMULATE_ID=MSVC, while still accepting GNU-style command-line
#   options. clang-cl.exe, by contrast, accepts MSVC-style options.
#
#   AdaptiveCpp's Windows CMake launcher uses the GNU-style clang++ frontend for
#   the generic compilation flow. Classifying clang++.exe as MSVC-style would
#   inject /W4, /O2, /Ob3, ... and cause AdaptiveCpp/clang++ to reject them.
#
# CMAKE_CXX_COMPILER_FRONTEND_VARIANT is the correct CMake variable for deciding
# which command-line syntax the selected compiler frontend accepts.

set(SUPERNOVA_MSVC_STYLE_FRONTEND OFF)
set(SUPERNOVA_GNU_STYLE_FRONTEND OFF)

if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(SUPERNOVA_MSVC_STYLE_FRONTEND ON)

elseif(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "GNU")
    set(SUPERNOVA_GNU_STYLE_FRONTEND ON)

# Fallbacks for older/simpler toolchains where the frontend variant may be
# empty. Do not use CMAKE_CXX_SIMULATE_ID here: it is not a syntax indicator.
elseif(MSVC)
    set(SUPERNOVA_MSVC_STYLE_FRONTEND ON)

elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang|IntelLLVM)$")
    set(SUPERNOVA_GNU_STYLE_FRONTEND ON)
endif()

if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT)
    set(
        SUPERNOVA_COMPILER_FRONTEND
        "${CMAKE_CXX_COMPILER_FRONTEND_VARIANT}"
    )
elseif(SUPERNOVA_MSVC_STYLE_FRONTEND)
    set(SUPERNOVA_COMPILER_FRONTEND "MSVC")
elseif(SUPERNOVA_GNU_STYLE_FRONTEND)
    set(SUPERNOVA_COMPILER_FRONTEND "GNU")
else()
    set(SUPERNOVA_COMPILER_FRONTEND "Unknown")
endif()

message(
    STATUS
    "SuperNova: compiler frontend = ${SUPERNOVA_COMPILER_FRONTEND}"
)

# The native-Windows AdaptiveCpp generic flow installed by this project is
# driven through clang++.exe. Fail early with a useful diagnostic instead of
# allowing clang-cl/MSVC-style options to reach AdaptiveCpp's clang++ stage.
if(
    WIN32 AND
    SUPERNOVA_ENABLE_ADAPTIVECPP AND
    SUPERNOVA_MSVC_STYLE_FRONTEND
)
    message(FATAL_ERROR
        "SuperNova + AdaptiveCpp on native Windows requires the GNU-style "
        "clang++.exe frontend from the AdaptiveCpp installation. "
        "Configure with "
        "-DCMAKE_CXX_COMPILER=<AdaptiveCpp>/bin/clang++.exe, not clang-cl.exe."
    )
endif()

# =============================================================================
# Per-target optimization / warning policy
# =============================================================================

function(supernova_optimize_compile TARGET_NAME)

    if(SUPERNOVA_MSVC_STYLE_FRONTEND)

        target_compile_options(
            ${TARGET_NAME}
            PRIVATE
                /W4
                $<$<CONFIG:Release>:/O2>
                # Aggressive automatic inlining. SuperNova has many tiny
                # façade/packing/validation helpers in hot APC/Fabric paths.
                $<$<CONFIG:Release>:/Ob3>
                $<$<CONFIG:Release>:/Oi>
                $<$<CONFIG:Release>:/Ot>
                $<$<CONFIG:Release>:/Gy>
                $<$<CONFIG:Release>:/Gw>
        )

        if(SUPERNOVA_WARNINGS_AS_ERRORS)
            target_compile_options(${TARGET_NAME} PRIVATE /WX)
        endif()

        # MSVC does not provide a true equivalent of -march=native. Keep the
        # semantic distinction explicit instead of silently calling AVX2
        # "native".
        if(SUPERNOVA_NATIVE_CPU)
            message(WARNING
                "SUPERNOVA_NATIVE_CPU has no exact MSVC-style equivalent. "
                "No ISA flag was added. Use SUPERNOVA_MSVC_AVX2=ON explicitly "
                "if an AVX2-only binary is acceptable."
            )
        endif()

        if(SUPERNOVA_MSVC_AVX2)
            target_compile_options(
                ${TARGET_NAME}
                PRIVATE
                    $<$<CONFIG:Release>:/arch:AVX2>
            )
        endif()

        if(SUPERNOVA_FAST_FP)
            target_compile_options(
                ${TARGET_NAME}
                PRIVATE
                    $<$<CONFIG:Release>:/fp:fast>
            )
        endif()

    elseif(SUPERNOVA_GNU_STYLE_FRONTEND)

        target_compile_options(
            ${TARGET_NAME}
            PRIVATE
                -Wall
                -Wextra
                -Wpedantic
                $<$<CONFIG:Release>:-O3>
        )

        if(SUPERNOVA_WARNINGS_AS_ERRORS)
            target_compile_options(${TARGET_NAME} PRIVATE -Werror)
        endif()

        if(SUPERNOVA_NATIVE_CPU)
            target_compile_options(
                ${TARGET_NAME}
                PRIVATE
                    $<$<CONFIG:Release>:-march=native>
                    $<$<CONFIG:Release>:-mtune=native>
            )
        endif()

        if(SUPERNOVA_FAST_FP)
            target_compile_options(
                ${TARGET_NAME}
                PRIVATE
                    $<$<CONFIG:Release>:-ffast-math>
            )
        endif()

    else()

        # Unknown compiler: stay standards-only. CMake still supplies the
        # compiler's normal Release flags for the selected configuration.
        message(STATUS
            "SuperNova: no custom warning/optimization flags for compiler "
            "'${CMAKE_CXX_COMPILER_ID}'. Using standard CMake/toolchain flags."
        )

        if(SUPERNOVA_NATIVE_CPU)
            message(WARNING
                "SUPERNOVA_NATIVE_CPU requested, but no portable native-tuning "
                "flag is known for '${CMAKE_CXX_COMPILER_ID}'. Ignoring it."
            )
        endif()

        if(SUPERNOVA_FAST_FP)
            message(WARNING
                "SUPERNOVA_FAST_FP requested, but no compiler-specific fast-FP "
                "flag is configured for '${CMAKE_CXX_COMPILER_ID}'. Ignoring it."
            )
        endif()

        if(SUPERNOVA_WARNINGS_AS_ERRORS)
            message(WARNING
                "SUPERNOVA_WARNINGS_AS_ERRORS requested, but no compiler-specific "
                "warnings-as-errors flag is configured for '${CMAKE_CXX_COMPILER_ID}'."
            )
        endif()

    endif()

    # Keep Release assertions disabled even with caller-supplied Release flags.
    target_compile_definitions(${TARGET_NAME} PRIVATE $<$<CONFIG:Release>:NDEBUG>)

    if(SUPERNOVA_IPO_SUPPORTED)
        set_property(
            TARGET ${TARGET_NAME}
            PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE
        )
    endif()

endfunction()

function(supernova_optimize_link TARGET_NAME)

    if(SUPERNOVA_MSVC_STYLE_FRONTEND)
        target_link_options(
            ${TARGET_NAME}
            PRIVATE
                $<$<CONFIG:Release>:/OPT:REF>
                $<$<CONFIG:Release>:/OPT:ICF>
                $<$<CONFIG:Release>:/INCREMENTAL:NO>
        )
    endif()

endfunction()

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

# =============================================================================
# Core library configuration
# =============================================================================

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

# =============================================================================
# Native core static library
# =============================================================================
#
# This target is intentionally NON-PIC unless the toolchain itself chooses PIC.
# It is the core linked into the native SuperNova executable and benchmarks.
# Python bindings must not force this target to become position-independent,
# because even a small code-generation difference is undesirable in ns-scale
# microbenchmarks.
# =============================================================================

add_library(
    atomiccim_core
    STATIC
    ${CORE_SOURCES}
    ${CORE_HEADERS}
)

# Public CMake name for consumers built in the same CMake graph.
# Existing code can continue using `atomiccim_core`; new consumers can use the
# architecture-oriented target name.
add_library(SuperNova::Core ALIAS atomiccim_core)

supernova_configure_core_target(atomiccim_core)
supernova_enable_adaptivecpp(
    atomiccim_core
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
        atomiccim_core_pic
        STATIC
        ${CORE_SOURCES}
        ${CORE_HEADERS}
    )

    set_property(
        TARGET atomiccim_core_pic
        PROPERTY POSITION_INDEPENDENT_CODE ON
    )

    supernova_configure_core_target(atomiccim_core_pic)
    supernova_enable_adaptivecpp(
        atomiccim_core_pic
        PUBLIC
        ${CORE_SOURCES}
    )
endif()

if(SUPERNOVA_ENABLE_DENSE_TRAINING)
    add_library(supernova_dense_training STATIC ${DENSE_TRAINING_SOURCES})
    add_library(SuperNova::DenseTraining ALIAS supernova_dense_training)
    set_property(TARGET supernova_dense_training PROPERTY POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(supernova_dense_training PUBLIC SN_ENABLE_DENSE_TRAINING=1)
    if(SUPERNOVA_BUILD_PYTHON)
        target_link_libraries(supernova_dense_training PUBLIC atomiccim_core_pic)
    else()
        target_link_libraries(supernova_dense_training PUBLIC atomiccim_core)
    endif()
    supernova_enable_adaptivecpp(supernova_dense_training PUBLIC ${DENSE_TRAINING_SOURCES})
    supernova_optimize_compile(supernova_dense_training)
endif()

# =============================================================================
# Optional CLI executable
# =============================================================================

set(MAIN_SRC "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")

if(SUPERNOVA_BUILD_CLI)
    if(EXISTS "${MAIN_SRC}")
        add_executable(
            SuperNova
            "${MAIN_SRC}"
        )

        target_link_libraries(
            SuperNova
            PRIVATE
                atomiccim_core
        )

        supernova_enable_adaptivecpp(
            SuperNova
            PRIVATE
            "${MAIN_SRC}"
        )

        supernova_optimize_compile(SuperNova)
        supernova_optimize_link(SuperNova)
    else()
        message(STATUS "SuperNova: main.cpp not found; CLI target will not be built")
    endif()
endif()

# =============================================================================
# Optional Python bindings
# =============================================================================

if(SUPERNOVA_BUILD_PYTHON)

    # Prefer a user-provided local checkout, then an already-installed package.
    # Network fetching is opt-in so the C++ core can always configure offline.
    set(PYBIND11_FINDPYTHON ON)
    if(CMAKE_VERSION VERSION_LESS 3.18)
        find_package(Python REQUIRED COMPONENTS Interpreter Development)
    else()
        find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    endif()
    if(PYBIND11_DIR)
        if(EXISTS "${PYBIND11_DIR}/CMakeLists.txt")
            message(STATUS "SuperNova: using local pybind11 at ${PYBIND11_DIR}")
            add_subdirectory("${PYBIND11_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/pybind11" EXCLUDE_FROM_ALL)
        else()
            message(FATAL_ERROR
                "PYBIND11_DIR was set, but no CMakeLists.txt exists at: "
                "${PYBIND11_DIR}"
            )
        endif()
    else()
        find_package(pybind11 CONFIG QUIET)

        if(NOT pybind11_FOUND)
            if(SUPERNOVA_FETCH_PYBIND11)
                include(FetchContent)

                FetchContent_Declare(
                    pybind11
                    GIT_REPOSITORY https://github.com/pybind/pybind11.git
                    GIT_TAG        v3.0.1
                    GIT_SHALLOW    TRUE
                )

                FetchContent_MakeAvailable(pybind11)
            else()
                message(FATAL_ERROR
                    "Python bindings were requested, but pybind11 was not found. "
                    "Either install pybind11, set PYBIND11_DIR, or configure with "
                    "-DSUPERNOVA_FETCH_PYBIND11=ON to allow downloading it."
                )
            endif()
        endif()
    endif()

    add_subdirectory(bindings)

    set(_supernova_python_output "${SUPERNOVA_PYTHON_OUTPUT_DIR}")
    if(NOT _supernova_python_output)
        get_filename_component(_supernova_python_output "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
    endif()

    set_target_properties(
        SuperNovaBind PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${_supernova_python_output}"
        RUNTIME_OUTPUT_DIRECTORY "${_supernova_python_output}"
        INSTALL_RPATH_USE_LINK_PATH ON
    )
    foreach(CONFIG_TYPE DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(
            SuperNovaBind PROPERTIES
            "LIBRARY_OUTPUT_DIRECTORY_${CONFIG_TYPE}" "${_supernova_python_output}"
            "RUNTIME_OUTPUT_DIRECTORY_${CONFIG_TYPE}" "${_supernova_python_output}"
        )
    endforeach()

    install(TARGETS SuperNovaBind
        LIBRARY DESTINATION . COMPONENT SuperNovaPython
        RUNTIME DESTINATION . COMPONENT SuperNovaPython
    )

endif()

# =============================================================================
# Optional C++ correctness tests
# =============================================================================

# Regenerate the root CTest file when reconfiguring a test build without tests.
enable_testing()
if(SUPERNOVA_BUILD_TESTS)
    add_subdirectory(tests)
endif()

# =============================================================================
# Convenience targets
# =============================================================================

# These are dependency aliases, not recursive `cmake --build` invocations.
# Therefore they work with Ninja, Makefiles, Visual Studio, Xcode, etc.
add_custom_target(build_core DEPENDS atomiccim_core)
if(TARGET supernova_dense_training)
    add_dependencies(build_core supernova_dense_training)
endif()

if(TARGET SuperNovaBind)
    add_custom_target(build_python_module DEPENDS SuperNovaBind)
endif()

# =============================================================================
# Configuration summary
# =============================================================================

message(STATUS "")
message(STATUS "SuperNova configuration summary")
message(STATUS "  C++ standard          : C++${CMAKE_CXX_STANDARD}")
message(STATUS "  Compiler frontend      : ${SUPERNOVA_COMPILER_FRONTEND}")
message(STATUS "  Build CLI             : ${SUPERNOVA_BUILD_CLI}")
message(STATUS "  Build Python bindings : ${SUPERNOVA_BUILD_PYTHON}")
message(STATUS "  Build C++ tests       : ${SUPERNOVA_BUILD_TESTS}")
message(STATUS "  Native core uses PIC   : NO (Python uses atomiccim_core_pic)")
message(STATUS "  Fetch pybind11        : ${SUPERNOVA_FETCH_PYBIND11}")
message(STATUS "  NUMA                   : ${HAVE_LIBNUMA}")
message(STATUS "  IPO/LTO                : ${SUPERNOVA_IPO_SUPPORTED}")
message(STATUS "  Native CPU tuning      : ${SUPERNOVA_NATIVE_CPU}")
message(STATUS "  MSVC AVX2              : ${SUPERNOVA_MSVC_AVX2}")
message(STATUS "  Fast FP                : ${SUPERNOVA_FAST_FP}")
message(STATUS "  Warnings as errors     : ${SUPERNOVA_WARNINGS_AS_ERRORS}")
message(STATUS "  AdaptiveCpp            : ${SUPERNOVA_ENABLE_ADAPTIVECPP}")
message(STATUS "  oneMath BLAS           : ${SUPERNOVA_ENABLE_ONEMATH}")
message(STATUS "  Native Dense training : ${SUPERNOVA_ENABLE_DENSE_TRAINING}")
if(SUPERNOVA_ENABLE_ADAPTIVECPP)
    message(STATUS "  AdaptiveCpp targets    : ${ACPP_TARGETS}")
endif()
message(STATUS "")
