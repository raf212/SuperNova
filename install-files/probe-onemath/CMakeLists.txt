
cmake_minimum_required(VERSION 3.24)

project(SuperNovaOneMathProbe LANGUAGES CXX)

# Discover the actual SYCL implementation.
find_package(AdaptiveCpp CONFIG REQUIRED)

# Explicitly require the installed oneMath package directory.
set(oneMath_DIR "" CACHE PATH
    "Directory containing oneMathTargets.cmake"
)

if(NOT EXISTS "${oneMath_DIR}/oneMathTargets.cmake")
    message(FATAL_ERROR
        "oneMathTargets.cmake was not found in: ${oneMath_DIR}"
    )
endif()

# Mirror the interface target used by oneMath's
# AdaptiveCpp source-build configuration.
if(NOT TARGET ONEMATH::SYCL::SYCL)
    add_library(ONEMATH::SYCL::SYCL INTERFACE IMPORTED)
endif()

# Experimental workaround:
# Import the exported libraries without invoking the
# DPC++-oriented oneMathConfig.cmake dependency finder.
include("${oneMath_DIR}/oneMathTargets.cmake")

if(NOT TARGET ONEMATH::onemath)
    message(FATAL_ERROR
        "oneMath runtime dispatch target is missing."
    )
endif()

message(STATUS "AdaptiveCpp version: ${AdaptiveCpp_VERSION}")
message(STATUS "oneMath package directory: ${oneMath_DIR}")

add_executable(supernova-onemath-probe gemm.cpp)

target_compile_features(
    supernova-onemath-probe PRIVATE cxx_std_20
)

set_property(
    TARGET supernova-onemath-probe
    PROPERTY CXX_SCAN_FOR_MODULES OFF
)

target_link_libraries(
    supernova-onemath-probe
    PRIVATE ONEMATH::onemath
)

add_sycl_to_target(
    TARGET supernova-onemath-probe
    SOURCES gemm.cpp
)

include(../adaptivecpp-launcher.cmake)

supernova_quote_sycl_launcher(supernova-onemath-probe)
