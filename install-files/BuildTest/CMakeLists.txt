cmake_minimum_required(VERSION 3.24)
project(SuperNovaBuildTest LANGUAGES CXX)

find_package(AdaptiveCpp ${SUPERNOVA_MIN_ADAPTIVECPP_VERSION} CONFIG REQUIRED)
include(../adaptivecpp-launcher.cmake)

function(add_supernova_probe target source)
    add_executable(${target} ${source})
    target_compile_features(${target} PRIVATE cxx_std_20)
    set_property(TARGET ${target} PROPERTY CXX_SCAN_FOR_MODULES OFF)
    add_sycl_to_target(TARGET ${target} SOURCES ${source})
    supernova_quote_sycl_launcher(${target})
endfunction()

add_supernova_probe(supernova-device-probe device.cpp)

option(SUPERNOVA_ENABLE_ONEMATH "Build the oneMath GEMM probe" OFF)
if(SUPERNOVA_ENABLE_ONEMATH)
    include(../onemath-package.cmake)
    supernova_find_onemath()
    add_supernova_probe(supernova-onemath-probe gemm.cpp)
    target_link_libraries(supernova-onemath-probe PRIVATE ONEMATH::onemath)
endif()
