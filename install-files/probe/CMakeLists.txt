cmake_minimum_required(VERSION 3.24)
project(SuperNovaDeviceProbe LANGUAGES CXX)

find_package(AdaptiveCpp ${SUPERNOVA_MIN_ADAPTIVECPP_VERSION} CONFIG REQUIRED)
add_executable(supernova-device-probe device.cpp)
target_compile_features(supernova-device-probe PRIVATE cxx_std_20)
add_sycl_to_target(TARGET supernova-device-probe SOURCES device.cpp)
include(../adaptivecpp-launcher.cmake)
supernova_quote_sycl_launcher(supernova-device-probe)
