# Copyright (c) 2025 Rifatul Majumder and contributors
# SPDX-License-Identifier: Apache-2.0

include(BoostTestHeaders.cmake)
supernova_boost_test_headers(boost_headers)
get_filename_component(boost_headers "${boost_headers}" ABSOLUTE)
message(STATUS "SuperNova tests: Boost headers at ${boost_headers}")

add_executable(SuperNovaTests TestMain.cpp)
target_link_libraries(SuperNovaTests PRIVATE SuperNova::Core)
target_include_directories(SuperNovaTests SYSTEM PRIVATE "${boost_headers}")
target_include_directories(SuperNovaTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(SuperNovaTests PRIVATE BOOST_TEST_NO_LIB)
set_target_properties(SuperNovaTests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# Keep the suite name, test source, and CTest name in sync.
set(test_sources
    #Model-tests
    "${CMAKE_CURRENT_SOURCE_DIR}/Models/DensePrecisionTests.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Models/ModelIR/DenseModelIRTests.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Models/ModelIR/DensePassTests.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Models/GHGF/graph_mutation.cpp"
    #APC-Tests
    "${CMAKE_CURRENT_SOURCE_DIR}/AdaptivePackedCellContainer/FabricExecutionTests.cpp"
    #Manager-Tests
    "${CMAKE_CURRENT_SOURCE_DIR}/SuperNovaComputeManager/Runtime/reduction_execution.cpp"
    #Fabric-Tests
    "${CMAKE_CURRENT_SOURCE_DIR}/NeuromorphicTimeSpace/fabric_capacity.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/NeuromorphicTimeSpace/fabric_layout.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/NeuromorphicTimeSpace/fabric_model_registry.cpp"

)
foreach(source IN LISTS test_sources)
    get_filename_component(filename "${source}" NAME_WE)
    string(REGEX REPLACE "Tests$" "" suite "${filename}")
    add_test(NAME "${suite}" COMMAND SuperNovaTests "--run_test=${suite}")
    set_tests_properties("${suite}" PROPERTIES LABELS supernova-unit TIMEOUT 60)
endforeach()
target_sources(SuperNovaTests PRIVATE ${test_sources})
supernova_enable_adaptivecpp(SuperNovaTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/TestMain.cpp" ${test_sources})
