cmake_minimum_required(VERSION 3.14)
project(SuperNova LANGUAGES CXX)

# Configure the toolchain and dependencies before creating targets.
include(cmake/Toolchain.cmake)
include(cmake/ProjectOptions.cmake)
include(cmake/Dependencies.cmake)
include(../install-files/BuildTest/CheckAtomics.cmake)
include(cmake/CompilePolicy.cmake)

include(src/CoreTargets.cmake)
include(src/Models/ModelIR/Runtime/DenseTraining.cmake)
include(cmake/Cli.cmake)

if(SUPERNOVA_BUILD_PYTHON)
    add_subdirectory(bindings)
endif()

# Regenerate the root CTest file when reconfiguring a build without unit tests.
enable_testing()
if(SUPERNOVA_BUILD_TESTS)
    add_subdirectory(tests)
endif()

# These are dependency aliases, not recursive `cmake --build` invocations.
# Therefore they work with Ninja, Makefiles, Visual Studio, Xcode, etc.
add_custom_target(build_core DEPENDS atomiccim_core)
if(TARGET supernova_dense_training)
    add_dependencies(build_core supernova_dense_training)
endif()

if(TARGET SuperNovaBind)
    add_custom_target(build_python_module DEPENDS SuperNovaBind)
endif()

include(cmake/Summary.cmake)
