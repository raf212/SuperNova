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
        add_subdirectory("${PYBIND11_DIR}" "${PROJECT_BINARY_DIR}/pybind11" EXCLUDE_FROM_ALL)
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

set(BINDING_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Module.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/AdaptivePackedCellContainer/APC.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Models/GHGF.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Models/ModelIR.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/NeuromorphicTimeSpace/Fabric.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/SuperNovaComputeManager/Computer.cpp"
)

pybind11_add_module(SuperNovaBind NO_EXTRAS ${BINDING_SOURCES})
target_link_libraries(SuperNovaBind PRIVATE atomiccim_core_pic)
target_include_directories(SuperNovaBind PRIVATE headers templates)

supernova_enable_adaptivecpp(SuperNovaBind PRIVATE ${BINDING_SOURCES})
supernova_optimize_compile(SuperNovaBind)
supernova_optimize_link(SuperNovaBind)

source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}" FILES ${BINDING_SOURCES})

set(_supernova_python_output "${SUPERNOVA_PYTHON_OUTPUT_DIR}")
if(NOT _supernova_python_output)
    get_filename_component(_supernova_python_output "${PROJECT_SOURCE_DIR}" DIRECTORY)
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
