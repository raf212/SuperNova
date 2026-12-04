# The optional CLI links the non-PIC core and uses the existing executable path.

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
                supernova_core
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
