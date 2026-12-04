# Compile and link the host probe in the core build's toolchain and cache.
include(CheckCXXSourceCompiles)

function(supernova_check_atomics source result)
    file(READ "${source}" _SUPERNOVA_ATOMIC_TEST_SOURCE)
    # A static-library try-compile would miss unresolved atomic runtime symbols.
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(atomic_library "")

    check_cxx_source_compiles(
        "${_SUPERNOVA_ATOMIC_TEST_SOURCE}"
        SUPERNOVA_CXX20_ATOMICS_WORK_WITHOUT_LIBATOMIC
    )

    if(NOT SUPERNOVA_CXX20_ATOMICS_WORK_WITHOUT_LIBATOMIC)
        # Do not rely on find_library() here: GCC/Clang often locate libatomic via
        # compiler-specific search directories that are not in CMake's generic
        # find_library() search path. Ask the selected compiler/linker directly.
        list(APPEND CMAKE_REQUIRED_LIBRARIES atomic)

        check_cxx_source_compiles(
            "${_SUPERNOVA_ATOMIC_TEST_SOURCE}"
            SUPERNOVA_CXX20_ATOMICS_WORK_WITH_LIBATOMIC
        )

        if(SUPERNOVA_CXX20_ATOMICS_WORK_WITH_LIBATOMIC)
            set(atomic_library atomic)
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
    set(${result} "${atomic_library}" PARENT_SCOPE)
endfunction()

supernova_check_atomics("${CMAKE_CURRENT_LIST_DIR}/atomics.cpp" SUPERNOVA_ATOMIC_LIBRARY)
