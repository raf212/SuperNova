# Detect compiler flag syntax and apply the per-target build policy.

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
