# Project-wide compiler, language and configuration requirements.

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
