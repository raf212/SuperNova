# Explicit preflight for installed CMake packages before their feature targets
# are wired into SuperNova. Feature requirements still belong to core CMake.
function(supernova_require_packages)
    foreach(spec IN LISTS SUPERNOVA_REQUIRED_PACKAGES)
        if(NOT spec MATCHES "^([A-Za-z_][A-Za-z0-9_]*)=([0-9]+(\\.[0-9]+)*)$")
            message(FATAL_ERROR "Expected Package=Version in SUPERNOVA_REQUIRED_PACKAGES, got '${spec}'")
        endif()
        set(package "${CMAKE_MATCH_1}")
        set(minimum "${CMAKE_MATCH_2}")
        find_package(${package} ${minimum} CONFIG REQUIRED)
        message(STATUS "SuperNova dependency ${package}: ${${package}_VERSION} (${${package}_DIR})")
    endforeach()
endfunction()
