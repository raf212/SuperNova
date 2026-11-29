# Use the release layout, which includes Boost.Test's transitive headers.
function(supernova_boost_test_headers output)
    set(release boost_1_88_0)
    set(parent "${CMAKE_CURRENT_SOURCE_DIR}/../../external/boost")
    set(root "${parent}/${release}")
    set(header "boost/test/included/unit_test.hpp")

    if(EXISTS "${root}/${header}")
        set("${output}" "${root}" PARENT_SCOPE)
        return()
    endif()
    if(NOT SUPERNOVA_FETCH_BOOST)
        message(FATAL_ERROR
            "Boost.Test headers are missing at ${root}/${header}. "
            "Extract Boost 1.88.0 into ${parent}, or allow the test download "
            "(omit --no-fetch-boost, or use -DSUPERNOVA_FETCH_BOOST=ON).")
    endif()

    file(MAKE_DIRECTORY "${parent}")
    # Test builds in different CMake trees share one download and extraction.
    file(LOCK "${parent}/.download.lock" GUARD FUNCTION TIMEOUT 900 RESULT_VARIABLE locked)
    if(NOT locked STREQUAL "0")
        message(FATAL_ERROR "Cannot lock the Boost headers directory: ${locked}")
    endif()
    if(EXISTS "${root}/${header}")
        set("${output}" "${root}" PARENT_SCOPE)
        return()
    endif()
    if(EXISTS "${root}")
        message(FATAL_ERROR
            "Incomplete Boost headers at ${root}. Move that directory or "
            "finish extracting Boost 1.88.0 there, then retry.")
    endif()

    set(stage "${parent}/.download")
    set(archive "${stage}/${release}.tar.bz2")
    file(REMOVE_RECURSE "${stage}")
    file(MAKE_DIRECTORY "${stage}")
    message(STATUS "SuperNova tests: downloading Boost 1.88.0 headers into ${root}")
    file(DOWNLOAD
        "https://archives.boost.io/release/1.88.0/source/${release}.tar.bz2"
        "${archive}"
        TLS_VERIFY ON
        TIMEOUT 600
        INACTIVITY_TIMEOUT 60
        STATUS download_status
    )
    list(GET download_status 0 download_code)
    if(NOT download_code EQUAL 0)
        file(REMOVE_RECURSE "${stage}")
        message(FATAL_ERROR
            "Boost download failed: ${download_status}. "
            "Retry online or extract Boost 1.88.0 into ${parent} and use --no-fetch-boost.")
    endif()

    file(SHA256 "${archive}" archive_hash)
    if(NOT archive_hash STREQUAL "46d9d2c06637b219270877c9e16155cbd015b6dc84349af064c088e9b5b12f7b")
        file(REMOVE_RECURSE "${stage}")
        message(FATAL_ERROR "Boost 1.88.0 archive failed SHA-256 verification. Retry the download.")
    endif()

    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E tar xf "${archive}"
            "${release}/boost" "${release}/LICENSE_1_0.txt"
        WORKING_DIRECTORY "${stage}"
        RESULT_VARIABLE extracted
    )
    if(NOT extracted STREQUAL "0" OR NOT EXISTS "${stage}/${release}/${header}")
        file(REMOVE_RECURSE "${stage}")
        message(FATAL_ERROR "Cannot extract Boost.Test headers into ${parent}.")
    endif()
    file(RENAME "${stage}/${release}" "${root}")
    file(REMOVE_RECURSE "${stage}")
    set("${output}" "${root}" PARENT_SCOPE)
endfunction()
