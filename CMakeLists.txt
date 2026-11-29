cmake_minimum_required(VERSION 3.20)
project(cache_simulator LANGUAGES CXX)

include(FetchContent)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_executable(cache_sim src/cache.cpp)
if(MSVC)
    target_compile_options(cache_sim PRIVATE /W4)
else()
    target_compile_options(cache_sim PRIVATE -Wall -Wextra)
endif()

if(BUILD_TESTING)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.14.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(test_cache tests/test_cache.cpp)
    target_link_libraries(test_cache PRIVATE GTest::gtest_main)
    if(MSVC)
        target_compile_options(test_cache PRIVATE /W4)
    else()
        target_compile_options(test_cache PRIVATE -Wall -Wextra)
    endif()

    include(GoogleTest)
    gtest_discover_tests(test_cache)

    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/empty_trace.bin" "")
    add_test(NAME CacheCli.AcceptsNonPowerOfTwoAssociativity
        COMMAND cache_sim --trace "${CMAKE_CURRENT_BINARY_DIR}/empty_trace.bin"
            --size 192 --line 64 --assoc 3 --json)
    add_test(NAME CacheCli.OutputIntegration
        COMMAND ${CMAKE_COMMAND}
            "-DCACHE_SIM=$<TARGET_FILE:cache_sim>"
            "-DTEST_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_cli_output.cmake")
    add_test(NAME CacheCli.RejectsTrailingCacheSize
        COMMAND cache_sim --size 2048abc)
    add_test(NAME CacheCli.RejectsNegativeCacheSize
        COMMAND cache_sim --size -1)
    add_test(NAME CacheCli.RejectsNegativeDumpCount
        COMMAND cache_sim --dump -1)
    add_test(NAME CacheCli.RejectsZeroAssociativity
        COMMAND cache_sim --assoc 0)
    add_test(NAME CacheCli.RejectsInvalidWeightPartition
        COMMAND cache_sim --trace "${CMAKE_CURRENT_BINARY_DIR}/empty_trace.bin"
            --size 256 --line 64 --assoc 4 --weight-ways 4)
    set_tests_properties(
        CacheCli.RejectsTrailingCacheSize
        CacheCli.RejectsNegativeCacheSize
        CacheCli.RejectsNegativeDumpCount
        CacheCli.RejectsZeroAssociativity
        CacheCli.RejectsInvalidWeightPartition
        PROPERTIES WILL_FAIL TRUE)
endif()
