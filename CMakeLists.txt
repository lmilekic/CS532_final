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
endif()
