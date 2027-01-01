cmake_minimum_required(VERSION 3.12)
project(behemoth_ecp LANGUAGES CXX)

# Everything required by the production library is vendored. Upstream tests
# fetch GoogleTest, so disable them here; Behemoth runs independent validation.
set(LIBECPINT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LIBECPINT_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(LIBECPINT_MAX_UNROL 1 CACHE STRING "" FORCE)
set(LIBECPINT_RADIAL_CACHE_MB 4 CACHE STRING "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
find_package(Python 3 COMPONENTS Interpreter REQUIRED)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../upstream" libecpint)
add_library(behemoth_ecp STATIC bridge.cpp)
target_compile_features(behemoth_ecp PUBLIC cxx_std_17)
target_link_libraries(behemoth_ecp PRIVATE ECPINT::ecpint)
set_target_properties(behemoth_ecp PROPERTIES POSITION_INDEPENDENT_CODE ON)
install(TARGETS behemoth_ecp ARCHIVE DESTINATION lib)
