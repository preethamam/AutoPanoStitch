# AutoPanoStitch, C++ version
#
#   cmake -S . -B build
#   cmake --build build --config Release
#
# Sources are found automatically:
#   include/autopanostitch/   public headers
#   src/                      library
#   apps/main.cpp             command line program
#   tests/CMakeLists.txt      tests (optional)

cmake_minimum_required(VERSION 3.21)
project(AutoPanoStitch VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(AUTOPANOSTITCH_BUILD_TESTS "Build the tests" ON)

# The program is always in build/bin or, with Visual Studio, build/bin/<configuration>
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")

# Libraries
find_package(OpenCV 4.5 REQUIRED COMPONENTS core imgproc imgcodecs features2d flann calib3d)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

if(NOT TARGET yaml-cpp::yaml-cpp)   # yaml-cpp before 0.8
  add_library(yaml-cpp::yaml-cpp ALIAS yaml-cpp)
endif()

# Library with all classes
file(GLOB_RECURSE AUTOPANOSTITCH_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/*.cpp")
if(NOT AUTOPANOSTITCH_SOURCES)
  message(FATAL_ERROR "No source files in ${PROJECT_SOURCE_DIR}/src")
endif()

add_library(autopanostitch STATIC ${AUTOPANOSTITCH_SOURCES})
target_compile_features(autopanostitch PUBLIC cxx_std_20)
target_include_directories(autopanostitch
  PUBLIC "${PROJECT_SOURCE_DIR}/include"
  PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_include_directories(autopanostitch SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(autopanostitch
  PUBLIC ${OpenCV_LIBS} Eigen3::Eigen yaml-cpp::yaml-cpp Threads::Threads)

# Command line program
add_executable(autopanostitch_app "${PROJECT_SOURCE_DIR}/apps/main.cpp")
set_target_properties(autopanostitch_app PROPERTIES OUTPUT_NAME autopanostitch)
target_link_libraries(autopanostitch_app PRIVATE autopanostitch)

# Standard C++ and warnings
foreach(target autopanostitch autopanostitch_app)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8 /MP)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endforeach()

# Tests
if(AUTOPANOSTITCH_BUILD_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/CMakeLists.txt")
  enable_testing()
  add_subdirectory(tests)
endif()
