# AutoPanoStitch, C++ version
#
#   cmake --preset release
#   cmake --build --preset release
#   ctest --preset release
#
# Sources are found automatically:
#   include/autopanostitch/   public headers
#   src/                      library, one folder per step; src/cuda/ holds the GPU code
#   apps/main.cpp             command line program
#   tests/                    tests (optional)

cmake_minimum_required(VERSION 3.25)
project(AutoPanoStitch VERSION 4.0.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(AUTOPANOSTITCH_BUILD_TESTS "Build the tests" ON)
option(AUTOPANOSTITCH_USE_CUDA "Use NVIDIA GPUs if the CUDA Toolkit is found" ON)
option(AUTOPANOSTITCH_USE_AVX2 "Use the AVX2 instructions of x64 processors (2015 and later)" ON)
option(AUTOPANOSTITCH_WARNINGS_AS_ERRORS "Stop at compiler warnings" OFF)

# The program is always in build/bin or, with Visual Studio, build/bin/<configuration>
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")

# Libraries. OpenCV is used for the feature detectors, for FLANN and for the settings useOpenCV
find_package(OpenCV 4.14 REQUIRED COMPONENTS core imgproc features2d flann calib3d xfeatures2d)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)
find_package(TBB REQUIRED)
find_package(libjpeg-turbo REQUIRED CONFIG)
find_package(PNG REQUIRED)
find_package(TIFF REQUIRED)
find_package(hdf5 CONFIG REQUIRED)

if(NOT TARGET yaml-cpp::yaml-cpp)   # yaml-cpp before 0.8
  add_library(yaml-cpp::yaml-cpp ALIAS yaml-cpp)
endif()

set(TURBOJPEG_TARGET libjpeg-turbo::turbojpeg)
if(NOT TARGET ${TURBOJPEG_TARGET})   # static libraries only
  set(TURBOJPEG_TARGET libjpeg-turbo::turbojpeg-static)
endif()

set(HDF5_TARGET hdf5::hdf5-shared)
if(NOT TARGET ${HDF5_TARGET})   # static libraries only
  set(HDF5_TARGET hdf5::hdf5-static)
endif()

# GPU code; everything also works without it
set(AUTOPANOSTITCH_HAS_CUDA OFF)
if(AUTOPANOSTITCH_USE_CUDA AND NOT APPLE)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES all-major)
    endif()
    enable_language(CUDA)
    set(AUTOPANOSTITCH_HAS_CUDA ON)
  else()
    message(STATUS "CUDA Toolkit not found: the program will use the CPU only")
  endif()
endif()

# Library with all classes
file(GLOB_RECURSE AUTOPANOSTITCH_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/*.cpp")
if(AUTOPANOSTITCH_HAS_CUDA)
  file(GLOB AUTOPANOSTITCH_CUDA_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/cuda/*.cu")
  list(APPEND AUTOPANOSTITCH_SOURCES ${AUTOPANOSTITCH_CUDA_SOURCES})
endif()

add_library(autopanostitch STATIC ${AUTOPANOSTITCH_SOURCES})
target_compile_features(autopanostitch PUBLIC cxx_std_20)
target_include_directories(autopanostitch
  PUBLIC "${PROJECT_SOURCE_DIR}/include"
  PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_include_directories(autopanostitch SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(autopanostitch PUBLIC Eigen3::Eigen)
target_link_libraries(autopanostitch PRIVATE
  ${OpenCV_LIBS} yaml-cpp::yaml-cpp TBB::tbb PNG::PNG TIFF::TIFF
  ${TURBOJPEG_TARGET} ${HDF5_TARGET})
if(AUTOPANOSTITCH_HAS_CUDA)
  target_compile_definitions(autopanostitch PRIVATE AUTOPANOSTITCH_HAS_CUDA)
  target_compile_features(autopanostitch PRIVATE cuda_std_20)
endif()

# Command line program
add_executable(autopanostitch_app "${PROJECT_SOURCE_DIR}/apps/main.cpp")
set_target_properties(autopanostitch_app PROPERTIES OUTPUT_NAME autopanostitch)
target_link_libraries(autopanostitch_app PRIVATE autopanostitch)
if(MSVC)   # file names in UTF-8
  target_sources(autopanostitch_app PRIVATE "${PROJECT_SOURCE_DIR}/apps/utf8.manifest")
endif()

# The memory allocator of Windows lets the threads wait for each other when OpenCV requests
# its large buffers: SIFT on 32 threads takes 4 times as long as with the allocator of TBB
if(MSVC AND TARGET TBB::tbbmalloc_proxy)
  target_link_libraries(autopanostitch_app PRIVATE TBB::tbbmalloc_proxy)
  target_link_options(autopanostitch_app PRIVATE /INCLUDE:__TBB_malloc_proxy)
endif()

# Tests
if(AUTOPANOSTITCH_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# Standard C++, warnings and processor instructions
include(cmake/CompilerOptions.cmake)
set_autopanostitch_options(autopanostitch)
set_autopanostitch_options(autopanostitch_app)
if(TARGET autopanostitch_reference_tests)
  set_autopanostitch_options(autopanostitch_reference_tests)
endif()
if(TARGET autopanostitch_tests)
  set_autopanostitch_options(autopanostitch_tests)
endif()
