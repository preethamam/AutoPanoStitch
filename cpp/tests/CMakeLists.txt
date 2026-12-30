find_package(GTest REQUIRED)
include(GoogleTest)

file(GLOB AUTOPANOSTITCH_TESTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*_test.cpp")
add_executable(autopanostitch_tests main.cpp ${AUTOPANOSTITCH_TESTS})
target_link_libraries(autopanostitch_tests PRIVATE autopanostitch TBB::tbb GTest::gtest
  ${HDF5_TARGET} PNG::PNG TIFF::TIFF)
target_include_directories(autopanostitch_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(autopanostitch_tests PRIVATE
  AUTOPANOSTITCH_INPUTS_FILE="${PROJECT_SOURCE_DIR}/../inputs.yaml"
  AUTOPANOSTITCH_CHURCH_FOLDER="${PROJECT_SOURCE_DIR}/../matlab/oop/images/Church"
  _CRT_SECURE_NO_WARNINGS)   # std::getenv with Visual Studio
gtest_discover_tests(autopanostitch_tests DISCOVERY_TIMEOUT 60 PROPERTIES TIMEOUT 300)

# Comparison with the saved data of the MATLAB program, which is not in the repository
set(AUTOPANOSTITCH_REFERENCE_DATA "" CACHE PATH "Folder with the reference data of the MATLAB version (optional)")
if(AUTOPANOSTITCH_REFERENCE_DATA)
  find_package(matio REQUIRED)
  file(GLOB AUTOPANOSTITCH_REFERENCE_TESTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/reference/*.cpp")
  add_executable(autopanostitch_reference_tests main.cpp ${AUTOPANOSTITCH_REFERENCE_TESTS})
  target_link_libraries(autopanostitch_reference_tests PRIVATE autopanostitch TBB::tbb matio::matio GTest::gtest)
  target_include_directories(autopanostitch_reference_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_compile_definitions(autopanostitch_reference_tests PRIVATE
    AUTOPANOSTITCH_REFERENCE_DATA="${AUTOPANOSTITCH_REFERENCE_DATA}")
endif()
