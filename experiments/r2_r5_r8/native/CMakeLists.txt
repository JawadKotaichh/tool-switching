cmake_minimum_required(VERSION 3.16)
project(ssp_r2_r5_r8 LANGUAGES CXX)
# The canonical source folders contain an ampersand, which cmd.exe would split on.
if(WIN32 AND CMAKE_GENERATOR MATCHES "Ninja")
  set(CMAKE_NINJA_FORCE_RESPONSE_FILE ON)
endif()
find_package(Python3 3.11 COMPONENTS Interpreter)
if(NOT Python3_FOUND)
  message(STATUS "Python 3.11+ not found: skipping the R2/R5/R8 worker")
  return()
endif()
get_filename_component(REPO "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(PI_SOURCE "${REPO}/PI-B&B/src")
set(GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(GLOB WATCHED CONFIGURE_DEPENDS "${REPO}/router/native/*.hpp" "${PI_SOURCE}/paper_ssp/*.hpp" "${PI_SOURCE}/*.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${WATCHED} "${REPO}/router/native/main.cpp"
  "${PI_SOURCE}/instance.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/generate.py" "${CMAKE_CURRENT_SOURCE_DIR}/pipeline.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp" "${REPO}/results/deployment_aware_pi_v1/instrument.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/generate.py" "${GENERATED}"
  RESULT_VARIABLE GENERATE_RESULT ERROR_VARIABLE GENERATE_ERROR)
if(NOT GENERATE_RESULT EQUAL 0)
  message(FATAL_ERROR "R2/R5/R8 source generation failed: ${GENERATE_ERROR}")
endif()

add_executable(ssp_r2_r5_r8_cbb main.cpp "${PI_SOURCE}/instance.cpp")
include(CTest)
set(TARGETS ssp_r2_r5_r8_cbb)
if(BUILD_TESTING)
  add_executable(ssp_r2_r5_r8_native_tests test_pipeline.cpp "${PI_SOURCE}/instance.cpp")
  list(APPEND TARGETS ssp_r2_r5_r8_native_tests)
  add_test(NAME ssp_r2_r5_r8_native_tests COMMAND ssp_r2_r5_r8_native_tests)
  set_tests_properties(ssp_r2_r5_r8_native_tests PROPERTIES TIMEOUT 30)
endif()
foreach(target ${TARGETS})
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${GENERATED}/native" "${PI_SOURCE}"
    "${REPO}/PE-B&B/src")
  target_compile_features(${target} PRIVATE cxx_std_17)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
endforeach()

# Build facts travel with the worker and become part of every campaign identity.
file(SHA256 "${GENERATED}/sources.json" SOURCES_SHA256)
string(TOUPPER "${CMAKE_BUILD_TYPE}" BUILD_KIND)
file(GENERATE OUTPUT "$<TARGET_FILE_DIR:ssp_r2_r5_r8_cbb>/ssp_r2_r5_r8_build.json" CONTENT
"{\"build_type\": \"$<CONFIG>\", \"compiler\": \"${CMAKE_CXX_COMPILER_ID}\", \"compiler_version\": \"${CMAKE_CXX_COMPILER_VERSION}\", \"cxx_flags\": \"${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${BUILD_KIND}}\", \"generator\": \"${CMAKE_GENERATOR}\", \"sources_sha256\": \"${SOURCES_SHA256}\", \"target\": \"${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}\"}\n")
