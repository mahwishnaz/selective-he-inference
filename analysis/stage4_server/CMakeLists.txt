cmake_minimum_required(VERSION 3.16.3)
project(stage4_server LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenFHE CONFIG REQUIRED)
if(NOT BASE_OPENFHE_VERSION VERSION_EQUAL "1.5.1")
  message(FATAL_ERROR "This reproducible harness requires OpenFHE 1.5.1; found ${BASE_OPENFHE_VERSION}.")
endif()
if(OpenFHE_NOISEDEBUG OR OpenFHE_REDUCEDNOISE)
  message(FATAL_ERROR "Noise-debug/reduced-noise OpenFHE builds are not permitted.")
endif()
if(NOT OpenFHE_NATIVE_SIZE STREQUAL "64" OR NOT OpenFHE_BACKEND STREQUAL "4")
  message(FATAL_ERROR "This reproducible harness requires NATIVE_SIZE=64 and MATHBACKEND=4.")
endif()
add_executable(stage4_server server.cpp)
target_include_directories(stage4_server SYSTEM PRIVATE
  ${OpenFHE_INCLUDE} ${OpenFHE_INCLUDE}/third-party/include
  ${OpenFHE_INCLUDE}/core ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe
  ${OPENMP_INCLUDES})
separate_arguments(OFHE_CXX_FLAGS NATIVE_COMMAND "${OpenFHE_CXX_FLAGS}")
target_compile_options(stage4_server PRIVATE ${OFHE_CXX_FLAGS} -Wall -Wextra)
target_compile_definitions(stage4_server PRIVATE
  SELECTIVE_HE_OPENFHE_VERSION="${BASE_OPENFHE_VERSION}"
  SELECTIVE_HE_OPENFHE_OPENMP="${OpenFHE_OPENMP}"
  SELECTIVE_HE_OPENFHE_NATIVE_SIZE="${OpenFHE_NATIVE_SIZE}")
target_link_directories(stage4_server PRIVATE ${OpenFHE_LIBDIR} ${OPENMP_LIBRARIES})
target_link_libraries(stage4_server PRIVATE ${OpenFHE_SHARED_LIBRARIES})
if(UNIX AND NOT APPLE)
  target_link_options(stage4_server PRIVATE -Wl,--no-as-needed)
endif()
set_target_properties(stage4_server PROPERTIES
  BUILD_RPATH "${OpenFHE_LIBDIR}" INSTALL_RPATH "${OpenFHE_LIBDIR}")
