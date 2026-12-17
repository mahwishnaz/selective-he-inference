cmake_minimum_required(VERSION 3.16.3)
project(selective_he_openfhe LANGUAGES CXX)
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
add_executable(selective_he_openfhe main.cpp)
target_include_directories(selective_he_openfhe SYSTEM PRIVATE
  ${OpenFHE_INCLUDE} ${OpenFHE_INCLUDE}/third-party/include
  ${OpenFHE_INCLUDE}/core ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe
  ${OPENMP_INCLUDES})
separate_arguments(OFHE_CXX_FLAGS NATIVE_COMMAND "${OpenFHE_CXX_FLAGS}")
target_compile_options(selective_he_openfhe PRIVATE ${OFHE_CXX_FLAGS} -Wall -Wextra)
target_compile_definitions(selective_he_openfhe PRIVATE
  SELECTIVE_HE_OPENFHE_VERSION="${BASE_OPENFHE_VERSION}"
  SELECTIVE_HE_OPENFHE_OPENMP="${OpenFHE_OPENMP}"
  SELECTIVE_HE_OPENFHE_NATIVE_SIZE="${OpenFHE_NATIVE_SIZE}")
target_link_directories(selective_he_openfhe PRIVATE ${OpenFHE_LIBDIR} ${OPENMP_LIBRARIES})
target_link_libraries(selective_he_openfhe PRIVATE ${OpenFHE_SHARED_LIBRARIES})
if(UNIX AND NOT APPLE)
  target_link_options(selective_he_openfhe PRIVATE -Wl,--no-as-needed)
endif()
set_target_properties(selective_he_openfhe PROPERTIES
  BUILD_RPATH "${OpenFHE_LIBDIR}" INSTALL_RPATH "${OpenFHE_LIBDIR}")
