cmake_minimum_required(VERSION 3.20)
project(edgealpr_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(EDGEALPR_ENABLE_ONNXRUNTIME "Enable ONNX Runtime backend" OFF)
option(EDGEALPR_ENABLE_TENSORRT "Enable TensorRT backend" OFF)
option(EDGEALPR_ENABLE_RTSP "Enable RTSP streaming output" OFF)
option(EDGEALPR_BUILD_TESTS "Build GoogleTest suites" ON)
option(EDGEALPR_ALLOW_FETCHCONTENT "Allow FetchContent fallback for missing dependencies" ON)

add_library(edgealpr_warnings INTERFACE)
target_compile_options(edgealpr_warnings INTERFACE
  -Wall
  -Wextra
  -Werror
  -Wpedantic
)

add_library(edgealpr_contracts INTERFACE)
target_include_directories(edgealpr_contracts INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/../contracts/pipeline-messages
  ${CMAKE_CURRENT_SOURCE_DIR}/../contracts/inference-backend
)

find_package(Threads REQUIRED)

# Core library: strictly backend-agnostic and free of vendor or JSON headers.
set(EDGEALPR_CORE_SOURCES
  src/core/frame_buffer_pool.cpp
  src/core/result_pool.cpp
)
foreach(_core_opt IN ITEMS
  src/core/metrics.cpp
  src/core/thread_pinning.cpp
  src/core/pipeline.cpp
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_core_opt}")
    list(APPEND EDGEALPR_CORE_SOURCES "${_core_opt}")
  endif()
endforeach()

add_library(edgealpr_core STATIC ${EDGEALPR_CORE_SOURCES})
target_include_directories(edgealpr_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(edgealpr_core
  PUBLIC
    edgealpr_contracts
    Threads::Threads
  PRIVATE
    edgealpr_warnings
)

# Backends library (enabled once backend sources are present).
set(EDGEALPR_BACKENDS_SOURCES)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/fake_backend.cpp")
  list(APPEND EDGEALPR_BACKENDS_SOURCES src/backends/fake_backend.cpp)
endif()
if(EDGEALPR_BACKENDS_SOURCES)
  add_library(edgealpr_backends STATIC ${EDGEALPR_BACKENDS_SOURCES})
  target_include_directories(edgealpr_backends PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(edgealpr_backends
    PUBLIC
      edgealpr_contracts
    PRIVATE
      edgealpr_warnings
  )
endif()

# IO library (enabled once IO sources are present).
set(EDGEALPR_IO_SOURCES)
foreach(_io_src IN ITEMS
  src/io/config.cpp
  src/io/synthetic_source.cpp
  src/io/jsonl_writer.cpp
  src/io/signal_handler.cpp
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_io_src}")
    list(APPEND EDGEALPR_IO_SOURCES "${_io_src}")
  endif()
endforeach()

if(EDGEALPR_IO_SOURCES)
  find_package(nlohmann_json QUIET)
  if(NOT nlohmann_json_FOUND)
    if(NOT EDGEALPR_ALLOW_FETCHCONTENT)
      message(FATAL_ERROR "nlohmann_json not found and EDGEALPR_ALLOW_FETCHCONTENT=OFF")
    endif()
    include(FetchContent)
    FetchContent_Declare(
      nlohmann_json
      GIT_REPOSITORY https://github.com/nlohmann/json.git
      GIT_TAG v3.11.3
      GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(nlohmann_json)
  endif()

  add_library(edgealpr_io STATIC ${EDGEALPR_IO_SOURCES})
  target_include_directories(edgealpr_io PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(edgealpr_io
    PUBLIC
      edgealpr_contracts
      edgealpr_core
      nlohmann_json::nlohmann_json
    PRIVATE
      edgealpr_warnings
  )
endif()

# Engine executable (enabled once src/main.cpp is present).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp" AND TARGET edgealpr_backends AND TARGET edgealpr_io)
  add_executable(edgealpr_engine src/main.cpp)
  target_link_libraries(edgealpr_engine
    PRIVATE
      edgealpr_core
      edgealpr_backends
      edgealpr_io
      edgealpr_warnings
  )
endif()

if(EDGEALPR_BUILD_TESTS)
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    if(NOT EDGEALPR_ALLOW_FETCHCONTENT)
      message(FATAL_ERROR "GTest not found and EDGEALPR_ALLOW_FETCHCONTENT=OFF")
    endif()
    include(FetchContent)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
      googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG v1.14.0
      GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(googletest)
  endif()

  enable_testing()
  add_subdirectory(tests)
endif()
