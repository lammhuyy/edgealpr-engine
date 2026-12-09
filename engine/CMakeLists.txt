cmake_minimum_required(VERSION 3.20)
project(edgealpr_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(EDGEALPR_ENABLE_ONNXRUNTIME "Enable ONNX Runtime backend" OFF)
option(ENABLE_TENSORRT "Enable TensorRT GPU backend" OFF)
option(EDGEALPR_ENABLE_TENSORRT "Enable TensorRT backend" OFF)

set(_edgealpr_enable_tensorrt OFF)
if(ENABLE_TENSORRT OR EDGEALPR_ENABLE_TENSORRT)
  set(_edgealpr_enable_tensorrt ON)
endif()
option(EDGEALPR_ENABLE_RTSP "Enable RTSP streaming output" OFF)
option(EDGEALPR_ENABLE_GSTREAMER "Enable GStreamer video file and Pi camera capture" OFF)
option(EDGEALPR_BUILD_TESTS "Build GoogleTest suites" ON)
option(EDGEALPR_ALLOW_FETCHCONTENT "Allow FetchContent fallback for missing dependencies" ON)
set(EDGEALPR_GOLDEN_FIXTURE_DIR "" CACHE PATH "Path to toolkit-generated golden test package")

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

# Shared JSON dependency (startup-only parsing for model_package and io).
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

# Core library: strictly backend-agnostic and free of vendor or JSON headers.
set(EDGEALPR_CORE_SOURCES
  src/core/frame_buffer_pool.cpp
  src/core/result_pool.cpp
)
foreach(_core_opt IN ITEMS
  src/core/metrics.cpp
  src/core/process_memory.cpp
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

# Model Package library (Contract A 0.1.0 validation + FIPS 180-4 SHA-256).
set(EDGEALPR_MODEL_PACKAGE_SOURCES)
foreach(_pkg_src IN ITEMS
  src/model_package/sha256.cpp
  src/model_package/manifest_parser.cpp
  src/model_package/package_loader.cpp
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_pkg_src}")
    list(APPEND EDGEALPR_MODEL_PACKAGE_SOURCES "${_pkg_src}")
  endif()
endforeach()

if(EDGEALPR_MODEL_PACKAGE_SOURCES)
  add_library(edgealpr_model_package STATIC ${EDGEALPR_MODEL_PACKAGE_SOURCES})
  target_include_directories(edgealpr_model_package PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(edgealpr_model_package
    PUBLIC
      edgealpr_contracts
    PRIVATE
      nlohmann_json::nlohmann_json
      edgealpr_warnings
  )
endif()

# Tracker library (fixed-capacity greedy IoU plate tracker; zero vendor or JSON headers).
set(EDGEALPR_TRACKER_SOURCES)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/tracker/tracker.cpp")
  list(APPEND EDGEALPR_TRACKER_SOURCES src/tracker/tracker.cpp)
endif()
if(EDGEALPR_TRACKER_SOURCES)
  add_library(edgealpr_tracker STATIC ${EDGEALPR_TRACKER_SOURCES})
  target_include_directories(edgealpr_tracker PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(edgealpr_tracker
    PUBLIC
      edgealpr_contracts
    PRIVATE
      edgealpr_warnings
  )
endif()

# Vision library (manifest-driven preprocessing and detector/OCR postprocessing; zero JSON/ORT/OpenCV).
set(EDGEALPR_VISION_SOURCES)
foreach(_vis_src IN ITEMS
  src/vision/preprocess.cpp
  src/vision/detector_postprocess.cpp
  src/vision/ocr_postprocess.cpp
  src/vision/ocr_gate/ocr_gate.cpp
  src/vision/alpr_inference_stage.cpp
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_vis_src}")
    list(APPEND EDGEALPR_VISION_SOURCES "${_vis_src}")
  endif()
endforeach()

if(EDGEALPR_VISION_SOURCES AND TARGET edgealpr_model_package)
  add_library(edgealpr_vision STATIC ${EDGEALPR_VISION_SOURCES})
  target_include_directories(edgealpr_vision PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(edgealpr_vision
    PUBLIC
      edgealpr_contracts
      edgealpr_core
      edgealpr_model_package
    PRIVATE
      edgealpr_warnings
  )
  if(TARGET edgealpr_tracker)
    target_link_libraries(edgealpr_vision PUBLIC edgealpr_tracker)
  endif()
endif()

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

# Optional ONNX Runtime CPU backend (zero ORT headers exposed outside this target).
if(EDGEALPR_ENABLE_ONNXRUNTIME AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/onnxruntime/onnxruntime_backend.cpp")
  find_package(ONNXRuntime REQUIRED)
  add_library(edgealpr_backend_onnxruntime STATIC
    src/backends/onnxruntime/onnxruntime_backend.cpp
  )
  target_include_directories(edgealpr_backend_onnxruntime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(edgealpr_backend_onnxruntime
    PUBLIC
      edgealpr_contracts
    PRIVATE
      ONNXRuntime::ONNXRuntime
      edgealpr_model_package
      edgealpr_warnings
  )
endif()

# Optional TensorRT GPU backend (zero CUDA/TensorRT headers exposed outside this target).
if(_edgealpr_enable_tensorrt)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "Target CUDA architectures" FORCE)
  endif()
  find_package(CUDAToolkit REQUIRED)
  find_package(TensorRT REQUIRED)

  set(EDGEALPR_TENSORRT_SOURCES)
  foreach(_trt_src IN ITEMS
    src/backends/tensorrt/tensorrt_backend.cpp
    src/backends/tensorrt/trt_engine_cache.cpp
  )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_trt_src}")
      list(APPEND EDGEALPR_TENSORRT_SOURCES "${_trt_src}")
    endif()
  endforeach()

  if(EDGEALPR_TENSORRT_SOURCES)
    add_library(edgealpr_backend_tensorrt STATIC ${EDGEALPR_TENSORRT_SOURCES})
    target_include_directories(edgealpr_backend_tensorrt PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(edgealpr_backend_tensorrt
      PUBLIC
        edgealpr_contracts
      PRIVATE
        TensorRT::TensorRT
        CUDA::cudart
        edgealpr_model_package
        edgealpr_warnings
    )
  endif()
endif()

# IO library (enabled once IO sources are present).
set(EDGEALPR_IO_SOURCES)
foreach(_io_src IN ITEMS
  src/io/config.cpp
  src/io/synthetic_source.cpp
  src/io/jsonl_writer.cpp
  src/io/signal_handler.cpp
  src/io/log_writer/rotating_file.cpp
  src/io/log_writer/async_log_writer.cpp
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_io_src}")
    list(APPEND EDGEALPR_IO_SOURCES "${_io_src}")
  endif()
endforeach()

if(EDGEALPR_IO_SOURCES)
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
  if(_edgealpr_enable_tensorrt)
    target_compile_definitions(edgealpr_io PRIVATE EDGEALPR_HAS_TENSORRT=1)
  endif()
endif()

# Capture library (GStreamer-free copy/backoff core + optional GStreamer 1.x sources).
set(EDGEALPR_CAPTURE_SOURCES)
foreach(_cap_src IN ITEMS
  src/capture/frame_copy.cpp
  src/capture/retrying_frame_source.cpp
  src/capture/source_factory.cpp
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_cap_src}")
    list(APPEND EDGEALPR_CAPTURE_SOURCES "${_cap_src}")
  endif()
endforeach()

if(EDGEALPR_ENABLE_GSTREAMER)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(GSTREAMER REQUIRED IMPORTED_TARGET
    gstreamer-1.0>=1.16
    gstreamer-app-1.0>=1.16
    gstreamer-video-1.0>=1.16
  )
  foreach(_gst_src IN ITEMS
    src/capture/gst_file_source.cpp
    src/capture/gst_camera_session.cpp
  )
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_gst_src}")
      list(APPEND EDGEALPR_CAPTURE_SOURCES "${_gst_src}")
    endif()
  endforeach()
endif()

if(EDGEALPR_CAPTURE_SOURCES AND TARGET edgealpr_io)
  add_library(edgealpr_capture STATIC ${EDGEALPR_CAPTURE_SOURCES})
  target_include_directories(edgealpr_capture PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  target_link_libraries(edgealpr_capture
    PUBLIC
      edgealpr_contracts
      edgealpr_core
      edgealpr_io
    PRIVATE
      edgealpr_warnings
  )
  if(EDGEALPR_ENABLE_GSTREAMER)
    target_link_libraries(edgealpr_capture PRIVATE PkgConfig::GSTREAMER)
    target_compile_definitions(edgealpr_capture PRIVATE EDGEALPR_HAS_GSTREAMER=1)
  endif()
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
  if(TARGET edgealpr_capture)
    target_link_libraries(edgealpr_engine PRIVATE edgealpr_capture)
  endif()
  if(TARGET edgealpr_model_package)
    target_link_libraries(edgealpr_engine PRIVATE edgealpr_model_package)
  endif()
  if(TARGET edgealpr_tracker)
    target_link_libraries(edgealpr_engine PRIVATE edgealpr_tracker)
  endif()
  if(TARGET edgealpr_vision)
    target_link_libraries(edgealpr_engine PRIVATE edgealpr_vision)
  endif()
  if(TARGET edgealpr_backend_onnxruntime)
    target_link_libraries(edgealpr_engine PRIVATE edgealpr_backend_onnxruntime)
    target_compile_definitions(edgealpr_engine PRIVATE EDGEALPR_HAS_ONNXRUNTIME=1)
  endif()
  if(TARGET edgealpr_backend_tensorrt)
    target_link_libraries(edgealpr_engine PRIVATE edgealpr_backend_tensorrt)
  endif()
  if(_edgealpr_enable_tensorrt)
    target_compile_definitions(edgealpr_engine PRIVATE EDGEALPR_HAS_TENSORRT=1)
  endif()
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
