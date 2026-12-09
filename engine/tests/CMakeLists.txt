include(GoogleTest)

function(edgealpr_add_gtest target_name source_file)
  add_executable(${target_name} ${source_file})
  target_link_libraries(${target_name}
    PRIVATE
      ${ARGN}
      GTest::gtest_main
      edgealpr_warnings
  )
  gtest_discover_tests(${target_name})
endfunction()

edgealpr_add_gtest(test_frame_buffer_pool
  unit/test_frame_buffer_pool.cpp
  edgealpr_core
)

# Phase 3-6 skeleton test hooks.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_bounded_spsc_queue.cpp")
  edgealpr_add_gtest(test_bounded_spsc_queue
    unit/test_bounded_spsc_queue.cpp
    edgealpr_core
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_metrics.cpp")
  edgealpr_add_gtest(test_metrics
    unit/test_metrics.cpp
    edgealpr_core
  )
  target_compile_definitions(test_metrics PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_thread_pinning.cpp")
  edgealpr_add_gtest(test_thread_pinning
    unit/test_thread_pinning.cpp
    edgealpr_core
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_config.cpp" AND TARGET edgealpr_io)
  edgealpr_add_gtest(test_config
    unit/test_config.cpp
    edgealpr_io
  )
  target_compile_definitions(test_config PRIVATE
    EDGEALPR_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  if(ENABLE_TENSORRT OR EDGEALPR_ENABLE_TENSORRT)
    target_compile_definitions(test_config PRIVATE EDGEALPR_HAS_TENSORRT=1)
  endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_jsonl_writer.cpp" AND TARGET edgealpr_io)
  edgealpr_add_gtest(test_jsonl_writer
    unit/test_jsonl_writer.cpp
    edgealpr_io
  )
  target_compile_definitions(test_jsonl_writer PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_async_log_writer.cpp" AND TARGET edgealpr_io)
  edgealpr_add_gtest(test_async_log_writer
    unit/test_async_log_writer.cpp
    edgealpr_io
    edgealpr_core
  )
  target_compile_definitions(test_async_log_writer PRIVATE
    EDGEALPR_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_tracker.cpp" AND TARGET edgealpr_tracker)
  edgealpr_add_gtest(test_tracker
    unit/test_tracker.cpp
    edgealpr_tracker
  )
  target_compile_definitions(test_tracker PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_ocr_gate.cpp" AND TARGET edgealpr_vision AND TARGET edgealpr_tracker)
  edgealpr_add_gtest(test_ocr_gate
    unit/test_ocr_gate.cpp
    edgealpr_vision
    edgealpr_tracker
    edgealpr_backends
    edgealpr_core
  )
  target_compile_definitions(test_ocr_gate PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_frame_copy.cpp" AND TARGET edgealpr_capture)
  edgealpr_add_gtest(test_frame_copy
    unit/test_frame_copy.cpp
    edgealpr_capture
    edgealpr_core
  )
  target_compile_definitions(test_frame_copy PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_capture_backoff.cpp" AND TARGET edgealpr_capture)
  edgealpr_add_gtest(test_capture_backoff
    unit/test_capture_backoff.cpp
    edgealpr_capture
    edgealpr_core
    edgealpr_backends
    edgealpr_io
  )
  if(EDGEALPR_ENABLE_GSTREAMER)
    target_compile_definitions(test_capture_backoff PRIVATE EDGEALPR_HAS_GSTREAMER=1)
  endif()
endif()

# Feature 002: Model Package, Vision, ONNX Runtime Backend, and Golden Conformance tests.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_sha256.cpp" AND TARGET edgealpr_model_package)
  edgealpr_add_gtest(test_sha256
    unit/test_sha256.cpp
    edgealpr_model_package
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_model_package_loader.cpp" AND TARGET edgealpr_model_package)
  edgealpr_add_gtest(test_model_package_loader
    unit/test_model_package_loader.cpp
    edgealpr_model_package
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_onnxruntime_backend.cpp" AND TARGET edgealpr_backend_onnxruntime)
  edgealpr_add_gtest(test_onnxruntime_backend
    unit/test_onnxruntime_backend.cpp
    edgealpr_backend_onnxruntime
    edgealpr_model_package
  )
  if(EDGEALPR_GOLDEN_FIXTURE_DIR)
    target_compile_definitions(test_onnxruntime_backend PRIVATE
      EDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR}"
    )
  endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_tensorrt_backend.cpp" AND TARGET edgealpr_backend_tensorrt)
  edgealpr_add_gtest(test_tensorrt_backend
    unit/test_tensorrt_backend.cpp
    edgealpr_backend_tensorrt
    edgealpr_model_package
  )
  target_include_directories(test_tensorrt_backend PRIVATE
    "${CMAKE_SOURCE_DIR}/src/backends/tensorrt"
  )
  if(EDGEALPR_GOLDEN_FIXTURE_DIR)
    target_compile_definitions(test_tensorrt_backend PRIVATE
      EDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR}"
    )
  endif()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_preprocess.cpp" AND TARGET edgealpr_vision)
  edgealpr_add_gtest(test_preprocess
    unit/test_preprocess.cpp
    edgealpr_vision
  )
  target_compile_definitions(test_preprocess PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_detector_postprocess.cpp" AND TARGET edgealpr_vision)
  edgealpr_add_gtest(test_detector_postprocess
    unit/test_detector_postprocess.cpp
    edgealpr_vision
  )
  target_compile_definitions(test_detector_postprocess PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_ocr_postprocess.cpp" AND TARGET edgealpr_vision)
  edgealpr_add_gtest(test_ocr_postprocess
    unit/test_ocr_postprocess.cpp
    edgealpr_vision
  )
  target_compile_definitions(test_ocr_postprocess PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/unit/test_npy_reader.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/conformance/npy_reader.cpp")
  add_executable(test_npy_reader
    unit/test_npy_reader.cpp
    conformance/npy_reader.cpp
  )
  target_include_directories(test_npy_reader PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/conformance")
  target_link_libraries(test_npy_reader
    PRIVATE
      edgealpr_model_package
      nlohmann_json::nlohmann_json
      GTest::gtest_main
      edgealpr_warnings
  )
  gtest_discover_tests(test_npy_reader)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/conformance/test_inference_backend_conformance.cpp" AND TARGET edgealpr_backends)
  set(_conf_sources conformance/test_inference_backend_conformance.cpp)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/conformance/npy_reader.cpp")
    list(APPEND _conf_sources conformance/npy_reader.cpp)
  endif()
  add_executable(test_inference_backend_conformance ${_conf_sources})
  target_include_directories(test_inference_backend_conformance PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/conformance")
  target_link_libraries(test_inference_backend_conformance
    PRIVATE
      edgealpr_backends
      ${CMAKE_DL_LIBS}
      GTest::gtest_main
      edgealpr_warnings
  )
  if(TARGET edgealpr_model_package)
    target_link_libraries(test_inference_backend_conformance PRIVATE edgealpr_model_package nlohmann_json::nlohmann_json)
  endif()
  if(TARGET edgealpr_backend_onnxruntime)
    target_link_libraries(test_inference_backend_conformance PRIVATE edgealpr_backend_onnxruntime)
    target_compile_definitions(test_inference_backend_conformance PRIVATE EDGEALPR_HAS_ONNXRUNTIME=1)
  endif()
  if(TARGET edgealpr_backend_tensorrt)
    target_link_libraries(test_inference_backend_conformance PRIVATE edgealpr_backend_tensorrt)
    target_compile_definitions(test_inference_backend_conformance PRIVATE EDGEALPR_HAS_TENSORRT=1)
  endif()
  if(EDGEALPR_GOLDEN_FIXTURE_DIR)
    target_compile_definitions(test_inference_backend_conformance PRIVATE
      EDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR}"
    )
  endif()
  target_compile_definitions(test_inference_backend_conformance PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
  gtest_discover_tests(test_inference_backend_conformance)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_pipeline_e2e.cpp"
   AND TARGET edgealpr_backends
   AND TARGET edgealpr_io)
  edgealpr_add_gtest(test_pipeline_e2e
    integration/test_pipeline_e2e.cpp
    edgealpr_core
    edgealpr_backends
    edgealpr_io
  )
  target_compile_definitions(test_pipeline_e2e PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_pipeline_saturation.cpp"
   AND TARGET edgealpr_backends
   AND TARGET edgealpr_io)
  edgealpr_add_gtest(test_pipeline_saturation
    integration/test_pipeline_saturation.cpp
    edgealpr_core
    edgealpr_backends
    edgealpr_io
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_pipeline_throttled_sink.cpp"
   AND TARGET edgealpr_backends
   AND TARGET edgealpr_io)
  edgealpr_add_gtest(test_pipeline_throttled_sink
    integration/test_pipeline_throttled_sink.cpp
    edgealpr_core
    edgealpr_backends
    edgealpr_io
  )
  target_compile_definitions(test_pipeline_throttled_sink PRIVATE
    EDGEALPR_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_onnxruntime_startup_and_pipeline.cpp"
   AND TARGET edgealpr_backend_onnxruntime
   AND TARGET edgealpr_vision
   AND TARGET edgealpr_io)
  edgealpr_add_gtest(test_onnxruntime_startup_and_pipeline
    integration/test_onnxruntime_startup_and_pipeline.cpp
    edgealpr_core
    edgealpr_model_package
    edgealpr_vision
    edgealpr_backends
    edgealpr_backend_onnxruntime
    edgealpr_io
    ${CMAKE_DL_LIBS}
  )
  if(EDGEALPR_GOLDEN_FIXTURE_DIR)
    target_compile_definitions(test_onnxruntime_startup_and_pipeline PRIVATE
      EDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR}"
    )
  endif()
  if(TARGET edgealpr_engine)
    target_compile_definitions(test_onnxruntime_startup_and_pipeline PRIVATE
      EDGEALPR_ENGINE_BIN="$<TARGET_FILE:edgealpr_engine>"
    )
  endif()
  target_compile_definitions(test_onnxruntime_startup_and_pipeline PRIVATE
    EDGEALPR_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_tensorrt_startup_and_pipeline.cpp"
   AND TARGET edgealpr_backend_tensorrt
   AND TARGET edgealpr_vision
   AND TARGET edgealpr_io)
  edgealpr_add_gtest(test_tensorrt_startup_and_pipeline
    integration/test_tensorrt_startup_and_pipeline.cpp
    edgealpr_core
    edgealpr_model_package
    edgealpr_vision
    edgealpr_backends
    edgealpr_backend_tensorrt
    edgealpr_io
    ${CMAKE_DL_LIBS}
  )
  if(TARGET edgealpr_backend_onnxruntime)
    target_link_libraries(test_tensorrt_startup_and_pipeline PRIVATE edgealpr_backend_onnxruntime)
    target_compile_definitions(test_tensorrt_startup_and_pipeline PRIVATE EDGEALPR_HAS_ONNXRUNTIME=1)
  endif()
  if(EDGEALPR_GOLDEN_FIXTURE_DIR)
    target_compile_definitions(test_tensorrt_startup_and_pipeline PRIVATE
      EDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR}"
    )
  endif()
  if(TARGET edgealpr_engine)
    target_compile_definitions(test_tensorrt_startup_and_pipeline PRIVATE
      EDGEALPR_ENGINE_BIN="$<TARGET_FILE:edgealpr_engine>"
    )
  endif()
  target_compile_definitions(test_tensorrt_startup_and_pipeline PRIVATE
    EDGEALPR_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
endif()

if(EDGEALPR_ENABLE_GSTREAMER
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/integration/test_gst_file_source.cpp"
   AND TARGET edgealpr_capture
   AND TARGET edgealpr_backends
   AND TARGET edgealpr_io)
  edgealpr_add_gtest(test_gst_file_source
    integration/test_gst_file_source.cpp
    edgealpr_capture
    edgealpr_core
    edgealpr_backends
    edgealpr_io
  )
  target_compile_definitions(test_gst_file_source PRIVATE
    EDGEALPR_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  if(TARGET edgealpr_backend_onnxruntime AND TARGET edgealpr_vision AND TARGET edgealpr_model_package)
    target_link_libraries(test_gst_file_source PRIVATE
      edgealpr_model_package
      edgealpr_vision
      edgealpr_backend_onnxruntime
    )
    target_compile_definitions(test_gst_file_source PRIVATE EDGEALPR_HAS_ONNXRUNTIME=1)
    if(EDGEALPR_GOLDEN_FIXTURE_DIR)
      target_compile_definitions(test_gst_file_source PRIVATE
        EDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR}"
      )
    endif()
  endif()
endif()
