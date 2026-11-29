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

# Phase 3-6 test hooks (registered automatically as subsequent phases add test files).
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

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/conformance/test_inference_backend_conformance.cpp" AND TARGET edgealpr_backends)
  edgealpr_add_gtest(test_inference_backend_conformance
    conformance/test_inference_backend_conformance.cpp
    edgealpr_backends
  )
  target_compile_definitions(test_inference_backend_conformance PRIVATE
    $<$<CONFIG:Debug>:EDGEALPR_ENABLE_ALLOC_TRAP=1>
  )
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
