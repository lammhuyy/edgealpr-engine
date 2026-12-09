#[=======================================================================[.rst:
FindTensorRT
------------

Finds the NVIDIA TensorRT 10.x C++ SDK (headers and shared libraries) and
defines the imported target ``TensorRT::TensorRT``.

Precedence:
  1. ``TENSORRT_ROOT`` (CMake cache variable or environment variable),
     pointing to an unpacked TensorRT tarball/SDK
     (e.g., ``.sdk/tensorrt-x64`` or ``TensorRT-10.x``).
     Searches using ``NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH`` so cross-compile
     or system root-path filters do not hide an explicit SDK path.
  2. Monorepo-local ``.sdk/tensorrt-x64`` fallback when ``TENSORRT_ROOT`` is unset.
  3. Standard system locations (e.g., ``/usr/include/x86_64-linux-gnu``,
     ``/usr/local/include``, ``/usr/lib/x86_64-linux-gnu``).
#]=======================================================================]

include(FindPackageHandleStandardArgs)

set(_trt_root "")
if(DEFINED TENSORRT_ROOT AND NOT "${TENSORRT_ROOT}" STREQUAL "")
  set(_trt_root "${TENSORRT_ROOT}")
elseif(DEFINED ENV{TENSORRT_ROOT} AND NOT "$ENV{TENSORRT_ROOT}" STREQUAL "")
  set(_trt_root "$ENV{TENSORRT_ROOT}")
elseif(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../.sdk/tensorrt-x64/include/NvInfer.h")
  get_filename_component(_trt_root "${CMAKE_CURRENT_LIST_DIR}/../../.sdk/tensorrt-x64" REALPATH)
endif()

if(_trt_root)
  find_path(TENSORRT_INCLUDE_DIR
    NAMES NvInfer.h
    PATHS "${_trt_root}/include"
    PATH_SUFFIXES x86_64-linux-gnu
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
  )
  find_path(TENSORRT_ONNXPARSER_INCLUDE_DIR
    NAMES NvOnnxParser.h
    PATHS "${_trt_root}/include"
    PATH_SUFFIXES x86_64-linux-gnu
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
  )
  find_library(TENSORRT_NVINFER_LIBRARY
    NAMES nvinfer
    PATHS "${_trt_root}/lib" "${_trt_root}/lib64" "${_trt_root}/targets/x86_64-linux/lib"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
  )
  find_library(TENSORRT_NVONNXPARSER_LIBRARY
    NAMES nvonnxparser
    PATHS "${_trt_root}/lib" "${_trt_root}/lib64" "${_trt_root}/targets/x86_64-linux/lib"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
  )
else()
  find_path(TENSORRT_INCLUDE_DIR
    NAMES NvInfer.h
    PATH_SUFFIXES x86_64-linux-gnu
  )
  find_path(TENSORRT_ONNXPARSER_INCLUDE_DIR
    NAMES NvOnnxParser.h
    PATH_SUFFIXES x86_64-linux-gnu
  )
  find_library(TENSORRT_NVINFER_LIBRARY
    NAMES nvinfer
    PATH_SUFFIXES x86_64-linux-gnu
  )
  find_library(TENSORRT_NVONNXPARSER_LIBRARY
    NAMES nvonnxparser
    PATH_SUFFIXES x86_64-linux-gnu
  )
endif()

set(TensorRT_VERSION "")
set(_trt_version_header "")
if(TENSORRT_INCLUDE_DIR AND EXISTS "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h")
  set(_trt_version_header "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h")
elseif(TENSORRT_INCLUDE_DIR AND EXISTS "${TENSORRT_INCLUDE_DIR}/NvInfer.h")
  set(_trt_version_header "${TENSORRT_INCLUDE_DIR}/NvInfer.h")
endif()

if(_trt_version_header)
  file(READ "${_trt_version_header}" _trt_hdr_text)
  string(REGEX MATCH "#define[ \t]+NV_TENSORRT_MAJOR[ \t]+([0-9]+)" _ "${_trt_hdr_text}")
  set(_trt_major "${CMAKE_MATCH_1}")
  string(REGEX MATCH "#define[ \t]+NV_TENSORRT_MINOR[ \t]+([0-9]+)" _ "${_trt_hdr_text}")
  set(_trt_minor "${CMAKE_MATCH_1}")
  string(REGEX MATCH "#define[ \t]+NV_TENSORRT_PATCH[ \t]+([0-9]+)" _ "${_trt_hdr_text}")
  set(_trt_patch "${CMAKE_MATCH_1}")
  if("${_trt_major}" STREQUAL "")
    string(REGEX MATCH "#define[ \t]+TRT_MAJOR_ENTERPRISE[ \t]+([0-9]+)" _ "${_trt_hdr_text}")
    set(_trt_major "${CMAKE_MATCH_1}")
    string(REGEX MATCH "#define[ \t]+TRT_MINOR_ENTERPRISE[ \t]+([0-9]+)" _ "${_trt_hdr_text}")
    set(_trt_minor "${CMAKE_MATCH_1}")
    string(REGEX MATCH "#define[ \t]+TRT_PATCH_ENTERPRISE[ \t]+([0-9]+)" _ "${_trt_hdr_text}")
    set(_trt_patch "${CMAKE_MATCH_1}")
  endif()
  if(NOT "${_trt_major}" STREQUAL "" AND NOT "${_trt_minor}" STREQUAL "" AND NOT "${_trt_patch}" STREQUAL "")
    set(TensorRT_VERSION "${_trt_major}.${_trt_minor}.${_trt_patch}")
  endif()
endif()

find_package_handle_standard_args(TensorRT
  REQUIRED_VARS
    TENSORRT_NVINFER_LIBRARY
    TENSORRT_NVONNXPARSER_LIBRARY
    TENSORRT_INCLUDE_DIR
    TENSORRT_ONNXPARSER_INCLUDE_DIR
  VERSION_VAR TensorRT_VERSION
)

if(TensorRT_FOUND AND NOT TARGET TensorRT::TensorRT)
  set(_trt_includes "${TENSORRT_INCLUDE_DIR}")
  if(NOT "${TENSORRT_ONNXPARSER_INCLUDE_DIR}" STREQUAL "${TENSORRT_INCLUDE_DIR}")
    list(APPEND _trt_includes "${TENSORRT_ONNXPARSER_INCLUDE_DIR}")
  endif()
  add_library(TensorRT::TensorRT UNKNOWN IMPORTED)
  set_target_properties(TensorRT::TensorRT PROPERTIES
    IMPORTED_LOCATION "${TENSORRT_NVINFER_LIBRARY}"
    INTERFACE_LINK_LIBRARIES "${TENSORRT_NVONNXPARSER_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${_trt_includes}"
  )
endif()

mark_as_advanced(
  TENSORRT_INCLUDE_DIR
  TENSORRT_ONNXPARSER_INCLUDE_DIR
  TENSORRT_NVINFER_LIBRARY
  TENSORRT_NVONNXPARSER_LIBRARY
)
