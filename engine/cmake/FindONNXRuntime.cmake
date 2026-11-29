#[=======================================================================[.rst:
FindONNXRuntime
---------------

Finds the ONNX Runtime C++ SDK (headers and shared library) and defines
the imported target ``ONNXRuntime::ONNXRuntime``.

Precedence:
  1. ``ONNXRUNTIME_ROOT`` (CMake cache variable or environment variable),
     pointing to an unpacked Microsoft ONNX Runtime release tarball
     (e.g., ``onnxruntime-linux-x64-<ver>`` or ``onnxruntime-linux-aarch64-<ver>``).
     Searches using ``NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH`` so cross-compile
     toolchain root-path filters do not hide an explicit SDK path.
  2. Standard system locations (e.g., ``libonnxruntime-dev``).
#]=======================================================================]

include(FindPackageHandleStandardArgs)

set(_ort_root "")
if(DEFINED ONNXRUNTIME_ROOT AND NOT "${ONNXRUNTIME_ROOT}" STREQUAL "")
  set(_ort_root "${ONNXRUNTIME_ROOT}")
elseif(DEFINED ENV{ONNXRUNTIME_ROOT} AND NOT "$ENV{ONNXRUNTIME_ROOT}" STREQUAL "")
  set(_ort_root "$ENV{ONNXRUNTIME_ROOT}")
endif()

if(_ort_root)
  find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS "${_ort_root}/include"
    PATH_SUFFIXES onnxruntime onnxruntime/core/session
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
  )
  find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS "${_ort_root}/lib" "${_ort_root}/lib64"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
  )
else()
  find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES onnxruntime onnxruntime/core/session
  )
  find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
  )
endif()

find_package_handle_standard_args(ONNXRuntime
  REQUIRED_VARS ONNXRUNTIME_LIBRARY ONNXRUNTIME_INCLUDE_DIR
)

if(ONNXRuntime_FOUND AND NOT TARGET ONNXRuntime::ONNXRuntime)
  add_library(ONNXRuntime::ONNXRuntime UNKNOWN IMPORTED)
  set_target_properties(ONNXRuntime::ONNXRuntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}"
  )
endif()

mark_as_advanced(ONNXRUNTIME_INCLUDE_DIR ONNXRUNTIME_LIBRARY)
