#include "edgealpr/backends/tensorrt_backend.hpp"

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <NvInferVersion.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "edgealpr/model_package/sha256.hpp"
#include "trt_engine_cache.hpp"
#include "trt_logger.hpp"

namespace edgealpr::backends {

namespace {

using inference::BackendInfo;
using inference::DataType;
using inference::ModelSpec;
using inference::Precision;
using inference::Result;
using inference::Shape;
using inference::Status;
using inference::StatusCode;
using inference::TensorSpec;
using inference::TensorView;
using inference::TensorViewSet;

class CudaDeviceBuffer {
 public:
  CudaDeviceBuffer() = default;
  ~CudaDeviceBuffer() { reset(); }

  CudaDeviceBuffer(const CudaDeviceBuffer&) = delete;
  CudaDeviceBuffer& operator=(const CudaDeviceBuffer&) = delete;
  CudaDeviceBuffer(CudaDeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), bytes_(std::exchange(other.bytes_, 0u)) {}
  CudaDeviceBuffer& operator=(CudaDeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0u);
    }
    return *this;
  }

  [[nodiscard]] bool allocate(std::size_t bytes, cudaError_t& err_out) noexcept {
    reset();
    const std::size_t alloc_bytes = std::max<std::size_t>(bytes, 16u);
    err_out = ::cudaMalloc(&ptr_, alloc_bytes);
    if (err_out != cudaSuccess) {
      ptr_ = nullptr;
      bytes_ = 0u;
      return false;
    }
    bytes_ = alloc_bytes;
    return true;
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      (void)::cudaFree(ptr_);
      ptr_ = nullptr;
    }
    bytes_ = 0u;
  }

  [[nodiscard]] void* data() noexcept { return ptr_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0u;
};

class CudaPinnedHostBuffer {
 public:
  CudaPinnedHostBuffer() = default;
  ~CudaPinnedHostBuffer() { reset(); }

  CudaPinnedHostBuffer(const CudaPinnedHostBuffer&) = delete;
  CudaPinnedHostBuffer& operator=(const CudaPinnedHostBuffer&) = delete;
  CudaPinnedHostBuffer(CudaPinnedHostBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), bytes_(std::exchange(other.bytes_, 0u)) {}
  CudaPinnedHostBuffer& operator=(CudaPinnedHostBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0u);
    }
    return *this;
  }

  [[nodiscard]] bool allocate(std::size_t bytes, cudaError_t& err_out) noexcept {
    reset();
    const std::size_t alloc_bytes = std::max<std::size_t>(bytes, 16u);
    err_out = ::cudaMallocHost(&ptr_, alloc_bytes);
    if (err_out != cudaSuccess) {
      ptr_ = nullptr;
      bytes_ = 0u;
      return false;
    }
    std::memset(ptr_, 0, alloc_bytes);
    bytes_ = alloc_bytes;
    return true;
  }

  void reset() noexcept {
    if (ptr_ != nullptr) {
      (void)::cudaFreeHost(ptr_);
      ptr_ = nullptr;
    }
    bytes_ = 0u;
  }

  [[nodiscard]] void* data() noexcept { return ptr_; }
  [[nodiscard]] const void* data() const noexcept { return ptr_; }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0u;
};

class CudaStreamHandle {
 public:
  CudaStreamHandle() = default;
  ~CudaStreamHandle() { reset(); }

  CudaStreamHandle(const CudaStreamHandle&) = delete;
  CudaStreamHandle& operator=(const CudaStreamHandle&) = delete;
  CudaStreamHandle(CudaStreamHandle&& other) noexcept
      : stream_(std::exchange(other.stream_, nullptr)) {}
  CudaStreamHandle& operator=(CudaStreamHandle&& other) noexcept {
    if (this != &other) {
      reset();
      stream_ = std::exchange(other.stream_, nullptr);
    }
    return *this;
  }

  [[nodiscard]] bool create(cudaError_t& err_out) noexcept {
    reset();
    err_out = ::cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (err_out != cudaSuccess) {
      stream_ = nullptr;
      return false;
    }
    return true;
  }

  void reset() noexcept {
    if (stream_ != nullptr) {
      (void)::cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
  }

  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

std::size_t dtype_byte_size(DataType dtype) noexcept {
  switch (dtype) {
    case DataType::kFloat32:
      return 4u;
    case DataType::kFloat16:
      return 2u;
    case DataType::kUInt8:
    case DataType::kInt8:
      return 1u;
    case DataType::kInt32:
      return 4u;
    case DataType::kInt64:
      return 8u;
  }
  return 0u;
}

const char* dtype_name(DataType dtype) noexcept {
  switch (dtype) {
    case DataType::kFloat32:
      return "float32";
    case DataType::kFloat16:
      return "float16";
    case DataType::kUInt8:
      return "uint8";
    case DataType::kInt8:
      return "int8";
    case DataType::kInt32:
      return "int32";
    case DataType::kInt64:
      return "int64";
  }
  return "unknown";
}

const char* precision_name(Precision precision) noexcept {
  switch (precision) {
    case Precision::kFp32:
      return "fp32";
    case Precision::kFp16:
      return "fp16";
    case Precision::kInt8:
      return "int8";
  }
  return "unknown";
}

bool to_trt_dtype(DataType dtype, nvinfer1::DataType& out) noexcept {
  switch (dtype) {
    case DataType::kFloat32:
      out = nvinfer1::DataType::kFLOAT;
      return true;
    case DataType::kFloat16:
      out = nvinfer1::DataType::kHALF;
      return true;
    case DataType::kUInt8:
      out = nvinfer1::DataType::kUINT8;
      return true;
    case DataType::kInt8:
      out = nvinfer1::DataType::kINT8;
      return true;
    case DataType::kInt32:
      out = nvinfer1::DataType::kINT32;
      return true;
    case DataType::kInt64:
      out = nvinfer1::DataType::kINT64;
      return true;
  }
  return false;
}

bool compute_concrete_byte_size(const Shape& shape,
                                DataType dtype,
                                std::size_t& bytes_out) noexcept {
  if (shape.rank == 0u || shape.rank > inference::kMaxTensorDims) {
    return false;
  }
  const std::size_t elem_size = dtype_byte_size(dtype);
  if (elem_size == 0u) {
    return false;
  }
  std::size_t total = elem_size;
  for (std::size_t i = 0u; i < shape.rank; ++i) {
    if (shape.dims[i] <= 0) {
      return false;
    }
    const auto dim = static_cast<std::size_t>(shape.dims[i]);
    if (total > std::numeric_limits<std::size_t>::max() / dim) {
      return false;
    }
    total *= dim;
  }
  bytes_out = total;
  return true;
}

std::string format_shape(const Shape& shape) {
  std::string out = "[";
  for (std::size_t i = 0u; i < shape.rank; ++i) {
    if (i > 0u) {
      out += ", ";
    }
    out += std::to_string(shape.dims[i]);
  }
  out += "]";
  return out;
}

std::string format_trt_dims(const nvinfer1::Dims& dims) {
  std::string out = "[";
  for (std::int32_t i = 0; i < dims.nbDims; ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += std::to_string(dims.d[i]);
  }
  out += "]";
  return out;
}

std::string format_cache_shape_key(const TensorSpec& spec, const Shape& fixed_shape) {
  std::string s = spec.name + ":" + dtype_name(spec.dtype) + ":";
  for (std::size_t i = 0u; i < fixed_shape.rank; ++i) {
    if (i > 0u) {
      s.push_back('x');
    }
    s += std::to_string(fixed_shape.dims[i]);
  }
  return s;
}

Shape fix_dynamic_shape(const Shape& manifest_shape, std::int64_t fixed_batch) noexcept {
  Shape out = manifest_shape;
  for (std::size_t d = 0u; d < out.rank; ++d) {
    if (out.dims[d] == -1) {
      out.dims[d] = fixed_batch;
    }
  }
  return out;
}

nvinfer1::Dims to_trt_dims(const Shape& shape) noexcept {
  nvinfer1::Dims dims{};
  dims.nbDims = static_cast<std::int32_t>(shape.rank);
  for (std::size_t i = 0u; i < shape.rank; ++i) {
    dims.d[i] = shape.dims[i];
  }
  return dims;
}

Status validate_spec_shape(const TensorSpec& spec,
                           const char* role_label,
                           bool allow_dynamic_batch) {
  if (spec.name.empty()) {
    return Status::Error(StatusCode::kInvalidArgument,
                         std::string(role_label) + " tensor name must be non-empty");
  }
  if (spec.shape.rank == 0u || spec.shape.rank > inference::kMaxTensorDims) {
    return Status::Error(StatusCode::kShapeMismatch,
                         std::string(role_label) + " tensor '" + spec.name + "' has invalid rank");
  }
  for (std::size_t d = 0u; d < spec.shape.rank; ++d) {
    const std::int64_t dim = spec.shape.dims[d];
    if (dim == -1) {
      if (d != 0u || !allow_dynamic_batch) {
        return Status::Error(StatusCode::kShapeMismatch,
                             std::string(role_label) + " tensor '" + spec.name +
                                 "' has unsupported dynamic dimension at axis " + std::to_string(d));
      }
    } else if (dim <= 0) {
      return Status::Error(StatusCode::kShapeMismatch,
                           std::string(role_label) + " tensor '" + spec.name +
                               "' has non-positive dimension at axis " + std::to_string(d));
    }
  }
  return Status::Ok();
}

Status validate_trt_tensor_against_spec(const char* role_label,
                                        const std::string& actual_name,
                                        const nvinfer1::Dims& actual_dims,
                                        nvinfer1::DataType actual_dtype,
                                        const TensorSpec& expected,
                                        bool engine_fixed_mode,
                                        std::int64_t fixed_batch) {
  if (actual_name != expected.name) {
    return Status::Error(StatusCode::kShapeMismatch,
                         std::string(role_label) + " tensor name mismatch: expected '" +
                             expected.name + "', graph/engine has '" + actual_name + "'");
  }

  nvinfer1::DataType expected_trt_dtype{};
  if (!to_trt_dtype(expected.dtype, expected_trt_dtype)) {
    return Status::Error(StatusCode::kUnsupported,
                         std::string(role_label) + " tensor '" + expected.name +
                             "' uses unsupported dtype");
  }
  if (actual_dtype != expected_trt_dtype) {
    return Status::Error(StatusCode::kDTypeMismatch,
                         std::string(role_label) + " tensor '" + expected.name +
                             "' dtype mismatch (expected " + dtype_name(expected.dtype) + ")");
  }

  if (actual_dims.nbDims < 0 ||
      static_cast<std::size_t>(actual_dims.nbDims) != expected.shape.rank) {
    return Status::Error(StatusCode::kShapeMismatch,
                         std::string(role_label) + " tensor '" + expected.name +
                             "' rank mismatch: expected " + format_shape(expected.shape) +
                             ", graph/engine has " + format_trt_dims(actual_dims));
  }

  for (std::size_t d = 0u; d < expected.shape.rank; ++d) {
    const std::int64_t exp_dim = expected.shape.dims[d];
    const std::int64_t act_dim = actual_dims.d[d];
    if (exp_dim == -1) {
      if (engine_fixed_mode) {
        if (act_dim > 0 && act_dim != fixed_batch) {
          return Status::Error(StatusCode::kShapeMismatch,
                               std::string(role_label) + " tensor '" + expected.name +
                                   "' fixed dim[" + std::to_string(d) + "] mismatch: expected " +
                                   std::to_string(fixed_batch) + ", engine has " +
                                   std::to_string(act_dim));
        }
      } else if (act_dim > 0) {
        return Status::Error(StatusCode::kShapeMismatch,
                             std::string(role_label) + " tensor '" + expected.name + "' dim[" +
                                 std::to_string(d) +
                                 "] mismatch: manifest dynamic, graph static " +
                                 std::to_string(act_dim));
      }
    } else if (act_dim != exp_dim) {
      return Status::Error(StatusCode::kShapeMismatch,
                           std::string(role_label) + " tensor '" + expected.name +
                               "' shape mismatch: expected " + format_shape(expected.shape) +
                               ", graph/engine has " + format_trt_dims(actual_dims));
    }
  }
  return Status::Ok();
}

Status validate_deserialized_engine_io(const nvinfer1::ICudaEngine& engine,
                                       const ModelSpec& spec,
                                       std::int64_t fixed_batch) {
  const std::int32_t nb_io = engine.getNbIOTensors();
  std::vector<std::string> in_names;
  std::vector<std::string> out_names;
  for (std::int32_t i = 0; i < nb_io; ++i) {
    const char* name = engine.getIOTensorName(i);
    if (name == nullptr) {
      continue;
    }
    const auto mode = engine.getTensorIOMode(name);
    if (mode == nvinfer1::TensorIOMode::kINPUT) {
      in_names.emplace_back(name);
    } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
      out_names.emplace_back(name);
    }
  }

  if (in_names.size() != 1u) {
    return Status::Error(StatusCode::kShapeMismatch,
                         "Expected 1 TensorRT engine input, got " + std::to_string(in_names.size()));
  }
  if (out_names.size() != spec.outputs.size()) {
    return Status::Error(StatusCode::kShapeMismatch,
                         "Expected " + std::to_string(spec.outputs.size()) +
                             " TensorRT engine outputs, got " + std::to_string(out_names.size()));
  }

  Status st = validate_trt_tensor_against_spec(
      "Input", in_names[0], engine.getTensorShape(in_names[0].c_str()),
      engine.getTensorDataType(in_names[0].c_str()), spec.input, true, fixed_batch);
  if (!st.ok()) {
    return st;
  }

  for (std::size_t i = 0u; i < spec.outputs.size(); ++i) {
    st = validate_trt_tensor_against_spec(
        "Output", out_names[i], engine.getTensorShape(out_names[i].c_str()),
        engine.getTensorDataType(out_names[i].c_str()), spec.outputs[i], true, fixed_batch);
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

std::string build_trt_version_string() {
  const std::int32_t lib_ver = ::getInferLibVersion();
  return std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
         std::to_string(NV_TENSORRT_PATCH) + "." + std::to_string(NV_TENSORRT_BUILD) +
         "_lib" + std::to_string(lib_ver);
}

std::filesystem::path resolve_model_package_root(const std::filesystem::path& model_path) {
  std::filesystem::path immediate_parent = model_path.parent_path();
  if (immediate_parent.empty()) {
    return {};
  }
  std::error_code ec;
  std::filesystem::path cur = std::filesystem::absolute(immediate_parent, ec);
  if (ec) {
    cur = immediate_parent;
  }
  cur = cur.lexically_normal();
  for (int depth = 0; depth < 8 && !cur.empty(); ++depth) {
    std::error_code exists_ec;
    if (std::filesystem::is_regular_file(cur / "manifest.json", exists_ec) && !exists_ec) {
      return cur;
    }
    const std::filesystem::path parent = cur.parent_path();
    if (parent == cur) {
      break;
    }
    cur = parent;
  }
  return immediate_parent;
}

}  // namespace

struct TensorRtBackend::Impl {
  explicit Impl(TensorRtBackendConfig cfg) : config(std::move(cfg)) {}

  ~Impl() { reset_state(); }

  void reset_state() noexcept {
    loaded = false;
    loaded_from_cache = false;
    last_load_ms = 0.0;
    resolved_cache_path.clear();
    gpu_name.clear();
    trt_version.clear();
    if (device_selected) {
      (void)::cudaSetDevice(config.gpu_index);
    }
    context.reset();
    engine.reset();
    runtime.reset();
    stream.reset();
    device_input.reset();
    pinned_input.reset();
    device_outputs.clear();
    pinned_outputs.clear();
    output_bytes.clear();
    cached_views = TensorViewSet{};
    fixed_input_shape = Shape{};
    fixed_input_bytes = 0u;
    spec = ModelSpec{};
    device_selected = false;
  }

  TensorRtBackendConfig config{};

  bool loaded = false;
  bool device_selected = false;
  bool loaded_from_cache = false;
  double last_load_ms = 0.0;
  std::string resolved_cache_path{};
  std::string gpu_name{};
  std::string trt_version{};

  ModelSpec spec{};
  Shape fixed_input_shape{};
  std::size_t fixed_input_bytes = 0u;

  CudaStreamHandle stream{};
  CudaPinnedHostBuffer pinned_input{};
  CudaDeviceBuffer device_input{};
  std::vector<CudaPinnedHostBuffer> pinned_outputs{};
  std::vector<CudaDeviceBuffer> device_outputs{};
  std::vector<std::size_t> output_bytes{};
  TensorViewSet cached_views{};

  // Destroy context -> engine -> runtime in strict reverse order.
  std::unique_ptr<nvinfer1::IRuntime> runtime{};
  std::unique_ptr<nvinfer1::ICudaEngine> engine{};
  std::unique_ptr<nvinfer1::IExecutionContext> context{};
};

TensorRtBackend::TensorRtBackend(TensorRtBackendConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

TensorRtBackend::~TensorRtBackend() = default;
TensorRtBackend::TensorRtBackend(TensorRtBackend&&) noexcept = default;
TensorRtBackend& TensorRtBackend::operator=(TensorRtBackend&&) noexcept = default;

Status TensorRtBackend::load(const ModelSpec& spec) {
  if (!impl_) {
    return Status::Error(StatusCode::kInvalidArgument,
                         "TensorRtBackend instance is in moved-from state");
  }
  const auto t_start = std::chrono::steady_clock::now();
  impl_->reset_state();

  // 1. Validate backend configuration & ModelSpec before CUDA/cache/engine build.
  if (impl_->config.gpu_index < 0) {
    return Status::Error(StatusCode::kInvalidArgument,
                         "backend.gpu_index must be >= 0, got " +
                             std::to_string(impl_->config.gpu_index));
  }
  if (impl_->config.fixed_dynamic_batch <= 0) {
    return Status::Error(StatusCode::kInvalidArgument,
                         "fixed_dynamic_batch must be >= 1, got " +
                             std::to_string(impl_->config.fixed_dynamic_batch));
  }
  if (spec.precision != Precision::kFp32 && spec.precision != Precision::kFp16) {
    return Status::Error(StatusCode::kUnsupported,
                         std::string("Unsupported precision '") + precision_name(spec.precision) +
                             "' for TensorRT backend (supported: fp32, fp16)");
  }
  if (spec.model_path.empty()) {
    return Status::Error(StatusCode::kInvalidArgument, "model_path must be non-empty");
  }
  if (spec.outputs.empty() || spec.outputs.size() > inference::kMaxOutputTensors) {
    return Status::Error(StatusCode::kInvalidArgument,
                         "ModelSpec.outputs must contain 1 to " +
                             std::to_string(inference::kMaxOutputTensors) + " tensors");
  }

  std::error_code ec;
  const std::filesystem::path model_fs_path(spec.model_path);
  if (!std::filesystem::exists(model_fs_path, ec)) {
    return Status::Error(StatusCode::kFileNotFound,
                         "ONNX model file not found: " + spec.model_path);
  }
  if (!std::filesystem::is_regular_file(model_fs_path, ec)) {
    return Status::Error(StatusCode::kInvalidArgument,
                         "ONNX model path is not a regular file: " + spec.model_path);
  }

  if (spec.expected_sha256.empty()) {
    return Status::Error(StatusCode::kInvalidArgument,
                         "ModelSpec.expected_sha256 must be non-empty for TensorRT model verification");
  }
  std::string actual_sha256;
  std::string sha_err;
  if (!model_package::sha256_file(spec.model_path, actual_sha256, sha_err)) {
    return Status::Error(StatusCode::kFileNotFound, std::move(sha_err));
  }
  if (actual_sha256 != spec.expected_sha256) {
    return Status::Error(StatusCode::kChecksumMismatch,
                         "SHA-256 checksum mismatch for '" + spec.model_path + "': expected " +
                             spec.expected_sha256 + ", actual " + actual_sha256);
  }

  Status st = validate_spec_shape(spec.input, "Input", true);
  if (!st.ok()) {
    return st;
  }
  const bool dynamic_batch = (spec.input.shape.dims[0] == -1);
  for (const auto& out_spec : spec.outputs) {
    st = validate_spec_shape(out_spec, "Output", dynamic_batch);
    if (!st.ok()) {
      return st;
    }
  }

  const std::filesystem::path cache_dir =
      !impl_->config.cache_dir.empty()
          ? std::filesystem::path(impl_->config.cache_dir)
          : (!spec.cache_dir.empty() ? std::filesystem::path(spec.cache_dir)
                                     : trt_detail::resolve_default_cache_dir());

  const std::filesystem::path pkg_dir = resolve_model_package_root(model_fs_path);
  if (!pkg_dir.empty() && trt_detail::is_path_inside_directory(cache_dir, pkg_dir)) {
    return Status::Error(StatusCode::kInvalidArgument,
                         "TensorRT engine cache directory '" + cache_dir.string() +
                             "' must not reside inside model package directory '" +
                             pkg_dir.string() + "'");
  }

  // 2. Select CUDA device on this inference thread BEFORE any GPU allocation.
  int device_count = 0;
  const cudaError_t cnt_err = ::cudaGetDeviceCount(&device_count);
  if (cnt_err != cudaSuccess || device_count <= 0) {
    return Status::Error(StatusCode::kBackendError,
                         std::string("No CUDA-capable GPU available (cudaGetDeviceCount: ") +
                             ::cudaGetErrorString(cnt_err) + ")");
  }
  if (impl_->config.gpu_index >= device_count) {
    return Status::Error(StatusCode::kInvalidArgument,
                         "Invalid backend.gpu_index " + std::to_string(impl_->config.gpu_index) +
                             " (available CUDA devices: " + std::to_string(device_count) + ")");
  }
  const cudaError_t set_err = ::cudaSetDevice(impl_->config.gpu_index);
  if (set_err != cudaSuccess) {
    return Status::Error(StatusCode::kBackendError,
                         std::string("cudaSetDevice(") + std::to_string(impl_->config.gpu_index) +
                             ") failed: " + ::cudaGetErrorString(set_err));
  }
  impl_->device_selected = true;

  cudaDeviceProp props{};
  const cudaError_t prop_err = ::cudaGetDeviceProperties(&props, impl_->config.gpu_index);
  if (prop_err != cudaSuccess) {
    impl_->reset_state();
    return Status::Error(StatusCode::kBackendError,
                         std::string("cudaGetDeviceProperties failed: ") +
                             ::cudaGetErrorString(prop_err));
  }
  if (spec.precision == Precision::kFp16 && props.major < 7) {
    impl_->reset_state();
    return Status::Error(StatusCode::kUnsupported,
                         std::string("GPU '") + props.name + "' (compute capability " +
                             std::to_string(props.major) + "." + std::to_string(props.minor) +
                             ") does not support FP16 tensor cores");
  }

  const std::string cc_str = std::to_string(props.major) + "." + std::to_string(props.minor);
  impl_->gpu_name = props.name;
  impl_->trt_version = build_trt_version_string();

  const Shape fixed_in_shape =
      fix_dynamic_shape(spec.input.shape, impl_->config.fixed_dynamic_batch);
  std::size_t fixed_in_bytes = 0u;
  if (!compute_concrete_byte_size(fixed_in_shape, spec.input.dtype, fixed_in_bytes)) {
    impl_->reset_state();
    return Status::Error(StatusCode::kShapeMismatch, "Failed computing fixed input byte size");
  }

  trt_detail::EngineCacheKeyInputs key_inputs{};
  key_inputs.model_sha256 = spec.expected_sha256;
  key_inputs.trt_version = impl_->trt_version;
  key_inputs.gpu_name = impl_->gpu_name;
  key_inputs.compute_capability = cc_str;
  key_inputs.precision = precision_name(spec.precision);
  key_inputs.fixed_input_shape = format_cache_shape_key(spec.input, fixed_in_shape);

  const trt_detail::EngineCacheKeyInfo key_info =
      trt_detail::build_engine_cache_key(key_inputs);
  const std::filesystem::path cache_path = cache_dir / key_info.filename;
  impl_->resolved_cache_path = cache_path.string();

  try {
    auto& trt_logger = trt_detail::shared_trt_logger();
    trt_logger.clear_last_error();
    impl_->runtime.reset(nvinfer1::createInferRuntime(trt_logger));
    if (!impl_->runtime) {
      impl_->reset_state();
      return Status::Error(StatusCode::kBackendError,
                           "nvinfer1::createInferRuntime failed");
    }

    // 3. Try local keyed cache first; verify integrity and deserialized I/O before trusting.
    if (std::filesystem::exists(cache_path, ec) && !ec) {
      std::vector<std::uint8_t> cached_plan;
      std::string cache_reason;
      if (trt_detail::read_verified_cache(cache_path, key_info.key_sha256_bytes, cached_plan,
                                          cache_reason)) {
        impl_->engine.reset(
            impl_->runtime->deserializeCudaEngine(cached_plan.data(), cached_plan.size()));
        if (impl_->engine) {
          const Status io_st = validate_deserialized_engine_io(
              *impl_->engine, spec, impl_->config.fixed_dynamic_batch);
          if (!io_st.ok()) {
            std::cerr << "[TensorRT Cache] Incompatible engine I/O in '" << cache_path.string()
                      << "' (" << io_st.message << "); rebuilding from ONNX\n";
            impl_->engine.reset();
          } else {
            impl_->loaded_from_cache = true;
          }
        } else {
          std::cerr << "[TensorRT Cache] Deserialization failed for '" << cache_path.string()
                    << "'; rebuilding from ONNX\n";
          impl_->engine.reset();
        }
      } else {
        std::cerr << "[TensorRT Cache] Discarding invalid cache entry '" << cache_path.string()
                  << "' (" << cache_reason << "); rebuilding from ONNX\n";
      }
    }

    // 4. On cache miss or invalid cache, parse ONNX, validate graph I/O, build, and cache atomically.
    if (!impl_->engine) {
      std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(trt_logger));
      if (!builder) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError, "nvinfer1::createInferBuilder failed");
      }

      std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
      if (!network) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError, "IBuilder::createNetworkV2 failed");
      }

      std::unique_ptr<nvonnxparser::IParser> parser(
          nvonnxparser::createParser(*network, trt_logger));
      if (!parser) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError, "nvonnxparser::createParser failed");
      }

      if (!parser->parseFromFile(spec.model_path.c_str(),
                                 static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        const std::string detail = trt_logger.last_error();
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError,
                             "Failed to parse ONNX model '" + spec.model_path + "'" +
                                 (detail.empty() ? "" : (": " + detail)));
      }

      if (network->getNbInputs() != 1) {
        const std::int32_t nb_in = network->getNbInputs();
        impl_->reset_state();
        return Status::Error(StatusCode::kShapeMismatch,
                             "Expected exactly 1 ONNX graph input, got " +
                                 std::to_string(nb_in));
      }
      if (network->getNbOutputs() < 0 ||
          static_cast<std::size_t>(network->getNbOutputs()) != spec.outputs.size()) {
        const std::int32_t nb_out = network->getNbOutputs();
        impl_->reset_state();
        return Status::Error(StatusCode::kShapeMismatch,
                             "Expected " + std::to_string(spec.outputs.size()) +
                                 " ONNX graph outputs, got " + std::to_string(nb_out));
      }

      const nvinfer1::ITensor* in_tensor = network->getInput(0);
      const std::string actual_in_name =
          (in_tensor != nullptr && in_tensor->getName() != nullptr) ? in_tensor->getName() : "";
      if (in_tensor == nullptr) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError, "ONNX network input(0) is null");
      }
      st = validate_trt_tensor_against_spec(
          "Input", actual_in_name, in_tensor->getDimensions(), in_tensor->getType(),
          spec.input, false, impl_->config.fixed_dynamic_batch);
      if (!st.ok()) {
        impl_->reset_state();
        return st;
      }

      for (std::size_t i = 0u; i < spec.outputs.size(); ++i) {
        const nvinfer1::ITensor* out_tensor = network->getOutput(static_cast<std::int32_t>(i));
        if (out_tensor == nullptr) {
          impl_->reset_state();
          return Status::Error(StatusCode::kBackendError, "ONNX network output tensor is null");
        }
        const std::string actual_out_name =
            out_tensor->getName() != nullptr ? out_tensor->getName() : "";
        st = validate_trt_tensor_against_spec(
            "Output", actual_out_name, out_tensor->getDimensions(), out_tensor->getType(),
            spec.outputs[i], false, impl_->config.fixed_dynamic_batch);
        if (!st.ok()) {
          impl_->reset_state();
          return st;
        }
      }

      std::unique_ptr<nvinfer1::IBuilderConfig> builder_cfg(builder->createBuilderConfig());
      if (!builder_cfg) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError, "IBuilder::createBuilderConfig failed");
      }

      builder_cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                                      impl_->config.workspace_pool_bytes);
      if (spec.precision == Precision::kFp16) {
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        builder_cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
      }

      // Single static optimization profile (min = opt = max) whenever any input dim is dynamic.
      bool has_dynamic_in_dim = false;
      const nvinfer1::Dims graph_in_dims = in_tensor->getDimensions();
      for (std::int32_t d = 0; d < graph_in_dims.nbDims; ++d) {
        if (graph_in_dims.d[d] == -1) {
          has_dynamic_in_dim = true;
          break;
        }
      }
      if (has_dynamic_in_dim) {
        nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
        if (profile == nullptr) {
          impl_->reset_state();
          return Status::Error(StatusCode::kBackendError,
                               "IBuilder::createOptimizationProfile failed");
        }
        const nvinfer1::Dims fixed_trt_dims = to_trt_dims(fixed_in_shape);
        if (!profile->setDimensions(spec.input.name.c_str(), nvinfer1::OptProfileSelector::kMIN,
                                    fixed_trt_dims) ||
            !profile->setDimensions(spec.input.name.c_str(), nvinfer1::OptProfileSelector::kOPT,
                                    fixed_trt_dims) ||
            !profile->setDimensions(spec.input.name.c_str(), nvinfer1::OptProfileSelector::kMAX,
                                    fixed_trt_dims) ||
            !profile->isValid()) {
          impl_->reset_state();
          return Status::Error(StatusCode::kShapeMismatch,
                               "Failed to configure fixed TensorRT optimization profile for '" +
                                   spec.input.name + "'");
        }
        if (builder_cfg->addOptimizationProfile(profile) < 0) {
          impl_->reset_state();
          return Status::Error(StatusCode::kBackendError,
                               "IBuilderConfig::addOptimizationProfile failed");
        }
      }

      std::unique_ptr<nvinfer1::IHostMemory> plan(
          builder->buildSerializedNetwork(*network, *builder_cfg));
      if (!plan || plan->data() == nullptr || plan->size() == 0u) {
        const std::string detail = trt_logger.last_error();
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError,
                             "TensorRT buildSerializedNetwork failed" +
                                 (detail.empty() ? "" : (": " + detail)));
      }

      std::string cache_write_err;
      if (!trt_detail::write_cache_atomic(cache_path, key_info.key_sha256_bytes, plan->data(),
                                          plan->size(), cache_write_err)) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError, std::move(cache_write_err));
      }

      impl_->engine.reset(
          impl_->runtime->deserializeCudaEngine(plan->data(), plan->size()));
      if (!impl_->engine) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError,
                             "Failed to deserialize freshly built TensorRT engine");
      }
      impl_->loaded_from_cache = false;
    }

    // 5. Create execution context, fix input shape, preallocate pinned/device buffers, and warm up.
    impl_->context.reset(impl_->engine->createExecutionContext());
    if (!impl_->context) {
      impl_->reset_state();
      return Status::Error(StatusCode::kBackendError,
                           "ICudaEngine::createExecutionContext failed");
    }

    const nvinfer1::Dims fixed_trt_in_dims = to_trt_dims(fixed_in_shape);
    if (!impl_->context->setInputShape(spec.input.name.c_str(), fixed_trt_in_dims) ||
        !impl_->context->allInputDimensionsSpecified()) {
      impl_->reset_state();
      return Status::Error(StatusCode::kShapeMismatch,
                           "Failed to bind fixed input shape on TensorRT execution context");
    }

    cudaError_t cuda_err = cudaSuccess;
    if (!impl_->stream.create(cuda_err)) {
      impl_->reset_state();
      return Status::Error(StatusCode::kBackendError,
                           std::string("cudaStreamCreateWithFlags failed: ") +
                               ::cudaGetErrorString(cuda_err));
    }

    if (!impl_->pinned_input.allocate(fixed_in_bytes, cuda_err)) {
      impl_->reset_state();
      return Status::Error(StatusCode::kBackendError,
                           std::string("cudaMallocHost failed for input: ") +
                               ::cudaGetErrorString(cuda_err));
    }
    if (!impl_->device_input.allocate(fixed_in_bytes, cuda_err)) {
      impl_->reset_state();
      return Status::Error(StatusCode::kBackendError,
                           std::string("cudaMalloc failed for input: ") +
                               ::cudaGetErrorString(cuda_err));
    }
    if (!impl_->context->setTensorAddress(spec.input.name.c_str(), impl_->device_input.data())) {
      impl_->reset_state();
      return Status::Error(StatusCode::kBackendError,
                           "setTensorAddress failed for input '" + spec.input.name + "'");
    }

    impl_->spec = spec;
    impl_->fixed_input_shape = fixed_in_shape;
    impl_->fixed_input_bytes = fixed_in_bytes;

    const std::size_t n_out = impl_->spec.outputs.size();
    impl_->pinned_outputs.resize(n_out);
    impl_->device_outputs.resize(n_out);
    impl_->output_bytes.resize(n_out);
    impl_->cached_views = TensorViewSet{};
    impl_->cached_views.count = n_out;

    for (std::size_t i = 0u; i < n_out; ++i) {
      const auto& out_spec = impl_->spec.outputs[i];
      const nvinfer1::Dims ctx_dims = impl_->context->getTensorShape(out_spec.name.c_str());
      Shape concrete_out_shape{};
      if (ctx_dims.nbDims <= 0 ||
          static_cast<std::size_t>(ctx_dims.nbDims) > inference::kMaxTensorDims) {
        impl_->reset_state();
        return Status::Error(StatusCode::kShapeMismatch,
                             "Invalid resolved TensorRT output rank for '" + out_spec.name + "'");
      }
      concrete_out_shape.rank = static_cast<std::size_t>(ctx_dims.nbDims);
      for (std::size_t d = 0u; d < concrete_out_shape.rank; ++d) {
        concrete_out_shape.dims[d] = ctx_dims.d[d];
      }

      std::size_t out_bytes = 0u;
      if (!compute_concrete_byte_size(concrete_out_shape, out_spec.dtype, out_bytes)) {
        impl_->reset_state();
        return Status::Error(StatusCode::kShapeMismatch,
                             "Unresolved dynamic output dimension on '" + out_spec.name + "'");
      }
      if (!impl_->pinned_outputs[i].allocate(out_bytes, cuda_err) ||
          !impl_->device_outputs[i].allocate(out_bytes, cuda_err)) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError,
                             std::string("Failed allocating TensorRT output buffer: ") +
                                 ::cudaGetErrorString(cuda_err));
      }
      if (!impl_->context->setTensorAddress(out_spec.name.c_str(),
                                            impl_->device_outputs[i].data())) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError,
                             "setTensorAddress failed for output '" + out_spec.name + "'");
      }

      impl_->output_bytes[i] = out_bytes;
      impl_->cached_views.tensors[i] = TensorView{
          impl_->pinned_outputs[i].data(),
          out_bytes,
          concrete_out_shape,
          out_spec.dtype,
          impl_->spec.outputs[i].name,
      };
    }

    // One warm-up run inside load() so driver/kernel lazy state settles before infer().
    cuda_err = ::cudaMemcpyAsync(impl_->device_input.data(), impl_->pinned_input.data(),
                                 impl_->fixed_input_bytes, cudaMemcpyHostToDevice,
                                 impl_->stream.get());
    if (cuda_err != cudaSuccess || !impl_->context->enqueueV3(impl_->stream.get())) {
      impl_->reset_state();
      return Status::Error(StatusCode::kBackendError, "TensorRT warm-up enqueueV3 failed");
    }
    for (std::size_t i = 0u; i < n_out; ++i) {
      cuda_err = ::cudaMemcpyAsync(impl_->pinned_outputs[i].data(),
                                   impl_->device_outputs[i].data(), impl_->output_bytes[i],
                                   cudaMemcpyDeviceToHost, impl_->stream.get());
      if (cuda_err != cudaSuccess) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError,
                             std::string("TensorRT warm-up D2H copy failed: ") +
                                 ::cudaGetErrorString(cuda_err));
      }
    }
    cuda_err = ::cudaStreamSynchronize(impl_->stream.get());
    if (cuda_err != cudaSuccess) {
      impl_->reset_state();
      return Status::Error(StatusCode::kBackendError,
                           std::string("TensorRT warm-up cudaStreamSynchronize failed: ") +
                               ::cudaGetErrorString(cuda_err));
    }

    const auto t_end = std::chrono::steady_clock::now();
    impl_->last_load_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    impl_->loaded = true;
    return Status::Ok();
  } catch (const std::exception& e) {
    impl_->reset_state();
    return Status::Error(StatusCode::kBackendError,
                         std::string("TensorRT load exception: ") + e.what());
  } catch (...) {
    impl_->reset_state();
    return Status::Error(StatusCode::kBackendError, "TensorRT load failed with unknown exception");
  }
}

Result<TensorViewSet> TensorRtBackend::infer(const TensorView& input) {
  try {
    if (!impl_ || !impl_->loaded || !impl_->context) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kNotLoaded, "not loaded"));
    }
    if (input.data == nullptr) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kInvalidArgument, "null input"));
    }
    if (input.dtype != impl_->spec.input.dtype) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kDTypeMismatch, "dtype mismatch"));
    }
    if (input.shape.rank != impl_->fixed_input_shape.rank) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kShapeMismatch, "rank mismatch"));
    }
    for (std::size_t d = 0u; d < input.shape.rank; ++d) {
      if (input.shape.dims[d] != impl_->fixed_input_shape.dims[d]) {
        return Result<TensorViewSet>::Error(
            Status::Error(StatusCode::kShapeMismatch, "shape mismatch"));
      }
    }
    if (input.byte_size != impl_->fixed_input_bytes) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kInvalidArgument, "bad byte_size"));
    }

    std::memcpy(impl_->pinned_input.data(), input.data, impl_->fixed_input_bytes);

    cudaError_t err = ::cudaMemcpyAsync(impl_->device_input.data(), impl_->pinned_input.data(),
                                        impl_->fixed_input_bytes, cudaMemcpyHostToDevice,
                                        impl_->stream.get());
    if (err != cudaSuccess) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kBackendError, "cuda H2D failed"));
    }

    if (!impl_->context->enqueueV3(impl_->stream.get())) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kBackendError, "trt enqueueV3 failed"));
    }

    for (std::size_t i = 0u; i < impl_->cached_views.count; ++i) {
      err = ::cudaMemcpyAsync(impl_->pinned_outputs[i].data(),
                              impl_->device_outputs[i].data(), impl_->output_bytes[i],
                              cudaMemcpyDeviceToHost, impl_->stream.get());
      if (err != cudaSuccess) {
        return Result<TensorViewSet>::Error(
            Status::Error(StatusCode::kBackendError, "cuda D2H failed"));
      }
    }

    err = ::cudaStreamSynchronize(impl_->stream.get());
    if (err != cudaSuccess) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kBackendError, "cuda sync failed"));
    }

    return Result<TensorViewSet>::Ok(impl_->cached_views);
  } catch (...) {
    return Result<TensorViewSet>::Error(
        Status::Error(StatusCode::kBackendError, "trt infer exception"));
  }
}

BackendInfo TensorRtBackend::info() const {
  if (!impl_) {
    return BackendInfo{"tensorrt", Precision::kFp32, "cuda:0"};
  }
  return BackendInfo{
      "tensorrt",
      impl_->spec.precision,
      "cuda:" + std::to_string(impl_->config.gpu_index),
  };
}

Shape TensorRtBackend::input_shape() const noexcept {
  return impl_ ? impl_->fixed_input_shape : Shape{};
}

std::vector<Shape> TensorRtBackend::output_shapes() const {
  std::vector<Shape> shapes;
  if (!impl_) {
    return shapes;
  }
  shapes.reserve(impl_->cached_views.count);
  for (std::size_t i = 0u; i < impl_->cached_views.count; ++i) {
    shapes.push_back(impl_->cached_views.tensors[i].shape);
  }
  return shapes;
}

bool TensorRtBackend::loaded_from_cache() const noexcept {
  return impl_ && impl_->loaded_from_cache;
}

double TensorRtBackend::last_load_ms() const noexcept {
  return impl_ ? impl_->last_load_ms : 0.0;
}

std::string TensorRtBackend::resolved_cache_path() const {
  return impl_ ? impl_->resolved_cache_path : std::string{};
}

std::string TensorRtBackend::gpu_name() const {
  return impl_ ? impl_->gpu_name : std::string{};
}

std::string TensorRtBackend::tensorrt_version() const {
  return impl_ ? impl_->trt_version : std::string{};
}

}  // namespace edgealpr::backends
