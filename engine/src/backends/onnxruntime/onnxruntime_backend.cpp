#include "edgealpr/backends/onnxruntime_backend.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "edgealpr/model_package/sha256.hpp"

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

struct alignas(64) CacheLineBlock {
  std::array<std::uint8_t, 64> bytes{};
};

class AlignedBuffer {
 public:
  bool allocate(std::size_t bytes) noexcept {
    try {
      const std::size_t alloc_bytes = std::max<std::size_t>(bytes, 64u);
      const std::size_t num_blocks = (alloc_bytes + 63u) / 64u;
      blocks_.assign(num_blocks, CacheLineBlock{});
      capacity_bytes_ = num_blocks * 64u;
      return true;
    } catch (...) {
      reset();
      return false;
    }
  }

  void reset() noexcept {
    blocks_.clear();
    blocks_.shrink_to_fit();
    capacity_bytes_ = 0;
  }

  std::uint8_t* data() noexcept {
    return blocks_.empty() ? nullptr : blocks_[0].bytes.data();
  }
  [[nodiscard]] const std::uint8_t* data() const noexcept {
    return blocks_.empty() ? nullptr : blocks_[0].bytes.data();
  }
  [[nodiscard]] std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }

 private:
  std::vector<CacheLineBlock> blocks_{};
  std::size_t capacity_bytes_ = 0;
};

Ort::Env& shared_ort_env() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "edgealpr");
  return env;
}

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

ONNXTensorElementDataType to_ort_dtype(DataType dtype) noexcept {
  switch (dtype) {
    case DataType::kFloat32:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    case DataType::kFloat16:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    case DataType::kUInt8:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    case DataType::kInt8:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    case DataType::kInt32:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    case DataType::kInt64:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  }
  return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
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

bool compute_concrete_byte_size(const Shape& shape,
                                DataType dtype,
                                std::size_t& bytes_out) noexcept {
  if (shape.rank == 0 || shape.rank > inference::kMaxTensorDims) {
    return false;
  }
  const std::size_t elem_size = dtype_byte_size(dtype);
  if (elem_size == 0) {
    return false;
  }
  std::size_t total = elem_size;
  for (std::size_t i = 0; i < shape.rank; ++i) {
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
  for (std::size_t i = 0; i < shape.rank; ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += std::to_string(shape.dims[i]);
  }
  out += "]";
  return out;
}

std::string format_ort_shape(const std::vector<std::int64_t>& dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += std::to_string(dims[i]);
  }
  out += "]";
  return out;
}

Status validate_spec_shape(const TensorSpec& spec, const char* role_label, bool allow_dynamic_batch) {
  if (spec.name.empty()) {
    return Status::Error(StatusCode::kInvalidArgument,
                         std::string(role_label) + " tensor name must be non-empty");
  }
  if (spec.shape.rank == 0 || spec.shape.rank > inference::kMaxTensorDims) {
    return Status::Error(StatusCode::kShapeMismatch,
                         std::string(role_label) + " tensor '" + spec.name + "' has invalid rank");
  }
  for (std::size_t d = 0; d < spec.shape.rank; ++d) {
    const std::int64_t dim = spec.shape.dims[d];
    if (dim == -1) {
      if (d != 0 || !allow_dynamic_batch) {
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

Status validate_ort_tensor_against_spec(const char* role_label,
                                        const std::string& actual_name,
                                        const Ort::ConstTensorTypeAndShapeInfo& type_info,
                                        const TensorSpec& expected) {
  if (actual_name != expected.name) {
    return Status::Error(StatusCode::kShapeMismatch,
                         std::string(role_label) + " tensor name mismatch: expected '" +
                             expected.name + "', graph has '" + actual_name + "'");
  }

  const ONNXTensorElementDataType expected_ort_dtype = to_ort_dtype(expected.dtype);
  const ONNXTensorElementDataType actual_ort_dtype = type_info.GetElementType();
  if (actual_ort_dtype != expected_ort_dtype) {
    return Status::Error(StatusCode::kDTypeMismatch,
                         std::string(role_label) + " tensor '" + expected.name +
                             "' dtype mismatch (expected " + dtype_name(expected.dtype) + ")");
  }

  const std::vector<std::int64_t> actual_dims = type_info.GetShape();
  if (actual_dims.size() != expected.shape.rank) {
    return Status::Error(StatusCode::kShapeMismatch,
                         std::string(role_label) + " tensor '" + expected.name +
                             "' rank mismatch: expected " + format_shape(expected.shape) +
                             ", graph has " + format_ort_shape(actual_dims));
  }

  for (std::size_t d = 0; d < expected.shape.rank; ++d) {
    const std::int64_t exp_dim = expected.shape.dims[d];
    const std::int64_t act_dim = actual_dims[d];
    if (exp_dim == -1) {
      // Manifest declared null/dynamic: accept dynamic dim (-1) in graph.
      if (act_dim > 0) {
        return Status::Error(StatusCode::kShapeMismatch,
                             std::string(role_label) + " tensor '" + expected.name +
                                 "' dim[" + std::to_string(d) + "] mismatch: manifest dynamic, graph static " +
                                 std::to_string(act_dim));
      }
    } else if (act_dim != exp_dim) {
      return Status::Error(StatusCode::kShapeMismatch,
                           std::string(role_label) + " tensor '" + expected.name +
                               "' shape mismatch: expected " + format_shape(expected.shape) +
                               ", graph has " + format_ort_shape(actual_dims));
    }
  }
  return Status::Ok();
}

struct BatchBindingSlot {
  std::int64_t batch_size = 1;
  Ort::Value input_value{nullptr};
  std::vector<Ort::Value> output_values{};
  Ort::IoBinding io_binding{nullptr};
  TensorViewSet cached_views{};
};

}  // namespace

struct OnnxRuntimeBackend::Impl {
  explicit Impl(OnnxRuntimeBackendConfig cfg) : config(cfg) {}

  void reset_state() noexcept {
    loaded = false;
    has_dynamic_batch = false;
    slots.clear();
    input_storage.reset();
    output_storages.clear();
    session.reset();
    spec = ModelSpec{};
  }

  OnnxRuntimeBackendConfig config{};
  bool loaded = false;
  bool has_dynamic_batch = false;
  ModelSpec spec{};
  Ort::MemoryInfo cpu_mem_info{nullptr};
  Ort::RunOptions run_options{};
  std::unique_ptr<Ort::Session> session{};
  AlignedBuffer input_storage{};
  std::vector<AlignedBuffer> output_storages{};
  std::vector<BatchBindingSlot> slots{};
};

OnnxRuntimeBackend::OnnxRuntimeBackend(OnnxRuntimeBackendConfig config)
    : impl_(std::make_unique<Impl>(config)) {}

OnnxRuntimeBackend::~OnnxRuntimeBackend() = default;
OnnxRuntimeBackend::OnnxRuntimeBackend(OnnxRuntimeBackend&&) noexcept = default;
OnnxRuntimeBackend& OnnxRuntimeBackend::operator=(OnnxRuntimeBackend&&) noexcept = default;

Status OnnxRuntimeBackend::load(const ModelSpec& spec) {
  impl_->reset_state();

  if (impl_->config.intra_op_threads <= 0) {
    return Status::Error(StatusCode::kInvalidArgument,
                         "intra_op_threads must be >= 1, got " +
                             std::to_string(impl_->config.intra_op_threads));
  }
  if (impl_->config.max_dynamic_batch == 0) {
    return Status::Error(StatusCode::kInvalidArgument, "max_dynamic_batch must be >= 1");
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
                         "ModelSpec.expected_sha256 must be non-empty for ONNX model verification");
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

  try {
    Ort::Env& env = shared_ort_env();
    Ort::SessionOptions sess_opts;
    sess_opts.SetIntraOpNumThreads(impl_->config.intra_op_threads);
    sess_opts.SetInterOpNumThreads(1);
    sess_opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    sess_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (impl_->config.enable_cpu_mem_arena) {
      sess_opts.EnableCpuMemArena();
    } else {
      sess_opts.DisableCpuMemArena();
    }
    if (impl_->config.enable_mem_pattern) {
      sess_opts.EnableMemPattern();
    } else {
      sess_opts.DisableMemPattern();
    }

    auto session = std::make_unique<Ort::Session>(env, spec.model_path.c_str(), sess_opts);

    if (session->GetInputCount() != 1u) {
      return Status::Error(StatusCode::kShapeMismatch,
                           "Expected exactly 1 ONNX graph input, got " +
                               std::to_string(session->GetInputCount()));
    }
    if (session->GetOutputCount() != spec.outputs.size()) {
      return Status::Error(StatusCode::kShapeMismatch,
                           "Expected " + std::to_string(spec.outputs.size()) +
                               " ONNX graph outputs, got " +
                               std::to_string(session->GetOutputCount()));
    }

    Ort::AllocatorWithDefaultOptions allocator;
    const auto in_name_alloc = session->GetInputNameAllocated(0u, allocator);
    const std::string actual_in_name = in_name_alloc ? in_name_alloc.get() : "";
    const auto in_type_info = session->GetInputTypeInfo(0u);
    st = validate_ort_tensor_against_spec(
        "Input", actual_in_name, in_type_info.GetTensorTypeAndShapeInfo(), spec.input);
    if (!st.ok()) {
      return st;
    }

    for (std::size_t i = 0; i < spec.outputs.size(); ++i) {
      const auto out_name_alloc = session->GetOutputNameAllocated(i, allocator);
      const std::string actual_out_name = out_name_alloc ? out_name_alloc.get() : "";
      const auto out_type_info = session->GetOutputTypeInfo(i);
      st = validate_ort_tensor_against_spec(
          "Output", actual_out_name, out_type_info.GetTensorTypeAndShapeInfo(), spec.outputs[i]);
      if (!st.ok()) {
        return st;
      }
    }

    // Preallocate contiguous 64-byte-aligned backing storage sized for max batch.
    const std::int64_t min_batch = dynamic_batch ? 1 : spec.input.shape.dims[0];
    const std::int64_t max_batch =
        dynamic_batch ? static_cast<std::int64_t>(impl_->config.max_dynamic_batch)
                      : spec.input.shape.dims[0];

    Shape max_in_shape = spec.input.shape;
    max_in_shape.dims[0] = max_batch;
    std::size_t max_in_bytes = 0;
    if (!compute_concrete_byte_size(max_in_shape, spec.input.dtype, max_in_bytes) ||
        !impl_->input_storage.allocate(max_in_bytes)) {
      return Status::Error(StatusCode::kBackendError,
                           "Failed to preallocate aligned input buffer");
    }

    impl_->output_storages.resize(spec.outputs.size());
    for (std::size_t i = 0; i < spec.outputs.size(); ++i) {
      Shape max_out_shape = spec.outputs[i].shape;
      if (max_out_shape.dims[0] == -1) {
        max_out_shape.dims[0] = max_batch;
      }
      std::size_t max_out_bytes = 0;
      if (!compute_concrete_byte_size(max_out_shape, spec.outputs[i].dtype, max_out_bytes) ||
          !impl_->output_storages[i].allocate(max_out_bytes)) {
        impl_->reset_state();
        return Status::Error(StatusCode::kBackendError,
                             "Failed to preallocate aligned output buffer");
      }
    }

    impl_->spec = spec;
    impl_->cpu_mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    impl_->session = std::move(session);
    impl_->has_dynamic_batch = dynamic_batch;

    const auto num_slots = static_cast<std::size_t>(max_batch - min_batch + 1);
    impl_->slots.reserve(num_slots);

    for (std::int64_t b = min_batch; b <= max_batch; ++b) {
      BatchBindingSlot slot{};
      slot.batch_size = b;

      Shape in_shape = impl_->spec.input.shape;
      in_shape.dims[0] = b;
      std::size_t in_bytes = 0;
      if (!compute_concrete_byte_size(in_shape, impl_->spec.input.dtype, in_bytes)) {
        impl_->reset_state();
        return Status::Error(StatusCode::kShapeMismatch, "Failed computing slot input byte size");
      }

      slot.input_value = Ort::Value::CreateTensor(
          impl_->cpu_mem_info,
          impl_->input_storage.data(),
          in_bytes,
          in_shape.dims.data(),
          in_shape.rank,
          to_ort_dtype(impl_->spec.input.dtype));

      slot.io_binding = Ort::IoBinding(*impl_->session);
      slot.io_binding.BindInput(impl_->spec.input.name.c_str(), slot.input_value);

      slot.output_values.reserve(impl_->spec.outputs.size());
      slot.cached_views.count = impl_->spec.outputs.size();

      for (std::size_t i = 0; i < impl_->spec.outputs.size(); ++i) {
        Shape out_shape = impl_->spec.outputs[i].shape;
        if (out_shape.dims[0] == -1) {
          out_shape.dims[0] = b;
        }
        std::size_t out_bytes = 0;
        if (!compute_concrete_byte_size(out_shape, impl_->spec.outputs[i].dtype, out_bytes)) {
          impl_->reset_state();
          return Status::Error(StatusCode::kShapeMismatch,
                               "Failed computing slot output byte size");
        }

        Ort::Value out_val = Ort::Value::CreateTensor(
            impl_->cpu_mem_info,
            impl_->output_storages[i].data(),
            out_bytes,
            out_shape.dims.data(),
            out_shape.rank,
            to_ort_dtype(impl_->spec.outputs[i].dtype));

        slot.io_binding.BindOutput(impl_->spec.outputs[i].name.c_str(), out_val);
        slot.output_values.push_back(std::move(out_val));

        slot.cached_views.tensors[i] = TensorView{
            impl_->output_storages[i].data(),
            out_bytes,
            out_shape,
            impl_->spec.outputs[i].dtype,
            impl_->spec.outputs[i].name,
        };
      }

      impl_->slots.push_back(std::move(slot));
    }

    impl_->loaded = true;
    return Status::Ok();
  } catch (const Ort::Exception& e) {
    impl_->reset_state();
    return Status::Error(StatusCode::kBackendError,
                         std::string("ONNX Runtime load failed: ") + e.what());
  } catch (const std::exception& e) {
    impl_->reset_state();
    return Status::Error(StatusCode::kBackendError,
                         std::string("ONNX Runtime load exception: ") + e.what());
  } catch (...) {
    impl_->reset_state();
    return Status::Error(StatusCode::kBackendError,
                         "ONNX Runtime load failed with unknown exception");
  }
}

Result<TensorViewSet> OnnxRuntimeBackend::infer(const TensorView& input) {
  try {
    if (!impl_ || !impl_->loaded || impl_->session == nullptr) {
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
    if (input.shape.rank != impl_->spec.input.shape.rank) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kShapeMismatch, "rank mismatch"));
    }

    for (std::size_t d = 1; d < input.shape.rank; ++d) {
      if (input.shape.dims[d] != impl_->spec.input.shape.dims[d]) {
        return Result<TensorViewSet>::Error(
            Status::Error(StatusCode::kShapeMismatch, "dim mismatch"));
      }
    }

    const std::int64_t batch = input.shape.dims[0];
    std::size_t slot_idx = 0;
    if (impl_->has_dynamic_batch) {
      if (batch < 1 || batch > static_cast<std::int64_t>(impl_->config.max_dynamic_batch)) {
        return Result<TensorViewSet>::Error(
            Status::Error(StatusCode::kShapeMismatch, "batch overflow"));
      }
      slot_idx = static_cast<std::size_t>(batch - 1);
    } else if (batch != impl_->spec.input.shape.dims[0]) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kShapeMismatch, "batch mismatch"));
    }

    std::size_t expected_bytes = 0;
    if (!compute_concrete_byte_size(input.shape, input.dtype, expected_bytes) ||
        input.byte_size != expected_bytes) {
      return Result<TensorViewSet>::Error(
          Status::Error(StatusCode::kInvalidArgument, "bad byte_size"));
    }

    std::memcpy(impl_->input_storage.data(), input.data, expected_bytes);

    auto& slot = impl_->slots[slot_idx];
    impl_->session->Run(impl_->run_options, slot.io_binding);

    return Result<TensorViewSet>::Ok(slot.cached_views);
  } catch (const Ort::Exception&) {
    return Result<TensorViewSet>::Error(
        Status::Error(StatusCode::kBackendError, "ort infer err"));
  } catch (const std::exception&) {
    return Result<TensorViewSet>::Error(
        Status::Error(StatusCode::kBackendError, "std infer err"));
  } catch (...) {
    return Result<TensorViewSet>::Error(
        Status::Error(StatusCode::kBackendError, "ort error"));
  }
}

BackendInfo OnnxRuntimeBackend::info() const {
  return BackendInfo{"onnxruntime", impl_->spec.precision, "cpu"};
}

Shape OnnxRuntimeBackend::input_shape() const noexcept {
  return impl_->spec.input.shape;
}

std::vector<Shape> OnnxRuntimeBackend::output_shapes() const {
  std::vector<Shape> shapes;
  shapes.reserve(impl_->spec.outputs.size());
  for (const auto& out : impl_->spec.outputs) {
    shapes.push_back(out.shape);
  }
  return shapes;
}

}  // namespace edgealpr::backends
