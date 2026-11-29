#include "edgealpr/backends/fake_backend.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

namespace edgealpr::backends {

namespace {

constexpr std::size_t kBoxFields = 6;
constexpr std::size_t kPlateSlotBytes = 16;

std::size_t dtype_byte_size(inference::DataType dtype) noexcept {
  switch (dtype) {
    case inference::DataType::kFloat32:
    case inference::DataType::kInt32:
      return 4;
    case inference::DataType::kFloat16:
      return 2;
    case inference::DataType::kUInt8:
    case inference::DataType::kInt8:
      return 1;
    case inference::DataType::kInt64:
      return 8;
  }
  return 0;
}

bool validate_shape(const inference::Shape& shape,
                    bool& has_dynamic,
                    std::size_t& element_count) noexcept {
  if (shape.rank == 0 || shape.rank > inference::kMaxTensorDims) {
    return false;
  }
  has_dynamic = false;
  std::uint64_t product = 1;
  for (std::size_t i = 0; i < shape.rank; ++i) {
    const std::int64_t dim = shape.dims[i];
    if (dim == -1) {
      has_dynamic = true;
      continue;
    }
    if (dim <= 0) {
      return false;
    }
    const auto udim = static_cast<std::uint64_t>(dim);
    if (product > std::numeric_limits<std::size_t>::max() / udim) {
      return false;
    }
    product *= udim;
  }
  element_count = static_cast<std::size_t>(product);
  return true;
}

bool shapes_compatible(const inference::Shape& expected,
                       const inference::Shape& actual) noexcept {
  if (expected.rank != actual.rank || actual.rank == 0 ||
      actual.rank > inference::kMaxTensorDims) {
    return false;
  }
  for (std::size_t i = 0; i < expected.rank; ++i) {
    if (actual.dims[i] <= 0) {
      return false;
    }
    if (expected.dims[i] != -1 && expected.dims[i] != actual.dims[i]) {
      return false;
    }
  }
  return true;
}

}  // namespace

inference::ModelSpec make_default_model_spec(std::uint32_t width,
                                             std::uint32_t height,
                                             std::uint32_t channels,
                                             inference::Precision precision,
                                             inference::DataType input_dtype) {
  inference::ModelSpec spec{};
  spec.model_path = "fake://0.1.0";
  spec.precision = precision;
  spec.input.name = "images";
  spec.input.shape = inference::Shape{
      {1, static_cast<std::int64_t>(channels), static_cast<std::int64_t>(height),
       static_cast<std::int64_t>(width)},
      4,
  };
  spec.input.dtype = input_dtype;

  inference::TensorSpec boxes_spec{};
  boxes_spec.name = "boxes";
  boxes_spec.shape = inference::Shape{{1, -1, static_cast<std::int64_t>(kBoxFields)}, 3};
  boxes_spec.dtype = inference::DataType::kFloat32;

  inference::TensorSpec texts_spec{};
  texts_spec.name = "plate_texts";
  texts_spec.shape = inference::Shape{{1, -1, static_cast<std::int64_t>(kPlateSlotBytes)}, 3};
  texts_spec.dtype = inference::DataType::kUInt8;

  spec.outputs.push_back(std::move(boxes_spec));
  spec.outputs.push_back(std::move(texts_spec));
  return spec;
}

FakeBackend::FakeBackend(FakeBackendConfig config) : config_(std::move(config)) {}

inference::Status FakeBackend::load(const inference::ModelSpec& spec) {
  loaded_ = false;
  frames_.clear();
  call_count_ = 0;

  if (spec.model_path.empty()) {
    return inference::Status::Error(inference::StatusCode::kInvalidArgument,
                                    "model_path must be non-empty");
  }
  if (spec.outputs.empty() || spec.outputs.size() > inference::kMaxOutputTensors) {
    return inference::Status::Error(inference::StatusCode::kShapeMismatch,
                                    "Invalid output tensor count");
  }

  const std::size_t in_elem_bytes = dtype_byte_size(spec.input.dtype);
  if (in_elem_bytes == 0) {
    return inference::Status::Error(inference::StatusCode::kDTypeMismatch,
                                    "Unsupported input dtype");
  }
  std::size_t in_elements = 0;
  if (!validate_shape(spec.input.shape, input_has_dynamic_dim_, in_elements)) {
    return inference::Status::Error(inference::StatusCode::kShapeMismatch,
                                    "Invalid input shape");
  }
  if (in_elements > std::numeric_limits<std::size_t>::max() / in_elem_bytes) {
    return inference::Status::Error(inference::StatusCode::kShapeMismatch,
                                    "Input byte size overflow");
  }
  expected_input_bytes_ = in_elements * in_elem_bytes;

  for (const auto& out_spec : spec.outputs) {
    if (dtype_byte_size(out_spec.dtype) == 0) {
      return inference::Status::Error(inference::StatusCode::kDTypeMismatch,
                                      "Unsupported output dtype");
    }
    bool dyn = false;
    std::size_t elems = 0;
    if (!validate_shape(out_spec.shape, dyn, elems)) {
      return inference::Status::Error(inference::StatusCode::kShapeMismatch,
                                      "Invalid output shape");
    }
  }

  spec_ = spec;

  if (!config_.raw_frames.empty()) {
    frames_.reserve(config_.raw_frames.size());
    for (const auto& raw : config_.raw_frames) {
      if (raw.buffers.size() != spec_.outputs.size()) {
        return inference::Status::Error(inference::StatusCode::kShapeMismatch,
                                        "raw_frames buffer count mismatch");
      }
      PreallocatedFrame pf{};
      pf.storage = raw.buffers;
      pf.view_set.count = spec_.outputs.size();
      for (std::size_t i = 0; i < spec_.outputs.size(); ++i) {
        const auto& out_spec = spec_.outputs[i];
        bool dyn = false;
        std::size_t elems = 0;
        validate_shape(out_spec.shape, dyn, elems);
        const std::size_t elem_size = dtype_byte_size(out_spec.dtype);
        if (!dyn && pf.storage[i].size() != elems * elem_size) {
          return inference::Status::Error(inference::StatusCode::kShapeMismatch,
                                          "raw_frames byte size mismatch");
        }
        pf.view_set.tensors[i] = inference::TensorView{
            pf.storage[i].empty() ? nullptr : pf.storage[i].data(),
            pf.storage[i].size(),
            out_spec.shape,
            out_spec.dtype,
            spec_.outputs[i].name,
        };
      }
      frames_.push_back(std::move(pf));
    }
  } else {
    if (spec_.outputs.size() < 1 || spec_.outputs.size() > 2 ||
        spec_.outputs[0].dtype != inference::DataType::kFloat32 ||
        spec_.outputs[0].shape.rank != 3 ||
        spec_.outputs[0].shape.dims[2] != static_cast<std::int64_t>(kBoxFields)) {
      return inference::Status::Error(inference::StatusCode::kShapeMismatch,
                                      "Expected boxes output [1, N, 6] float32");
    }
    if (spec_.outputs.size() == 2 &&
        (spec_.outputs[1].dtype != inference::DataType::kUInt8 ||
         spec_.outputs[1].shape.rank != 3 ||
         spec_.outputs[1].shape.dims[2] != static_cast<std::int64_t>(kPlateSlotBytes))) {
      return inference::Status::Error(inference::StatusCode::kShapeMismatch,
                                      "Expected plate_texts output [1, N, 16] uint8");
    }

    const std::vector<std::vector<CannedDetection>> empty_default = {{}};
    const auto& source_frames =
        config_.canned_frames.empty() ? empty_default : config_.canned_frames;
    frames_.reserve(source_frames.size());

    for (const auto& dets : source_frames) {
      const std::size_t n = dets.size();
      if (spec_.outputs[0].shape.dims[1] != -1 &&
          spec_.outputs[0].shape.dims[1] != static_cast<std::int64_t>(n)) {
        return inference::Status::Error(inference::StatusCode::kShapeMismatch,
                                        "Static detection count mismatch");
      }

      PreallocatedFrame pf{};
      pf.storage.resize(spec_.outputs.size());
      pf.view_set.count = spec_.outputs.size();

      const std::size_t boxes_bytes = n * kBoxFields * sizeof(float);
      pf.storage[0].resize(boxes_bytes, 0);
      if (n > 0) {
        std::vector<float> packed(n * kBoxFields, 0.0f);
        for (std::size_t i = 0; i < n; ++i) {
          const std::size_t base = i * kBoxFields;
          packed[base + 0] = dets[i].bbox.x1;
          packed[base + 1] = dets[i].bbox.y1;
          packed[base + 2] = dets[i].bbox.x2;
          packed[base + 3] = dets[i].bbox.y2;
          packed[base + 4] = dets[i].confidence;
          packed[base + 5] = static_cast<float>(dets[i].track_id);
        }
        std::memcpy(pf.storage[0].data(), packed.data(), boxes_bytes);
      }

      inference::Shape boxes_shape = spec_.outputs[0].shape;
      boxes_shape.dims[1] = static_cast<std::int64_t>(n);
      pf.view_set.tensors[0] = inference::TensorView{
          pf.storage[0].empty() ? nullptr : pf.storage[0].data(),
          boxes_bytes,
          boxes_shape,
          inference::DataType::kFloat32,
          spec_.outputs[0].name,
      };

      if (spec_.outputs.size() == 2) {
        const std::size_t texts_bytes = n * kPlateSlotBytes;
        pf.storage[1].resize(texts_bytes, 0);
        for (std::size_t i = 0; i < n; ++i) {
          const std::size_t copy_len =
              std::min(dets[i].plate_text.size(), kPlateSlotBytes - 1u);
          if (copy_len > 0) {
            std::memcpy(pf.storage[1].data() + (i * kPlateSlotBytes),
                        dets[i].plate_text.data(),
                        copy_len);
          }
        }
        inference::Shape texts_shape = spec_.outputs[1].shape;
        texts_shape.dims[1] = static_cast<std::int64_t>(n);
        pf.view_set.tensors[1] = inference::TensorView{
            pf.storage[1].empty() ? nullptr : pf.storage[1].data(),
            texts_bytes,
            texts_shape,
            inference::DataType::kUInt8,
            spec_.outputs[1].name,
        };
      }

      frames_.push_back(std::move(pf));
    }
  }

  loaded_ = true;
  return inference::Status::Ok();
}

inference::Result<inference::TensorViewSet> FakeBackend::infer(const inference::TensorView& input) {
  try {
    if (!loaded_) {
      return inference::Result<inference::TensorViewSet>::Error(
          inference::Status{inference::StatusCode::kNotLoaded, "not loaded"});
    }
    if (input.data == nullptr) {
      return inference::Result<inference::TensorViewSet>::Error(
          inference::Status{inference::StatusCode::kInvalidArgument, "null input"});
    }
    if (input.dtype != spec_.input.dtype) {
      return inference::Result<inference::TensorViewSet>::Error(
          inference::Status{inference::StatusCode::kDTypeMismatch, "dtype mismatch"});
    }
    if (!shapes_compatible(spec_.input.shape, input.shape)) {
      return inference::Result<inference::TensorViewSet>::Error(
          inference::Status{inference::StatusCode::kShapeMismatch, "shape mismatch"});
    }
    if (input.byte_size == 0) {
      return inference::Result<inference::TensorViewSet>::Error(
          inference::Status{inference::StatusCode::kInvalidArgument, "zero byte_size"});
    }
    if (!input_has_dynamic_dim_) {
      if (input.byte_size != expected_input_bytes_) {
        return inference::Result<inference::TensorViewSet>::Error(
            inference::Status{inference::StatusCode::kInvalidArgument, "bad byte_size"});
      }
    } else {
      bool actual_dyn = false;
      std::size_t actual_elems = 0;
      const std::size_t elem_bytes = dtype_byte_size(input.dtype);
      if (!validate_shape(input.shape, actual_dyn, actual_elems) || actual_dyn ||
          elem_bytes == 0 ||
          actual_elems > std::numeric_limits<std::size_t>::max() / elem_bytes ||
          input.byte_size != actual_elems * elem_bytes) {
        return inference::Result<inference::TensorViewSet>::Error(
            inference::Status{inference::StatusCode::kInvalidArgument, "bad byte_size"});
      }
    }

    const std::uint64_t current_call = call_count_++;
    if (config_.simulated_latency.count() > 0) {
      std::this_thread::sleep_for(config_.simulated_latency);
    }

    for (const auto& rule : config_.fault_rules) {
      if (rule.call_index == current_call) {
        return inference::Result<inference::TensorViewSet>::Error(rule.status);
      }
    }

    const auto idx = static_cast<std::size_t>(current_call % frames_.size());
    return inference::Result<inference::TensorViewSet>::Ok(frames_[idx].view_set);
  } catch (...) {
    return inference::Result<inference::TensorViewSet>::Error(
        inference::Status{inference::StatusCode::kBackendError, "backend error"});
  }
}

inference::BackendInfo FakeBackend::info() const {
  return inference::BackendInfo{"fake", spec_.precision, config_.device};
}

inference::Shape FakeBackend::input_shape() const noexcept {
  return spec_.input.shape;
}

std::vector<inference::Shape> FakeBackend::output_shapes() const {
  std::vector<inference::Shape> shapes;
  shapes.reserve(spec_.outputs.size());
  for (const auto& out : spec_.outputs) {
    shapes.push_back(out.shape);
  }
  return shapes;
}

std::uint64_t FakeBackend::call_count() const noexcept {
  return call_count_;
}

}  // namespace edgealpr::backends
