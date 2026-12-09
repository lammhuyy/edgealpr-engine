#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace edgealpr::inference {

inline constexpr std::string_view kContractVersion = "0.2.0";
inline constexpr std::size_t kMaxTensorDims = 8;
inline constexpr std::size_t kMaxOutputTensors = 8;

enum class StatusCode : std::uint8_t {
  kOk = 0,
  kInvalidArgument,
  kNotLoaded,
  kFileNotFound,
  kChecksumMismatch,
  kShapeMismatch,
  kDTypeMismatch,
  kUnsupported,
  kBackendError,
};

struct Status {
  StatusCode code = StatusCode::kOk;
  std::string message{};

  [[nodiscard]] bool ok() const noexcept { return code == StatusCode::kOk; }

  static Status Ok() noexcept { return Status{StatusCode::kOk, {}}; }
  static Status Error(StatusCode c, std::string msg) {
    return Status{c, std::move(msg)};
  }
};

template <typename T>
struct Result {
  Status status = Status::Ok();
  std::optional<T> value{};

  [[nodiscard]] bool ok() const noexcept {
    return status.ok() && value.has_value();
  }

  static Result<T> Ok(T v) noexcept(std::is_nothrow_move_constructible_v<T>) {
    return Result<T>{Status::Ok(), std::move(v)};
  }
  static Result<T> Error(Status s) { return Result<T>{std::move(s), std::nullopt}; }
};

enum class DataType : std::uint8_t {
  kFloat32 = 0,
  kFloat16,
  kUInt8,
  kInt8,
  kInt32,
  kInt64,
};

enum class Precision : std::uint8_t {
  kFp32 = 0,
  kInt8,
  kFp16,
};

// Fixed-capacity tensor shape; dynamic dimensions are represented as -1.
struct Shape {
  std::array<std::int64_t, kMaxTensorDims> dims{};
  std::size_t rank = 0;
};

struct TensorSpec {
  std::string name{};
  Shape shape{};
  DataType dtype = DataType::kFloat32;
};

struct ModelSpec {
  std::string model_path{};
  std::string expected_sha256{};
  Precision precision = Precision::kFp32;
  TensorSpec input{};
  std::vector<TensorSpec> outputs{};
  std::string cache_dir{};  // Local engine cache (e.g., TensorRT .engine); never in model package.
};

// Non-owning view into contiguous tensor memory.
struct TensorView {
  const void* data = nullptr;
  std::size_t byte_size = 0;
  Shape shape{};
  DataType dtype = DataType::kFloat32;
  std::string_view name{};
};

// Fixed-capacity set of backend-owned output views (no heap allocation on infer()).
struct TensorViewSet {
  std::array<TensorView, kMaxOutputTensors> tensors{};
  std::size_t count = 0;
};

struct BackendInfo {
  std::string backend_name{};  // e.g., "onnxruntime", "tensorrt", "fake"
  Precision precision = Precision::kFp32;
  std::string device{};        // e.g., "cpu", "cuda:0"
};

// Single-threaded, non-throwing inference backend interface.
// See SPEC.md for lifetime, zero-allocation, and determinism guarantees.
class IInferenceBackend {
 public:
  virtual ~IInferenceBackend() = default;

  // Loads and validates the model, preallocating all I/O buffers.
  virtual Status load(const ModelSpec& spec) = 0;

  // Runs inference on `input`. Must not throw or allocate on the hot path.
  // Returned views remain valid until the next infer() call or destruction.
  virtual Result<TensorViewSet> infer(const TensorView& input) = 0;

  // Metadata and loaded tensor shapes.
  virtual BackendInfo info() const = 0;
  virtual Shape input_shape() const noexcept = 0;
  virtual std::vector<Shape> output_shapes() const = 0;
};

}  // namespace edgealpr::inference
