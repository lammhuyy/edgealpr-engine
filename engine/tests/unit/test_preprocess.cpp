#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "edgealpr/vision/preprocess.hpp"

#if defined(EDGEALPR_ENABLE_ALLOC_TRAP) && !defined(__SANITIZE_ADDRESS__) && \
    !defined(__SANITIZE_THREAD__)
#define EDGEALPR_ACTIVE_ALLOC_TRAP 1
#endif

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
namespace {
std::atomic<bool> g_trap_allocs{false};
std::atomic<std::uint64_t> g_hot_allocs{0};
}  // namespace

void* operator new(std::size_t size) {
  if (g_trap_allocs.load(std::memory_order_relaxed)) {
    g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
  }
  void* ptr = std::malloc(size);
  if (ptr == nullptr) {
    throw std::bad_alloc();
  }
  return ptr;
}

void operator delete(void* ptr) noexcept {
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
  std::free(ptr);
}
#endif

namespace edgealpr::vision::testing {

namespace {

model_package::ModelInputSpec make_input_spec(
    model_package::TensorLayout layout,
    model_package::ColorOrder color,
    model_package::ResizeMode resize_mode,
    std::uint8_t pad_val,
    model_package::NormalizationMode norm_mode,
    std::uint32_t h,
    std::uint32_t w,
    inference::DataType dtype = inference::DataType::kFloat32) {
  model_package::ModelInputSpec spec{};
  spec.tensor.name = "images";
  spec.tensor.dtype = dtype;
  spec.tensor.shape.rank = 4;
  if (layout == model_package::TensorLayout::kNchw) {
    spec.tensor.shape.dims = {1, 3, static_cast<std::int64_t>(h), static_cast<std::int64_t>(w)};
  } else {
    spec.tensor.shape.dims = {1, static_cast<std::int64_t>(h), static_cast<std::int64_t>(w), 3};
  }
  spec.layout = layout;
  spec.color_order = color;
  spec.resize_policy = model_package::ResizePolicy{resize_mode, pad_val};
  if (norm_mode == model_package::NormalizationMode::kScale) {
    spec.normalization.mode = model_package::NormalizationMode::kScale;
    spec.normalization.scale = 1.0f / 255.0f;
  } else {
    spec.normalization.mode = model_package::NormalizationMode::kMeanStd;
    spec.normalization.mean_std_count = 3;
    spec.normalization.mean = {0.5f, 0.25f, 0.75f, 0.0f};
    spec.normalization.std = {0.5f, 0.5f, 0.25f, 1.0f};
  }
  return spec;
}

}  // namespace

TEST(PreprocessorTest, LetterboxCenteredPaddingAndScaleNormalizationMatchParity) {
  // 8x4 (W=8, H=4) -> 8x8 letterbox: scale = min(8/8, 8/4) = 1.0, new_w=8, new_h=4,
  // pad_x=0, pad_y=(8-4)/2 = 2, pad_value=114 -> norm = 114/255.
  const auto spec = make_input_spec(
      model_package::TensorLayout::kNchw, model_package::ColorOrder::kRgb,
      model_package::ResizeMode::kLetterbox, 114u,
      model_package::NormalizationMode::kScale, 8u, 8u);

  Preprocessor prep;
  std::string err;
  ASSERT_TRUE(prep.configure(spec, 64u, 64u, &err)) << err;
  ASSERT_EQ(prep.output_byte_size(), 1u * 3u * 8u * 8u * sizeof(float));

  // Source BGR8 image with R=255, G=128, B=0 at every pixel.
  std::vector<std::uint8_t> src(8u * 4u * 3u);
  for (std::size_t i = 0; i < 8u * 4u; ++i) {
    src[i * 3u + 0u] = 0u;
    src[i * 3u + 1u] = 128u;
    src[i * 3u + 2u] = 255u;
  }

  std::vector<float> dst(3u * 8u * 8u, -1.0f);
  PreprocessTransform tf{};
  ASSERT_TRUE(prep.process(src.data(), 8u, 4u, 24u, pipeline::PixelFormat::kBGR8,
                           dst.data(), dst.size() * sizeof(float), tf));

  EXPECT_EQ(tf.src_width, 8u);
  EXPECT_EQ(tf.src_height, 4u);
  EXPECT_EQ(tf.dst_width, 8u);
  EXPECT_EQ(tf.dst_height, 8u);
  EXPECT_FLOAT_EQ(tf.scale_x, 1.0f);
  EXPECT_FLOAT_EQ(tf.scale_y, 1.0f);
  EXPECT_FLOAT_EQ(tf.pad_x, 0.0f);
  EXPECT_FLOAT_EQ(tf.pad_y, 2.0f);

  const float expected_pad = 114.0f / 255.0f;
  // Top padding row (y=0,1) and bottom padding row (y=6,7).
  EXPECT_NEAR(dst[0u * 64u + 0u * 8u + 3u], expected_pad, 1e-5f);
  EXPECT_NEAR(dst[0u * 64u + 7u * 8u + 3u], expected_pad, 1e-5f);
  // Active region row y=2 (BGR -> RGB swapped: C0=R=255, C1=G=128, C2=B=0).
  EXPECT_NEAR(dst[0u * 64u + 2u * 8u + 4u], 1.0f, 1e-5f);
  EXPECT_NEAR(dst[1u * 64u + 2u * 8u + 4u], 128.0f / 255.0f, 1e-5f);
  EXPECT_NEAR(dst[2u * 64u + 2u * 8u + 4u], 0.0f, 1e-5f);
}

TEST(PreprocessorTest, StretchNhwcBgrMeanStdAndCropWorkCorrectly) {
  const auto spec = make_input_spec(
      model_package::TensorLayout::kNhwc, model_package::ColorOrder::kBgr,
      model_package::ResizeMode::kStretch, 0u,
      model_package::NormalizationMode::kMeanStd, 4u, 6u);

  Preprocessor prep;
  ASSERT_TRUE(prep.configure(spec, 64u, 64u));

  // 12x8 RGB8 source; put distinct color inside crop [x=4..10, y=2..6] (6x4).
  std::vector<std::uint8_t> src(12u * 8u * 3u, 0u);
  for (std::uint32_t y = 2u; y < 6u; ++y) {
    for (std::uint32_t x = 4u; x < 10u; ++x) {
      const std::size_t idx = (y * 12u + x) * 3u;
      src[idx + 0u] = 255u;  // R
      src[idx + 1u] = 0u;    // G
      src[idx + 2u] = 127u;  // B
    }
  }

  std::vector<float> dst(4u * 6u * 3u, 0.0f);
  PreprocessTransform tf{};
  ASSERT_TRUE(prep.process_crop(src.data(), 12u, 8u, 36u, pipeline::PixelFormat::kRGB8,
                                CropRect{4u, 2u, 6u, 4u}, dst.data(), dst.size() * sizeof(float), tf));
  EXPECT_FLOAT_EQ(tf.pad_x, 0.0f);
  EXPECT_FLOAT_EQ(tf.pad_y, 0.0f);
  EXPECT_FLOAT_EQ(tf.scale_x, 1.0f);
  EXPECT_FLOAT_EQ(tf.scale_y, 1.0f);

  // Target order is BGR, normalization is (x/255 - mean[c]) / std[c].
  const float exp_b = (127.0f / 255.0f - 0.5f) / 0.5f;
  const float exp_g = (0.0f / 255.0f - 0.25f) / 0.5f;
  const float exp_r = (255.0f / 255.0f - 0.75f) / 0.25f;
  EXPECT_NEAR(dst[0], exp_b, 1e-4f);
  EXPECT_NEAR(dst[1], exp_g, 1e-4f);
  EXPECT_NEAR(dst[2], exp_r, 1e-4f);
}

TEST(PreprocessorTest, SupportsGray8Nv12AndYuv420SourceFormats) {
  const auto spec = make_input_spec(
      model_package::TensorLayout::kNchw, model_package::ColorOrder::kRgb,
      model_package::ResizeMode::kStretch, 0u,
      model_package::NormalizationMode::kScale, 4u, 4u);

  Preprocessor prep;
  ASSERT_TRUE(prep.configure(spec, 32u, 32u));
  std::vector<float> dst(3u * 4u * 4u, 0.0f);
  PreprocessTransform tf{};

  // Gray8: 4x4 value=128 -> all 3 channels ~ 128/255.
  std::vector<std::uint8_t> gray(16u, 128u);
  ASSERT_TRUE(prep.process(gray.data(), 4u, 4u, 4u, pipeline::PixelFormat::kGray8,
                           dst.data(), dst.size() * sizeof(float), tf));
  EXPECT_NEAR(dst[0], 128.0f / 255.0f, 1e-5f);
  EXPECT_NEAR(dst[16], 128.0f / 255.0f, 1e-5f);
  EXPECT_NEAR(dst[32], 128.0f / 255.0f, 1e-5f);

  // NV12: 4x4 neutral gray Y=128, U=128, V=128 -> R=G=B=128.
  std::vector<std::uint8_t> nv12(16u + 8u, 128u);
  ASSERT_TRUE(prep.process(nv12.data(), 4u, 4u, 4u, pipeline::PixelFormat::kNV12,
                           dst.data(), dst.size() * sizeof(float), tf));
  EXPECT_NEAR(dst[0], 128.0f / 255.0f, 2e-2f);
  EXPECT_NEAR(dst[16], 128.0f / 255.0f, 2e-2f);

  // YUV420 (I420): 4x4 neutral gray Y=128, U=128, V=128 -> R=G=B=128.
  std::vector<std::uint8_t> yuv420(16u + 4u + 4u, 128u);
  ASSERT_TRUE(prep.process(yuv420.data(), 4u, 4u, 4u, pipeline::PixelFormat::kYUV420,
                           dst.data(), dst.size() * sizeof(float), tf));
  EXPECT_NEAR(dst[0], 128.0f / 255.0f, 2e-2f);
  EXPECT_NEAR(dst[32], 128.0f / 255.0f, 2e-2f);
}

TEST(PreprocessorTest, HotPathPerformsZeroHeapAllocations) {
  const auto spec = make_input_spec(
      model_package::TensorLayout::kNchw, model_package::ColorOrder::kRgb,
      model_package::ResizeMode::kLetterbox, 114u,
      model_package::NormalizationMode::kScale, 16u, 16u);

  Preprocessor prep;
  ASSERT_TRUE(prep.configure(spec, 64u, 64u));

  std::vector<std::uint8_t> src(64u * 48u * 3u, 99u);
  std::vector<float> dst(1u * 3u * 16u * 16u, 0.0f);
  PreprocessTransform tf{};

  // Warm call.
  ASSERT_TRUE(prep.process(src.data(), 64u, 48u, 64u * 3u, pipeline::PixelFormat::kBGR8,
                           dst.data(), dst.size() * sizeof(float), tf));

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  for (int i = 0; i < 20; ++i) {
    ASSERT_TRUE(prep.process(src.data(), 64u, 48u, 64u * 3u, pipeline::PixelFormat::kBGR8,
                             dst.data(), dst.size() * sizeof(float), tf));
    ASSERT_TRUE(prep.process_crop(src.data(), 64u, 48u, 64u * 3u, pipeline::PixelFormat::kBGR8,
                                  CropRect{4u, 4u, 24u, 16u}, dst.data(),
                                  dst.size() * sizeof(float), tf));
  }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif
}

TEST(PreprocessorTest, NonUniformBilinearParityMeanStdBroadcastAndOutputDtypes) {
  auto fp16_to_fp32 = [](std::uint16_t h) noexcept -> float {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp = (h >> 10u) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t f_bits = 0;
    if (exp == 0u) {
      f_bits = sign;
    } else if (exp == 31u) {
      f_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
      f_bits = sign | ((exp + 127u - 15u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
  };

  // 1. Non-uniform 4x4 RGB8 gradient -> 2x2 stretch bilinear parity.
  std::vector<std::uint8_t> grad(4u * 4u * 3u);
  for (std::uint32_t y = 0u; y < 4u; ++y) {
    for (std::uint32_t x = 0u; x < 4u; ++x) {
      const std::size_t idx = (y * 4u + x) * 3u;
      grad[idx + 0u] = static_cast<std::uint8_t>(20u * x + 10u * y);
      grad[idx + 1u] = static_cast<std::uint8_t>(40u * y);
      grad[idx + 2u] = static_cast<std::uint8_t>(50u * x);
    }
  }
  {
    const auto spec = make_input_spec(
        model_package::TensorLayout::kNchw, model_package::ColorOrder::kRgb,
        model_package::ResizeMode::kStretch, 0u,
        model_package::NormalizationMode::kScale, 2u, 2u);
    Preprocessor prep;
    ASSERT_TRUE(prep.configure(spec, 16u, 16u));
    std::vector<float> dst(3u * 2u * 2u, 0.0f);
    PreprocessTransform tf{};
    ASSERT_TRUE(prep.process(grad.data(), 4u, 4u, 12u, pipeline::PixelFormat::kRGB8,
                             dst.data(), dst.size() * sizeof(float), tf));
    // Output (0,0) averages (0..1, 0..1): R=15, G=20, B=25.
    EXPECT_NEAR(dst[0 * 4 + 0], 15.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[1 * 4 + 0], 20.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[2 * 4 + 0], 25.0f / 255.0f, 1e-5f);
    // Output (1,0) averages (2..3, 0..1): R=55, G=20, B=125.
    EXPECT_NEAR(dst[0 * 4 + 1], 55.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[1 * 4 + 1], 20.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[2 * 4 + 1], 125.0f / 255.0f, 1e-5f);
    // Output (0,1) averages (0..1, 2..3): R=35, G=100, B=25.
    EXPECT_NEAR(dst[0 * 4 + 2], 35.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[1 * 4 + 2], 100.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[2 * 4 + 2], 25.0f / 255.0f, 1e-5f);
    // Output (1,1) averages (2..3, 2..3): R=75, G=100, B=125.
    EXPECT_NEAR(dst[0 * 4 + 3], 75.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[1 * 4 + 3], 100.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[2 * 4 + 3], 125.0f / 255.0f, 1e-5f);
  }

  // 2. Non-uniform 4x2 letterbox -> 4x4 with pad_value=114.
  {
    std::vector<std::uint8_t> rect(4u * 2u * 3u);
    for (std::uint32_t y = 0u; y < 2u; ++y) {
      for (std::uint32_t x = 0u; x < 4u; ++x) {
        const std::size_t idx = (y * 4u + x) * 3u;
        rect[idx + 0u] = static_cast<std::uint8_t>(40u * x + 20u * y);
        rect[idx + 1u] = static_cast<std::uint8_t>(30u * x);
        rect[idx + 2u] = static_cast<std::uint8_t>(60u * y);
      }
    }
    const auto spec = make_input_spec(
        model_package::TensorLayout::kNchw, model_package::ColorOrder::kRgb,
        model_package::ResizeMode::kLetterbox, 114u,
        model_package::NormalizationMode::kScale, 4u, 4u);
    Preprocessor prep;
    ASSERT_TRUE(prep.configure(spec, 16u, 16u));
    std::vector<float> dst(3u * 4u * 4u, 0.0f);
    PreprocessTransform tf{};
    ASSERT_TRUE(prep.process(rect.data(), 4u, 2u, 12u, pipeline::PixelFormat::kRGB8,
                             dst.data(), dst.size() * sizeof(float), tf));
    EXPECT_FLOAT_EQ(tf.pad_y, 1.0f);
    EXPECT_NEAR(dst[0 * 16 + 0 * 4 + 2], 114.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[0 * 16 + 3 * 4 + 2], 114.0f / 255.0f, 1e-5f);
    // Active row dy=1 (src y=0), dx=2: R=80, G=60, B=0.
    EXPECT_NEAR(dst[0 * 16 + 1 * 4 + 2], 80.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[1 * 16 + 1 * 4 + 2], 60.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(dst[2 * 16 + 1 * 4 + 2], 0.0f, 1e-5f);
  }

  // 3. mean_std_count=1 scalar broadcast normalization.
  {
    auto spec = make_input_spec(
        model_package::TensorLayout::kNhwc, model_package::ColorOrder::kRgb,
        model_package::ResizeMode::kStretch, 0u,
        model_package::NormalizationMode::kMeanStd, 4u, 4u);
    spec.normalization.mean_std_count = 1u;
    spec.normalization.mean = {0.5f, 0.0f, 0.0f, 0.0f};
    spec.normalization.std = {0.25f, 1.0f, 1.0f, 1.0f};
    Preprocessor prep;
    ASSERT_TRUE(prep.configure(spec, 16u, 16u));
    std::vector<float> dst(4u * 4u * 3u, 0.0f);
    PreprocessTransform tf{};
    ASSERT_TRUE(prep.process(grad.data(), 4u, 4u, 12u, pipeline::PixelFormat::kRGB8,
                             dst.data(), dst.size() * sizeof(float), tf));
    // Pixel (x=1, y=0): R=20, G=0, B=50.
    EXPECT_NEAR(dst[1 * 3 + 0], (20.0f / 255.0f - 0.5f) / 0.25f, 1e-4f);
    EXPECT_NEAR(dst[1 * 3 + 1], (0.0f / 255.0f - 0.5f) / 0.25f, 1e-4f);
    EXPECT_NEAR(dst[1 * 3 + 2], (50.0f / 255.0f - 0.5f) / 0.25f, 1e-4f);
  }

  // 4. Target dtypes: kUInt8, kInt8, and kFloat16.
  {
    auto spec_u8 = make_input_spec(
        model_package::TensorLayout::kNhwc, model_package::ColorOrder::kRgb,
        model_package::ResizeMode::kStretch, 0u,
        model_package::NormalizationMode::kScale, 4u, 4u, inference::DataType::kUInt8);
    spec_u8.normalization.scale = 1.0f;
    Preprocessor prep_u8;
    ASSERT_TRUE(prep_u8.configure(spec_u8, 16u, 16u));
    std::vector<std::uint8_t> dst_u8(4u * 4u * 3u, 0u);
    PreprocessTransform tf{};
    ASSERT_TRUE(prep_u8.process(grad.data(), 4u, 4u, 12u, pipeline::PixelFormat::kRGB8,
                                dst_u8.data(), dst_u8.size(), tf));
    EXPECT_EQ(dst_u8[1 * 3 + 0], 20u);
    EXPECT_EQ(dst_u8[1 * 3 + 1], 0u);
    EXPECT_EQ(dst_u8[1 * 3 + 2], 50u);

    auto spec_i8 = spec_u8;
    spec_i8.tensor.dtype = inference::DataType::kInt8;
    spec_i8.normalization.scale = 0.5f;
    Preprocessor prep_i8;
    ASSERT_TRUE(prep_i8.configure(spec_i8, 16u, 16u));
    std::vector<std::int8_t> dst_i8(4u * 4u * 3u, 0);
    ASSERT_TRUE(prep_i8.process(grad.data(), 4u, 4u, 12u, pipeline::PixelFormat::kRGB8,
                                dst_i8.data(), dst_i8.size(), tf));
    EXPECT_EQ(dst_i8[1 * 3 + 0], 10);
    EXPECT_EQ(dst_i8[1 * 3 + 1], 0);
    EXPECT_EQ(dst_i8[1 * 3 + 2], 25);

    auto spec_f16 = make_input_spec(
        model_package::TensorLayout::kNhwc, model_package::ColorOrder::kRgb,
        model_package::ResizeMode::kStretch, 0u,
        model_package::NormalizationMode::kScale, 4u, 4u, inference::DataType::kFloat16);
    Preprocessor prep_f16;
    ASSERT_TRUE(prep_f16.configure(spec_f16, 16u, 16u));
    std::vector<std::uint16_t> dst_f16(4u * 4u * 3u, 0u);
    ASSERT_TRUE(prep_f16.process(grad.data(), 4u, 4u, 12u, pipeline::PixelFormat::kRGB8,
                                 dst_f16.data(), dst_f16.size() * sizeof(std::uint16_t), tf));
    EXPECT_NEAR(fp16_to_fp32(dst_f16[1 * 3 + 0]), 20.0f / 255.0f, 1e-3f);
    EXPECT_NEAR(fp16_to_fp32(dst_f16[1 * 3 + 1]), 0.0f, 1e-4f);
    EXPECT_NEAR(fp16_to_fp32(dst_f16[1 * 3 + 2]), 50.0f / 255.0f, 1e-3f);
  }
}

}  // namespace edgealpr::vision::testing
