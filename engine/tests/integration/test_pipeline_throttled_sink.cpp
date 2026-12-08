#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/log_writer/async_log_writer.hpp"
#include "edgealpr/io/synthetic_source.hpp"
#include "../unit/log_record_schema_validator.hpp"

namespace edgealpr::integration::testing {

namespace {

core::PipelineMetrics run_with_sink_delay(const std::filesystem::path& log_path,
                                          std::chrono::microseconds sink_delay) {
  core::PipelineOptions opts{};
  opts.width = 160u;
  opts.height = 120u;
  opts.fps = 120.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 16u;
  opts.q1_capacity = 4u;
  opts.q2_capacity = 4u;
  opts.pin_threads = false;
  opts.model_package_version = "0.1.0";
  opts.backend_name = "fake";

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);

  backends::FakeBackendConfig be_cfg{};
  be_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{20.0f, 30.0f, 100.0f, 60.0f},
          0.95f,
          1u,
          "51A-12345",
      }},
  };
  be_cfg.simulated_latency = std::chrono::milliseconds(1);
  auto backend = std::make_unique<backends::FakeBackend>(std::move(be_cfg));
  EXPECT_TRUE(backend->load(backends::make_default_model_spec(
                                opts.width, opts.height, 3u,
                                inference::Precision::kFp32,
                                inference::DataType::kUInt8))
                  .ok());

  io::log_writer::AsyncLogWriterConfig lw_cfg{};
  lw_cfg.file.path = log_path.string();
  lw_cfg.file.max_file_size_bytes = 10ULL * 1024ULL * 1024ULL;
  lw_cfg.file.max_rotated_files = 3u;
  lw_cfg.queue_capacity = 4u;
  lw_cfg.gated_mode = false;
  lw_cfg.pin_thread = false;
  lw_cfg.model_package_version = opts.model_package_version;
  lw_cfg.backend_name = opts.backend_name;

  auto sink = std::make_unique<io::log_writer::AsyncLogWriter>(std::move(lw_cfg));
  sink->set_simulated_delay(sink_delay);

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));
  pipeline.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  pipeline.stop();
  return pipeline.collect_metrics();
}

}  // namespace

TEST(PipelineThrottledSinkTest, SlowDiskDropsAndCountsWithoutStallingInferenceStage) {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "edgealpr_test_throttled_sink";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const std::filesystem::path fast_log = tmp_dir / "fast.jsonl";
  const std::filesystem::path slow_log = tmp_dir / "slow.jsonl";

  const auto fast_metrics = run_with_sink_delay(fast_log, std::chrono::microseconds(0));
  const auto slow_metrics = run_with_sink_delay(slow_log, std::chrono::milliseconds(25));

  EXPECT_TRUE(fast_metrics.accounting_ok());
  EXPECT_EQ(fast_metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_EQ(fast_metrics.log_queue.counters.dropped, 0u);

  EXPECT_TRUE(slow_metrics.accounting_ok());
  EXPECT_EQ(slow_metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_GT(slow_metrics.frames_processed, 20u);
  EXPECT_GT(slow_metrics.log_queue.counters.dropped, 0u);
  EXPECT_EQ(slow_metrics.log_queue.counters.enqueued + slow_metrics.log_queue.counters.dropped,
            slow_metrics.frames_processed);
  EXPECT_EQ(slow_metrics.log_records_written, slow_metrics.log_queue.counters.enqueued);

  // Stage 2 inference latency must not inherit the 25,000 us disk stall.
  const auto fast_s2 = fast_metrics.stage2_inference.summarize();
  const auto slow_s2 = slow_metrics.stage2_inference.summarize();
  EXPECT_LT(slow_s2.p50_us, 5000.0);
  EXPECT_LT(slow_s2.p95_us, 5000.0);
  EXPECT_NEAR(slow_s2.p50_us, fast_s2.p50_us, 1500.0);

#ifdef EDGEALPR_SOURCE_DIR
  const auto validator = edgealpr::testing::LogRecordSchemaValidator::load_from_file(
      edgealpr::testing::LogRecordSchemaValidator::default_schema_path(EDGEALPR_SOURCE_DIR));
  std::ifstream ifs(slow_log);
  std::string line;
  std::size_t line_count = 0;
  while (std::getline(ifs, line)) {
    if (line.empty()) {
      continue;
    }
    std::string err;
    EXPECT_TRUE(validator.validate_line(line, &err)) << err;
    ++line_count;
  }
  EXPECT_EQ(line_count, slow_metrics.log_records_written);
#endif

  std::filesystem::remove_all(tmp_dir);
}

}  // namespace edgealpr::integration::testing
