#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "edgealpr/core/thread_pinning.hpp"
#include "edgealpr/io/log_writer/async_log_writer.hpp"
#include "log_record_schema_validator.hpp"

#if defined(EDGEALPR_ENABLE_ALLOC_TRAP) && !defined(__SANITIZE_ADDRESS__) && \
    !defined(__SANITIZE_THREAD__)
#define EDGEALPR_ACTIVE_ALLOC_TRAP 1
#endif

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
namespace {
thread_local bool t_trap_allocs{false};
std::atomic<std::uint64_t> g_hot_allocs{0};
}  // namespace

void* operator new(std::size_t size) {
  if (t_trap_allocs) {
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

namespace edgealpr::io::log_writer::testing {

namespace {

core::FinalizedTrackRecord make_finalized(std::uint64_t tid,
                                          const std::string& plate,
                                          float conf) {
  core::FinalizedTrackRecord rec{};
  rec.track_id = tid;
  const std::size_t n = std::min(plate.size(), rec.plate_text.size());
  std::memcpy(rec.plate_text.data(), plate.data(), n);
  rec.plate_text_len = static_cast<std::uint8_t>(n);
  rec.confidence = conf;
  rec.bbox = pipeline::BoundingBox{10.5f, 20.25f, 110.5f, 60.75f};
  return rec;
}

std::vector<std::string> read_lines_if_exists(const std::filesystem::path& p) {
  std::vector<std::string> lines;
  std::ifstream ifs(p);
  if (!ifs.is_open()) {
    return lines;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  return lines;
}

}  // namespace

TEST(AsyncLogWriterTest, EnqueuesZeroAllocOnT3FormatsViaNlohmannJsonAndValidatesAgainstSchema) {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "edgealpr_test_async_lw_basic";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const std::filesystem::path log_path = tmp_dir / "plates.jsonl";

  const auto allowed = core::get_allowed_cpu_cores();
  ASSERT_FALSE(allowed.empty());

  AsyncLogWriterConfig cfg{};
  cfg.file.path = log_path.string();
  cfg.file.max_file_size_bytes = 1024ULL * 1024ULL;
  cfg.file.max_rotated_files = 3;
  cfg.queue_capacity = 16;
  cfg.gated_mode = true;
  cfg.pin_thread = true;
  cfg.log_writer_core = allowed.back();
  cfg.model_package_version = "0.1.0";
  cfg.backend_name = "onnxruntime";

  AsyncLogWriter writer(cfg);
  writer.start();
  EXPECT_EQ(writer.pinned_core(), allowed.back());

  const auto rec1 = make_finalized(1u, "51A-12345", 0.92f);
  const auto rec2 = make_finalized(2u, "51Đ-999\"88\"", 0.88f);

  // Warm call before trapping T3 caller allocations.
  ASSERT_TRUE(writer.write_finalized_records(&rec1, 1u, "0.1.0", "onnxruntime"));

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  t_trap_allocs = true;
#endif
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(writer.write_finalized_records(&rec2, 1u, "0.1.0", "onnxruntime"));
  }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  t_trap_allocs = false;
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif

  writer.stop();
  const auto stats = writer.log_writer_stats();
  EXPECT_EQ(stats.queue.counters.enqueued, 9u);
  EXPECT_EQ(stats.queue.counters.dropped, 0u);
  EXPECT_EQ(stats.records_written, 9u);
  EXPECT_EQ(stats.write_errors, 0u);

  const auto lines = read_lines_if_exists(log_path);
  ASSERT_EQ(lines.size(), 9u);

#ifdef EDGEALPR_SOURCE_DIR
  const auto validator = edgealpr::testing::LogRecordSchemaValidator::load_from_file(
      edgealpr::testing::LogRecordSchemaValidator::default_schema_path(EDGEALPR_SOURCE_DIR));
  for (const auto& line : lines) {
    std::string err;
    EXPECT_TRUE(validator.validate_line(line, &err)) << err << " line=" << line;
  }
#endif

  std::filesystem::remove_all(tmp_dir);
}

TEST(AsyncLogWriterTest, DropNewestCountsSaturationAndRecoversFromWriteErrors) {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "edgealpr_test_async_lw_drops";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const std::filesystem::path log_path = tmp_dir / "plates.jsonl";

  AsyncLogWriterConfig cfg{};
  cfg.file.path = log_path.string();
  cfg.queue_capacity = 2u;
  cfg.gated_mode = true;
  cfg.pin_thread = false;
  cfg.model_package_version = "0.1.0";
  cfg.backend_name = "fake";

  AsyncLogWriter writer(cfg);
  writer.set_simulated_delay(std::chrono::milliseconds(15));
  writer.start();

  // Rapidly burst 30 records into a 2-slot queue -> most dropped with drop-newest without blocking.
  const auto t0 = std::chrono::steady_clock::now();
  for (std::uint64_t i = 1; i <= 30; ++i) {
    const auto rec = make_finalized(i, "51A-12345", 0.9f);
    EXPECT_TRUE(writer.write_finalized_records(&rec, 1u, "0.1.0", "fake"));
  }
  const auto elapsed = std::chrono::steady_clock::now() - t0;
  EXPECT_LT(elapsed, std::chrono::milliseconds(50));

  writer.stop();
  const auto stats = writer.log_writer_stats();
  EXPECT_GT(stats.queue.counters.dropped, 0u);
  EXPECT_EQ(stats.queue.counters.enqueued + stats.queue.counters.dropped, 30u);
  EXPECT_EQ(stats.records_written, stats.queue.counters.enqueued);

  // Also test write-error injection (simulated disk full) + recovery.
  const std::filesystem::path err_path = tmp_dir / "err.jsonl";
  AsyncLogWriterConfig err_cfg = cfg;
  err_cfg.file.path = err_path.string();
  err_cfg.queue_capacity = 8u;
  AsyncLogWriter err_writer(err_cfg);
  err_writer.set_inject_write_error(true);
  err_writer.start();

  const auto r1 = make_finalized(1u, "51A-11111", 0.9f);
  EXPECT_TRUE(err_writer.write_finalized_records(&r1, 1u, "0.1.0", "fake"));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  err_writer.set_inject_write_error(false);
  const auto r2 = make_finalized(2u, "51A-22222", 0.95f);
  EXPECT_TRUE(err_writer.write_finalized_records(&r2, 1u, "0.1.0", "fake"));
  err_writer.stop();

  const auto estats = err_writer.log_writer_stats();
  EXPECT_EQ(estats.write_errors, 1u);
  EXPECT_EQ(estats.records_written, 1u);

  std::filesystem::remove_all(tmp_dir);
}

TEST(AsyncLogWriterTest, RotatesBySizeWithoutSplittingJsonLinesAcrossArchives) {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "edgealpr_test_async_lw_rotate";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const std::filesystem::path log_path = tmp_dir / "plates.jsonl";

  AsyncLogWriterConfig cfg{};
  cfg.file.path = log_path.string();
  // ~180 bytes per JSON line -> max_file_size_bytes = 400 forces frequent rotation (~2 lines/file).
  cfg.file.max_file_size_bytes = 400u;
  cfg.file.max_rotated_files = 2u;
  cfg.queue_capacity = 64u;
  cfg.gated_mode = true;
  cfg.pin_thread = false;
  cfg.model_package_version = "0.1.0";
  cfg.backend_name = "fake";

  AsyncLogWriter writer(cfg);
  writer.start();

  for (std::uint64_t i = 1; i <= 12; ++i) {
    const auto rec = make_finalized(i, "51A-77777", 0.88f);
    ASSERT_TRUE(writer.write_finalized_records(&rec, 1u, "0.1.0", "fake"));
  }
  writer.stop();

  const auto stats = writer.log_writer_stats();
  EXPECT_EQ(stats.records_written, 12u);
  EXPECT_GT(stats.rotations, 0u);
  EXPECT_TRUE(std::filesystem::exists(log_path));
  EXPECT_TRUE(std::filesystem::exists(log_path.string() + ".1"));
  EXPECT_TRUE(std::filesystem::exists(log_path.string() + ".2"));
  EXPECT_FALSE(std::filesystem::exists(log_path.string() + ".3"));

#ifdef EDGEALPR_SOURCE_DIR
  const auto validator = edgealpr::testing::LogRecordSchemaValidator::load_from_file(
      edgealpr::testing::LogRecordSchemaValidator::default_schema_path(EDGEALPR_SOURCE_DIR));
  for (const auto& p : {log_path,
                        std::filesystem::path(log_path.string() + ".1"),
                        std::filesystem::path(log_path.string() + ".2")}) {
    const auto lines = read_lines_if_exists(p);
    EXPECT_FALSE(lines.empty());
    for (const auto& line : lines) {
      std::string err;
      EXPECT_TRUE(validator.validate_line(line, &err)) << err << " file=" << p;
    }
  }
#endif

  std::filesystem::remove_all(tmp_dir);
}

TEST(AsyncLogWriterTest, RejectsDisallowedPinCoreAtStart) {
  const std::filesystem::path log_path =
      std::filesystem::temp_directory_path() / "edgealpr_test_async_lw_pin.jsonl";
  std::remove(log_path.c_str());

  AsyncLogWriterConfig cfg{};
  cfg.file.path = log_path.string();
  cfg.queue_capacity = 4u;
  cfg.pin_thread = true;
  cfg.log_writer_core = 99999;

  AsyncLogWriter writer(cfg);
  EXPECT_THROW(writer.start(), core::PinningError);
  std::remove(log_path.c_str());
}

TEST(AsyncLogWriterTest, FlushDrainsQueuedRecordsSanitizesNonFiniteBboxAndCountsSerializationErrors) {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "edgealpr_test_async_lw_flush";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const std::filesystem::path log_path = tmp_dir / "plates.jsonl";

  AsyncLogWriterConfig cfg{};
  cfg.file.path = log_path.string();
  cfg.queue_capacity = 8u;
  cfg.gated_mode = true;
  cfg.pin_thread = false;
  cfg.model_package_version = "0.1.0";
  cfg.backend_name = "fake";

  AsyncLogWriter writer(cfg);
  writer.start();

  core::FinalizedTrackRecord nan_bbox = make_finalized(1u, "51A-12345", 0.91f);
  nan_bbox.bbox.x1 = std::numeric_limits<float>::quiet_NaN();
  nan_bbox.bbox.y2 = std::numeric_limits<float>::infinity();
  ASSERT_TRUE(writer.write_finalized_records(&nan_bbox, 1u, "0.1.0", "fake"));

  // Invalid UTF-8 triggers nlohmann::json::type_error during dump() inside T3_helper.
  core::FinalizedTrackRecord bad_utf8{};
  bad_utf8.track_id = 2u;
  bad_utf8.plate_text[0] = '\xC3';
  bad_utf8.plate_text[1] = '\x28';
  bad_utf8.plate_text_len = 2u;
  bad_utf8.confidence = 0.85f;
  bad_utf8.bbox = pipeline::BoundingBox{1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_TRUE(writer.write_finalized_records(&bad_utf8, 1u, "0.1.0", "fake"));

  writer.flush();
  const auto stats = writer.log_writer_stats();
  EXPECT_EQ(stats.records_written, 1u);
  EXPECT_EQ(stats.write_errors, 1u);

  // stop() remains idempotent after flush().
  writer.stop();

  const auto lines = read_lines_if_exists(log_path);
  ASSERT_EQ(lines.size(), 1u);
  const auto parsed = nlohmann::json::parse(lines[0]);
  EXPECT_DOUBLE_EQ(parsed.at("bbox").at("x1").get<double>(), 0.0);
  EXPECT_DOUBLE_EQ(parsed.at("bbox").at("y2").get<double>(), 0.0);
#ifdef EDGEALPR_SOURCE_DIR
  const auto validator = edgealpr::testing::LogRecordSchemaValidator::load_from_file(
      edgealpr::testing::LogRecordSchemaValidator::default_schema_path(EDGEALPR_SOURCE_DIR));
  std::string err;
  EXPECT_TRUE(validator.validate_line(lines[0], &err)) << err;
#endif

  std::filesystem::remove_all(tmp_dir);
}

}  // namespace edgealpr::io::log_writer::testing
