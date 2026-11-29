#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <new>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <unistd.h>

#include "edgealpr/io/jsonl_writer.hpp"
#include "edgealpr/io/signal_handler.hpp"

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

namespace edgealpr::io::testing {

namespace {

bool is_valid_rfc3339_utc(const std::string& ts) {
  // Matches ^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$
  if (ts.size() < 20 || ts.back() != 'Z') {
    return false;
  }
  auto is_digit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };
  for (std::size_t i : {0u, 1u, 2u, 3u, 5u, 6u, 8u, 9u, 11u, 12u, 14u, 15u, 17u, 18u}) {
    if (!is_digit(ts[i])) {
      return false;
    }
  }
  if (ts[4] != '-' || ts[7] != '-' || ts[10] != 'T' || ts[13] != ':' || ts[16] != ':') {
    return false;
  }
  if (ts.size() == 20) {
    return true;
  }
  if (ts[19] != '.' || ts.size() < 22) {
    return false;
  }
  for (std::size_t i = 20; i + 1 < ts.size(); ++i) {
    if (!is_digit(ts[i])) {
      return false;
    }
  }
  return true;
}

std::vector<std::string> read_all_lines(std::FILE* file) {
  std::fflush(file);
  std::rewind(file);
  std::vector<std::string> lines;
  char buf[4096];
  while (std::fgets(buf, sizeof(buf), file) != nullptr) {
    std::string line(buf);
    if (!line.empty() && line.back() == '\n') {
      line.pop_back();
    }
    lines.push_back(std::move(line));
  }
  return lines;
}

}  // namespace

TEST(JsonlWriterTest, FormatsValidCompactContractDLogRecordsAndEscapesStrings) {
  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  JsonlWriter writer(tmp);
  pipeline::DetectionResult result{};
  result.seq_no = 7;
  result.boxes.push_back(
      pipeline::DetectionBox{pipeline::BoundingBox{12.5f, 34.25f, 112.5f, 84.75f}, 0.945f});
  result.track_ids.push_back(42u);
  result.ocr_results.push_back(pipeline::OcrResult{"51A-\"12\\34\"\n", 0.99f});

  // Zero-OCR entry should be skipped cleanly while confirmed entry emits 1 line.
  result.boxes.push_back(
      pipeline::DetectionBox{pipeline::BoundingBox{1.0f, 2.0f, 3.0f, 4.0f}, 0.50f});
  result.track_ids.push_back(43u);
  result.ocr_results.push_back(std::nullopt);

  EXPECT_TRUE(writer.write_result(result, "0.1.0", "fake"));
  writer.flush();
  EXPECT_EQ(writer.records_written(), 1u);

  const auto lines = read_all_lines(tmp);
  std::fclose(tmp);

  ASSERT_EQ(lines.size(), 1u);
  const auto j = nlohmann::json::parse(lines[0]);
  EXPECT_EQ(j.size(), 7u);

  EXPECT_TRUE(is_valid_rfc3339_utc(j.at("wall_ts_utc").get<std::string>()));
  EXPECT_EQ(j.at("track_id").get<std::uint64_t>(), 42u);
  EXPECT_EQ(j.at("plate_text").get<std::string>(), "51A-\"12\\34\"\n");
  EXPECT_NEAR(j.at("confidence").get<double>(), 0.945, 1e-3);
  EXPECT_EQ(j.at("model_package_version").get<std::string>(), "0.1.0");
  EXPECT_EQ(j.at("backend_name").get<std::string>(), "fake");

  const auto& bbox = j.at("bbox");
  EXPECT_EQ(bbox.size(), 4u);
  EXPECT_NEAR(bbox.at("x1").get<double>(), 12.5, 1e-3);
  EXPECT_NEAR(bbox.at("y1").get<double>(), 34.25, 1e-3);
  EXPECT_NEAR(bbox.at("x2").get<double>(), 112.5, 1e-3);
  EXPECT_NEAR(bbox.at("y2").get<double>(), 84.75, 1e-3);
}

TEST(JsonlWriterTest, ZeroDetectionsReturnsTrueWithoutEmittingLines) {
  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  JsonlWriter writer(tmp);
  pipeline::DetectionResult empty{};
  EXPECT_TRUE(writer.write_result(empty, "0.1.0", "fake"));
  EXPECT_EQ(writer.records_written(), 0u);

  const auto lines = read_all_lines(tmp);
  std::fclose(tmp);
  EXPECT_TRUE(lines.empty());
}

TEST(JsonlWriterTest, HandlesInjectedWriteErrorAndFileOutputWithoutThrowing) {
  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  JsonlWriter writer(tmp);
  writer.set_inject_write_error(true);

  pipeline::DetectionResult result{};
  result.boxes.push_back(
      pipeline::DetectionBox{pipeline::BoundingBox{1.0f, 2.0f, 3.0f, 4.0f}, 0.9f});
  result.track_ids.push_back(1u);
  result.ocr_results.push_back(pipeline::OcrResult{"51A-12345", 0.9f});

  EXPECT_FALSE(writer.write_result(result, "0.1.0", "fake"));
  EXPECT_EQ(writer.records_written(), 0u);
  std::fclose(tmp);

  const std::string path = "/tmp/edgealpr_test_jsonl_writer.jsonl";
  std::remove(path.c_str());
  {
    JsonlWriter file_writer(path);
    EXPECT_TRUE(file_writer.write_result(result, "0.1.0", "fake"));
    file_writer.flush();
    EXPECT_EQ(file_writer.records_written(), 1u);
  }
  std::ifstream ifs(path);
  std::string line;
  ASSERT_TRUE(static_cast<bool>(std::getline(ifs, line)));
  const auto j = nlohmann::json::parse(line);
  EXPECT_EQ(j.at("plate_text").get<std::string>(), "51A-12345");
  std::remove(path.c_str());
}

TEST(JsonlWriterTest, ZeroHeapAllocationsOnHotPath) {
  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  JsonlWriter writer(tmp);
  pipeline::DetectionResult result{};
  result.boxes.push_back(
      pipeline::DetectionBox{pipeline::BoundingBox{10.0f, 20.0f, 100.0f, 60.0f}, 0.92f});
  result.track_ids.push_back(5u);
  result.ocr_results.push_back(pipeline::OcrResult{"51A-99999", 0.95f});

  // Warm call.
  ASSERT_TRUE(writer.write_result(result, "0.1.0", "fake"));

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  for (int i = 0; i < 50; ++i) {
    ASSERT_TRUE(writer.write_result(result, "0.1.0", "fake"));
  }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif
  std::fclose(tmp);
}

TEST(JsonlWriterTest, BrokenPipeReturnsFalseWithoutSigpipeTermination) {
  SignalHandler signal_handler;

  std::array<int, 2> pipe_fds{-1, -1};
  ASSERT_EQ(::pipe(pipe_fds.data()), 0);
  ::close(pipe_fds[0]);

  std::FILE* broken = ::fdopen(pipe_fds[1], "w");
  if (broken == nullptr) {
    ::close(pipe_fds[1]);
    FAIL() << "fdopen failed";
  }
  std::setvbuf(broken, nullptr, _IONBF, 0);

  JsonlWriter writer(broken);
  pipeline::DetectionResult result{};
  result.boxes.push_back(
      pipeline::DetectionBox{pipeline::BoundingBox{1.0f, 2.0f, 3.0f, 4.0f}, 0.9f});
  result.track_ids.push_back(1u);
  result.ocr_results.push_back(pipeline::OcrResult{"51A-12345", 0.9f});

  EXPECT_FALSE(writer.write_result(result, "0.1.0", "fake"));
  EXPECT_EQ(writer.records_written(), 0u);
  std::fclose(broken);
}

}  // namespace edgealpr::io::testing
