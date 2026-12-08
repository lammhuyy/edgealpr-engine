#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "edgealpr/tracker/tracker.hpp"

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

namespace edgealpr::tracker::testing {

namespace {

pipeline::DetectionBox make_box(float x1, float y1, float x2, float y2, float conf = 0.9f) {
  return pipeline::DetectionBox{pipeline::BoundingBox{x1, y1, x2, y2}, conf};
}

}  // namespace

TEST(TrackerTest, ComputesIouAndRejectsInvalidConfigurations) {
  const pipeline::BoundingBox a{0.0f, 0.0f, 10.0f, 10.0f};
  const pipeline::BoundingBox b{5.0f, 0.0f, 15.0f, 10.0f};
  const pipeline::BoundingBox disjoint{20.0f, 20.0f, 30.0f, 30.0f};
  const pipeline::BoundingBox invalid{10.0f, 0.0f, 10.0f, 10.0f};

  EXPECT_NEAR(compute_iou(a, a), 1.0f, 1e-6f);
  EXPECT_NEAR(compute_iou(a, b), 50.0f / 150.0f, 1e-5f);
  EXPECT_FLOAT_EQ(compute_iou(a, disjoint), 0.0f);
  EXPECT_FLOAT_EQ(compute_iou(a, invalid), 0.0f);

  Tracker tracker;
  std::string err;
  EXPECT_FALSE(tracker.configure(TrackerConfig{0, 3, 15, 0.3f}, 64, &err));
  EXPECT_FALSE(tracker.configure(TrackerConfig{1025, 3, 15, 0.3f}, 64, &err));
  EXPECT_FALSE(tracker.configure(TrackerConfig{64, 0, 15, 0.3f}, 64, &err));
  EXPECT_FALSE(tracker.configure(TrackerConfig{64, 3, 0, 0.3f}, 64, &err));
  EXPECT_FALSE(tracker.configure(TrackerConfig{64, 3, 15, -0.1f}, 64, &err));
  EXPECT_FALSE(tracker.configure(TrackerConfig{64, 3, 15, 1.1f}, 64, &err));
  EXPECT_FALSE(tracker.configure(
      TrackerConfig{64, 3, 15, std::numeric_limits<float>::quiet_NaN()}, 64, &err));
  EXPECT_FALSE(tracker.configure(TrackerConfig{64, 3, 15, 0.3f}, 0, &err));
}

TEST(TrackerTest, BirthsTentativeTrackAndConfirmsAfterNConsecutiveFrames) {
  Tracker tracker;
  ASSERT_TRUE(tracker.configure(TrackerConfig{64, 3, 15, 0.3f}, 64));
  TrackerUpdateResult out;
  tracker.reserve_update_result(out);

  // Frame 1: birth (tentative, hits = 1).
  const auto f1 = make_box(100.0f, 100.0f, 200.0f, 140.0f);
  tracker.update(&f1, 1, out);
  ASSERT_EQ(out.det_to_track_slot.size(), 1u);
  const Track* t = tracker.track_at(out.det_to_track_slot[0]);
  ASSERT_NE(t, nullptr);
  const std::uint64_t tid = t->track_id;
  EXPECT_FALSE(t->confirmed);
  EXPECT_EQ(t->consecutive_hits, 1u);

  // Frame 2: matched (tentative, hits = 2).
  const auto f2 = make_box(104.0f, 101.0f, 204.0f, 141.0f);
  tracker.update(&f2, 1, out);
  t = tracker.track_at(out.det_to_track_slot[0]);
  ASSERT_NE(t, nullptr);
  EXPECT_EQ(t->track_id, tid);
  EXPECT_FALSE(t->confirmed);
  EXPECT_EQ(t->consecutive_hits, 2u);

  // Frame 3: missed -> resets tentative consecutive_hits to 0.
  tracker.update(nullptr, 0, out);
  t = tracker.track_at(0);
  ASSERT_NE(t, nullptr);
  EXPECT_FALSE(t->confirmed);
  EXPECT_EQ(t->consecutive_hits, 0u);
  EXPECT_EQ(t->missed_frames, 1u);

  // Frames 4, 5, 6: 3 consecutive matches -> confirmed on frame 6.
  for (int k = 1; k <= 3; ++k) {
    tracker.update(&f2, 1, out);
    t = tracker.track_at(out.det_to_track_slot[0]);
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->track_id, tid);
    EXPECT_EQ(t->confirmed, k == 3);
  }
  EXPECT_EQ(tracker.stats().tracks_created, 1u);
  EXPECT_EQ(tracker.stats().tracks_confirmed, 1u);
}

TEST(TrackerTest, GreedyOneToOneAssociationPreventsDuplicateMatchesAcrossMultiplePlates) {
  Tracker tracker;
  ASSERT_TRUE(tracker.configure(TrackerConfig{64, 2, 15, 0.3f}, 64));
  TrackerUpdateResult out;
  tracker.reserve_update_result(out);

  const pipeline::DetectionBox frame1[2] = {
      make_box(10.0f, 10.0f, 110.0f, 50.0f),
      make_box(80.0f, 10.0f, 180.0f, 50.0f),
  };
  tracker.update(frame1, 2, out);
  const std::uint64_t id0 = tracker.track_at(out.det_to_track_slot[0])->track_id;
  const std::uint64_t id1 = tracker.track_at(out.det_to_track_slot[1])->track_id;
  EXPECT_NE(id0, id1);

  // Reversed detection order + slight motion still associates one-to-one without swapping/merging.
  const pipeline::DetectionBox frame2[2] = {
      make_box(82.0f, 10.0f, 182.0f, 50.0f),
      make_box(12.0f, 10.0f, 112.0f, 50.0f),
  };
  tracker.update(frame2, 2, out);
  ASSERT_EQ(out.det_to_track_slot.size(), 2u);
  EXPECT_NE(out.det_to_track_slot[0], out.det_to_track_slot[1]);
  EXPECT_EQ(tracker.track_at(out.det_to_track_slot[0])->track_id, id1);
  EXPECT_EQ(tracker.track_at(out.det_to_track_slot[1])->track_id, id0);
}

TEST(TrackerTest, SurvivesOcclusionBelowMAndExpiresAtMWearingSlotReuse) {
  Tracker tracker;
  ASSERT_TRUE(tracker.configure(TrackerConfig{64, 3, 15, 0.3f}, 64));
  TrackerUpdateResult out;
  tracker.reserve_update_result(out);

  const auto box = make_box(50.0f, 50.0f, 150.0f, 90.0f);
  for (int i = 0; i < 3; ++i) {
    tracker.update(&box, 1, out);
  }
  const std::size_t slot = out.det_to_track_slot[0];
  const std::uint64_t orig_id = tracker.track_at(slot)->track_id;
  EXPECT_TRUE(tracker.track_at(slot)->confirmed);

  // 14 missed frames (< M=15) -> track survives occlusion.
  for (int m = 0; m < 14; ++m) {
    tracker.update(nullptr, 0, out);
    EXPECT_TRUE(out.expired_tracks.empty());
  }
  const Track* occluded = tracker.track_at(slot);
  ASSERT_NE(occluded, nullptr);
  EXPECT_EQ(occluded->missed_frames, 14u);

  // Reappears on frame 15 -> re-associates to orig_id and resets missed_frames = 0.
  tracker.update(&box, 1, out);
  EXPECT_EQ(out.det_to_track_slot[0], slot);
  EXPECT_EQ(tracker.track_at(slot)->track_id, orig_id);
  EXPECT_EQ(tracker.track_at(slot)->missed_frames, 0u);

  // Now miss 15 consecutive frames -> expires on the 15th miss.
  for (int m = 1; m <= 14; ++m) {
    tracker.update(nullptr, 0, out);
    EXPECT_TRUE(out.expired_tracks.empty());
  }
  tracker.update(nullptr, 0, out);
  ASSERT_EQ(out.expired_tracks.size(), 1u);
  EXPECT_EQ(out.expired_tracks[0].track_id, orig_id);
  EXPECT_EQ(tracker.track_at(slot), nullptr);
  EXPECT_EQ(tracker.active_count(), 0u);
  EXPECT_EQ(tracker.stats().tracks_expired, 1u);

  // New detection reuses freed slot with a brand-new track ID.
  tracker.update(&box, 1, out);
  EXPECT_EQ(out.det_to_track_slot[0], slot);
  EXPECT_GT(tracker.track_at(slot)->track_id, orig_id);
}

TEST(TrackerTest, FixedCapacity64IgnoresAndCountsOverflowWithZeroHotPathAllocs) {
  Tracker tracker;
  ASSERT_TRUE(tracker.configure(TrackerConfig{64, 3, 15, 0.3f}, 64));
  TrackerUpdateResult out;
  tracker.reserve_update_result(out);
  std::vector<Track> flushed;
  flushed.reserve(64);

  // Fill all 64 slots across 2 frames of 32 non-overlapping boxes (within 64 detections/frame).
  std::vector<pipeline::DetectionBox> batch_a;
  std::vector<pipeline::DetectionBox> batch_b;
  for (int i = 0; i < 32; ++i) {
    const float x = static_cast<float>(i) * 30.0f;
    batch_a.push_back(make_box(x, 0.0f, x + 20.0f, 20.0f));
    batch_b.push_back(make_box(x, 100.0f, x + 20.0f, 120.0f));
  }

  tracker.update(batch_a.data(), batch_a.size(), out);
  tracker.update(batch_b.data(), batch_b.size(), out);
  EXPECT_EQ(tracker.active_count(), 64u);
  EXPECT_EQ(tracker.stats().tracks_dropped_capacity, 0u);

  // Re-send batch_a + 3 new unmatched boxes while full -> new boxes ignored & counted.
  std::vector<pipeline::DetectionBox> full_plus_extra = batch_a;
  full_plus_extra.push_back(make_box(5000.0f, 5000.0f, 5040.0f, 5020.0f));
  full_plus_extra.push_back(make_box(5200.0f, 5000.0f, 5240.0f, 5020.0f));
  full_plus_extra.push_back(make_box(5400.0f, 5000.0f, 5440.0f, 5020.0f));

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  tracker.update(full_plus_extra.data(), full_plus_extra.size(), out);
  tracker.flush_active(flushed);
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif

  EXPECT_EQ(tracker.active_count(), 64u);
  EXPECT_EQ(tracker.stats().tracks_dropped_capacity, 3u);
  EXPECT_EQ(out.det_to_track_slot[32], kNoTrackSlot);
  EXPECT_EQ(out.det_to_track_slot[33], kNoTrackSlot);
  EXPECT_EQ(out.det_to_track_slot[34], kNoTrackSlot);

  // Confirm batch_a on 3rd consecutive hit (full_plus_extra was hit 1) -> flush_active returns 32 confirmed tracks.
  tracker.update(batch_a.data(), batch_a.size(), out);
  tracker.update(batch_a.data(), batch_a.size(), out);
  tracker.flush_active(flushed);
  EXPECT_EQ(flushed.size(), 32u);
}

}  // namespace edgealpr::tracker::testing
