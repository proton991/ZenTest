#include "Graphics/RenderCore/StreamingView.h"
#include "Graphics/RenderCore/GeometryPagePool.h"
#include <future>
#include "ZenAsset/Reader/GeometryPages.h"
#include <gtest/gtest.h>
#include <array>

namespace
{
using namespace zen;
using namespace zen::rc;

std::array<zenasset::GeometryLevel, 3> Section()
{
    std::array<zenasset::GeometryLevel, 3> levels{};
    levels[0].bounds      = {zenasset::Vec3(-0.1f), zenasset::Vec3(0.1f)};
    levels[1].objectError = 0.02f;
    levels[2].objectError = 0.08f;
    return levels;
}

Mat4 At(float depth)
{
    return glm::translate(Mat4(1), Vec3(0, 0, -depth));
}

TEST(GeometryStreamingTests, HoldsTheBandButDoesNotDelayPromotionOrCameraCuts)
{
    const StreamingView view(Mat4(1), glm::perspective(glm::radians(90.0f), 1.0f, 0.01f, 1000.0f), 1000, 1000);
    const std::array<zenasset::GeometryLevel, 3> levels    = Section();
    uint32_t                                     previous  = UINT32_MAX;
    uint32_t                                     crossings = 0;
    for (int i = 0; i < 240; ++i)
    {
        const float          depth   = 9.0f + 0.05f * (60 - std::abs(60 - i % 120));
        const GeometryDemand demand  = view.SelectGeometry(levels, At(depth), previous, 1.0f);
        crossings                   += previous != UINT32_MAX && demand.level != previous;
        previous                     = demand.level;
    }
    EXPECT_EQ(crossings, 0u);
    const GeometryDemand first = view.SelectGeometry(levels, At(13), previous, 1.0f);
    EXPECT_EQ(first.level, 1u);
    EXPECT_NEAR(first.projectedError, 0.775f, 0.001f);
    EXPECT_GT(first.fallbackError, 3.0f);
    EXPECT_FALSE(view.IsCameraCut(Vec3(0, 0, -1), view.forward, 100));
    EXPECT_TRUE(view.IsCameraCut(Vec3(0, 0, -50), view.forward, 100));
    const StreamingView approach = view.Predict(Vec3(0), Vec3(0, 0, -4), view.forward);
    EXPECT_EQ(approach.SelectGeometry(levels, At(13), first.level, 1).level, 0u);
    EXPECT_EQ(view.SelectGeometry(levels, At(11), first.level, 1).level, 1u);
    EXPECT_EQ(view.SelectGeometry(levels, At(10), first.level, 1).level, 0u);
    EXPECT_EQ(view.SelectGeometry(levels, At(11), UINT32_MAX, 1).level, 1u);
    EXPECT_EQ(view.SelectGeometry(levels, At(100), 0, 1).level, 2u);
    EXPECT_EQ(view.SelectGeometry(levels, At(0.05f), 2, 1).level, 0u);
}

TEST(GeometryStreamingTests, AccountsForResolutionFovShearAndOffscreenContributors)
{
    const std::array<zenasset::GeometryLevel, 3> levels = Section();
    const Mat4                                   wide   = glm::perspective(glm::radians(90.0f), 1.0f, 0.01f, 1000.0f);
    const Mat4                                   narrow = glm::perspective(glm::radians(45.0f), 1.0f, 0.01f, 1000.0f);
    const StreamingView                          view(Mat4(1), wide, 1000, 1000);
    const Mat4                                   model = At(16);
    EXPECT_EQ(view.SelectGeometry(levels, model, UINT32_MAX, 1).level, 1u);
    EXPECT_EQ(StreamingView(Mat4(1), wide, 2000, 2000).SelectGeometry(levels, model, UINT32_MAX, 1).level, 0u);
    EXPECT_EQ(StreamingView(Mat4(1), narrow, 1000, 1000).SelectGeometry(levels, model, UINT32_MAX, 1).level, 0u);
    Mat4 shear = model;
    shear[1].x = 1;
    EXPECT_EQ(view.SelectGeometry(levels, shear, UINT32_MAX, 1).level, 0u);
    const GeometryDemand behind = view.SelectGeometry(levels, At(-16), UINT32_MAX, 1);
    EXPECT_FALSE(behind.visible);
    EXPECT_EQ(behind.level, 1u);
    const StreamingView parallel(Mat4(1), glm::ortho(-15.0f, 15.0f, -15.0f, 15.0f, 0.01f, 1000.0f), 1000, 1000);
    EXPECT_EQ(parallel.SelectGeometry(levels, At(100), UINT32_MAX, 1).level, 1u);
    EXPECT_EQ(parallel.SelectGeometry(levels, At(1), UINT32_MAX, 1).level, 1u);
}
TEST(GeometryStreamingTests, SharesTheDetailBudgetWithPlacedRecordsAndHonorsTheUvHeader)
{
    GeometryCapacity room{4096, 12288, 8 * 4096 * sizeof(glm::uvec4)};
    const uint64_t   half = (room.StreamBytes(5) + room.triangleBytes) / 2;
    room.Fit({200, 600}, 5, half, UINT32_MAX);
    EXPECT_EQ(room.vertices, 2048u);
    EXPECT_EQ(room.indices, 6144u);
    EXPECT_EQ(room.StreamBytes(5) + room.triangleBytes, half);
    const uint64_t limit = 256 * 32 * sizeof(Vec2);
    room.Fit({200, 600}, 32, UINT64_MAX, limit);
    EXPECT_EQ(room.vertices, 55u);
    room.Fit({200, 600}, 32, 4, limit);
    EXPECT_EQ(room.StreamBytes(32) + room.triangleBytes, 0u);
}

TEST(GeometryStreamingTests, LastCellReleaseWaitsForUnresolvedAndMultiQueueUses)
{
    GeometryPagePool pool({100, 200}, 8, 12);
    GeometryPageKey  key{{123, 456}, {789, 10}, {0, 1}, 3};
    GeometryLease    west = pool.Acquire(key, 8, 12);
    ASSERT_TRUE(west);
    GeometryLease east = pool.Acquire(key, 8, 12);
    ASSERT_EQ(east.Get(), west.Get());
    GeometryPageKey changed = key;
    ++changed.model.headerHash;
    EXPECT_FALSE(pool.Acquire(changed, 8, 12));
    changed            = key;
    changed.uvSlots[1] = 2;
    EXPECT_FALSE(pool.Acquire(changed, 8, 12));
    west.Reset();
    pool.Collect({}, {});
    EXPECT_EQ(pool.RetiringBytes(2), 0u);
    EXPECT_FALSE(pool.Acquire(changed, 8, 12));
    std::promise<RHIBatchResult> delayed;
    ResourceRetirement           outgoing;
    outgoing.requiredSerials.Extend(RHICommandContextType::eGraphics, 11);
    outgoing.pending.push_back(RHISubmissionTicket(delayed.get_future().share(), {}, {}));
    east.Reset();
    RHICompletionSet done;
    pool.Collect(outgoing, done);
    EXPECT_GT(pool.RetiringBytes(2), 0u);
    done.Extend(RHICommandContextType::eGraphics, 11);
    pool.Collect({}, done);
    EXPECT_FALSE(pool.Acquire(changed, 8, 12));
    RHIBatchResult accepted;
    accepted.submission = RHISubmissionResult::eSuccess;
    accepted.requiredSerials.Extend(RHICommandContextType::eTransfer, 7);
    delayed.set_value(accepted);
    pool.Collect({}, done);
    EXPECT_FALSE(pool.Acquire(changed, 8, 12));
    done.Extend(RHICommandContextType::eTransfer, 7);
    pool.Collect({}, done);
    GeometryLease replacement = pool.Acquire(changed, 8, 12);
    ASSERT_TRUE(replacement);
    EXPECT_EQ(replacement->range.firstVertex, 100u);
    EXPECT_EQ(replacement->range.firstIndex, 200u);
}

TEST(GeometryStreamingTests, RefusalIsAtomicAndDiscardedRangesCoalesce)
{
    GeometryPagePool pool({4, 3}, 12, 18);
    GeometryPageKey  key{{123, 456}, {789, 10}, {0, 1}, 0};
    EXPECT_FALSE(pool.Acquire(key, 12, 21));
    GeometryLease left = pool.Acquire(key, 4, 6);
    ++key.page;
    GeometryLease middle = pool.Acquire(key, 4, 6);
    ++key.page;
    GeometryLease right = pool.Acquire(key, 4, 6);
    ASSERT_TRUE(left && middle && right);
    left.Reset();
    right.Reset();
    pool.Collect({}, {});
    ++key.page;
    EXPECT_FALSE(pool.Acquire(key, 8, 12));
    ResourceRetirement           pending;
    std::promise<RHIBatchResult> rejected;
    pending.pending.push_back(RHISubmissionTicket(rejected.get_future().share(), {}, {}));
    middle.Reset();
    pool.Collect(pending, {});
    RHIBatchResult discarded;
    discarded.submission = RHISubmissionResult::eRejected;
    rejected.set_value(discarded);
    pool.Collect({}, {});
    EXPECT_TRUE(pool.Acquire(key, 12, 18));
}

} // namespace
