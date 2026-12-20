#include "Graphics/RenderCore/ResidencyBudget.h"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace zen;
using namespace zen::rc;

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

RHIGPUMemoryStats MakeTelemetry(uint64_t deviceLocalCommitted,
                                uint64_t textureAllocated,
                                uint64_t textureRetiring,
                                uint64_t geometryAllocated,
                                uint64_t accelAllocated)
{
    RHIGPUMemoryStats stats{};
    stats.available                       = true;
    stats.committedBytes                  = deviceLocalCommitted;
    stats.deviceLocalBytes                = deviceLocalCommitted;

    RHIGPUMemoryStats::CategoryStats& tex = stats.categories[static_cast<uint32_t>(RHIGPUMemoryCategory::eMaterialTexture)];
    tex.deviceLocalAllocationBytes        = textureAllocated;
    tex.retiringDeviceLocalBytes          = textureRetiring;

    RHIGPUMemoryStats::CategoryStats& geo = stats.categories[static_cast<uint32_t>(RHIGPUMemoryCategory::eGeometry)];
    geo.deviceLocalAllocationBytes        = geometryAllocated;

    RHIGPUMemoryStats::CategoryStats& accel =
        stats.categories[static_cast<uint32_t>(RHIGPUMemoryCategory::eAccelerationStructure)];
    accel.deviceLocalAllocationBytes = accelAllocated;

    return stats;
}

TEST(ResidencyBudgetTests, ExactLimitsZeroLimitsAndOverflowRejected)
{
    ResidencyBudgetConfig config{};
    config.SetPoolLimit(ResidencyPool::eTexture, 100 * kMiB);
    config.SetPoolLimit(ResidencyPool::eGeometry, 0); // Explicit zero limit.
    config.totalCeilingBytes = 150 * kMiB;

    ResidencyBudget   budget(config);
    RHIGPUMemoryStats unavailable{};
    budget.BeginTick(1, unavailable);

    // Zero bytes and invalid pool rejected.
    const ResidencyReserveResult zeroRes = budget.TryReserve(ResidencyPool::eTexture, 0, ResidencyPriority::eVisible);
    EXPECT_FALSE(zeroRes.Succeeded());
    EXPECT_EQ(zeroRes.rejectReason, ResidencyRejectReason::eInvalidRequest);

    const ResidencyReserveResult invalidPoolRes =
        budget.TryReserve(ResidencyPool::eCount, 16 * kMiB, ResidencyPriority::eVisible);
    EXPECT_FALSE(invalidPoolRes.Succeeded());
    EXPECT_EQ(invalidPoolRes.rejectReason, ResidencyRejectReason::eInvalidRequest);

    // Explicit zero pool limit rejects any allocation.
    const ResidencyReserveResult zeroPoolRes = budget.TryReserve(ResidencyPool::eGeometry, 1, ResidencyPriority::ePinned);
    EXPECT_FALSE(zeroPoolRes.Succeeded());
    EXPECT_EQ(zeroPoolRes.rejectReason, ResidencyRejectReason::ePoolLimit);

    // Exact byte limit succeeds; +1 byte fails.
    const ResidencyReserveResult exactRes = budget.TryReserve(ResidencyPool::eTexture, 100 * kMiB, ResidencyPriority::eVisible);
    EXPECT_TRUE(exactRes.Succeeded());

    const ResidencyReserveResult overByOne = budget.TryReserve(ResidencyPool::eTexture, 1, ResidencyPriority::ePinned);
    EXPECT_FALSE(overByOne.Succeeded());
    EXPECT_EQ(overByOne.rejectReason, ResidencyRejectReason::ePoolLimit);

    // Overflowing byte request rejected safely.
    const uint64_t               maxU64 = std::numeric_limits<uint64_t>::max();
    const ResidencyReserveResult overflowRes =
        budget.TryReserve(ResidencyPool::eAcceleration, maxU64, ResidencyPriority::eVisible);
    EXPECT_FALSE(overflowRes.Succeeded());
    EXPECT_EQ(overflowRes.rejectReason, ResidencyRejectReason::eInvalidRequest);

    // Acceleration pool remains usable even though Texture pool is full.
    const ResidencyReserveResult accelRes =
        budget.TryReserve(ResidencyPool::eAcceleration, 50 * kMiB, ResidencyPriority::eVisible);
    EXPECT_TRUE(accelRes.Succeeded());
}

TEST(ResidencyBudgetTests, LifecycleFailCancelRetireReclaimAndNonReusedIds)
{
    ResidencyBudgetConfig config{};
    config.SetPoolLimit(ResidencyPool::eTexture, 256 * kMiB);
    config.totalCeilingBytes = 512 * kMiB;

    ResidencyBudget budget(config);
    budget.BeginTick(1, MakeTelemetry(0, 0, 0, 0, 0));

    // Reserve and reject oversize commit safely.
    const ResidencyReserveResult r1 = budget.TryReserve(ResidencyPool::eTexture, 64 * kMiB, ResidencyPriority::eVisible, 101);
    ASSERT_TRUE(r1.Succeeded());
    EXPECT_FALSE(budget.CommitAllocation(r1.id, 64 * kMiB + 1));
    EXPECT_FALSE(budget.CommitAllocation(r1.id, 0));

    ResidencyEntryState state = ResidencyEntryState::eRetiring;
    ASSERT_TRUE(budget.TryGetEntryState(r1.id, state));
    EXPECT_EQ(state, ResidencyEntryState::eReserved);

    // Caller frees rejected native memory and cancels reservation.
    EXPECT_TRUE(budget.CancelReservation(r1.id));
    EXPECT_FALSE(budget.CancelReservation(r1.id)); // Stale/duplicate rejected.
    EXPECT_EQ(budget.GetStats().commitOversizeRejectedCount, 1u);

    // In-flight cancellation remains charged until CompleteCancel.
    const ResidencyReserveResult r2 =
        budget.TryReserve(ResidencyPool::eTexture, 64 * kMiB, ResidencyPriority::eSpeculative, 102);
    ASSERT_TRUE(r2.Succeeded());
    EXPECT_GT(r2.id, r1.id); // Non-reused monotonically increasing ID.
    EXPECT_TRUE(budget.BeginCancel(r2.id));
    EXPECT_FALSE(budget.BeginCancel(r2.id));
    EXPECT_FALSE(budget.CommitAllocation(r2.id, 32 * kMiB));

    const ResidencyBudgetStats whileCancelling = budget.GetStats();
    EXPECT_EQ(whileCancelling.pools[static_cast<uint32_t>(ResidencyPool::eTexture)].cancellingBytes, 64 * kMiB);
    EXPECT_EQ(whileCancelling.pools[static_cast<uint32_t>(ResidencyPool::eTexture)].projectedBytes, 64 * kMiB);

    EXPECT_TRUE(budget.CompleteCancel(r2.id));
    EXPECT_FALSE(budget.CompleteCancel(r2.id));
    EXPECT_EQ(budget.GetStats().pools[static_cast<uint32_t>(ResidencyPool::eTexture)].projectedBytes, 0u);

    // Commit smaller-than-reserved actual size, then Retire -> Reclaim pair.
    const ResidencyReserveResult r3 = budget.TryReserve(ResidencyPool::eTexture, 64 * kMiB, ResidencyPriority::eVisible, 200);
    ASSERT_TRUE(r3.Succeeded());
    EXPECT_TRUE(budget.CommitAllocation(r3.id, 48 * kMiB));
    EXPECT_FALSE(budget.CommitAllocation(r3.id, 48 * kMiB)); // Duplicate commit rejected.

    EXPECT_TRUE(budget.Retire(r3.id));
    EXPECT_FALSE(budget.Retire(r3.id)); // Duplicate retire rejected.
    EXPECT_EQ(budget.GetOwnerRetiringCount(200), 1u);
    EXPECT_EQ(budget.GetStats().pools[static_cast<uint32_t>(ResidencyPool::eTexture)].retiringBytes, 48 * kMiB);
    EXPECT_EQ(budget.GetStats().pools[static_cast<uint32_t>(ResidencyPool::eTexture)].occupiedBytes, 48 * kMiB);

    EXPECT_TRUE(budget.Reclaim(r3.id));
    EXPECT_FALSE(budget.Reclaim(r3.id)); // Duplicate reclaim rejected.
    EXPECT_EQ(budget.GetOwnerRetiringCount(200), 0u);
    EXPECT_EQ(budget.GetStats().pools[static_cast<uint32_t>(ResidencyPool::eTexture)].occupiedBytes, 0u);
}

TEST(ResidencyBudgetTests, NoDoubleCountAgainstNativeTelemetryAndUntrackedPersistent)
{
    ResidencyBudgetConfig config{};
    config.SetPoolLimit(ResidencyPool::eTexture, 512 * kMiB);
    config.totalCeilingBytes = 1 * kGiB;

    ResidencyBudget budget(config);
    // 100 MiB untracked persistent textures + 200 MiB other engine device-local allocations.
    budget.BeginTick(1, MakeTelemetry(300 * kMiB, 100 * kMiB, 0, 0, 0));

    const ResidencyReserveResult r1 = budget.TryReserve(ResidencyPool::eTexture, 64 * kMiB, ResidencyPriority::eVisible, 1);
    ASSERT_TRUE(r1.Succeeded());
    ASSERT_TRUE(budget.CommitAllocation(r1.id, 64 * kMiB));

    // Now native telemetry reflects the new 64 MiB allocation (total 164 MiB texture, 364 MiB global).
    budget.UpdateMemoryStats(MakeTelemetry(364 * kMiB, 164 * kMiB, 0, 0, 0));

    const ResidencyBudgetStats stats = budget.GetStats();
    const ResidencyPoolStats&  tex   = stats.pools[static_cast<uint32_t>(ResidencyPool::eTexture)];
    EXPECT_EQ(tex.trackedResidentBytes, 64 * kMiB);
    EXPECT_EQ(tex.physicalBytes, 164 * kMiB);
    EXPECT_EQ(tex.untrackedPersistentBytes, 100 * kMiB);
    EXPECT_EQ(tex.occupiedBytes, 164 * kMiB); // Not 228 MiB (no double count).
    EXPECT_EQ(stats.globalOccupiedBytes, 364 * kMiB);

    // Retire r1; native telemetry marks 64 MiB retiring (still inside deviceLocalAllocationBytes).
    ASSERT_TRUE(budget.Retire(r1.id));
    budget.UpdateMemoryStats(MakeTelemetry(364 * kMiB, 164 * kMiB, 64 * kMiB, 0, 0));

    const ResidencyBudgetStats retiringStats = budget.GetStats();
    EXPECT_EQ(retiringStats.pools[static_cast<uint32_t>(ResidencyPool::eTexture)].occupiedBytes, 164 * kMiB);
    EXPECT_EQ(retiringStats.pools[static_cast<uint32_t>(ResidencyPool::eTexture)].retiringBytes, 64 * kMiB);
}

TEST(ResidencyBudgetTests, ForcedBudgetDropWithMixedPendingAndReplacementOverlap)
{
    ResidencyBudgetConfig config{};
    config.SetPoolLimit(ResidencyPool::eTexture, 500 * kMiB);
    config.totalCeilingBytes        = 1 * kGiB;
    config.speculativeCooldownTicks = 3;

    ResidencyBudget budget(config);
    budget.BeginTick(1, MakeTelemetry(0, 0, 0, 0, 0));

    // Pinned fallback (must never be evicted).
    const ResidencyReserveResult pinned =
        budget.TryReserve(ResidencyPool::eTexture, 50 * kMiB, ResidencyPriority::ePinned, 1, 100.0f);
    ASSERT_TRUE(pinned.Succeeded());
    ASSERT_TRUE(budget.CommitAllocation(pinned.id, 50 * kMiB));

    // Old + new replacement overlap for owner 2 (separate IDs, both resident).
    const ResidencyReserveResult oldDetail =
        budget.TryReserve(ResidencyPool::eTexture, 80 * kMiB, ResidencyPriority::eSpeculative, 2, 10.0f);
    ASSERT_TRUE(oldDetail.Succeeded());
    ASSERT_TRUE(budget.CommitAllocation(oldDetail.id, 80 * kMiB));

    budget.BeginTick(2, MakeTelemetry(130 * kMiB, 130 * kMiB, 0, 0, 0));
    const ResidencyReserveResult newDetail =
        budget.TryReserve(ResidencyPool::eTexture, 80 * kMiB, ResidencyPriority::eVisible, 2, 5.0f);
    ASSERT_TRUE(newDetail.Succeeded());
    ASSERT_TRUE(budget.CommitAllocation(newDetail.id, 80 * kMiB));

    // Newer unused live detail.
    budget.BeginTick(3, MakeTelemetry(210 * kMiB, 210 * kMiB, 0, 0, 0));
    const ResidencyReserveResult newerSpecLive =
        budget.TryReserve(ResidencyPool::eTexture, 70 * kMiB, ResidencyPriority::eSpeculative, 3, 20.0f);
    ASSERT_TRUE(newerSpecLive.Succeeded());
    ASSERT_TRUE(budget.CommitAllocation(newerSpecLive.id, 70 * kMiB));

    // Pending speculative prefetch.
    const ResidencyReserveResult pendingSpec =
        budget.TryReserve(ResidencyPool::eTexture, 60 * kMiB, ResidencyPriority::eSpeculative, 4, 50.0f);
    ASSERT_TRUE(pendingSpec.Succeeded());

    // Total projected in Texture = 50 + 80 + 80 + 70 + 60 = 340 MiB.
    // Force a budget drop to 200 MiB (140 MiB over budget).
    config.SetPoolLimit(ResidencyPool::eTexture, 200 * kMiB);
    budget.SetConfig(config);

    HeapVector<ResidencyCandidate> candidates;
    budget.SelectCandidates(ResidencyPool::eTexture, 0, candidates);

    // Must cancel pendingSpec (60 MiB) FIRST, then evict oldDetail (80 MiB, oldest live) = 140 MiB.
    // Must NOT cascade into newerSpecLive, and must NEVER select pinned or visible newDetail.
    ASSERT_EQ(candidates.size(), 2u);
    EXPECT_EQ(candidates[0].id, pendingSpec.id);
    EXPECT_EQ(candidates[0].action, ResidencyCandidateAction::eCancelPending);
    EXPECT_EQ(candidates[0].reason, ResidencyCandidateReason::ePoolPressure);
    EXPECT_EQ(candidates[1].id, oldDetail.id);
    EXPECT_EQ(candidates[1].action, ResidencyCandidateAction::eEvictResident);
    EXPECT_EQ(candidates[1].reason, ResidencyCandidateReason::ePoolPressure);

    // Execute the retirement of oldDetail and cancel pendingSpec.
    ASSERT_TRUE(budget.CancelReservation(pendingSpec.id));
    ASSERT_TRUE(budget.Retire(oldDetail.id));

    // Planned retirement (80 MiB) is credited toward eviction selection so no further candidates
    // are selected and oldDetail is never selected twice.
    budget.SelectCandidates(ResidencyPool::eTexture, 0, candidates);
    EXPECT_TRUE(candidates.empty());

    // Planned retirement is NOT credited toward admission until Reclaim.
    const ResidencyReserveResult blockedVisible =
        budget.TryReserve(ResidencyPool::eTexture, 10 * kMiB, ResidencyPriority::eVisible, 5);
    EXPECT_FALSE(blockedVisible.Succeeded());
    EXPECT_EQ(blockedVisible.rejectReason, ResidencyRejectReason::ePoolLimit);

    // Speculative work is in cooldown after the budget drop (prevents churn).
    const ResidencyReserveResult blockedSpec =
        budget.TryReserve(ResidencyPool::eTexture, 1 * kMiB, ResidencyPriority::eSpeculative, 6);
    EXPECT_FALSE(blockedSpec.Succeeded());
    EXPECT_EQ(blockedSpec.rejectReason, ResidencyRejectReason::eSpeculativeCooldown);
}

TEST(ResidencyBudgetTests, VisiblePrecedenceAndProtectedHeadroom)
{
    ResidencyBudgetConfig config{};
    config.SetPoolLimit(ResidencyPool::eTexture, 200 * kMiB);
    config.totalCeilingBytes             = 200 * kMiB;
    config.protectedVisibleHeadroomBytes = 64 * kMiB;
    config.speculativeCooldownTicks      = 2;

    ResidencyBudget budget(config);
    budget.BeginTick(1, MakeTelemetry(0, 0, 0, 0, 0));

    // Speculative can use up to 200 - 64 = 136 MiB.
    const ResidencyReserveResult specOk =
        budget.TryReserve(ResidencyPool::eTexture, 136 * kMiB, ResidencyPriority::eSpeculative, 1);
    EXPECT_TRUE(specOk.Succeeded());

    // Additional speculative intrudes into protected visible headroom -> rejected.
    const ResidencyReserveResult specBlocked =
        budget.TryReserve(ResidencyPool::eTexture, 1 * kMiB, ResidencyPriority::eSpeculative, 2);
    EXPECT_FALSE(specBlocked.Succeeded());
    EXPECT_EQ(specBlocked.rejectReason, ResidencyRejectReason::eProtectedHeadroom);

    // Visible and pinned CAN use the protected headroom even while speculative is in cooldown.
    const ResidencyReserveResult visibleOk =
        budget.TryReserve(ResidencyPool::eTexture, 64 * kMiB, ResidencyPriority::eVisible, 3);
    EXPECT_TRUE(visibleOk.Succeeded());
}

TEST(ResidencyBudgetTests, DriverPressureConservativeLimitAndMultipleDeviceLocalHeaps)
{
    ResidencyBudgetConfig config{};
    config.SetPoolLimit(ResidencyPool::eTexture, 4 * kGiB);
    config.totalCeilingBytes         = 12 * kGiB;
    config.driverBudgetSafetyPercent = 90;

    ResidencyBudget   budget(config);
    RHIGPUMemoryStats stats = MakeTelemetry(1 * kGiB, 0, 0, 0, 0);
    stats.budgetAvailable   = true;
    stats.heapCount         = 2;

    // Heap 0: 10 GiB budget (90% = 9 GiB), 8.5 GiB used -> 0.5 GiB safe headroom.
    stats.heaps[0].deviceLocal = true;
    stats.heaps[0].sizeBytes   = 12 * kGiB;
    stats.heaps[0].budgetBytes = 10 * kGiB;
    stats.heaps[0].usageBytes  = 8500 * kMiB;

    // Heap 1: 2 GiB budget (90% = 1843.2 MiB), 1800 MiB used -> ~43.2 MiB safe headroom.
    // Must NEVER sum headrooms across heaps; must use the minimum (~43.2 MiB).
    stats.heaps[1].deviceLocal = true;
    stats.heaps[1].sizeBytes   = 2 * kGiB;
    stats.heaps[1].budgetBytes = 2 * kGiB;
    stats.heaps[1].usageBytes  = 1800 * kMiB;

    budget.BeginTick(1, stats);

    // 100 MiB would fit in Heap 0 and pool/global limits, but exceeds the conservative min heap headroom.
    const ResidencyReserveResult rejectedByDriver =
        budget.TryReserve(ResidencyPool::eTexture, 100 * kMiB, ResidencyPriority::eVisible, 1);
    EXPECT_FALSE(rejectedByDriver.Succeeded());
    EXPECT_EQ(rejectedByDriver.rejectReason, ResidencyRejectReason::eDriverBudget);

    // Simulate driver budget shrink pushing Heap 1 over its 90% limit.
    stats.heaps[1].usageBytes = 1900 * kMiB;
    budget.BeginTick(2, stats);

    const ResidencyBudgetStats pressureStats = budget.GetStats();
    EXPECT_TRUE(pressureStats.driverPressure);
    EXPECT_EQ(pressureStats.globalPressureCause & ResidencyPressureCause::kDriverBudget, ResidencyPressureCause::kDriverBudget);
    EXPECT_EQ(pressureStats.pools[static_cast<uint32_t>(ResidencyPool::eTexture)].pressureCause
                  & ResidencyPressureCause::kPoolCapacity,
              0u);
    EXPECT_EQ(pressureStats.driverPressureTicks, 1u);
    EXPECT_EQ(pressureStats.poolPressureTicks, 0u);
}
TEST(ResidencyBudgetTests, AllocationBetweenSnapshotsCannotHidePersistentImagesOrBypassDriverBudget)
{
    ResidencyBudgetConfig config{};
    config.SetPoolLimit(ResidencyPool::eTexture, 200 * kMiB);
    config.totalCeilingBytes = 425 * kMiB;
    ResidencyBudget   budget(config);
    RHIGPUMemoryStats memory = MakeTelemetry(300 * kMiB, 100 * kMiB, 0, 0, 0);
    memory.budgetAvailable   = true;
    memory.heapCount         = 1;
    memory.heaps[0]          = {1024 * kMiB, 400 * kMiB, 500 * kMiB, true};
    budget.BeginTick(1, memory);
    const ResidencyReserveResult upload = budget.TryReserve(ResidencyPool::eTexture, 50 * kMiB, ResidencyPriority::eVisible);
    ASSERT_TRUE(upload.Succeeded());
    ASSERT_TRUE(budget.CommitAllocation(upload.id, 40 * kMiB));
    const ResidencyBudgetStats stats = budget.GetStats();
    EXPECT_EQ(stats.pools[0].occupiedBytes, 140 * kMiB);
    EXPECT_EQ(stats.globalOccupiedBytes, 340 * kMiB);
    EXPECT_EQ(stats.driverSafeHeadroomBytes, 10 * kMiB);
    EXPECT_EQ(budget.TryReserve(ResidencyPool::eGeometry, 10 * kMiB + 1, ResidencyPriority::eVisible).rejectReason,
              ResidencyRejectReason::eDriverBudget);
    memory.deviceLocalBytes = memory.committedBytes                                                              = 340 * kMiB;
    memory.heaps[0].usageBytes                                                                                  += 40 * kMiB;
    memory.categories[static_cast<uint32_t>(RHIGPUMemoryCategory::eMaterialTexture)].deviceLocalAllocationBytes += 40 * kMiB;
    budget.UpdateMemoryStats(memory);
    EXPECT_EQ(budget.GetStats().globalOccupiedBytes, 340 * kMiB);
    EXPECT_TRUE(budget.TryReserve(ResidencyPool::eGeometry, 10 * kMiB, ResidencyPriority::eVisible).Succeeded());
}

TEST(ResidencyBudgetTests, GlobalRoomForVisibleRequestUsesOtherPoolsAndCreditsPendingCancellationOnce)
{
    ResidencyBudgetConfig config{};
    config.totalCeilingBytes = 100 * kMiB;
    ResidencyBudget budget(config);
    budget.BeginTick(1, {});
    const ResidencyReserveResult prefetch =
        budget.TryReserve(ResidencyPool::eAcceleration, 60 * kMiB, ResidencyPriority::eSpeculative);
    const ResidencyReserveResult spare = budget.TryReserve(ResidencyPool::eTexture, 40 * kMiB, ResidencyPriority::eSpeculative);
    ASSERT_TRUE(prefetch.Succeeded());
    ASSERT_TRUE(spare.Succeeded());
    ASSERT_TRUE(budget.CommitAllocation(spare.id, 40 * kMiB));
    HeapVector<ResidencyCandidate> candidates;
    budget.SelectCandidates(ResidencyPool::eGeometry, 55 * kMiB, candidates);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0].id, prefetch.id);
    EXPECT_EQ(candidates[0].action, ResidencyCandidateAction::eCancelPending);
    ASSERT_TRUE(budget.BeginCancel(prefetch.id));
    budget.SelectCandidates(ResidencyPool::eGeometry, 55 * kMiB, candidates);
    EXPECT_TRUE(candidates.empty());
    EXPECT_FALSE(budget.TryReserve(ResidencyPool::eGeometry, 55 * kMiB, ResidencyPriority::eVisible).Succeeded());
    ASSERT_TRUE(budget.CompleteCancel(prefetch.id));
    EXPECT_TRUE(budget.TryReserve(ResidencyPool::eGeometry, 55 * kMiB, ResidencyPriority::eVisible).Succeeded());
    EXPECT_FALSE(budget.Touch(spare.id, std::numeric_limits<float>::quiet_NaN()));
}
TEST(ResidencyBudgetTests, RepeatedGlobalPressureKeepsVisibleAssetsAndStopsAfterEnoughPlannedRelief)
{
    ResidencyBudgetConfig config;
    config.totalCeilingBytes        = 180 * kMiB;
    config.speculativeCooldownTicks = 4;
    ResidencyBudget budget(config);
    budget.BeginTick(1, {});
    const ResidencyReserveResult visible = budget.TryReserve(ResidencyPool::eTexture, 70 * kMiB, ResidencyPriority::eVisible);
    const ResidencyReserveResult spare =
        budget.TryReserve(ResidencyPool::eGeometry, 20 * kMiB, ResidencyPriority::eSpeculative);
    const ResidencyReserveResult upload =
        budget.TryReserve(ResidencyPool::eAcceleration, 60 * kMiB, ResidencyPriority::eSpeculative);
    ASSERT_TRUE(budget.CommitAllocation(visible.id, 70 * kMiB));
    ASSERT_TRUE(budget.CommitAllocation(spare.id, 20 * kMiB));
    ASSERT_TRUE(upload.Succeeded());
    config.totalCeilingBytes = 85 * kMiB;
    budget.SetConfig(config);
    HeapVector<ResidencyCandidate> victims;
    budget.SelectGlobalPressureCandidates(victims);
    ASSERT_EQ(victims.size(), 2u);
    EXPECT_EQ(victims[0].id, upload.id);
    EXPECT_EQ(victims[1].id, spare.id);
    ASSERT_TRUE(budget.BeginCancel(upload.id));
    ASSERT_TRUE(budget.Retire(spare.id));
    for (uint64_t tick = 2; tick <= 9; ++tick)
    {
        budget.BeginTick(tick, MakeTelemetry(90 * kMiB, 70 * kMiB, 0, 20 * kMiB, 0));
        budget.SelectGlobalPressureCandidates(victims);
        EXPECT_TRUE(victims.empty());
        EXPECT_FALSE(budget.TryReserve(ResidencyPool::eTexture, 1, ResidencyPriority::eVisible).Succeeded());
        EXPECT_EQ(budget.GetStats().globalProjectedBytes, 150 * kMiB);
    }
    ASSERT_TRUE(budget.CompleteCancel(upload.id));
    ASSERT_TRUE(budget.Reclaim(spare.id));
    budget.BeginTick(10, MakeTelemetry(70 * kMiB, 70 * kMiB, 0, 0, 0));
    EXPECT_EQ(budget.GetStats().globalProjectedBytes, 70 * kMiB);
    EXPECT_FALSE(budget.TryReserve(ResidencyPool::eGeometry, 15 * kMiB, ResidencyPriority::eSpeculative).Succeeded());
    budget.BeginTick(13, MakeTelemetry(70 * kMiB, 70 * kMiB, 0, 0, 0));
    EXPECT_TRUE(budget.TryReserve(ResidencyPool::eGeometry, 15 * kMiB, ResidencyPriority::eSpeculative).Succeeded());
}
} // namespace
