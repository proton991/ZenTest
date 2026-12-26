#include "ZenRender/Features/GI/RadianceCache/RadianceCache.h"
#include "ZenRender/Features/GI/PerPixelGI.h"
#include "ZenRender/Renderer/ScenePipelineWarmup.h"

namespace zen::rc
{
struct RadianceCacheTestAccess
{
    static RadianceCache& Cache(PerPixelGI& pixels)
    {
        return pixels.m_radianceCache;
    }

    static const RadianceCache& Cache(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache;
    }

    static RHIBuffer* CommittedCache(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache.m_committed.cache;
    }

    static RHIBuffer* CommittedUpdates(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache.m_committed.updates;
    }

    static bool CommittedValid(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache.m_committed.history.valid;
    }

    static uint32_t CommittedEpoch(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache.m_committed.history.epoch;
    }

    static uint32_t CommittedAge(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache.m_committed.history.framesSinceChange;
    }

    static uint32_t CommittedStride(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache.m_committed.stride;
    }

    static RadianceCacheResetReason CommittedResetReason(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache.m_committed.lastResetReason;
    }

    static bool PendingOwnsCandidate(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache.m_pending.ownsCandidate;
    }

    static bool PendingResetRecorded(const PerPixelGI& pixels)
    {
        return pixels.m_radianceCache.m_pending.resetRecorded;
    }

    static void SetForceReplacement(PerPixelGI& pixels, bool force)
    {
        pixels.m_radianceCache.m_forceReplacement = force;
    }

    static void MarkRecordedForTest(PerPixelGI& pixels, bool resolveRecorded)
    {
        pixels.m_recorded                                = true;
        pixels.m_radianceCache.m_pending.recorded        = true;
        pixels.m_radianceCache.m_pending.updateRecorded  = resolveRecorded;
        pixels.m_radianceCache.m_pending.resolveRecorded = resolveRecorded;
    }

    static void RecordPreShadeForTest(PerPixelGI&  pixels,
                                      RenderGraph& graph,
                                      uint64_t     sceneIdentity,
                                      bool         parentHistoryValid,
                                      uint64_t     lightingRevision,
                                      size_t       lightSet)
    {
        const RadianceCacheFrameInput input{sceneIdentity, parentHistoryValid, lightingRevision, lightSet};
        pixels.m_radianceCache.RecordPreShade(graph, input);
    }
};
} // namespace zen::rc

TEST(RadianceCachePolicy, LightingDiscontinuityThresholdBoundaries)
{
    RadianceCacheLightState base{};
    base.id        = 7u;
    base.type      = static_cast<uint32_t>(SceneLightType::ePoint);
    base.position  = Vec3(1.0f, 2.0f, 3.0f);
    base.direction = Vec3(0.0f, -1.0f, 0.0f);
    base.flux      = Vec3(10.0f, 10.0f, 10.0f);
    base.outerCos  = 0.8f;

    // Identical light and 0.05 mm smooth micro-motion stay smooth.
    RadianceCacheLightState moved  = base;
    moved.position.x               += 0.00005f;
    EXPECT_FALSE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &moved, 1u, 1.0f));
    EXPECT_TRUE(CompareGILights({&base, 1u}, {&moved, 1u}, 1.0f, false).reuseIndirect);
    moved.flux.x *= 0.9f;
    EXPECT_FALSE(CompareGILights({&base, 1u}, {&moved, 1u}, 1.0f, true).reuseIndirect);
    moved             = base;
    moved.position.x += 0.01f;
    // The same displacement spans more than a fine cell over the
    // responsive window when world coordinates are scaled down.
    EXPECT_TRUE(CompareGILights({&base, 1u}, {&moved, 1u}, 1.0f, true).reuseIndirect);
    EXPECT_FALSE(CompareGILights({&base, 1u}, {&moved, 1u}, 0.5f, true).reuseIndirect);

    const AABB              bounds(Vec3(-1.f), Vec3(1.f));
    RadianceCacheLightState remote  = base;
    remote.attenuation.x            = 0.5f;
    moved                           = remote;
    moved.position.x               += 8.f;
    const GILightingChange outside  = CompareGILights({&remote, 1u}, {&moved, 1u}, 1.f, false, &bounds);
    EXPECT_TRUE(outside.motionOutsideScene);
    EXPECT_FALSE(outside.discontinuity);
    moved.position = Vec3(1.4f, 0.f, 0.f);
    EXPECT_FALSE(CompareGILights({&remote, 1u}, {&moved, 1u}, 1.f, false, &bounds).motionOutsideScene);
    EXPECT_FALSE(CompareGILights({&moved, 1u}, {&remote, 1u}, 1.f, false, &bounds).motionOutsideScene);
    moved             = base;
    moved.position.x += 8.f;
    EXPECT_FALSE(CompareGILights({&base, 1u}, {&moved, 1u}, 1.f, false, &bounds).motionOutsideScene);

    RadianceCacheLightState shadowed = base;
    shadowed.attenuation.z           = 1.0f;
    EXPECT_TRUE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &shadowed, 1u, 1.0f));

    // Exact position threshold: 0.5 * unitsPerMeter is smooth, > 0.5 * unitsPerMeter resets.
    RadianceCacheLightState posAtEdge  = base;
    posAtEdge.position.x              += 0.5f;
    EXPECT_FALSE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &posAtEdge, 1u, 1.0f));
    RadianceCacheLightState posOver  = base;
    posOver.position.x              += 0.501f;
    EXPECT_TRUE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &posOver, 1u, 1.0f));
    EXPECT_FALSE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &posOver, 1u, 2.0f));

    // Directional light ignores position delta, checks direction dot < 0.9659258 (~15 deg).
    RadianceCacheLightState sun       = base;
    sun.type                          = static_cast<uint32_t>(SceneLightType::eDirectional);
    RadianceCacheLightState sunMoved  = sun;
    sunMoved.position                += Vec3(100.0f, 0.0f, 0.0f);
    sunMoved.direction = glm::normalize(Vec3(std::sin(glm::radians(14.5f)), -std::cos(glm::radians(14.5f)), 0.0f));
    EXPECT_FALSE(HasRadianceCacheLightingDiscontinuity(&sun, 1u, &sunMoved, 1u, 1.0f));
    sunMoved.direction = glm::normalize(Vec3(std::sin(glm::radians(15.5f)), -std::cos(glm::radians(15.5f)), 0.0f));
    EXPECT_TRUE(HasRadianceCacheLightingDiscontinuity(&sun, 1u, &sunMoved, 1u, 1.0f));

    // Point light ignores direction change.
    RadianceCacheLightState pointTurned = base;
    pointTurned.direction               = Vec3(0.0f, 1.0f, 0.0f);
    EXPECT_FALSE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &pointTurned, 1u, 1.0f));

    // Flux threshold: <= 25% of max(prev, cur) stays smooth; 10.0 -> 0.01 triggers discontinuity.
    RadianceCacheLightState fluxAtEdge = base;
    fluxAtEdge.flux                    = Vec3(7.5f, 10.0f, 10.0f);
    EXPECT_FALSE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &fluxAtEdge, 1u, 1.0f));
    RadianceCacheLightState fluxOver = base;
    fluxOver.flux                    = Vec3(7.49f, 10.0f, 10.0f);
    EXPECT_TRUE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &fluxOver, 1u, 1.0f));
    RadianceCacheLightState discreteDim = base;
    discreteDim.flux                    = Vec3(0.01f, 0.01f, 0.01f);
    EXPECT_TRUE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &discreteDim, 1u, 1.0f));

    // Tiny flux below 1e-6 does not trip relative threshold.
    RadianceCacheLightState tinyPrev = base;
    RadianceCacheLightState tinyCur  = base;
    tinyPrev.flux                    = Vec3(5e-7f);
    tinyCur.flux                     = Vec3(0.0f);
    EXPECT_FALSE(HasRadianceCacheLightingDiscontinuity(&tinyPrev, 1u, &tinyCur, 1u, 1.0f));

    // Spot cone outerCos threshold: <= 0.1 smooth, > 0.1 resets.
    RadianceCacheLightState spot      = base;
    spot.type                         = static_cast<uint32_t>(SceneLightType::eSpot);
    RadianceCacheLightState spotSmall = spot;
    spotSmall.outerCos                = 0.71f;
    EXPECT_FALSE(HasRadianceCacheLightingDiscontinuity(&spot, 1u, &spotSmall, 1u, 1.0f));
    RadianceCacheLightState spotLarge = spot;
    spotLarge.outerCos                = 0.69f;
    EXPECT_TRUE(HasRadianceCacheLightingDiscontinuity(&spot, 1u, &spotLarge, 1u, 1.0f));

    // Light replacement (different ID or different type) resets; reordering the same IDs stays smooth.
    RadianceCacheLightState replacedId = base;
    replacedId.id                      = 8u;
    EXPECT_TRUE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &replacedId, 1u, 1.0f));
    RadianceCacheLightState replacedType = base;
    replacedType.type                    = static_cast<uint32_t>(SceneLightType::eSpot);
    EXPECT_TRUE(HasRadianceCacheLightingDiscontinuity(&base, 1u, &replacedType, 1u, 1.0f));

    RadianceCacheLightState pairA[2]{base, replacedId};
    RadianceCacheLightState pairB[2]{replacedId, base};
    EXPECT_FALSE(HasRadianceCacheLightingDiscontinuity(pairA, 2u, pairB, 2u, 1.0f));

    // Both lights must scale all channels together, with no other source
    // or visibility change. The denoiser still sees a discontinuity.
    pairB[0]                     = base;
    pairB[1]                     = replacedId;
    pairB[0].flux               *= 1000.0f;
    pairB[1].flux               *= 1000.0f;
    const GILightingChange gain  = CompareGILights(pairA, pairB, 1.0f, true);
    EXPECT_TRUE(gain.discontinuity);
    EXPECT_FLOAT_EQ(gain.radianceScale, 1000.0f);
    EXPECT_FLOAT_EQ(CompareGILights(pairA, pairB, 1.0f, false).radianceScale, 1.0f);
    pairB[1].attenuation.x = 1.0f;
    EXPECT_FLOAT_EQ(CompareGILights(pairA, pairB, 1.0f, true).radianceScale, 1.0f);
    pairB[1].attenuation.x = 0.0f;
    pairB[1].flux.y        = 1.0f;
    EXPECT_FLOAT_EQ(CompareGILights(pairA, pairB, 1.0f, true).radianceScale, 1.0f);
}

TEST(RadianceCachePolicy, EpochWrapSkipZeroAndResetPrecedence)
{
    RadianceCacheLightingHistory history{};
    history.valid             = true;
    history.sceneIdentity     = 42u;
    history.receiverGrid      = glm::uvec3(1920u, 1080u, 1u);
    history.lightingRevision  = 10u;
    history.lightSet          = 99u;
    history.epoch             = kRadianceCacheEpochMask - 1u;
    history.framesSinceChange = 31u;

    RadianceCacheLightingInput input{};
    input.sceneIdentity      = 42u;
    input.receiverGrid       = glm::uvec3(1920u, 1080u, 1u);
    input.parentHistoryValid = true;
    input.lightingRevision   = 10u;
    input.lightSet           = 99u;

    // Stable frame saturates age at 32.
    RadianceCacheLightingTransition t = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_FALSE(t.reset);
    EXPECT_FALSE(t.lightingChanged);
    EXPECT_EQ(t.epoch, kRadianceCacheEpochMask - 1u);
    EXPECT_EQ(t.framesSinceChange, kRadianceCacheMaxAge);

    ++input.lightingRevision;
    input.change.motionOutsideScene = true;
    t                               = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_FALSE(t.reset);
    EXPECT_FALSE(t.lightingChanged);
    EXPECT_EQ(t.epoch, history.epoch);
    input.change.motionOutsideScene = false;
    --input.lightingRevision;

    // Subcell motion refreshes direct visibility in the same indirect epoch.
    input.lightingRevision     = 11u;
    input.change.reuseIndirect = true;
    t                          = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_FALSE(t.reset);
    EXPECT_TRUE(t.lightingChanged);
    EXPECT_EQ(t.epoch, history.epoch);
    EXPECT_EQ(t.framesSinceChange, 0u);

    // An unsupported move increments the epoch to 0x00ffffff, then wraps to 1 (skipping 0).
    input.change.reuseIndirect = false;
    t                          = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_FALSE(t.reset);
    EXPECT_TRUE(t.lightingChanged);
    EXPECT_EQ(t.epoch, kRadianceCacheEpochMask);
    EXPECT_EQ(t.framesSinceChange, 0u);

    history.epoch          = kRadianceCacheEpochMask;
    input.lightingRevision = 12u;
    t                      = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_FALSE(t.reset);
    EXPECT_TRUE(t.lightingChanged);
    EXPECT_EQ(t.epoch, 1u);
    EXPECT_EQ(t.framesSinceChange, 0u);

    // Explicit reset, scene change, grid change, invalid parent, light set change all reset to epoch 1, age 0.
    input.lightingRevision = 10u;
    input.explicitReset    = true;
    t                      = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_TRUE(t.reset);
    EXPECT_EQ(t.resetReason, RadianceCacheResetReason::eExplicitReset);
    EXPECT_EQ(t.epoch, 1u);
    EXPECT_EQ(t.framesSinceChange, 0u);

    input.explicitReset = false;
    input.sceneIdentity = 43u;
    t                   = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_TRUE(t.reset);
    EXPECT_EQ(t.resetReason, RadianceCacheResetReason::eSceneChanged);

    input.sceneIdentity = 42u;
    input.receiverGrid  = glm::uvec3(960u, 540u, 2u);
    t                   = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_TRUE(t.reset);
    EXPECT_EQ(t.resetReason, RadianceCacheResetReason::eIncompatibleView);

    input.receiverGrid       = glm::uvec3(1920u, 1080u, 1u);
    input.parentHistoryValid = false;
    t                        = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_TRUE(t.reset);
    EXPECT_EQ(t.resetReason, RadianceCacheResetReason::eParentHistoryInvalid);

    input.parentHistoryValid = true;
    input.lightSet           = 100u;
    t                        = EvaluateRadianceCacheLightingTransition(history, input);
    EXPECT_TRUE(t.reset);
    EXPECT_EQ(t.resetReason, RadianceCacheResetReason::eLightSetChanged);
}

TEST(RadianceCachePolicy, ComputeStrideRespectsBudgetWith64BitArithmetic)
{
    EXPECT_EQ(ComputeRadianceCacheStride(glm::uvec2(0u, 1080u)), 0u);
    EXPECT_EQ(ComputeRadianceCacheStride(glm::uvec2(1920u, 0u)), 0u);
    EXPECT_EQ(ComputeRadianceCacheStride(glm::uvec2(1920u, 1080u)), 4u);
    EXPECT_EQ(ComputeRadianceCacheStride(glm::uvec2(3840u, 2160u)), 8u);
    for (const glm::uvec2 extent : {glm::uvec2(7680u, 4320u), glm::uvec2(16384u, 16384u), glm::uvec2(65535u, 65535u)})
    {
        const uint32_t s = ComputeRadianceCacheStride(extent);
        ASSERT_GE(s, kRadianceCacheMinStride);
        const uint64_t blocksX = (uint64_t(extent.x) + s - 1u) / s;
        const uint64_t blocksY = (uint64_t(extent.y) + s - 1u) / s;
        EXPECT_LE(blocksX * blocksY, uint64_t(ZEN_GI_CACHE_UPDATES));
        if (s > kRadianceCacheMinStride)
        {
            const uint64_t prevX = (uint64_t(extent.x) + (s - 1u) - 1u) / (s - 1u);
            const uint64_t prevY = (uint64_t(extent.y) + (s - 1u) - 1u) / (s - 1u);
            EXPECT_GT(prevX * prevY, uint64_t(ZEN_GI_CACHE_UPDATES));
        }
    }
}

TEST_F(RenderCoreTest, RadianceCacheTransactionalPrepareDeclineSuspendAndFailureInjection)
{
    PerPixelGI pixels(device);
    GISettings settings;
    settings.diffuseCache    = true;
    settings.restirGI        = false;
    settings.perPixelSamples = 1.0f;
    const glm::uvec2 extent(1920u, 1080u);
    const glm::uvec2 smallExtent(960u, 540u);

    // 1. Failed preparation due to storage range limit allocates nothing.
    const uint32_t savedRange       = rhi->info.maxStorageBufferRange;
    rhi->info.maxStorageBufferRange = 16u * 1024u * 1024u;
    const uint32_t beforeFail       = rhi->bufferCreations;
    EXPECT_FALSE(pixels.Prepare(extent, settings));
    EXPECT_FALSE(pixels.IsCacheActiveForRecording());
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), nullptr);
    EXPECT_LE(rhi->bufferCreations, beforeFail + 1u); // Only sourceStorage may have been created.
    rhi->info.maxStorageBufferRange = savedRange;

    // 2. Partial allocation failure (2nd cache buffer DiffuseUpdates fails) cleans up 1st buffer without leaking.
    const uint32_t creationsBeforePartial = rhi->bufferCreations;
    rhi->failBufferCreationAt             = creationsBeforePartial + 2u; // 1st = DiffuseCache, 2nd = DiffuseUpdates
    EXPECT_FALSE(pixels.Prepare(extent, settings));
    EXPECT_FALSE(pixels.IsCacheActiveForRecording());
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), nullptr);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedUpdates(pixels), nullptr);
    rhi->failBufferCreationAt = 0u;

    // 3. Initial prepare + declined frame discards candidate buffers and leaves committed None.
    ASSERT_TRUE(pixels.Prepare(extent, settings));
    EXPECT_TRUE(pixels.IsCacheActiveForRecording());
    EXPECT_TRUE(RadianceCacheTestAccess::PendingOwnsCandidate(pixels));
    pixels.OnRenderGraphExecuted(RenderFrameResult::eDeclined);
    EXPECT_EQ(pixels.GetCommittedCacheMode(), RadianceCacheMode::eNone);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), nullptr);

    // 4. Submitted initial frame promotes candidate and records reset -> epoch 1, age 0.
    {
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        ASSERT_TRUE(pixels.Prepare(extent, settings));
        RadianceCacheTestAccess::RecordPreShadeForTest(pixels, graph, 1u, false, 1u, 10u);
        EXPECT_TRUE(RadianceCacheTestAccess::PendingResetRecorded(pixels));
        RadianceCacheTestAccess::MarkRecordedForTest(pixels, true);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        pixels.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
        device->NextFrame();
    }
    RHIBuffer* const committedCache   = RadianceCacheTestAccess::CommittedCache(pixels);
    RHIBuffer* const committedUpdates = RadianceCacheTestAccess::CommittedUpdates(pixels);
    ASSERT_NE(committedCache, nullptr);
    ASSERT_NE(committedUpdates, nullptr);
    EXPECT_EQ(pixels.GetCommittedCacheMode(), RadianceCacheMode::eHashGrid);
    EXPECT_TRUE(RadianceCacheTestAccess::CommittedValid(pixels));
    EXPECT_EQ(RadianceCacheTestAccess::CommittedEpoch(pixels), 1u);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedAge(pixels), 0u);
    {
        const RadianceCacheStats stats = pixels.GetRadianceCacheStats();
        EXPECT_TRUE(stats.active);
        EXPECT_EQ(stats.requestedMode, RadianceCacheMode::eHashGrid);
        EXPECT_EQ(stats.mode, RadianceCacheMode::eHashGrid);
        EXPECT_EQ(stats.lastResetReason, RadianceCacheResetReason::eInitial);
        EXPECT_EQ(stats.logicalBytes, uint64_t(RadianceCache::kCacheBytes) + uint64_t(RadianceCache::kUpdateBytes));
        EXPECT_GE(stats.allocatedBytes, stats.logicalBytes);
        EXPECT_EQ(stats.transientBytes, 0u);
        EXPECT_EQ(stats.peakReplacementBytes, 0u);
    }

    // 4b. RecordUpdate rejects a missing diffuseHits image without emitting passes.
    {
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        ASSERT_TRUE(pixels.Prepare(extent, settings));
        RadianceCacheTestAccess::RecordPreShadeForTest(pixels, graph, 1u, true, 1u, 10u);
        RDGComputePassDesc             emptyUpdate;
        const RadianceCacheUpdateInput missingHits{RayTransmissionMode::Binary, RDGTexture{}, RDGTexture{}};
        EXPECT_FALSE(RadianceCacheTestAccess::Cache(pixels).RecordUpdate(graph, std::move(emptyUpdate), missingHits));
        RadianceCacheTestAccess::Cache(pixels).RecordResolve(graph);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        pixels.OnRenderGraphExecuted(RenderFrameResult::eDeclined);
        graph.Reset();
    }

    // 5. Declined switch to None keeps committed buffers and metadata intact.
    settings.diffuseCache = false;
    ASSERT_TRUE(pixels.Prepare(extent, settings));
    EXPECT_FALSE(pixels.IsCacheActiveForRecording());
    pixels.OnRenderGraphExecuted(RenderFrameResult::eDeclined);
    EXPECT_EQ(pixels.GetCommittedCacheMode(), RadianceCacheMode::eHashGrid);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), committedCache);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedUpdates(pixels), committedUpdates);
    EXPECT_TRUE(RadianceCacheTestAccess::CommittedValid(pixels));

    // 6. Declined candidate replacement discards candidate and keeps committed pair intact.
    settings.diffuseCache = true;
    RadianceCacheTestAccess::SetForceReplacement(pixels, true);
    ASSERT_TRUE(pixels.Prepare(extent, settings));
    EXPECT_TRUE(RadianceCacheTestAccess::PendingOwnsCandidate(pixels));
    pixels.OnRenderGraphExecuted(RenderFrameResult::eDeclined);
    RadianceCacheTestAccess::SetForceReplacement(pixels, false);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), committedCache);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedUpdates(pixels), committedUpdates);
    EXPECT_TRUE(RadianceCacheTestAccess::CommittedValid(pixels));

    // 7. Resize reuses the compatible committed pair without reallocating!
    const uint32_t creationsBeforeResize = rhi->bufferCreations;
    ASSERT_TRUE(pixels.Prepare(smallExtent, settings));
    EXPECT_FALSE(RadianceCacheTestAccess::PendingOwnsCandidate(pixels));
    EXPECT_EQ(rhi->bufferCreations, creationsBeforeResize);
    // Declined resize preserves committed state for original extent.
    pixels.OnRenderGraphExecuted(RenderFrameResult::eDeclined);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), committedCache);

    // 8. Explicit reset survives eDeclined and eSuspended, consumed only on eSubmitted.
    pixels.RequestCacheReset();
    ASSERT_TRUE(pixels.Prepare(extent, settings));
    pixels.OnRenderGraphExecuted(RenderFrameResult::eSuspended);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), committedCache);
    EXPECT_TRUE(RadianceCacheTestAccess::CommittedValid(pixels));
    {
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        ASSERT_TRUE(pixels.Prepare(extent, settings));
        RadianceCacheTestAccess::RecordPreShadeForTest(pixels, graph, 1u, true, 1u, 10u);
        EXPECT_TRUE(RadianceCacheTestAccess::PendingResetRecorded(pixels));
        RadianceCacheTestAccess::MarkRecordedForTest(pixels, true);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        pixels.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
        device->NextFrame();
    }
    EXPECT_EQ(RadianceCacheTestAccess::CommittedResetReason(pixels), RadianceCacheResetReason::eExplicitReset);

    // 9. Submitted fallback (resolve not recorded) invalidates committed history without publishing metadata.
    ASSERT_TRUE(pixels.Prepare(extent, settings));
    pixels.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
    EXPECT_FALSE(RadianceCacheTestAccess::CommittedValid(pixels));
    {
        const RadianceCacheStats fallbackStats = pixels.GetRadianceCacheStats();
        EXPECT_FALSE(fallbackStats.active);
        EXPECT_EQ(fallbackStats.mode, RadianceCacheMode::eNone);
        EXPECT_FALSE(fallbackStats.historyValid);
        EXPECT_GE(fallbackStats.allocatedBytes, fallbackStats.logicalBytes);
    }

    // 9b. Submitted candidate replacement tracks overlap peak separately from logical and steady-state bytes.
    RadianceCacheTestAccess::SetForceReplacement(pixels, true);
    {
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        ASSERT_TRUE(pixels.Prepare(extent, settings));
        EXPECT_TRUE(RadianceCacheTestAccess::PendingOwnsCandidate(pixels));
        RadianceCacheTestAccess::RecordPreShadeForTest(pixels, graph, 1u, true, 1u, 10u);
        RadianceCacheTestAccess::MarkRecordedForTest(pixels, true);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        pixels.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
        device->NextFrame();
    }
    RadianceCacheTestAccess::SetForceReplacement(pixels, false);
    {
        const RadianceCacheStats replacedStats = pixels.GetRadianceCacheStats();
        EXPECT_TRUE(replacedStats.active);
        EXPECT_GE(replacedStats.peakReplacementBytes, 2u * replacedStats.logicalBytes);
    }

    // 10. Submitted disable commits None and retires committed pair.
    settings.diffuseCache = false;
    ASSERT_TRUE(pixels.Prepare(extent, settings));
    RadianceCacheTestAccess::MarkRecordedForTest(pixels, false);
    pixels.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
    EXPECT_EQ(pixels.GetCommittedCacheMode(), RadianceCacheMode::eNone);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), nullptr);
    {
        const RadianceCacheStats noneStats = pixels.GetRadianceCacheStats();
        EXPECT_FALSE(noneStats.active);
        EXPECT_EQ(noneStats.mode, RadianceCacheMode::eNone);
        EXPECT_EQ(noneStats.logicalBytes, 0u);
        EXPECT_EQ(noneStats.allocatedBytes, 0u);
    }

    // 11. eFailed / eBlocked destroys committed cache cleanly.
    settings.diffuseCache = true;
    {
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        ASSERT_TRUE(pixels.Prepare(extent, settings));
        RadianceCacheTestAccess::RecordPreShadeForTest(pixels, graph, 1u, false, 1u, 10u);
        RadianceCacheTestAccess::MarkRecordedForTest(pixels, true);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        pixels.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
        device->NextFrame();
    }
    ASSERT_NE(RadianceCacheTestAccess::CommittedCache(pixels), nullptr);
    pixels.OnRenderGraphExecuted(RenderFrameResult::eBlocked);
    EXPECT_EQ(pixels.GetCommittedCacheMode(), RadianceCacheMode::eNone);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), nullptr);

    pixels.Destroy();
}

TEST_F(ThreadedRenderCoreTest, RadianceCacheTeardownDefersBufferDestructionWhileInFlight)
{
    PerPixelGI pixels(device);
    GISettings settings;
    settings.diffuseCache    = true;
    settings.restirGI        = false;
    settings.perPixelSamples = 1.0f;

    RenderGraph& graph       = *device->GetCurrentFrameRDG();
    ASSERT_TRUE(graph.Begin());
    ASSERT_TRUE(pixels.Prepare(glm::uvec2(640u, 360u), settings));
    RadianceCacheTestAccess::RecordPreShadeForTest(pixels, graph, 1u, false, 1u, 10u);
    RadianceCacheTestAccess::MarkRecordedForTest(pixels, true);
    ASSERT_TRUE(graph.End()) << graph.GetResult().message;

    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(pixels), nullptr);
    ArmGate();
    ASSERT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eSubmitted);
    ASSERT_EQ(gate.entered.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    pixels.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
    const uint64_t cacheId   = RadianceCacheTestAccess::CommittedCache(pixels)->GetStableId();
    const uint64_t updatesId = RadianceCacheTestAccess::CommittedUpdates(pixels)->GetStableId();

    // Destroy the view while the submitted graph is still held at the RHI submission gate.
    pixels.Destroy();
    EXPECT_FALSE(destroyed.contains(cacheId));
    EXPECT_FALSE(destroyed.contains(updatesId));

    gate.Open();
    device->FlushRHIThread();
    device->WaitForPreviousFrames();
    for (uint32_t i = 0u; i < 6u; ++i)
    {
        device->NextFrame();
        ASSERT_TRUE(device->GetCurrentFrameRDG()->Reset());
        device->CollectCompletedResources();
    }
    EXPECT_TRUE(destroyed.contains(cacheId));
    EXPECT_TRUE(destroyed.contains(updatesId));
}

#if defined(ZENRENDER_ENABLE_ASYNC_PIPELINES)
bool HasWarmupProgram(const HeapVector<ScenePipelineWarmup>& list, const char* name)
{
    const NameID target(name);
    bool         found = false;
    for (const ScenePipelineWarmup& entry : list)
    {
        if (entry.program == target)
        {
            found = true;
            break;
        }
    }
    return found;
}

TEST_F(RenderCoreTest, RadianceCacheWarmupSelectionMatchesRecordingRules)
{
    rhi->info.rayQuery.rayQuery                        = true;
    rhi->info.rayQuery.accelerationStructure           = true;
    rhi->info.rayQuery.bufferDeviceAddress             = true;
    rhi->info.rayQuery.graphicsBuild                   = true;
    rhi->info.rayQuery.triangleFloat3                  = true;
    rhi->info.rayQuery.scratchAlignment                = 256u;
    rhi->info.rayTracing.pipeline                      = true;
    rhi->info.rayTracing.shaderGroupHandleSize         = 32u;
    rhi->info.rayTracing.shaderGroupHandleAlignment    = 32u;
    rhi->info.rayTracing.shaderGroupBaseAlignment      = 64u;
    rhi->info.rayTracing.maxShaderGroupStride          = 4096u;
    rhi->info.rayTracing.maxRayRecursionDepth          = 2u;
    rhi->info.rayTracing.maxRayDispatchInvocationCount = 1u << 24u;
    rhi->info.supportStorageImageWithoutFormat         = true;

    CreateTestShaderProgram(device, "DiffuseCacheUpdateSPGrouped");
    CreateTestShaderProgram(device, "ForwardHardwareShadowsUV2SPGrouped");
    for (const bool cacheOn : {true, false})
    {
        for (const bool reblurOn : {true, false})
        {
            GISettings settings;
            settings.rayProvider                          = GISettings::RayProvider::Hardware;
            settings.diffuseCache                         = cacheOn;
            settings.reblur                               = reblurOn;
            settings.specularOcclusion                    = true;
            settings.restirGI                             = true;
            settings.restirHistory                        = true;
            const HeapVector<ScenePipelineWarmup> warmups = GetScenePipelineWarmups(*device, settings);
            EXPECT_EQ(HasWarmupProgram(warmups, "DiffuseCacheResolveSP"), cacheOn);
            EXPECT_EQ(HasWarmupProgram(warmups, "DiffuseCacheUpdateBinarySP"), cacheOn);
            EXPECT_EQ(HasWarmupProgram(warmups, "DiffuseCacheUpdateThinSP"), cacheOn);
            EXPECT_EQ(HasWarmupProgram(warmups, "DiffuseCacheUpdateSP"), cacheOn);
            EXPECT_EQ(HasWarmupProgram(warmups, "DiffuseCacheUpdateSPGrouped"), cacheOn);
            EXPECT_FALSE(HasWarmupProgram(warmups, "DiffuseCacheUpdateThinSPGrouped"));
            EXPECT_TRUE(HasWarmupProgram(warmups, "ForwardHardwareShadowsUV2SPGrouped"));
#    if ZEN_ENABLE_REBLUR
            EXPECT_EQ(HasWarmupProgram(warmups, "ReflectionWorkSetupSP"), reblurOn);
            EXPECT_EQ(HasWarmupProgram(warmups, "PerPixelSpecularFirstSP"), reblurOn && cacheOn);
            EXPECT_EQ(HasWarmupProgram(warmups, "PerPixelSpecularLastSP"), reblurOn && cacheOn);
            EXPECT_EQ(HasWarmupProgram(warmups, "PerPixelSpecularFirstNoCacheSP"), reblurOn && !cacheOn);
            EXPECT_EQ(HasWarmupProgram(warmups, "PerPixelSpecularLastNoCacheSP"), reblurOn && !cacheOn);
            EXPECT_EQ(HasWarmupProgram(warmups, "PerPixelSpecularShadeBinarySP"), !reblurOn);
#    else
            EXPECT_FALSE(HasWarmupProgram(warmups, "ReflectionWorkSetupSP"));
            EXPECT_TRUE(HasWarmupProgram(warmups, "PerPixelSpecularShadeBinarySP"));
#    endif
            EXPECT_TRUE(HasWarmupProgram(warmups, "PerPixelSpecularShadeThinSP"));
            EXPECT_TRUE(HasWarmupProgram(warmups, "PerPixelSpecularShadeSP"));
        }
    }

    GISettings settings;
    settings.rayProvider        = GISettings::RayProvider::Hardware;
    settings.staticBlasGrouping = false;
    EXPECT_FALSE(HasWarmupProgram(GetScenePipelineWarmups(*device, settings), "DiffuseCacheUpdateSPGrouped"));
    settings.staticBlasGrouping            = true;
    settings.accelerationStructureBudgetMB = 1;
    EXPECT_FALSE(HasWarmupProgram(GetScenePipelineWarmups(*device, settings), "DiffuseCacheUpdateSPGrouped"));
}
#endif
