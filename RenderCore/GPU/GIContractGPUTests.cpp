#include "RenderCoreGPUFixture.h"
#include "ZenRender/Features/GBufferFeature.h"
#include "ZenRender/Features/SceneCullingFeature.h"
#include "ZenRender/Features/Shared/HybridGI.h"
#include "ZenRender/Features/Shared/SurfaceIrradiance.h"
#include "ZenRender/Renderer/ShaderPrograms.h"
#include <cstdlib>
#include <string_view>

namespace zen::rc
{
struct RadianceCacheTestAccess
{
    static PerPixelGI& Pixels(HybridGIRenderer& hybrid)
    {
        return hybrid.m_pixels;
    }

    static const PerPixelGI& Pixels(const HybridGIRenderer& hybrid)
    {
        return hybrid.m_pixels;
    }

    static Mat4 PreviousCamera(const HybridGIRenderer& hybrid)
    {
        return hybrid.m_uniforms.previousProjectionView;
    }

    static RHIBuffer* PreviousReservoir(const HybridGIRenderer& hybrid)
    {
        return hybrid.m_pixels.m_submittedReservoirs.read;
    }

    static RHIBuffer* NextReservoir(const HybridGIRenderer& hybrid)
    {
        return hybrid.m_pixels.m_submittedReservoirs.write;
    }

    static RHIBuffer* CommittedCache(const HybridGIRenderer& hybrid)
    {
        return hybrid.m_pixels.m_radianceCache.m_committed.cache;
    }

    static RHIBuffer* CommittedUpdates(const HybridGIRenderer& hybrid)
    {
        return hybrid.m_pixels.m_radianceCache.m_committed.updates;
    }

    static RadianceCacheMode CommittedMode(const HybridGIRenderer& hybrid)
    {
        return hybrid.m_pixels.m_radianceCache.m_committed.mode;
    }

    static uint32_t CommittedEpoch(const HybridGIRenderer& hybrid)
    {
        return hybrid.m_pixels.m_radianceCache.m_committed.history.epoch;
    }

    static void SetForceReplacement(HybridGIRenderer& hybrid, bool force)
    {
        hybrid.m_pixels.m_radianceCache.m_forceReplacement = force;
    }

    static void RequestReset(HybridGIRenderer& hybrid)
    {
        hybrid.m_pixels.RequestCacheReset();
    }

    static void SetTestInactiveOverride(HybridGIRenderer& hybrid, RHIBuffer* buffer)
    {
        hybrid.m_pixels.m_radianceCache.m_testInactiveOverride = buffer;
    }
};
} // namespace zen::rc

namespace
{
#include "Modules/ForwardBlendFixture.inl"
#include "Modules/HybridGIPassListTests.inl"
#include "Modules/RayOriginTests.inl"
} // namespace
