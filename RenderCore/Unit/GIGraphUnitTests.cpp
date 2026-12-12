#include "RenderCoreUnitFixture.h"
#include "Graphics/RenderCore/V2/Features/GI/GIFeatures.h"

namespace
{
// These tests inject captures and failures between recording stages and control the history outcome themselves.
bool RecordHybridGI(RenderGraph&           graph,
                    const RenderView&      view,
                    VoxelGIRenderer&       gi,
                    HybridGIRenderer&      hybrid,
                    const GBufferTextures& surfaces)
{
    const GIGather            gather  = WorldRadianceCacheFeature::Record(graph, view, hybrid, surfaces, {&gi, nullptr});
    const ScreenProbeLighting probes  = ScreenProbeFeature::Record(graph, gather);
    const GlossyLighting      glossy  = GlossyReflectionsFeature::Record(graph, gather, probes);
    const LightingSources     sources = ScreenProbeGatherFeature::Record(graph, gather, probes, glossy);
    return PixelGatherFeature::Record(graph, gather, sources).gi != nullptr;
}
} // namespace

#include "Modules/VoxelGIRendererTests.inl"
#include "Modules/HybridGIRendererTests.inl"
