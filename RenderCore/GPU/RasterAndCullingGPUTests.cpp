#include "RenderCoreGPUFixture.h"
#include "ZenRender/Features/GBufferFeature.h"
#include "ZenRender/Features/SceneCullingFeature.h"
#include "ZenRender/Features/Shared/MaterialSampling.h"
#include "Graphics/RenderCore/TextureStreaming.h"
#include "Graphics/RenderCore/TextureDemand.h"

#if ZEN_TEST_WORLD_ASSETS
#include "../../Support/AssemblyFiles.h"
#include "Systems/SceneEditor.h"
#endif

namespace
{
#if ZEN_TEST_WORLD_ASSETS
#include "Modules/WorldStreamingTests.inl"
#endif
#include "Modules/CompactGBufferTests.inl"
#include "Modules/SceneGeometryUpdatesTests.inl"
#include "Modules/SceneCullingTests.inl"
#include "Modules/SceneCullingRasterTests.inl"
#include "Modules/ForwardBlendRasterTests.inl"
#include "Modules/ForwardDepthSortTests.inl"
#include "Modules/ForwardClusterCullingTests.inl"

INSTANTIATE_TEST_SUITE_P(SubmissionModes, RasterComputeGPUTest, testing::ValuesIn(GetGPUExecutionModes()));
} // namespace
