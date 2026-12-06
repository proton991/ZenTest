#include "RenderCoreGPUFixture.h"

namespace
{
#include "Modules/CompactGBufferTests.inl"
#include "Modules/SceneGeometryUpdatesTests.inl"
#include "Modules/SceneCullingTests.inl"
#include "Modules/SceneCullingRasterTests.inl"
#include "Modules/ForwardBlendRasterTests.inl"
#include "Modules/ForwardDepthSortTests.inl"
#include "Modules/ForwardClusterCullingTests.inl"

INSTANTIATE_TEST_SUITE_P(SubmissionModes, RasterComputeGPUTest, testing::ValuesIn(GetGPUExecutionModes()));
} // namespace
