#include "RenderCoreGPUFixture.h"
#include "ZenRender/Features/Shared/HybridGI.h"

namespace
{
#include "Modules/ForwardBlendFixture.inl"
#include "Modules/HybridGIPassListTests.inl"
#include "Modules/GICacheTests.inl"
#include "Modules/RayOriginTests.inl"
} // namespace
