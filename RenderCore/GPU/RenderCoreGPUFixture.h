#pragma once
#include <span>
#include "Graphics/RenderCore/V2/RenderConfig.h"
#include "Math/Math.h"
#include "AssetLib/SceneRuntimeBuilder.h"
#include "AssetLib/SceneLoader.h"
#include "Graphics/RenderCore/V2/RenderDevice.h"
#include "Graphics/RenderCore/V2/ShaderProgram.h"
#include "Graphics/RenderCore/V2/SceneRayQuery.h"
#include "Graphics/RenderCore/V2/DistanceFieldScene.h"
#include "Graphics/RenderCore/V2/ComputeDispatch.h"
#include "Graphics/RenderCore/V2/Renderer/VoxelizerBase.h"
#include "Graphics/RenderCore/V2/Renderer/VoxelGIRenderer.h"
#include "Graphics/RenderCore/V2/Renderer/HybridGIRenderer.h"
#include "Graphics/RenderCore/V2/Renderer/SceneShadowRenderer.h"
#include "Graphics/RenderCore/V2/Renderer/RendererServer.h"
#include "Graphics/RenderCore/V2/Renderer/DeferredLightingRenderer.h"
#include "Graphics/RenderCore/V2/Renderer/GBuffer.h"
#include "Graphics/RenderCore/V2/Renderer/SceneCulling.h"
#include "Graphics/RenderCore/V2/Renderer/ForwardDrawCache.h"
#include "Graphics/RenderCore/V2/Renderer/ForwardDepthSort.h"
#include "Graphics/RenderCore/V2/Renderer/RendererUtils.h"
#include "Graphics/Shared/ReSTIRGI.h"
#include "Graphics/Shared/LightingCapture.h"
#include "Graphics/Shared/EnvironmentSampling.h"
#include "Graphics/RenderCore/V2/RenderScene.h"
#include "ZenRHI/RHIGPUFrameTiming.h"
#include "SceneGraph/Camera.h"
#include "SceneGraph/Light.h"
#include <glm/gtc/packing.hpp>
#include <volk.h>
#include "ZenRHI/Vulkan/VulkanInterop.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <thread>
#include <vector>

namespace zen::test::rc_gpu
{
using namespace zen;
using namespace zen::rc;

// Returns {3u} (Threaded + AsyncComputeAuto) by default for fast Tier-1 GPU runs,
// or {0u, 1u, 2u, 3u} when ZENTEST_GPU_FULL_MATRIX=1 for Tier-2 nightly matrices.
std::vector<uint32_t> GetGPUExecutionModes();

// Shared per-process Vulkan RenderDevice cache keyed by (hardwareRayTracing, executionMode).
// Avoids rebuilding VkDevice + 50 validated pipelines on every single test case.
class SharedGPUDevicePool
{
public:
    static RenderDevice* Acquire(uint32_t executionMode, bool hardwareRayTracing);
    static void          EnsureEngineShadersBuilt(RenderDevice* device);
    static void          EnsureRendererServer(RenderDevice* device);
    static void          ResetBetweenTests(RenderDevice* device);
    static void          Shutdown();
};

class RayQueryIntegrationTest : public testing::TestWithParam<uint32_t>
{
protected:
    RenderDevice*                         device{nullptr};
    HeapVector<RHIBuffer*>                buffers;
    HeapVector<RHITexture*>               textures;
    HeapVector<RHIAccelerationStructure*> structures;

    void SetUp() override;
    void TearDown() override;

    void EnsureEngineShadersBuilt()
    {
        SharedGPUDevicePool::EnsureEngineShadersBuilt(device);
    }

    void EnsureRendererServer()
    {
        SharedGPUDevicePool::EnsureRendererServer(device);
    }

    RHIBuffer* Buffer(uint32_t                         size,
                      RHIFlags<RHIBufferUsageFlagBits> usage,
                      const void*                      data       = nullptr,
                      RHIBufferAllocateType            allocation = RHIBufferAllocateType::eCPUWriteGPURead);

    RHIAccelerationStructure* Structure(const RHIAccelerationStructureBuildDesc&   desc,
                                        std::span<RHIAccelerationStructure* const> references = {});

    void CheckQueryQueue(const RenderGraph& graph, uint32_t expectedQueries = 1) const;

    void AllocateBuildScratch(RHIAccelerationStructureBuildInfo& build);

    void CheckSceneHits(RenderScene&   scene,
                        SceneRayQuery& queries,
                        float          dynamicDistance,
                        bool           rawIntersection = false,
                        float          staticDistance  = 1.5f);

    RHIBuffer* RecordScenePipelineCheck(RenderGraph&   graph,
                                        RenderScene&   scene,
                                        SceneRayQuery& queries,
                                        Vec4           worldOffset,
                                        bool           indirect,
                                        bool           reorder);

    static void TraceScenePipeline(RDGPassCmdEncoder& encoder, Vec4 worldOffset, RHIBuffer* arguments);

    void Query(RenderGraph& graph, RHIAccelerationStructure* tlas, RHIBuffer* output);
};

class RasterComputeGPUTest : public testing::TestWithParam<uint32_t>
{
protected:
    RenderDevice*           device{nullptr};
    HeapVector<RHIBuffer*>  buffers;
    HeapVector<RHITexture*> textures;

    void SetUp() override;
    void TearDown() override;

    void EnsureRendererServer()
    {
        SharedGPUDevicePool::EnsureRendererServer(device);
    }

    RHIBuffer* Buffer(uint32_t bytes, RHIBufferAllocateType type, const void* data = nullptr);
};

template <class T> HeapVector<T> ReadStaticBuffer(RHIBuffer* buffer)
{
    HeapVector<T> result(buffer->GetRequiredSize() / sizeof(T));

    const uint8_t* data = buffer->Map();

    EXPECT_NE(data, nullptr);

    if (data != nullptr)
    {
        std::memcpy(result.data(), data, buffer->GetRequiredSize());

        buffer->Unmap();
    }

    return result;
}

inline uint32_t VisibilityRandom(uint32_t& state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
} // namespace zen::test::rc_gpu

using namespace zen::test::rc_gpu;
