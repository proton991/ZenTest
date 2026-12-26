#pragma once
#include <span>
#include "Graphics/RenderCore/RenderConfig.h"
#include "Graphics/RenderCore/TextureManager.h"
#include "ZenRender/Scene/Math.h"
#include "AssetLib/SceneRuntimeBuilder.h"
#include "AssetLib/SceneLoader.h"
#include "ZenRender/Runtime/RenderDevice.h"
#include "ZenRender/Runtime/ShaderProgram.h"
#include "ZenRender/Scene/SceneRayQuery.h"
#include "ZenRender/Scene/DistanceFieldScene.h"
#include "ZenRender/Features/ComputeDispatch.h"
#include "ZenRender/Features/GI/GIRenderer.h"
#include "ZenRender/Features/GI/HybridGIRenderer.h"
#include "ZenRender/Features/SceneShadowRenderer.h"
#include "ZenRender/Renderer/RendererServer.h"
#include "ZenRender/Features/DeferredLightingRenderer.h"
#include "ZenRender/Features/GBuffer.h"
#include "ZenRender/Features/SceneCulling.h"
#include "ZenRender/Features/ForwardDrawCache.h"
#include "ZenRender/Features/ForwardDepthSort.h"
#include "ZenRender/Features/RendererUtils.h"
#include "ZenRender/Features/Shared/ReSTIRGI.h"
#include "ZenRender/Features/Shared/LightingCapture.h"
#include "ZenRender/Features/Shared/EnvironmentSampling.h"
#include "Graphics/RenderCore/RenderScene.h"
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
    static bool          EnsureEngineShadersBuilt(RenderDevice* device);
    static bool          EnsureRendererServer(RenderDevice* device);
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
    UniquePtr<TextureManager>             textureManager;

    void SetUp() override;
    void TearDown() override;

    RHIBuffer* Buffer(uint32_t                         size,
                      RHIFlags<RHIBufferUsageFlagBits> usage,
                      const void*                      data       = nullptr,
                      RHIBufferAllocateType            allocation = RHIBufferAllocateType::eCPUWriteGPURead);

    RHIAccelerationStructure* Structure(const RHIAccelerationStructureBuildDesc&   desc,
                                        std::span<RHIAccelerationStructure* const> references = {});

    void CheckQueryQueue(const RenderGraph& graph, uint32_t expectedQueries = 1) const;

    struct TriangleBuild;
    void CreateTriangleBuild(TriangleBuild& rig);
    void AllocateTriangleBuild(TriangleBuild& rig);

    void AllocateBuildScratch(RHIAccelerationStructureBuildInfo& build);

    void CheckSceneHits(RenderScene&   scene,
                        SceneRayQuery& queries,
                        float          dynamicDistance,
                        bool           rawIntersection = false,
                        float          staticDistance  = 1.5f,
                        uint32_t       expectedQueries = 1);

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
