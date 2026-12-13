#pragma once
#include "Graphics/RenderCore/RenderCoreDefs.h"
#include "ZenRender/Renderer/ShaderPrograms.h"
#include "ZenRender/RDG/Detail/RDGPassCompiler.h"
#include "ZenRHI/TestSupport/FakeRHI.h"
#include <span>
#include "ZenRender/Scene/Math.h"
#include "Utils/Errors.h"
#include "ZenRender/RDG/RDGDebugSnapshot.h"
#include "ZenRender/Runtime/RenderDevice.h"
#include "Graphics/RenderCore/RenderScene.h"
#include "ZenRender/Scene/RenderObject.h"
#include "ZenRHI/RHIShaderUtil.h"
#include "Platform/FileSystem.h"
#include "Graphics/RenderCore/TextureManager.h"
#include "ZenRender/Renderer/RendererServer.h"
#include "ZenRender/Features/RendererUtils.h"
#include "ZenRender/Features/GBuffer.h"
#include "ZenRender/Features/SceneCulling.h"
#include "ZenRender/Features/GI/VoxelizerBase.h"
#include "ZenRender/Features/GI/VoxelGIRenderer.h"
#include "ZenRender/Features/GI/HybridGIRenderer.h"
#include "ZenRender/Features/SceneShadowRenderer.h"
#include "ZenRender/Features/DeferredLightingRenderer.h"
#include "ZenRender/Features/SkyboxRenderer.h"
#include "Graphics/RenderCore/RenderConfig.h"
#include "ZenRender/Features/Shared/LightingCapture.h"
#include "SceneGraph/Camera.h"
#include "SceneGraph/Scene.h"
#include "AssetLib/TextureLoader.h"
#include <gli/gli.hpp>
#include <glm/packing.hpp>
#include <filesystem>
#include <gtest/gtest.h>
#include <spdlog/sinks/ostream_sink.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

using namespace zen;
using namespace zen::rc;

namespace zen::rc
{
struct RDGSubmissionTestAccess
{
    static bool LoggedAsyncCompute(const RenderDevice& device)
    {
        return device.GetRDGContext().m_loggedAsyncComputeSubmission;
    }

    static RHICompletionSet FrameCompletion(const RenderDevice& device)
    {
        return device.m_frames[ToIndex(device.GetFrameState().GetFrameSlot())].retirement.requiredSerials;
    }

    static RHIViewport* RecreateViewport(const RenderDevice& device)
    {
        return device.m_recreateViewports.empty() ? nullptr : device.m_recreateViewports.back();
    }

    static void SetRecreateViewport(RenderDevice& device, RHIViewport* viewport)
    {
        device.m_recreateViewports.clear();

        device.SetViewportRecreationPending(viewport, true);
    }

    static RenderSubmissionHistory& History(RenderDevice& device)
    {
        return device.GetRDGContext().m_submissionHistory;
    }

    static bool PrepareHistory(RenderDevice&           device,
                               const RenderGraph&      graph,
                               const RDGSchedule&      schedule,
                               RenderSubmissionUpdate& update)
    {
        return device.GetRDGContext().PrepareScheduledSubmissionHistory(graph, schedule, update);
    }

    static ResourceStateTracker& Tracker(RenderDevice& device)
    {
        return device.GetRDGContext().m_rdgExecutor.GetResourceStateTracker();
    }

    static RHISubmissionDependency Submission(const RenderDevice& device, const RHIResource* resource)
    {
        RHISubmissionDependency result;

        const RenderResourceHistory* history = device.GetRDGContext().m_submissionHistory.Find(resource->GetStableId());

        if (history != nullptr)
        {
            history->writer.point.Resolve(result);
        }

        return result;
    }

    static bool HasHistory(const ResourceStateTracker& tracker, uint64_t id)
    {
        return tracker.HasResourceState(id);
    }

    static const RDGResourceContent* StoredContents(const ResourceStateTracker& tracker, uint64_t id)
    {
        const auto found = tracker.m_contents.find(id);

        return found == tracker.m_contents.end() ? nullptr : &found->second;
    }

    static bool HasHistory(const RenderDevice& device, uint64_t id)
    {
        bool found = HasHistory(device.GetRDGContext().m_rdgExecutor.GetResourceStateTracker(), id)
                  || device.GetRDGContext().m_submissionHistory.Find(id) != nullptr
                  || device.GetRDGContext().m_rdgExecutor.GetMetrics().m_validator.HasState(id);

        return found;
    }

    static size_t PendingFrameCount(const RenderDevice& device)
    {
        size_t count = 0;

        for (const RDGContext::PendingSubmission& pending : device.GetRDGContext().m_pendingSubmissions)
        {
            count += pending.frame != nullptr ? 1u : 0u;
        }

        return count;
    }
};


// Exercise invalidation boundaries without exposing execution plans to renderer callers.
struct RDGExecutionPlanTestAccess
{
    using Plan = RDGExecutor::ExecutionPlan;

    static RDGExecutor& Executor(RenderDevice& device)
    {
        return device.GetRDGContext().m_rdgExecutor;
    }

    static bool Prepare(RDGExecutor& executor, RenderGraph& graph, Plan& plan)
    {
        return executor.PrepareExecution(&graph, plan);
    }

    static bool Refresh(RDGExecutor& executor, Plan& plan)
    {
        return executor.RefreshExecution(plan);
    }

    static bool Execute(RDGExecutor& executor, Plan& plan, RHICommandList& commands)
    {
        return executor.ExecutePrepared(plan, &commands);
    }

    static bool ExecuteGroups(RDGExecutor&                           executor,
                              Plan&                                  plan,
                              std::span<RHICommandList*>             lists,
                              std::span<const RDGExternalQueueState> external = {})
    {
        return executor.ExecutePreparedGroups(plan, lists, external);
    }

    static void AcquireGroups(RenderDevice& device, const RDGSchedule& schedule, HeapVector<RHICommandList*>& lists)
    {
        device.GetRDGContext().AcquireScheduledCmdLists(schedule, lists);
    }

    static void ReleaseGroups(RenderDevice& device, std::span<RHICommandList*> lists)
    {
        device.GetRDGContext().ReleaseScheduledCmdLists(lists);
    }

    static RDGGraphicsPass* Graphics(RenderGraph& graph)
    {
        return graph.m_compiledGfxPasses.empty() ? nullptr : graph.m_compiledGfxPasses[0];
    }

    static RDGDispatchPass* Compute(RenderGraph& graph)
    {
        return graph.m_compiledDispatchPasses.empty() ? nullptr : graph.m_compiledDispatchPasses[0];
    }

    static size_t IdleCount(const RenderGraph& graph)
    {
        return graph.m_idleGfxPasses.size() + graph.m_idleDispatchPasses.size();
    }

    static const RDGCompiledNode& CompiledNode(const RenderGraph& graph, size_t index = 0)
    {
        return graph.m_compiledNodes[index];
    }

    static const RDGPassNode& RecordedNode(const RenderGraph& graph, size_t index = 0)
    {
        return *static_cast<const RDGPassNode*>(graph.m_nodes[index]);
    }

    static size_t IdleBytes(const RenderGraph& graph)
    {
        return graph.m_idlePassBytes;
    }

    template <typename Pass> static void CheckIdlePass(Pass* pass, size_t& bytes)
    {
        EXPECT_EQ(pass->pPipeline, nullptr);

        EXPECT_EQ(pass->queuePreference, RDGQueuePreference::eDefault);

        EXPECT_TRUE(pass->passTag.ToString().empty());

        EXPECT_FALSE(pass->shaderParameters.HasAnyParameter());

        EXPECT_TRUE(pass->indirectBindings.empty());

        bytes += pass->GetStorageBytes();
    }

    static void CheckIdle(const RenderGraph& graph)
    {
        size_t bytes = 0;

        for (RDGGraphicsPass* pass : graph.m_idleGfxPasses)
        {
            CheckIdlePass(pass, bytes);

            EXPECT_EQ(pass->pRenderingLayout, nullptr);

            EXPECT_TRUE(pass->geometryBuffer.vertexBuffers.empty());

            EXPECT_EQ(pass->geometryBuffer.pIndexBuffer, nullptr);

            EXPECT_EQ(pass->geometryBuffer.indexBufferFormat, DataFormat::eR32UInt);

            EXPECT_EQ(pass->geometryBuffer.indexBufferOffset, 0u);
        }

        for (RDGDispatchPass* pass : graph.m_idleDispatchPasses)
        {
            CheckIdlePass(pass, bytes);
        }

        EXPECT_EQ(bytes, IdleBytes(graph));

        EXPECT_LE(bytes, graph.cMaxIdlePassBytes);

        EXPECT_LE(IdleCount(graph), graph.cMaxIdlePassCount);
    }
};

} // namespace zen::rc

namespace zen::test::rc_unit
{
struct SceneInputs
{
    TextureManager*                                textureOwner{nullptr};
    const FrameBufferRing*                         vertexRing{};
    RHIBuffer*                                     vertices{};
    RHIBuffer*                                     indices{};
    RHIBuffer*                                     nodes{};
    RHIBuffer*                                     materials{};
    RHIBuffer*                                     uv{};
    HeapVector<RHITextureView*>                    textures;
    HeapVector<RHISampler*>                        samplers;
    EnvTexture                                     environment;
    sg::CameraUniformData                          camera{};
    SceneUniformData                               uniforms{};
    HeapVector<RenderScene::ShadowCaster>          shadowCasters;
    HeapVector<RenderScene::InstanceTriangleRange> triangleRanges;
    HeapVector<asset::Vertex>                      cpuVertices;
    HeapVector<uint32_t>                           cpuIndices;
    HeapVector<sg::MaterialData>                   materialsData;
};

extern std::unordered_map<std::string, asset::TextureInfo> textureFiles;
extern SceneInputs                                         sceneInputs;

void           RegisterReflectedShader(TestRHI& rhi, NameID name, RHIShaderCreateInfo info);
ShaderProgram* CreateTestShaderProgram(RenderDevice* device, NameID name);

class RenderCoreTest : public testing::Test
{
protected:
    void SetUp() override;

    testing::AssertionResult RecordSkybox(RenderGraph&      graph,
                                          SkyboxRenderer&   skybox,
                                          RenderScene&      scene,
                                          const RenderView& view);
    GBufferTextures          RecordGBuffer(RenderGraph&              graph,
                                           DeferredLightingRenderer& renderer,
                                           RenderScene&              scene,
                                           const RenderView&         view,
                                           bool                      hybrid = false);
    void RecordPBR(RenderGraph& graph, DeferredLightingRenderer& renderer, RenderScene& scene, const RenderView& view);

    void InitializeDevice(RHIViewport*              viewport,
                          uint32_t                  frameCount  = 2,
                          RHIExecutionMode          mode        = RHIExecutionMode::eInline,
                          AsyncComputeMode          asyncMode   = RenderConfig::GetInstance().asyncComputeMode,
                          RHIQueueCapabilities      queues      = {false, false, {0, 1, 2}},
                          RHIQueueCopyCapabilities  computeCopy = {false, true, true, {1, 1, 1}},
                          RHIRayQueryCapabilities   rayQuery    = {},
                          RHIRayTracingCapabilities rayTracing  = {});

    void TearDown() override;

    TestBuffer* Buffer(uint32_t size = 64);

    RHITexture* Texture(uint32_t mipmaps = 1);

    void AllocateRendererInputs(int                      epoch,
                                TestViewport&            viewport,
                                HeapVector<RHIBuffer*>&  ownedBuffers,
                                HeapVector<RHITexture*>& ownedTextures);

    DestructionLog destroyed;
    TestRHI*       rhi{nullptr};
    RenderDevice*  device{nullptr};
};

class RenderCoreEnvironmentTest : public RenderCoreTest
{
protected:
    TestViewport              viewport;
    UniquePtr<RendererServer> server;

    void SetUp() override;
    void TearDown() override;
};

class ThreadedRenderCoreTest : public RenderCoreTest
{
protected:
    void SetUp() override
    {
        InitializeDevice(nullptr, 3, RHIExecutionMode::eThreaded);
        device->FlushRHIThread();
    }

    void TearDown() override
    {
        gate.Open();
        viewport.ReleaseForTeardown();
        RenderCoreTest::TearDown();
    }

    void ArmGate()
    {
        device->FlushRHIThread();
        gate.frameState       = &rhi->GetRuntime().frameState;
        rhi->beforeSubmission = std::bind_front(&RHISubmissionGate::OnSubmission, &gate);
    }

    TestViewport      viewport;
    RHISubmissionGate gate;
};

// Exercise the actual shared allocation/reset contract without loading a scene or GPU shaders.
class TestVoxelVolumes : public VoxelizerBase
{
public:
    TestVoxelVolumes(TestRHI&      backend,
                     RenderDevice* device,
                     DataFormat    format,
                     bool          radianceInputs = false,
                     uint32_t      dimension      = 8) :
        VoxelizerBase(device), m_backend(backend), m_radianceInputs(radianceInputs)
    {
        m_voxelTexResolution = dimension;

        m_voxelCount         = dimension * dimension * dimension;

        m_voxelTexFormat     = format;
    }

    void Init(uint32_t = 0) override
    {
        RHIShaderCreateInfo info;

        info.stageFlags.SetFlag(RHIShaderStageFlagBits::eCompute);

        info.spirvFileName[ToUnderlying(RHIShaderStage::eCompute)] = "VoxelGI/clear_owners.comp.spv";

        RegisterReflectedShader(m_backend, "VoxelClearOwnersSP", info);

        CreateTestShaderProgram(static_cast<RenderDevice*>(m_pRenderDevice), "VoxelClearOwnersSP");

        PrepareTextures();

        // Mock fixtures select their policy explicitly, independent of engine.cfg.
        m_requestAveragedReflectance = false;

        if (m_radianceInputs)
        {
            EXPECT_TRUE(EnableRadianceInputs());
        }
    }

    bool BeginVolumeUpdate(RenderGraph& graph, RDGQueuePreference preference = RDGQueuePreference::eDefault)
    {
        return BeginVoxelization(graph, preference);
    }

    void ResolveVolume(RenderGraph& graph)
    {
        ResolveSurface(graph, RDGQueuePreference::eDefault);
    }

    void EnableAveragedReflectanceForTest()
    {
        m_requestAveragedReflectance = true;

        m_reflectanceBudgetBytes     = 8 * 1024 * 1024;

        RHIShaderCreateInfo info;

        info.stageFlags.SetFlag(RHIShaderStageFlagBits::eCompute);

        info.spirvFileName[ToUnderlying(RHIShaderStage::eCompute)] = "VoxelGI/clear_owners_averaged.comp.spv";

        RegisterReflectedShader(m_backend, "VoxelClearOwnersAveragedSP", info);

        CreateTestShaderProgram(static_cast<RenderDevice*>(m_pRenderDevice), "VoxelClearOwnersAveragedSP");
    }

private:
    TestRHI& m_backend;
    bool     m_radianceInputs;
};


inline RDGResourceInfo DescribeResource(RDGResourceManager* resources, RDGResource resource)
{
    RDGResourceInfo info;
    EXPECT_TRUE(resources->GetResourceInfo(resource, info));
    return info;
}

inline RDGTextureDesc LogicalTexture(uint32_t mips = 1)
{
    RDGTextureDesc desc{};
    desc.name      = "logical_texture";
    desc.texFormat = {DataFormat::eR8G8B8A8UNORM, TextureDimension::e2D, SampleCount::e1, 8, 8, 1, 1, mips, false};
    desc.usageFlags.SetFlag(RHITextureUsageFlagBits::eSampled);
    return desc;
}

inline RDGBufferDesc LogicalBuffer()
{
    RDGBufferDesc desc{};
    desc.name = "logical_buffer";
    desc.size = 64;
    desc.usageFlags.SetFlag(RHIBufferUsageFlagBits::eStorageBuffer);
    return desc;
}

inline RDGComputePassDesc IntentPass(NameID tag = "intent")
{
    RDGComputePassDesc desc;
    desc.SetShaderProgramName("intent");
    desc.SetPassTag(tag);
    return desc;
}

inline bool IsResourceBound(const TestContext& context, RHIResource* resource)
{
    return std::find(context.boundResources.begin(), context.boundResources.end(), resource) != context.boundResources.end();
}

template <typename T> inline bool HasShaderValue(const TestContext& context, const T& value)
{
    return std::any_of(context.values.begin(), context.values.end(), [&value](const std::vector<uint8_t>& bytes) {
        return bytes.size() == sizeof(value) && std::memcmp(bytes.data(), &value, sizeof(value)) == 0;
    });
}

inline void CaptureVersionGraph(RenderDevice* device)
{
    RDGMetricsOptions options;
    options.logging.sampleEvery  = 1;
    options.logging.minInterval  = std::chrono::milliseconds(0);
    options.includeTransferNodes = true;
    options.maxNodeDetails       = 128;
    device->GetRDGMetrics().Configure(options);
    device->GetRDGMetrics().SetSink({});
}

inline std::vector<int32_t> CapturedOrder(RenderDevice* device)
{
    const RDGMetricsSnapshot& sample = device->GetRDGMetrics().GetLastSnapshot();
    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eOrdering)], 0u) << RDGMetrics::Format(sample);
    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eMissingBarrier)], 0u);
    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eAccessCoverage)], 0u);
    std::vector<int32_t> order;
    for (const RDGNodeMetrics& node : sample.nodes)
    {
        order.push_back(node.id);
    }
    return order;
}

inline uint32_t CountGIPasses(const RDGMetricsSnapshot& snapshot, std::string_view prefix)
{
    uint32_t count = 0;
    for (const RDGNodeMetrics& node : snapshot.nodes)
    {
        if (std::string_view(node.name.CStr()).starts_with(prefix))
        {
            ++count;
        }
    }
    return count;
}
} // namespace zen::test::rc_unit

using namespace zen::test::rc_unit;
