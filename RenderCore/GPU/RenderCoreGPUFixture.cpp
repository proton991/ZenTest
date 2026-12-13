#include "RenderCoreGPUFixture.h"
#include "Graphics/RenderCore/RenderingSettings.h"
#include "ZenRender/Renderer/ShaderPrograms.h"

namespace zen::test::rc_gpu
{
namespace
{
struct SharedDeviceState
{
    UniquePtr<RenderDevice>   device;
    UniquePtr<RendererServer> server;
    VkDebugUtilsMessengerEXT  messenger{VK_NULL_HANDLE};
    VkInstance                instance{VK_NULL_HANDLE};
    uint32_t                  mode{UINT32_MAX};
    bool                      hardwareRT{true};
    bool                      engineShadersBuilt{false};
};

SharedDeviceState g_sharedState{};

VKAPI_ATTR VkBool32 VKAPI_CALL GPUValidationCallback(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                     VkDebugUtilsMessageTypeFlagsEXT,
                                                     const VkDebugUtilsMessengerCallbackDataEXT* data,
                                                     void*)
{
    ADD_FAILURE() << data->pMessage;
    return VK_FALSE;
}

class SharedGPUShutdownEnv final : public testing::Environment
{
public:
    void TearDown() override
    {
        SharedGPUDevicePool::Shutdown();
    }
};

void RegisterShutdownEnvOnce()
{
    static bool registered = false;
    if (!registered)
    {
        registered = true;
        testing::AddGlobalTestEnvironment(new SharedGPUShutdownEnv());
    }
}

void RegisterRayQueryCheckPrograms(RenderDevice* device)
{
    if (device->GetGPUInfo().rayQuery.IsUsable())
    {
        device->GetShaderProgramManager().StoreProgram(
            ZEN_NEW() ComputeFileSP(device, "RayQueryCheckSP", "VoxelGI/Calibration/ray_query_check.comp.spv"));
        device->GetShaderProgramManager().StoreProgram(
            ZEN_NEW() ComputeFileSP(device, "SceneRayQueryCheckSP", "VoxelGI/Calibration/scene_ray_query_check.comp.spv"));
    }
    if (device->GetGPUInfo().rayTracing.IsUsable())
    {
        const HeapVector<ShaderProgram::StageFile> modules = {
            {RHIShaderStage::eRayGeneration, "VoxelGI/Calibration/scene_rt_check.rgen.spv"},
            {RHIShaderStage::eMiss, "VoxelGI/Calibration/scene_rt_check.rmiss.spv"},
            {RHIShaderStage::eClosestHit, "VoxelGI/Calibration/scene_rt_check.rchit.spv"},
            {RHIShaderStage::eAnyHit, "VoxelGI/Calibration/scene_rt_check.rahit.spv"}};
        device->GetShaderProgramManager().StoreProgram(ZEN_NEW() RayTracingFileSP(device, "SceneRTCheckSP", modules));
        device->GetShaderProgramManager().StoreProgram(ZEN_NEW()
                                                           RayTracingFileSP(device, "SceneRTPlainCheckSP", modules, false));
    }
}
} // namespace

std::vector<uint32_t> GetGPUExecutionModes()
{
    std::vector<uint32_t> modes;
    const char*           env = std::getenv("ZENTEST_GPU_FULL_MATRIX");
    if (env != nullptr && std::string_view(env) == "1")
    {
        modes = {0u, 1u, 2u, 3u};
    }
    else
    {
        modes = {3u};
    }
    return modes;
}

RenderDevice* SharedGPUDevicePool::Acquire(uint32_t executionMode, bool hardwareRayTracing)
{
    RegisterShutdownEnvOnce();

    if (g_sharedState.device && (g_sharedState.mode != executionMode || g_sharedState.hardwareRT != hardwareRayTracing))
    {
        Shutdown();
    }

    if (!g_sharedState.device)
    {
        zen::rc::RenderConfig::GetInstance().rhiDevice.SetExecutionCountersEnabled(true);
        zen::rc::RenderConfig::GetInstance().rhiDevice.SetValidationMode(RHIValidationMode::eRequired);
        zen::rc::RenderConfig::GetInstance().rhiDevice.SetGPUProfilerMarkers(true);
        zen::rc::RenderConfig::GetInstance().rhiDevice.SetRayTracingDisabled(!hardwareRayTracing);

        g_sharedState.device =
            CreateRenderDevice(2, (executionMode & 1u) ? RHIExecutionMode::eThreaded : RHIExecutionMode::eInline,
                               (executionMode & 2u) ? AsyncComputeMode::eAuto : AsyncComputeMode::eDisabled);
        g_sharedState.device->Init();

        g_sharedState.mode               = executionMode;
        g_sharedState.hardwareRT         = hardwareRayTracing;
        g_sharedState.engineShadersBuilt = false;
        g_sharedState.instance           = GetVulkanDeviceHandles(g_sharedState.device->GetRHI()).instance;

        if (zen::rc::RenderConfig::GetInstance().rhiDevice.ValidationEnabled())
        {
            VkDebugUtilsMessengerCreateInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            info.messageType     = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
            info.pfnUserCallback = GPUValidationCallback;
            EXPECT_EQ(vkCreateDebugUtilsMessengerEXT(g_sharedState.instance, &info, nullptr, &g_sharedState.messenger),
                      VK_SUCCESS);
        }

        if (hardwareRayTracing)
        {
            RegisterRayQueryCheckPrograms(g_sharedState.device.Get());
        }
    }

    return g_sharedState.device.Get();
}

bool SharedGPUDevicePool::EnsureEngineShadersBuilt(RenderDevice* device)
{
    if (!g_sharedState.engineShadersBuilt)
    {
        g_sharedState.engineShadersBuilt = BuildShaderPrograms(*device, RenderConfig::GetInstance().hybridHitStream);
    }
    return g_sharedState.engineShadersBuilt;
}

bool SharedGPUDevicePool::EnsureRendererServer(RenderDevice* device)
{
    const bool ready = EnsureEngineShadersBuilt(device);
    if (ready && device->GetRendererServer() == nullptr)
    {
        g_sharedState.server = MakeUnique<RendererServer>(*device, LoadRendererSettings(platform::ConfigLoader::GetInstance()));
    }
    return ready;
}

void SharedGPUDevicePool::ResetBetweenTests(RenderDevice* device)
{
    if (device != nullptr)
    {
        device->FlushRHIThread();
        device->WaitForIdle();
        if (device->GetRendererServer() != nullptr)
        {
            device->GetRendererServer()->SetRenderScene(nullptr);
            device->GetRendererServer()->SetRenderOption(RenderOption::ePBR);
        }
        device->CollectCompletedResources();
        EXPECT_TRUE(device->PrepareForSceneReplacement());
    }
}

void SharedGPUDevicePool::Shutdown()
{
    if (g_sharedState.device)
    {
        g_sharedState.device->FlushRHIThread();
        g_sharedState.device->WaitForIdle();
        g_sharedState.server.Reset();
        if (g_sharedState.messenger != VK_NULL_HANDLE)
        {
            vkDestroyDebugUtilsMessengerEXT(g_sharedState.instance, g_sharedState.messenger, nullptr);
            g_sharedState.messenger = VK_NULL_HANDLE;
        }
        g_sharedState.device.Reset();
        g_sharedState.instance           = VK_NULL_HANDLE;
        g_sharedState.mode               = UINT32_MAX;
        g_sharedState.engineShadersBuilt = false;
        zen::rc::RenderConfig::GetInstance().rhiDevice.SetRayTracingDisabled(false);
        zen::rc::RenderConfig::GetInstance().rhiDevice.SetGPUProfilerMarkers(false);
    }
}

void RayQueryIntegrationTest::SetUp()
{
    device = SharedGPUDevicePool::Acquire(GetParam(), true);
    ASSERT_NE(device, nullptr);
}

void RayQueryIntegrationTest::TearDown()
{
    if (device != nullptr)
    {
        device->FlushRHIThread();
        device->WaitForIdle();
        if (textureManager)
        {
            textureManager->Destroy();
            textureManager.Reset();
        }
        for (RHIAccelerationStructure* structure : structures)
        {
            device->DeferReleaseResource(structure);
        }
        for (RHIBuffer* buffer : buffers)
        {
            device->DestroyBuffer(buffer);
        }
        for (RHITexture* texture : textures)
        {
            device->DestroyTexture(texture);
        }
        structures.clear();
        buffers.clear();
        textures.clear();
        SharedGPUDevicePool::ResetBetweenTests(device);
    }
}

RHIBuffer* RayQueryIntegrationTest::Buffer(uint32_t                         size,
                                           RHIFlags<RHIBufferUsageFlagBits> usage,
                                           const void*                      data,
                                           RHIBufferAllocateType            allocation)
{
    RHIBufferCreateInfo info;
    info.size         = size;
    info.usageFlags   = usage;
    info.allocateType = allocation;
    RHIBuffer* buffer = device->CreateBuffer(info);
    buffers.push_back(buffer);
    if (data != nullptr && buffer != nullptr)
    {
        std::memcpy(buffer->Map(), data, size);
        buffer->Unmap();
    }
    return buffer;
}

RHIAccelerationStructure* RayQueryIntegrationTest::Structure(const RHIAccelerationStructureBuildDesc&   desc,
                                                             std::span<RHIAccelerationStructure* const> references)
{
    const RHIAccelerationStructureBuildSizes sizes = device->GetRHI().GetAccelerationStructureBuildSizes(desc);
    RHIAccelerationStructureCreateInfo       info;
    info.type                        = desc.type;
    info.size                        = sizes.storageSize;
    info.referencedStructures        = references;
    RHIAccelerationStructure* result = device->GetRHI().CreateAccelerationStructure(info);
    structures.push_back(result);
    return result;
}

void RayQueryIntegrationTest::CheckQueryQueue(const RenderGraph& graph, uint32_t expectedQueries) const
{
    const bool compute = device->GetAsyncComputeStatus() == AsyncComputeStatus::eAvailable;
    uint32_t   queries = 0;

    for (const RDGSubmissionGroup& group : graph.GetSchedule().groups)
    {
        for (const RDGScheduledPass& pass : group.passes)
        {
            if (pass.preference == RDGQueuePreference::ePreferAsyncCompute)
            {
                ++queries;
                EXPECT_EQ(group.queue, compute ? RHICommandContextType::eAsyncCompute : RHICommandContextType::eGraphics);
                EXPECT_EQ(pass.eligibility == RDGAsyncComputeEligibility::eEligible, compute);
            }
        }
    }

    EXPECT_EQ(queries, expectedQueries);
}

void RayQueryIntegrationTest::AllocateBuildScratch(RHIAccelerationStructureBuildInfo& build)
{
    const RHIAccelerationStructureBuildSizes sizes     = device->GetRHI().GetAccelerationStructureBuildSizes(build.description);
    const uint64_t                           alignment = device->GetGPUInfo().rayQuery.scratchAlignment;
    RHIFlags<RHIBufferUsageFlagBits>         usage;
    usage.SetFlags(RHIBufferUsageFlagBits::eDeviceAddress, RHIBufferUsageFlagBits::eStorageBuffer);
    build.pScratchBuffer =
        Buffer(static_cast<uint32_t>(std::max(sizes.buildScratchSize, sizes.updateScratchSize) + alignment), usage);
    if (build.pScratchBuffer != nullptr)
    {
        build.scratchOffset = (alignment - build.pScratchBuffer->GetDeviceAddress() % alignment) % alignment;
    }
}

void RayQueryIntegrationTest::CheckSceneHits(RenderScene&   scene,
                                             SceneRayQuery& queries,
                                             float          dynamicDistance,
                                             bool           rawIntersection,
                                             float          staticDistance)
{
    RenderGraph&                     graph = *device->GetCurrentFrameRDG();
    RHIFlags<RHIBufferUsageFlagBits> usage;
    usage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
    RHIBuffer* output   = Buffer(4 * sizeof(Vec4), usage, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* readback = Buffer(4 * sizeof(Vec4), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
                                 nullptr, RHIBufferAllocateType::eCPURead);
    RDGComputePassDesc pass;
    pass.SetShaderProgramName(rawIntersection ? "RayQueryCheckSP" : "SceneRayQueryCheckSP");
    pass.SetQueuePreference(RDGQueuePreference::ePreferAsyncCompute);
    pass.BindStorageBuffer("Results", output, RDGContentGuarantee::eFullWrite);
    if (rawIntersection)
    {
        RDGComputePassDesc bindings;
        queries.BindInputs(bindings, scene);
        ASSERT_EQ(bindings.accelerationStructureBindings.size(), 1u);
        pass.BindAccelerationStructure("testScene", bindings.accelerationStructureBindings[0].pStructure);
    }
    else
    {
        const Vec4 gi[] = {Vec4(0, 0, 0, 1), Vec4(64), Vec4(0), Vec4(0), Vec4(0), Vec4(1, 0, 0, 0)};
        pass.BindValue("uGISettings", gi, sizeof(gi));
        pass.BindValue("uSceneData", scene.GetSceneUniformData(), sizeof(SceneUniformData));
        queries.BindInputs(pass, scene);
    }
    graph.AddComputePass(std::move(pass)).RecordPassCommands([rawIntersection](RDGPassCmdEncoder& encoder) {
        if (!rawIntersection)
        {
            encoder.SetPushConstants(Vec4(0));
        }
        encoder.Dispatch(4, 1, 1);
    });
    graph.AddTransferPass("ReadSceneQueries").CopyBuffer(output, readback, {0, 0, 4 * sizeof(Vec4)});
    ASSERT_TRUE(graph.End()) << graph.GetResult().message;
    const bool succeeded = device->ExecuteRenderGraph(graph);
    queries.OnRenderGraphExecuted(succeeded ? RenderFrameResult::eSubmitted : RenderFrameResult::eFailed);
    ASSERT_TRUE(succeeded);
    CheckQueryQueue(graph);
    device->WaitForIdle();
    const Vec4* result = reinterpret_cast<const Vec4*>(readback->Map());
    EXPECT_NEAR(result[0].x, dynamicDistance, 1e-5f);
    EXPECT_NEAR(result[rawIntersection ? 2 : 1].x, staticDistance, 1e-5f);
    if (!rawIntersection)
    {
        EXPECT_EQ(result[0].w, float(queries.GetGeneration()));
    }
    readback->Unmap();
}

RHIBuffer* RayQueryIntegrationTest::RecordScenePipelineCheck(RenderGraph&   graph,
                                                             RenderScene&   scene,
                                                             SceneRayQuery& queries,
                                                             Vec4           worldOffset,
                                                             bool           indirect,
                                                             bool           reorder)
{
    RHIBuffer* readback = nullptr;
    if (device->GetGPUInfo().rayTracing.IsUsable())
    {
        RHIFlags<RHIBufferUsageFlagBits> usage;
        usage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
        RHIBuffer* output = Buffer(4 * sizeof(Vec4), usage, nullptr, RHIBufferAllocateType::eGPU);
        readback = Buffer(4 * sizeof(Vec4), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
                          nullptr, RHIBufferAllocateType::eCPURead);
        EXPECT_NE(output, nullptr);
        EXPECT_NE(readback, nullptr);
        if (output != nullptr && readback != nullptr)
        {
            RDGRayTracingPassDesc pass;
            pass.SetShaderProgramName(reorder ? "SceneRTCheckSP" : "SceneRTPlainCheckSP");
            pass.SetPassTag("SceneRTPipelineCheck");
            pass.SetQueuePreference(RDGQueuePreference::ePreferAsyncCompute);
            pass.SetShaderGroups({{RHIRayTracingShaderGroupType::eRayGeneration, 0},
                                  {RHIRayTracingShaderGroupType::eMiss, 1},
                                  {RHIRayTracingShaderGroupType::eHit, kUnusedRayTracingShader, 2, 3}});
            pass.BindStorageBuffer("Results", output, RDGContentGuarantee::eFullWrite);
            const Vec4 gi[] = {Vec4(0, 0, 0, 1), Vec4(64), Vec4(0), Vec4(0), Vec4(0), Vec4(1, 0, 0, 0)};
            pass.BindValue("uGISettings", gi, sizeof(gi));
            pass.BindValue("uSceneData", scene.GetSceneUniformData(), sizeof(SceneUniformData));
            queries.BindInputs(pass, scene);
            RHIBuffer* arguments = nullptr;
            if (indirect && device->GetGPUInfo().rayTracing.indirect)
            {
                const uint32_t                   dimensions[] = {0, 4, 1, 1};
                RHIFlags<RHIBufferUsageFlagBits> indirectUsage;
                indirectUsage.SetFlags(RHIBufferUsageFlagBits::eIndirectBuffer, RHIBufferUsageFlagBits::eDeviceAddress);
                arguments = Buffer(sizeof(dimensions), indirectUsage, dimensions);
                EXPECT_NE(arguments, nullptr);
                if (arguments != nullptr)
                {
                    graph.GetResourceManager()->ImportBuffer(arguments, RDGImportContents::eDefined);
                    pass.UseIndirectBuffer(arguments);
                }
            }
            graph.AddRayTracingPass(std::move(pass)).RecordPassCommands([worldOffset, arguments](RDGPassCmdEncoder& encoder) {
                TraceScenePipeline(encoder, worldOffset, arguments);
            });
            graph.AddTransferPass("ReadScenePipelineResults").CopyBuffer(output, readback, {0, 0, 4 * sizeof(Vec4)});
        }
    }
    return readback;
}

void RayQueryIntegrationTest::TraceScenePipeline(RDGPassCmdEncoder& encoder, Vec4 worldOffset, RHIBuffer* arguments)
{
    encoder.SetPushConstants(worldOffset);
    if (arguments != nullptr)
    {
        encoder.TraceRaysIndirect(arguments, sizeof(uint32_t));
    }
    else
    {
        encoder.TraceRays(4, 1);
    }
}

void RayQueryIntegrationTest::Query(RenderGraph& graph, RHIAccelerationStructure* tlas, RHIBuffer* output)
{
    RHIFlags<RHIBufferUsageFlagBits> usage;
    usage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
    RHIBuffer*         result = Buffer(sizeof(Vec4) * 4, usage, nullptr, RHIBufferAllocateType::eGPU);
    RDGComputePassDesc pass;
    pass.SetShaderProgramName("RayQueryCheckSP");
    pass.SetPassTag("RayQueryCheck");
    pass.SetQueuePreference(RDGQueuePreference::ePreferAsyncCompute);
    pass.BindAccelerationStructure("testScene", tlas);
    pass.BindStorageBuffer("Results", result, RDGContentGuarantee::eFullWrite);
    graph.AddComputePass(std::move(pass)).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(4, 1, 1); });
    graph.AddTransferPass("ReadQueryResults").CopyBuffer(result, output, {0, 0, sizeof(Vec4) * 4});
}

void RasterComputeGPUTest::SetUp()
{
    device = SharedGPUDevicePool::Acquire(GetParam(), false);
    ASSERT_NE(device, nullptr);
    EXPECT_FALSE(device->GetGPUInfo().rayQuery.accelerationStructure);
    EXPECT_FALSE(device->GetGPUInfo().rayQuery.rayQuery);
    EXPECT_FALSE(device->GetGPUInfo().rayTracing.pipeline);
    ASSERT_TRUE(SharedGPUDevicePool::EnsureEngineShadersBuilt(device));
}

void RasterComputeGPUTest::TearDown()
{
    if (device != nullptr)
    {
        device->FlushRHIThread();
        device->WaitForIdle();
        for (RHIBuffer* buffer : buffers)
        {
            device->DestroyBuffer(buffer);
        }
        for (RHITexture* texture : textures)
        {
            device->DestroyTexture(texture);
        }
        buffers.clear();
        textures.clear();
        SharedGPUDevicePool::ResetBetweenTests(device);
    }
}

RHIBuffer* RasterComputeGPUTest::Buffer(uint32_t bytes, RHIBufferAllocateType type, const void* data)
{
    RHIBufferCreateInfo info;
    info.size         = bytes;
    info.allocateType = type;
    info.usageFlags.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer,
                             RHIBufferUsageFlagBits::eTransferDstBuffer);
    RHIBuffer* buffer = device->CreateBuffer(info);
    buffers.push_back(buffer);
    if (data != nullptr && buffer != nullptr)
    {
        uint8_t* mapped = buffer->Map();
        EXPECT_NE(mapped, nullptr);
        if (mapped != nullptr)
        {
            std::memcpy(mapped, data, bytes);
            buffer->Unmap();
        }
    }
    return buffer;
}
} // namespace zen::test::rc_gpu
