#include "RenderCoreUnitFixture.h"

TEST_F(RenderCoreTest, DeviceExecutionPreparesOnceForFirstBuildReplayAndViewport)
{
    CreateTestShaderProgram(device, "intent");

    CaptureVersionGraph(device);

    RenderGraph graph("single_preparation");

    ASSERT_TRUE(graph.Begin());

    graph.AddComputePass(IntentPass());

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(device->GetRDGMetrics().GetLastSnapshot().preparationPasses, 1u);

    EXPECT_FALSE(device->GetRDGMetrics().GetLastSnapshot().precompiled);

    EXPECT_GT(device->GetRDGMetrics().GetLastSnapshot().compileCPUUs, 0);

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(device->GetRDGMetrics().GetLastSnapshot().preparationPasses, 1u);

    EXPECT_TRUE(device->GetRDGMetrics().GetLastSnapshot().precompiled);

    TestViewport viewport;

    RenderGraph* frame = device->GetCurrentFrameRDG();

    ASSERT_TRUE(frame->Begin());

    frame->AddComputePass(IntentPass());

    ASSERT_TRUE(frame->End());

    ASSERT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eSubmitted);

    EXPECT_EQ(device->GetRDGMetrics().GetLastSnapshot().preparationPasses, 1u);

    EXPECT_FALSE(device->GetRDGMetrics().GetLastSnapshot().precompiled);

    // Frame batches retain their viewport until retirement; this one lives on the stack.
    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    device->FlushRHIThread();
}

TEST_F(RenderCoreTest, UploadFlushRefreshesPlanContentsBarriersAndQueueChoice)
{
    CreateTestShaderProgram(device, "intent");

    CaptureVersionGraph(device);

    for (bool priorShaderRead : {false, true})
    {
        TestBuffer* source = Buffer();

        TestBuffer* output = Buffer();

        if (priorShaderRead)
        {
            RenderGraph reader("prior_reader");

            ASSERT_TRUE(reader.Begin());

            RDGBuffer logical       = reader.GetResourceManager()->ImportBuffer(source, RDGImportContents::eDefined);

            RDGComputePassDesc pass = IntentPass();

            pass.BindStorageBuffer("read_buffer", logical);

            reader.AddComputePass(pass);

            ASSERT_TRUE(reader.End());

            ASSERT_TRUE(device->ExecuteRenderGraph(reader));
        }

        std::array<uint8_t, 64> bytes{};

        std::iota(bytes.begin(), bytes.end(), uint8_t(11));

        device->UpdateBuffer(source, bytes.size(), bytes.data());

        RenderGraph copy("after_upload");

        ASSERT_TRUE(copy.Begin());

        copy.AddTransferPass("copy").CopyBuffer(source, output, {0, 0, 64});

        ASSERT_TRUE(copy.End());

        const size_t transferCopies = rhi->transfer.bufferCopies.size();

        const size_t graphicsCopies = rhi->graphics.bufferCopies.size();

        ASSERT_TRUE(device->ExecuteRenderGraph(copy));

        EXPECT_EQ(device->GetRDGMetrics().GetLastSnapshot().preparationPasses, 2u);

        EXPECT_FALSE(device->GetRDGMetrics().GetLastSnapshot().precompiled);

        EXPECT_TRUE(copy.GetWarnings().empty());

        EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(), output->bytes.begin()));

        // A prior compute read puts the upload on graphics. Its final transfer state permits
        // the consumer on transfer; using the pre-upload queue choice would be stale.
        EXPECT_EQ(rhi->graphics.bufferCopies.size() - graphicsCopies, priorShaderRead ? 1u : 0u);

        EXPECT_EQ(rhi->transfer.bufferCopies.size() - transferCopies, priorShaderRead ? 1u : 2u);

        bool hasTransferReadBarrier = false;

        for (const TestContext::BarrierBatch& batch : rhi->transfer.barrierBatches)
        {
            for (const RHIBufferTransition& transition : batch.buffers)
            {
                if (transition.pBuffer == source && transition.oldUsage == RHIBufferUsage::eTransferDst
                    && transition.newUsage == RHIBufferUsage::eTransferSrc)
                {
                    hasTransferReadBarrier = true;

                    break;
                }
            }

            if (hasTransferReadBarrier)
            {
                break;
            }
        }

        EXPECT_TRUE(hasTransferReadBarrier);

        device->DestroyBuffer(source);

        device->DestroyBuffer(output);
    }
}

TEST_F(RenderCoreTest, ConsumedResetForeignAndUnrefreshedPlansRecordNoCommands)
{
    using Access = RDGExecutionPlanTestAccess;

    for (int scenario = 0; scenario < 4; ++scenario)
    {
        RDGExecutor executor(device), other(device);

        RenderGraph graph("invalid_plan");

        ASSERT_TRUE(graph.Begin());

        ASSERT_TRUE(graph.End());

        Access::Plan plan;

        ASSERT_TRUE(Access::Prepare(executor, graph, plan));

        RHICommandList commands;

        if (scenario == 0)
        {
            ASSERT_TRUE(Access::Execute(executor, plan, commands));
        }
        else if (scenario == 1)
        {
            ASSERT_TRUE(graph.Begin());

            ASSERT_TRUE(graph.End());
        }
        else if (scenario == 3)
        {
            TestBuffer* resource = Buffer();

            executor.GetResourceStateTracker().SetContents(resource, {});

            device->DestroyBuffer(resource);
        }

        const uint32_t count = commands.GetCommandCount();

        EXPECT_FALSE(Access::Execute(scenario == 2 ? other : executor, plan, commands));

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

        EXPECT_EQ(commands.GetCommandCount(), count);
    }
}

TEST_F(RenderCoreTest, PlanRefreshReconcilesForeignPreparationAndContentInvalidation)
{
    using Access       = RDGExecutionPlanTestAccess;

    TestBuffer* source = Buffer();

    TestBuffer* output = Buffer();

    RDGExecutor executor(device), other(device);

    RenderGraph graph("foreign_preparation");

    ASSERT_TRUE(graph.Begin());

    graph.AddTransferPass("copy").CopyBuffer(source, output, {0, 0, 64});

    ASSERT_TRUE(graph.End());

    ResourceStateTracker& tracker = executor.GetResourceStateTracker();

    RDGResourceContent defined;

    defined.status = RDGContentStatus::eDefined;

    tracker.SetContents(source, defined);

    Access::Plan plan;

    ASSERT_TRUE(Access::Prepare(executor, graph, plan));

    EXPECT_TRUE(plan.transfer);

    ASSERT_TRUE(other.Prepare(&graph));

    ASSERT_TRUE(Access::Refresh(executor, plan));

    EXPECT_EQ(plan.preparationPasses, 2u);

    tracker.UpdateBufferState(source, RHIAccessMode::eReadWrite,
                              RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eStorageBuffer),
                              RHIFlags<RHIPipelineStageFlagBits>(RHIPipelineStageFlagBits::eComputeShader));

    tracker.SetContents(source, defined);

    ASSERT_TRUE(Access::Refresh(executor, plan));

    EXPECT_FALSE(plan.transfer);

    EXPECT_EQ(plan.preparationPasses, 3u);

    RHICommandList commands;

    ASSERT_TRUE(Access::Execute(executor, plan, commands));

    commands.Reset();

    Access::Plan next;

    ASSERT_TRUE(Access::Prepare(executor, graph, next));

    RDGResourceContent undefined;

    undefined.status = RDGContentStatus::eUndefined;

    tracker.SetContents(source, undefined);

    EXPECT_FALSE(Access::Refresh(executor, next));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);

    EXPECT_TRUE(next.consumed);

    device->DestroyBuffer(source);

    device->DestroyBuffer(output);
}

TEST_F(RenderCoreTest, ShaderReplacementAfterPlanPreparationRejectsWithoutPublishingExtraction)
{
    using Access = RDGExecutionPlanTestAccess;

    for (bool reinitialize : {false, true})
    {
        ShaderProgram* shader = CreateTestShaderProgram(device, "intent");

        RDGExecutor executor(device);

        RenderGraph graph("plan_shader_reload");

        ASSERT_TRUE(graph.Begin());

        RDGBuffer buffer   = graph.GetResourceManager()->CreateBuffer(LogicalBuffer());

        TestBuffer* source = Buffer();

        RDGBuffer input    = graph.GetResourceManager()->ImportHostWrittenBuffer(source);

        graph.AddTransferPass("fill").CopyBuffer(input, buffer, {0, 0, 64});

        device->DestroyBuffer(source);

        graph.AddComputePass(IntentPass());

        RDGExtractedBuffer extracted = graph.GetResourceManager()->QueueBufferExtraction(buffer);

        ASSERT_TRUE(graph.End());

        Access::Plan plan;

        ASSERT_TRUE(Access::Prepare(executor, graph, plan));

        if (reinitialize)
        {
            ASSERT_TRUE(shader->Init());
        }
        else
        {
            CreateTestShaderProgram(device, "intent");
        }

        RHICommandList commands;

        EXPECT_FALSE(Access::Execute(executor, plan, commands));

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eShader);

        EXPECT_EQ(commands.GetCommandCount(), 0u);

        EXPECT_FALSE(extracted);

        EXPECT_TRUE(plan.consumed);
    }
}

TEST_F(RenderCoreTest, TrackerAssignmentCannotReuseAPlanWithACollidingRevision)
{
    using Access       = RDGExecutionPlanTestAccess;

    TestBuffer* source = Buffer();

    for (bool move : {false, true})
    {
        RDGExecutor executor(device);

        ResourceStateTracker& tracker = executor.GetResourceStateTracker();

        RDGResourceContent defined, undefined;

        defined.status   = RDGContentStatus::eDefined;

        undefined.status = RDGContentStatus::eUndefined;

        tracker.SetContents(source, defined);

        ResourceStateTracker replacement;

        replacement.SetContents(source, undefined);

        ASSERT_EQ(tracker.GetRevision(), replacement.GetRevision());

        RenderGraph graph("assigned_tracker");

        ASSERT_TRUE(graph.Begin());

        ASSERT_TRUE(graph.End());

        Access::Plan plan;

        ASSERT_TRUE(Access::Prepare(executor, graph, plan));

        if (move)
        {
            tracker = std::move(replacement);
        }
        else
        {
            tracker = replacement;
        }

        RHICommandList commands;

        EXPECT_FALSE(Access::Execute(executor, plan, commands));

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

        EXPECT_EQ(commands.GetCommandCount(), 0u);

        EXPECT_EQ(tracker.GetContents(source).status, RDGContentStatus::eUndefined);
    }

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, CompiledPassStorageRebuildsBindingsAndClearsFailedRecordings)
{
    using Access                = RDGExecutionPlanTestAccess;

    ShaderProgram* firstShader  = CreateTestShaderProgram(device, "storage_first");

    ShaderProgram* secondShader = CreateTestShaderProgram(device, "storage_second");

    RHIBuffer* buffers[]        = {Buffer(), Buffer()};

    RHITexture* textures[]      = {Texture(), Texture()};

    RenderGraph graph("storage_rebuild");

    RDGGraphicsPass* firstGraphics = nullptr;

    RDGDispatchPass* firstCompute  = nullptr;

    for (uint32_t run = 0; run < 5; ++run)
    {
        ASSERT_TRUE(graph.Begin());

        Access::CheckIdle(graph);

        if (run != 0)
        {
            EXPECT_EQ(Access::IdleCount(graph), 2u);
        }

        const bool empty  = run == 3;

        const bool fail   = run == 2;

        RHIBuffer* buffer = buffers[run % 2];

        RDGBuffer logical = graph.GetResourceManager()->ImportBuffer(buffer, RDGImportContents::eDefined);

        for (RHITexture* texture : textures)
        {
            graph.GetResourceManager()->ImportTexture(texture, RDGImportContents::eDefined);
        }

        const NameID shader = run % 2 ? "storage_second" : "storage_first";

        const size_t count  = empty ? 0 : (run == 0 ? 32 : 1);

        std::vector<RHITextureView*> views(count, textures[run % 2]->GetDefaultView());

        std::vector<uint32_t> values(run == 0 ? 128 : 1, 0x12340000u + run);

        RDGGraphicsPassDesc graphics;

        graphics.SetShaderProgramName(shader);

        RDGComputePassDesc compute;

        compute.SetShaderProgramName(shader);

        if (!empty)
        {
            graphics.BindValue("value", values.data(), uint32_t(values.size() * sizeof(uint32_t)));

            graphics.BindSampledTexture("uTextureArray", nullptr, MakeVecView(views.data(), views.size()));

            if (run % 2 == 0)
            {
                graphics.BindVertexBuffer(logical);

                graphics.BindIndexBuffer(logical, DataFormat::eR16UInt, 4);
            }
            else
            {
                graphics.BindVertexBuffer(buffer);

                graphics.BindIndexBuffer(buffer, DataFormat::eR32UInt, 8);
            }

            compute.BindStorageBuffer("read_buffer", logical);

            compute.UseIndirectBuffer(logical);
        }

        graph.AddGraphicsPass(std::move(graphics)).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Draw(3, 1); });

        graph.AddComputePass(std::move(compute)).RecordPassCommands([=](RDGPassCmdEncoder& encoder) {
            if (fail)
            {
                encoder.Fail(RDGErrorCode::eCallback, "storage failure probe");
            }
            else if (!empty)
            {
                encoder.DispatchIndirect(logical, 0);
            }
        });

        ASSERT_TRUE(graph.End());

        rhi->graphics.values.clear();

        rhi->graphics.boundResources.clear();

        rhi->graphics.vertexBuffers.clear();

        if (fail)
        {
            EXPECT_FALSE(device->ExecuteRenderGraph(graph));

            EXPECT_TRUE(rhi->graphics.values.empty());

            EXPECT_TRUE(rhi->graphics.boundResources.empty());

            EXPECT_EQ(Access::Graphics(graph), nullptr);

            EXPECT_EQ(Access::Compute(graph), nullptr);

            Access::CheckIdle(graph);

            continue;
        }

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        RDGGraphicsPass* compiledGraphics = Access::Graphics(graph);

        RDGDispatchPass* compiledCompute  = Access::Compute(graph);

        ASSERT_NE(compiledGraphics, nullptr);

        ASSERT_NE(compiledCompute, nullptr);

        if (run == 0)
        {
            firstGraphics = compiledGraphics;

            firstCompute  = compiledCompute;
        }

        EXPECT_EQ(compiledGraphics, firstGraphics);

        EXPECT_EQ(compiledCompute, firstCompute);

        ShaderProgram* expectedShader = run % 2 ? secondShader : firstShader;

        EXPECT_EQ(compiledGraphics->pPipeline->GetShader(), expectedShader->GetShader());

        EXPECT_EQ(compiledCompute->pPipeline->GetShader(), expectedShader->GetShader());

        EXPECT_EQ(Access::IdleBytes(graph), 0u);

        EXPECT_EQ(rhi->graphics.values.size(), empty ? 0u : 1u);

        EXPECT_EQ(rhi->graphics.boundResources.size(), empty ? 0u : count + 1);

        EXPECT_EQ(rhi->graphics.vertexBuffers.size(), empty ? 0u : 1u);

        EXPECT_EQ(compiledGraphics->geometryBuffer.pIndexBuffer, empty ? nullptr : buffer);

        EXPECT_EQ(compiledGraphics->geometryBuffer.indexBufferOffset, empty ? 0u : (run % 2 ? 8u : 4u));

        EXPECT_EQ(compiledGraphics->geometryBuffer.indexBufferFormat,
                  empty || run % 2 ? DataFormat::eR32UInt : DataFormat::eR16UInt);

        EXPECT_EQ(compiledCompute->indirectBindings.size(), empty ? 0u : 1u);

        if (!empty)
        {
            const std::vector<uint8_t>& bytes = rhi->graphics.values.back();

            ASSERT_EQ(bytes.size(), values.size() * sizeof(uint32_t));

            EXPECT_EQ(std::memcmp(bytes.data(), values.data(), bytes.size()), 0);

            EXPECT_EQ(rhi->graphics.vertexBuffers.back(), buffer);

            for (size_t i = 0; i < count; ++i)
            {
                EXPECT_EQ(rhi->graphics.boundResources[i], textures[run % 2]->GetDefaultView());
            }

            EXPECT_EQ(rhi->graphics.boundResources.back(), buffer);

            EXPECT_EQ(compiledCompute->indirectBindings[0].resource, logical);

            EXPECT_EQ(compiledCompute->indirectBindings[0].buffer, buffer);
        }
    }

    ASSERT_TRUE(graph.Reset());

    Access::CheckIdle(graph);

    for (RHIBuffer* buffer : buffers)
    {
        device->DestroyBuffer(buffer);
    }

    for (RHITexture* texture : textures)
    {
        device->DestroyTexture(texture);
    }
}

TEST_F(RenderCoreTest, CompiledPassStorageBoundsIdleCountBytesAndTrimsOnResize)
{
    using Access = RDGExecutionPlanTestAccess;

    CreateTestShaderProgram(device, "storage_budget");

    for (const std::pair<uint32_t, uint32_t> workload : {std::pair{300u, 0u}, {48u, 32768u}, {1u, 1048576u}})
    {
        RenderGraph graph("storage_budget");

        ASSERT_TRUE(graph.Begin());

        std::vector<uint8_t> values(workload.second, 0x51);

        for (uint32_t i = 0; i < workload.first; ++i)
        {
            RDGGraphicsPassDesc pass;

            pass.SetShaderProgramName("storage_budget");

            if (workload.second)
            {
                pass.BindValue("value", values.data(), workload.second);
            }

            if (i % 2)
            {
                graph.AddGraphicsPass(std::move(pass));
            }
            else
            {
                RDGComputePassDesc compute;

                static_cast<RDGPassDescBase&>(compute) = std::move(static_cast<RDGPassDescBase&>(pass));

                graph.AddComputePass(std::move(compute));
            }
        }

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ASSERT_TRUE(graph.Reset());

        Access::CheckIdle(graph);

        if (workload.second == 0)
        {
            EXPECT_EQ(Access::IdleCount(graph), 256u);
        }
        else if (workload.first == 1)
        {
            EXPECT_EQ(Access::IdleCount(graph), 0u); // One oversize object cannot bypass the cap.
        }
        else
        {
            EXPECT_GT(Access::IdleCount(graph), 0u);

            EXPECT_LT(Access::IdleCount(graph), workload.first);
        }
    }

    RenderGraph* frame = device->GetCurrentFrameRDG();

    ASSERT_TRUE(frame->Begin());

    RDGComputePassDesc compute;

    compute.SetShaderProgramName("storage_budget");

    frame->AddComputePass(std::move(compute));

    ASSERT_TRUE(frame->End());

    ASSERT_TRUE(device->ExecuteRenderGraph(*frame));

    ASSERT_TRUE(frame->Reset());

    ASSERT_GT(Access::IdleBytes(*frame), 0u);

    device->InvalidateRDGPassCompilerForResize();

    EXPECT_EQ(Access::IdleCount(*frame), 0u);

    EXPECT_EQ(Access::IdleBytes(*frame), 0u);
}

static void RebuildTimedGraph(RenderGraph& graph, RenderDevice* device)
{
    EXPECT_TRUE(graph.Begin());

    RDGComputePassDesc pass;

    pass.SetShaderProgramName("setup_timing");

    pass.BindValue("value", uint32_t(42));

    graph.AddComputePass(std::move(pass));

    EXPECT_TRUE(graph.End());

    EXPECT_TRUE(device->ExecuteRenderGraph(graph));
}

TEST_F(RenderCoreTest, PassSetupTimingsDistinguishDisabledRebuildAndReplay)
{
    CreateTestShaderProgram(device, "setup_timing");

    RDGMetrics& metrics = device->GetRDGMetrics();

    CaptureVersionGraph(device);

    RDGMetricsOptions options  = metrics.GetOptions();

    options.preparationTimings = true;

    metrics.Configure(options);

    RenderGraph graph("setup_timing");

    RebuildTimedGraph(graph, device);

    const RDGMetricsSnapshot measured   = metrics.GetLastSnapshot();

    const RDGPassCompileTimings& timing = measured.passCompileTimings;

    EXPECT_TRUE(timing.enabled);

    EXPECT_GT(timing.bindingCPUUs, 0);

    EXPECT_GT(timing.pipelineCPUUs, 0);

    EXPECT_GE(timing.totalCPUUs, timing.bindingCPUUs + timing.pipelineCPUUs);

    EXPECT_GE(measured.compileCPUUs, timing.totalCPUUs);

    EXPECT_EQ(RDGMetrics::Format(measured).find("pass_setup_cpu_us=disabled"), std::string::npos);

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_TRUE(metrics.GetLastSnapshot().passCompileTimings.enabled);

    EXPECT_EQ(metrics.GetLastSnapshot().passCompileTimings.totalCPUUs, 0); // No recompilation.

    RebuildTimedGraph(graph, device);

    EXPECT_GT(metrics.GetLastSnapshot().passCompileTimings.totalCPUUs, 0);

    options.preparationTimings = false;

    metrics.Configure(options);

    RebuildTimedGraph(graph, device);

    EXPECT_FALSE(metrics.GetLastSnapshot().passCompileTimings.enabled);

    EXPECT_EQ(metrics.GetLastSnapshot().passCompileTimings.totalCPUUs, 0);

    EXPECT_NE(RDGMetrics::Format(metrics.GetLastSnapshot()).find("pass_setup_cpu_us=disabled"), std::string::npos);

    EXPECT_EQ(RDGMetrics::Format(measured).find("pass_setup_cpu_us=disabled"), std::string::npos);
}

namespace zen::rc
{
struct PipelineCacheTestAccess
{
    using KeyType = RenderDevice::PipelineKey;

    static KeyType Key(RHIShader*                                             shader,
                       const RHIGfxPipelineStates&                            states,
                       const RHIRenderingLayout&                              layout,
                       const HashMap<uint32_t, RHIShaderSpecializationValue>& constants = {})
    {
        return RenderDevice::MakePipelineKey(shader, &states, &layout, constants);
    }

    static void CheckCollisions(RHIShader* shader, const RHIRenderingLayout& layout)
    {
        RHIGfxPipelineStates states;

        PipelineCacheTestAccess::KeyType first  = Key(shader, states, layout);

        states.rasterizationState.lineWidth     = 2;

        PipelineCacheTestAccess::KeyType second = Key(shader, states, layout);

        ASSERT_FALSE(first == second);

        // Force identical hashes while using the production key equality and LRU container.
        first.hash = second.hash = 0;

        LRUCache<PipelineCacheTestAccess::KeyType, int, RenderDevice::PipelineKeyHasher> cache(2);

        cache.try_emplace(first, 11);

        cache.try_emplace(second, 29);

        ASSERT_EQ(cache.size(), 2u);

        EXPECT_EQ(cache.find(first)->second, 11);

        EXPECT_EQ(cache.find(second)->second, 29);
    }

    static size_t KeySize()
    {
        return sizeof(PipelineCacheTestAccess::KeyType);
    }
};
} // namespace zen::rc

TEST_F(RenderCoreTest, PipelineKeysCompareDescriptorsAndSurviveHashCollisions)
{
    using Access      = PipelineCacheTestAccess;

    RHIShader* shader = CreateTestShaderProgram(device, "pipeline_keys")->GetShader();

    RHIRenderingLayout layout;

    RHIGfxPipelineStates base;

    base.colorBlendState.AddAttachment();

    const PipelineCacheTestAccess::KeyType key = Access::Key(shader, base, layout);

    std::array<RHIGfxPipelineStates, 12> changes;

    changes.fill(base);

    changes[0].primitiveType                                       = RHIDrawPrimitiveType::eLineList;

    changes[1].rasterizationState.lineWidth                        = 2;

    changes[2].rasterizationState.depthBiasClamp                   = 0.25f;

    changes[3].multiSampleState.sampleCount                        = SampleCount::e4;

    changes[4].multiSampleState.sampleMasks                       ^= 4;

    changes[5].depthStencilState.enableDepthWrite                  = true;

    changes[6].depthStencilState.frontOp.reference                 = 7;

    changes[7].depthStencilState.backOp.writeMask                  = 0x80000000;

    changes[8].colorBlendState.attachments[0].srcColorBlendFactor  = RHIBlendFactor::eOne;

    changes[9].colorBlendState.attachments[0].srcAlphaBlendFactor  = RHIBlendFactor::eOne;

    changes[10].colorBlendState.blendConstants.r                   = 0.25f;

    changes[11].dynamicStates.Enable(RHIDynamicState::eLineWidth);

    for (size_t i = 0; i < changes.size(); ++i)
    {
        SCOPED_TRACE(i);

        EXPECT_FALSE(key == Access::Key(shader, changes[i], layout));
    }

    Access::CheckCollisions(shader, layout);

    // A 64-sample pipeline must retain mask bits above the first Vulkan mask word.
    RHIGfxPipelineStates fullMask             = base;

    fullMask.multiSampleState.sampleCount     = SampleCount::e64;

    RHIGfxPipelineStates partialMask          = fullMask;

    partialMask.multiSampleState.sampleMasks ^= uint64_t{1} << 40;

    EXPECT_FALSE(Access::Key(shader, fullMask, layout) == Access::Key(shader, partialMask, layout));

    // Bitwise float identity remains reflexive, including unusual payloads.
    base.rasterizationState.lineWidth = std::numeric_limits<float>::quiet_NaN();

    EXPECT_TRUE(Access::Key(shader, base, layout) == Access::Key(shader, base, layout));
}

TEST_F(RenderCoreTest, PipelineCacheReusesDynamicAttachmentsAndKeepsLegacyKeysSeparate)
{
    using Access              = PipelineCacheTestAccess;

    RHIShader* shader         = CreateTestShaderProgram(device, "pipeline_layouts")->GetShader();

    RHITexture* firstTexture  = Texture();

    RHITexture* secondTexture = Texture();

    RHIRenderingLayout first;

    first.AddColorRenderTarget(firstTexture->GetFormat(), firstTexture, RHIRenderTargetLoadOp::eClear,
                               RHIRenderTargetStoreOp::eStore);

    RHIRenderingLayout second             = first;

    second.colorRenderTargets[0].pTexture = secondTexture;

    second.colorRenderTargets[0].loadOp   = RHIRenderTargetLoadOp::eLoad;

    second.colorRenderTargets[0].storeOp  = RHIRenderTargetStoreOp::eNone;

    second.SetRenderArea(3, 5, 13, 17);

    RHIGfxPipelineStates states;

    states.colorBlendState.AddAttachment();

    EXPECT_TRUE(Access::Key(shader, states, first) == Access::Key(shader, states, second));

    RHIPipeline* pipeline = device->GetOrCreateGfxPipeline(states, shader, &first, {});

    ASSERT_NE(pipeline, nullptr);

    EXPECT_EQ(pipeline, device->GetOrCreateGfxPipeline(states, shader, &second, {}));

    second.colorRenderTargets[0].format = DataFormat::eR16G16B16A16SFloat;

    EXPECT_NE(pipeline, device->GetOrCreateGfxPipeline(states, shader, &second, {}));

    second                                  = first;

    second.colorRenderTargets[0].numSamples = SampleCount::e4;

    EXPECT_FALSE(Access::Key(shader, states, first) == Access::Key(shader, states, second));

    second                                 = first;

    second.hasDepthStencilRT               = true;

    second.depthStencilRenderTarget.format = DataFormat::eD32SFloat;

    EXPECT_FALSE(Access::Key(shader, states, first) == Access::Key(shader, states, second));

    first                                      = second;

    second.depthStencilRenderTarget.numSamples = SampleCount::e4;

    EXPECT_FALSE(Access::Key(shader, states, first) == Access::Key(shader, states, second));

    device->DestroyTexture(firstTexture);

    device->DestroyTexture(secondTexture);
}

TEST_F(RenderCoreTest, PipelineCacheDistinguishesExplicitDepthStencilAspectsAndReusesEquivalentViews)
{
    RHIShader* shader = CreateTestShaderProgram(device, "pipeline_attachment_aspects")->GetShader();

    RHITextureCreateInfo textureInfo{};

    textureInfo.format = DataFormat::eD32SFloatS8UInt;

    textureInfo.type   = RHITextureType::e2D;

    textureInfo.width = textureInfo.height = 8;

    textureInfo.mipmaps                    = 2;

    textureInfo.arrayLayers                = 2;

    textureInfo.usageFlags.SetFlag(RHITextureUsageFlagBits::eDepthStencilAttachment);

    RHITexture* texture = rhi->CreateTexture(textureInfo);

    RHIGfxPipelineStates states{};

    RHIRenderingLayout combined{};

    combined.AddDepthStencilRenderTarget(texture->GetFormat(), texture, RHIRenderTargetLoadOp::eClear,
                                         RHIRenderTargetStoreOp::eStore);

    RHIPipeline* both = device->GetOrCreateGfxPipeline(states, shader, &combined, {});

    RHITextureViewCreateInfo viewInfo{};

    viewInfo.format = textureInfo.format;

    viewInfo.type   = textureInfo.type;

    viewInfo.aspect.SetFlag(RHITextureAspectFlagBits::eDepth);

    RHIRenderingLayout depth{};

    depth.AddDepthStencilRenderTarget(texture->CreateView(viewInfo), RHIRenderTargetLoadOp::eClear,
                                      RHIRenderTargetStoreOp::eStore);

    RHIPipeline* depthOnly = device->GetOrCreateGfxPipeline(states, shader, &depth, {});

    EXPECT_NE(depthOnly, both);

    viewInfo.baseArrayLayer = viewInfo.baseMipLevel = 1;

    RHIRenderingLayout otherMip{};

    otherMip.AddDepthStencilRenderTarget(texture->CreateView(viewInfo), RHIRenderTargetLoadOp::eLoad,
                                         RHIRenderTargetStoreOp::eStore);

    EXPECT_EQ(depthOnly, device->GetOrCreateGfxPipeline(states, shader, &otherMip, {}));

    viewInfo.aspect.Clear();

    viewInfo.aspect.SetFlag(RHITextureAspectFlagBits::eStencil);

    RHIRenderingLayout stencil{};

    stencil.AddDepthStencilRenderTarget(texture->CreateView(viewInfo), RHIRenderTargetLoadOp::eClear,
                                        RHIRenderTargetStoreOp::eStore);

    RHIPipeline* stencilOnly = device->GetOrCreateGfxPipeline(states, shader, &stencil, {});

    EXPECT_NE(stencilOnly, both);

    EXPECT_NE(stencilOnly, depthOnly);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, RecordedBufferClearPreservesWideRangeAndWholeSize)
{
    TestContext& context = rhi->graphics;

    RHICommandListPtr commands(RHICommandList::Create(rhi->GetCommandContext(RHICommandContextType::eGraphics)));

    RHIBufferCreateInfo info{};

    info.size             = 16;

    TestBuffer* buffer    = ZEN_NEW() TestBuffer(info);

    const uint64_t offset = (uint64_t(1) << 32) + 16;

    const uint64_t size   = (uint64_t(1) << 32) + 64;

    commands->ClearBuffer(buffer, offset, size);

    commands->Execute();

    EXPECT_EQ(context.clearOffset, offset);

    EXPECT_EQ(context.clearSize, size);

    commands->Reset();

    commands->ClearBuffer(buffer, 0, ZEN_BUFFER_WHOLE_SIZE);

    commands->Execute();

    EXPECT_EQ(context.clearSize, UINT64_MAX);

    commands->Reset();

    buffer->ReleaseReference();
}

TEST_F(RenderCoreTest, PipelineCachePreservesLargeSpecializationsAndCanonicalOrder)
{
    RHIShader* shader = CreateTestShaderProgram(device, "pipeline_constants")->GetShader();

    RHIGfxPipelineStates states;

    RHIRenderingLayout layout;

    HashMap<uint32_t, RHIShaderSpecializationValue> forward, reverse;

    for (uint32_t i = 0; i < 256; ++i)
    {
        forward[i * 65537] = int(i) - 128;
    }

    for (uint32_t i = 256; i > 0; --i)
    {
        reverse[(i - 1) * 65537] = int(i - 1) - 128;
    }

    RHIPipeline* first = device->GetOrCreateGfxPipeline(states, shader, &layout, forward);

    ASSERT_NE(first, nullptr);

    EXPECT_EQ(first, device->GetOrCreateGfxPipeline(states, shader, &layout, reverse));

    const RHIShaderCreateInfo                             specialized = first->GetShader()->GetCreateInfo();
    const HashMap<uint32_t, RHIShaderSpecializationValue> actual(specialized.specializationConstants.begin(),
                                                                 specialized.specializationConstants.end());
    EXPECT_EQ(actual, forward);

    EXPECT_TRUE(shader->GetCreateInfo().specializationConstants.empty());

    reverse[0] = int(reverse[0].bits) + 65536;

    HashMap<uint32_t, RHIShaderSpecializationValue> fractional{{1, 1.25f}};

    RHIPipeline* floatPipeline = device->GetOrCreateGfxPipeline(states, shader, &layout, fractional);

    EXPECT_NE(floatPipeline, device->GetOrCreateGfxPipeline(states, shader, &layout, {{1, 1.5f}}));

    EXPECT_NE(floatPipeline, device->GetOrCreateGfxPipeline(states, shader, &layout, {{1, std::bit_cast<uint32_t>(1.25f)}}));

    EXPECT_NE(first, device->GetOrCreateGfxPipeline(states, shader, &layout, reverse));
}

TEST_F(RenderCoreTest, PipelineCacheTracksIdentityFailuresEvictionAndResize)
{
    ShaderProgram* program = CreateTestShaderProgram(device, "pipeline_lifecycle");

    RHIShader* shader      = program->GetShader();

    RHIGfxPipelineStates states;

    RHIRenderingLayout layout;

    const PipelineCacheMetrics initial = device->GetPipelineCacheMetrics();

    RHIPipeline* first                 = device->GetOrCreateComputePipeline(shader);

    ASSERT_NE(first, nullptr);

    EXPECT_EQ(first, device->GetOrCreateComputePipeline(shader));

    ASSERT_TRUE(program->Init());

    shader                   = program->GetShader();

    RHIPipeline* replacement = device->GetOrCreateComputePipeline(shader);

    EXPECT_NE(first, replacement);

    rhi->failPipelineCreationAt = rhi->pipelineCount + 1;

    EXPECT_EQ(device->GetOrCreateGfxPipeline(states, shader, &layout, {}), nullptr);

    ASSERT_NE(device->GetOrCreateGfxPipeline(states, shader, &layout, {}), nullptr);

    rhi->failShaderCreation = true;

    EXPECT_EQ(device->GetOrCreateGfxPipeline(states, shader, &layout, {{1, 7}}), nullptr);

    rhi->failShaderCreation = false;

    ASSERT_NE(device->GetOrCreateGfxPipeline(states, shader, &layout, {{1, 7}}), nullptr);

    PipelineCacheMetrics measured = device->GetPipelineCacheMetrics().Since(initial);

    EXPECT_EQ(measured.requests, 7u);

    EXPECT_EQ(measured.hits, 1u);

    EXPECT_EQ(measured.misses, 6u);

    EXPECT_EQ(measured.creations, 4u);

    EXPECT_EQ(measured.failures, 2u);

    EXPECT_EQ(measured.timedRequests, 0u);

    EXPECT_EQ(measured.keyCPUUs + measured.lookupCPUUs + measured.creationCPUUs, 0);

    for (uint32_t i = 0; i < 260; ++i)
    {
        states.rasterizationState.lineWidth = float(i + 2);

        ASSERT_NE(device->GetOrCreateGfxPipeline(states, shader, &layout, {}), nullptr);
    }

    measured = device->GetPipelineCacheMetrics().Since(initial);

    EXPECT_EQ(measured.evictions, measured.creations - 256);

    const uint64_t replacementId = replacement->GetStableId();

    EXPECT_FALSE(destroyed.contains(replacementId));

    device->InvalidateRDGPassCompilerForResize();

    measured = device->GetPipelineCacheMetrics().Since(initial);

    EXPECT_EQ(measured.invalidations, 1u);

    EXPECT_EQ(measured.invalidatedEntries, 256u);

    ASSERT_NE(device->GetOrCreateComputePipeline(shader), nullptr);

    device->NextFrame();

    device->NextFrame();

    EXPECT_TRUE(destroyed.contains(replacementId));

    layout.numColorRenderTargets = MAX_NUM_COLOR_ATTACHMENTS + 1;

    EXPECT_EQ(device->GetOrCreateGfxPipeline(states, shader, &layout, {}), nullptr);
}

TEST_F(RenderCoreTest, ComputePipelineFailureIsNotCached)
{
    ShaderProgram* program             = CreateTestShaderProgram(device, "compute_pipeline_retry");

    RHIShader* shader                  = program->GetShader();

    const PipelineCacheMetrics initial = device->GetPipelineCacheMetrics();

    rhi->failPipelineCreationAt        = rhi->pipelineCount + 1;

    EXPECT_EQ(device->GetOrCreateComputePipeline(shader), nullptr);

    RHIPipeline* retry = device->GetOrCreateComputePipeline(shader);

    ASSERT_NE(retry, nullptr);

    EXPECT_EQ(device->GetOrCreateComputePipeline(shader), retry);

    const PipelineCacheMetrics measured = device->GetPipelineCacheMetrics().Since(initial);

    EXPECT_EQ(measured.misses, 2u);

    EXPECT_EQ(measured.failures, 1u);

    EXPECT_EQ(measured.creations, 1u);

    EXPECT_EQ(measured.hits, 1u);
}

TEST_F(RenderCoreTest, RepeatedPipelineFailureDefersRetriesAcrossFrames)
{
    ShaderProgram* program = CreateTestShaderProgram(device, "compute_pipeline_backoff");

    RHIShader* shader      = program->GetShader();

    // The first failure retries at once; the second defers this key for two frames.
    rhi->failPipelineCreationAt = rhi->pipelineCount + 1;

    EXPECT_EQ(device->GetOrCreateComputePipeline(shader), nullptr);

    rhi->failPipelineCreationAt = rhi->pipelineCount + 1;

    EXPECT_EQ(device->GetOrCreateComputePipeline(shader), nullptr);

    const uint32_t attempts = rhi->pipelineCount;

    EXPECT_EQ(device->GetOrCreateComputePipeline(shader), nullptr);

    EXPECT_EQ(rhi->pipelineCount, attempts);

    device->NextFrame();

    device->NextFrame();

    RHIPipeline* retry = device->GetOrCreateComputePipeline(shader);

    ASSERT_NE(retry, nullptr);

    EXPECT_EQ(rhi->pipelineCount, attempts + 1);

    EXPECT_EQ(device->GetOrCreateComputePipeline(shader), retry);
}

static void RecordPipelineMetrics(RenderGraph& graph, RDGExecutor& executor, RHICommandList& commands)
{
    EXPECT_TRUE(graph.Begin());

    RDGComputePassDesc pass;

    pass.SetShaderProgramName("pipeline_metrics");

    graph.AddComputePass(std::move(pass));

    EXPECT_TRUE(graph.End());

    EXPECT_TRUE(executor.Execute(&graph, &commands));

    commands.Reset();
}

TEST_F(RenderCoreTest, PipelineMetricsUseTheExecutingGraphsTimingOptionAndResetOnReplay)
{
    CreateTestShaderProgram(device, "pipeline_metrics");

    RDGExecutor executor(device);

    RDGMetricsOptions options;

    options.logging.sampleEvery = 1;

    options.logging.minInterval = std::chrono::milliseconds(0);

    options.preparationTimings  = true;

    executor.GetMetrics().Configure(options);

    executor.GetMetrics().SetSink({});

    EXPECT_FALSE(device->GetRDGMetrics().GetOptions().preparationTimings);

    RenderGraph graph("pipeline_metrics");

    RHICommandList commands;

    RecordPipelineMetrics(graph, executor, commands);

    const RDGMetricsSnapshot first      = executor.GetMetrics().GetLastSnapshot();

    const PipelineCacheMetrics& metrics = first.passCompileTimings.pipelines;

    EXPECT_EQ(metrics.requests, 1u);

    EXPECT_EQ(metrics.misses, 1u);

    EXPECT_EQ(metrics.creations, 1u);

    EXPECT_EQ(metrics.timedRequests, 1u);

    // Short key/empty-cache lookups can fall within one clock tick on faster builds.
    EXPECT_GE(metrics.keyCPUUs, 0);

    EXPECT_GE(metrics.lookupCPUUs, 0);

    EXPECT_GT(metrics.creationCPUUs, 0);

    // Adding three converted durations can round above the enclosing duration by a few ULPs.
    const double summedCPUUs = metrics.keyCPUUs + metrics.lookupCPUUs + metrics.creationCPUUs;
    EXPECT_GE(first.passCompileTimings.pipelineCPUUs + 4 * std::numeric_limits<double>::epsilon() * summedCPUUs, summedCPUUs);

    ASSERT_TRUE(executor.Execute(&graph, &commands));

    commands.Reset();

    EXPECT_EQ(executor.GetMetrics().GetLastSnapshot().passCompileTimings.pipelines.requests, 0u);

    RecordPipelineMetrics(graph, executor, commands);

    const PipelineCacheMetrics& hit = executor.GetMetrics().GetLastSnapshot().passCompileTimings.pipelines;

    EXPECT_EQ(hit.hits, 1u);

    EXPECT_EQ(hit.creations, 0u);

    EXPECT_EQ(hit.creationCPUUs, 0);

    options.preparationTimings = false;

    executor.GetMetrics().Configure(options);

    RDGMetricsOptions deviceOptions  = device->GetRDGMetrics().GetOptions();

    deviceOptions.preparationTimings = true;

    device->GetRDGMetrics().Configure(deviceOptions);

    RecordPipelineMetrics(graph, executor, commands);

    const RDGMetricsSnapshot disabled = executor.GetMetrics().GetLastSnapshot();

    EXPECT_EQ(disabled.passCompileTimings.pipelines.hits, 1u);

    EXPECT_EQ(disabled.passCompileTimings.pipelines.timedRequests, 0u);

    EXPECT_EQ(disabled.passCompileTimings.pipelines.keyCPUUs, 0);

    EXPECT_NE(RDGMetrics::Format(disabled).find("pipeline_cpu_us=disabled"), std::string::npos);

    EXPECT_EQ(RDGMetrics::Format(first).find("pipeline_cpu_us=disabled"), std::string::npos);
}
