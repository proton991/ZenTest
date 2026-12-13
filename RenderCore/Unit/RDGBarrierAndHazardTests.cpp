#include "RenderCoreUnitFixture.h"

TEST_F(RenderCoreTest, GraphRecordsTransfersAndSurvivesRebuildAndRepeatedExecution)
{
    TestBuffer* source      = Buffer();

    TestBuffer* destination = Buffer();

    source->bytes[0]        = 42;

    RenderGraph graph(device->GetRDGContext(), "copy");

    graph.Begin();
    {
        RDGTransferPassCmdRecorder first  = graph.AddTransferPass("first");

        RDGTransferPassCmdRecorder second = graph.AddTransferPass("second");

        first.CopyBuffer(source, destination, {0, 0, 4});

        second.CopyBuffer(destination, source, {0, 4, 4});
    }

    graph.End();

    device->ExecuteRenderGraph(graph);

    EXPECT_EQ(source->bytes[4], 42);

    device->ExecuteRenderGraph(graph);

    graph.Begin();

    graph.AddTransferPass("again").CopyBuffer(source, destination, {4, 8, 4});

    graph.End();

    device->ExecuteRenderGraph(graph);

    EXPECT_EQ(destination->bytes[8], 42);

    device->DestroyBuffer(source);

    device->DestroyBuffer(destination);
}

TEST_F(RenderCoreTest, InvalidLifecycleRejectsExecutionAndBeginRecovers)
{
    RenderGraph graph(device->GetRDGContext(), "state");

    EXPECT_FALSE(graph.End());

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    ASSERT_TRUE(graph.Begin());

    EXPECT_FALSE(graph.Begin());

    EXPECT_FALSE(graph.End());

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->finalizedLists, 0u);

    ASSERT_TRUE(graph.Begin());

    ASSERT_TRUE(graph.End());

    EXPECT_TRUE(device->ExecuteRenderGraph(graph));
}

TEST_F(RenderCoreTest, InvalidShaderAndBindingDeclarationsEmitNoCommands)
{
    CreateTestShaderProgram(device, "validation");

    TestBuffer* buffer             = Buffer();

    RHITexture* texture            = Texture();

    const uint32_t initialTextures = rhi->textureCreations;

    for (int scenario = 0; scenario < 9; ++scenario)
    {
        SCOPED_TRACE(scenario);

        RenderGraph graph(device->GetRDGContext(), "invalid_binding");

        ASSERT_TRUE(graph.Begin());

        RDGComputePassDesc desc{};

        desc.SetShaderProgramName("validation");

        desc.SetPassTag("bad_pass");

        switch (scenario)
        {
            case 0: desc.SetShaderProgramName("missing_shader"); break;
            case 1: desc.BindStorageBuffer("missing_binding", buffer); break;
            case 2: desc.BindStorageBuffer("texture", buffer); break;
            case 3:
                desc.BindStorageBuffer("buffer", buffer);
                desc.UAVBufferBindings[0].buffers.offset = UINT32_MAX;
                break;

            case 4: desc.BindSampledTexture("texture", nullptr, "missing_producer"); break;
            case 5: desc.BindStorageBuffer("buffer", nullptr); break;
            case 6:
                desc.BindSampledTexture("texture", nullptr, texture->GetDefaultView());
                desc.sampledTexBindings[0].views.count = UINT32_MAX;
                break;

            case 7:
                desc.BindValue("value", uint32_t(7));
                desc.valueBindings[0].bytes.offset = UINT32_MAX;
                break;

            case 8: desc.BindValue("value", nullptr, 4); break;
        }

        bool callbackRan = false;

        graph.AddComputePass(desc).RecordPassCommands([&](RDGPassCmdEncoder&) { callbackRan = true; });

        EXPECT_FALSE(graph.End());

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(graph.GetExecutionState(), RDGExecutionState::eInvalid);

        EXPECT_FALSE(graph.GetResult().message.empty());

        if (scenario == 0)
        {
            EXPECT_EQ(graph.GetResult().message, "Pass 'bad_pass': Unknown or uninitialized shader 'missing_shader'");
        }

        EXPECT_FALSE(callbackRan);

        EXPECT_EQ(rhi->finalizedLists, 0u);

        EXPECT_EQ(rhi->pipelineCount, 0u);

        EXPECT_EQ(rhi->textureCreations, initialTextures);
    }

    device->DestroyBuffer(buffer);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, AttachmentCountsAndDuplicateProducerTagsFailBeforeAllocation)
{
    CreateTestShaderProgram(device, "validation");

    for (int scenario = 0; scenario < 5; ++scenario)
    {
        SCOPED_TRACE(scenario);

        RenderGraph graph(device->GetRDGContext(), "invalid_outputs");

        graph.Begin();

        RDGGraphicsPassDesc desc{};

        desc.SetShaderProgramName("validation");

        if (scenario == 0)
        {
            for (uint32_t i = 0; i <= MAX_NUM_COLOR_ATTACHMENTS; ++i)
            {
                desc.AddColorOutput(DataFormat::eR8G8B8A8UNORM, 8, 8, "output_" + std::to_string(i));
            }
        }
        else if (scenario == 1)
        {
            desc.colorOutputCount = MAX_NUM_COLOR_ATTACHMENTS + 1;
        }
        else if (scenario == 2)
        {
            desc.AddColorOutput(static_cast<RHITexture*>(nullptr));
        }
        else
        {
            desc.AddColorOutput(DataFormat::eR8G8B8A8UNORM, 8, 8, "duplicate");

            if (scenario == 3)
            {
                graph.AddGraphicsPass(desc);
            }
            else
            {
                desc.AddColorOutput(DataFormat::eR8G8B8A8UNORM, 8, 8, "duplicate");
            }
        }

        graph.AddGraphicsPass(desc);

        EXPECT_FALSE(graph.End());

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(graph.GetResult().code, scenario >= 3 ? RDGErrorCode::eDuplicateTag : RDGErrorCode::eAttachment);

        EXPECT_EQ(rhi->textureCreations, 0u);

        EXPECT_EQ(rhi->pipelineCount, 0u);

        EXPECT_EQ(rhi->finalizedLists, 0u);
    }
}

TEST_F(RenderCoreTest, ConflictingTransferLayoutsRejectTheEntireGraph)
{
    RHITexture* first  = Texture();

    RHITexture* middle = Texture();

    RHITexture* last   = Texture();

    RHITextureCopyRegion region{};

    region.size = {1, 1, 1};

    region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    RenderGraph graph(device->GetRDGContext(), "conflicting_layouts");

    graph.Begin();
    {
        RDGTransferPassCmdRecorder pass = graph.AddTransferPass("bad_chain");

        pass.CopyTexture(first, middle, MakeVecView(&region, 1));

        pass.CopyTexture(middle, last, MakeVecView(&region, 1));
    }

    EXPECT_FALSE(graph.End());

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eConflictingLayout);

    EXPECT_NE(graph.GetResult().message.find("bad_chain"), std::string::npos);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->finalizedLists, 0u);

    EXPECT_TRUE(rhi->transfer.textureTransitions.empty());

    EXPECT_TRUE(rhi->graphics.textureTransitions.empty());

    device->DestroyTexture(first);

    device->DestroyTexture(middle);

    device->DestroyTexture(last);
}

TEST_F(RenderCoreTest, TruncatedBufferTextureCopyIsRejectedBeforeSubmission)
{
    TestBuffer* source  = Buffer(64);

    RHITexture* texture = Texture();

    RHIBufferTextureCopyRegion region{};

    region.textureSize = {8, 8, 1};

    region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    RenderGraph graph(device->GetRDGContext(), "truncated_upload");

    graph.Begin();

    graph.AddTransferPass("bad_upload").CopyBufferToTexture(source, texture, region);

    EXPECT_FALSE(graph.End());

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eRange);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->finalizedLists, 0u);

    device->DestroyBuffer(source);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, InvalidRangesAndLateRecordersFailSafely)
{
    TestBuffer* source = Buffer();

    TestBuffer* target = Buffer();

    for (RHIBufferCopyRegion const& region :
         {RHIBufferCopyRegion{UINT64_MAX, 0, 4}, RHIBufferCopyRegion{0, 63, 4}, RHIBufferCopyRegion{0, 0, 0}})
    {
        RenderGraph graph(device->GetRDGContext(), "invalid_range");

        graph.Begin();

        graph.AddTransferPass("bad_copy").CopyBuffer(source, target, region);

        EXPECT_FALSE(graph.End());

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eRange);

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));
    }

    RenderGraph graph(device->GetRDGContext(), "late_recorder");

    graph.Begin();

    RDGTransferPassCmdRecorder recorder = graph.AddTransferPass("late_copy");

    graph.End();

    recorder.CopyBuffer(source, target, {0, 0, 4});

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

    EXPECT_EQ(rhi->finalizedLists, 0u);

    device->DestroyBuffer(source);

    device->DestroyBuffer(target);
}

TEST_F(RenderCoreTest, CallbackFailureRollsBackCommandsStateAndMetrics)
{
    CreateTestShaderProgram(device, "validation");

    TestBuffer* source = Buffer();

    TestBuffer* target = Buffer();

    RDGExecutor executor(&device->GetRDGContext());

    executor.GetMetrics().SetSink({});

    RDGMetricsOptions profilingOptions    = executor.GetMetrics().GetOptions();

    profilingOptions.gpuTimings           = true;

    profilingOptions.includeTransferNodes = true;

    executor.GetMetrics().Configure(profilingOptions);

    RHICommandList* list = RHICommandList::Create(ZEN_NEW() TestContextProxy(rhi->graphics));

    list->CopyBuffer(source, target, {0, 4, 4});

    const uint32_t originalCommands     = list->GetCommandCount();

    const RDGMetricsSnapshot oldMetrics = executor.GetMetrics().GetLastSnapshot();

    executor.GetResourceStateTracker().UpdateBufferState(
        target, RHIAccessMode::eRead, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eVertexBuffer),
        RHIFlags<RHIPipelineStageFlagBits>(RHIPipelineStageFlagBits::eVertexInput));

    const RDGBufferResourceState oldState = executor.GetResourceStateTracker().GetBufferState(target);

    RenderGraph graph(device->GetRDGContext(), "bad_callback");

    graph.Begin();

    graph.AddTransferPass("copy_before_failure").CopyBuffer(source, target, {0, 0, 4});

    RDGComputePassDesc desc{};

    desc.SetShaderProgramName("validation");

    desc.independentDispatches = true;

    graph.AddComputePass(desc).RecordPassCommands([target](RDGPassCmdEncoder& encoder) {
        encoder.Dispatch(1, 1, 1);

        encoder.DispatchIndirect(target,
                                 0); // Missing declaration after an already recorded command.
    });

    uint32_t laterCallbacks = 0;

    graph.AddComputePass(desc).RecordPassCommands([&](RDGPassCmdEncoder& encoder) {
        ++laterCallbacks;

        encoder.Dispatch(1, 1, 1);
    });

    graph.End();

    EXPECT_FALSE(executor.Execute(&graph, list));

    EXPECT_EQ(list->GetCommandCount(), originalCommands);

    EXPECT_EQ(laterCallbacks, 0u);

    const RDGBufferResourceState restoredState = executor.GetResourceStateTracker().GetBufferState(target);

    EXPECT_EQ(restoredState.accessMode, oldState.accessMode);

    EXPECT_EQ(int64_t(restoredState.usage), int64_t(oldState.usage));

    EXPECT_EQ(int64_t(restoredState.pipelineStages), int64_t(oldState.pipelineStages));

    EXPECT_EQ(restoredState.writer.visibleStages, oldState.writer.visibleStages);

    EXPECT_EQ(executor.GetMetrics().GetLastSnapshot().execution, oldMetrics.execution);

    EXPECT_EQ(executor.GetMetrics().GetLastSnapshot().graph, oldMetrics.graph);

    EXPECT_EQ(executor.GetMetrics().GetPendingGPUCaptureCount(), 0u);

    EXPECT_TRUE(rhi->graphics.bufferCopies.empty());

    EXPECT_EQ(target->bytes[0], 0xCD);

    EXPECT_EQ(rhi->finalizedLists, 0u);

    ZEN_DELETE(list);

    device->DestroyBuffer(source);

    device->DestroyBuffer(target);
}

TEST_F(RenderCoreTest, DirectDispatchRejectsDeviceAxisLimitsBeforeSubmission)
{
    CreateTestShaderProgram(device, "validation");

    rhi->info.maxComputeWorkGroupCount = {2, 3, 4};

    struct Case
    {
        uint32_t x;
        int32_t  y;
        int32_t  z;
        bool     valid;
    };

    const Case cases[] = {{2, 3, 4, true},  {3, 1, 1, false},  {1, 4, 1, false},
                          {1, 1, 5, false}, {1, -1, 1, false}, {0, 1, 1, true}};

    for (const Case& test : cases)
    {
        const uint32_t submissions = rhi->finalizedLists;

        RenderGraph graph(device->GetRDGContext(), "dispatch_limits");

        graph.Begin();

        RDGComputePassDesc desc;

        desc.SetShaderProgramName("validation");

        graph.AddComputePass(desc).RecordPassCommands(
            [test](RDGPassCmdEncoder& encoder) { encoder.Dispatch(test.x, test.y, test.z); });

        EXPECT_TRUE(graph.End());

        EXPECT_EQ(device->ExecuteRenderGraph(graph), test.valid);

        device->FlushRHIThread();

        if (!test.valid)
        {
            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eRange);

            EXPECT_EQ(rhi->finalizedLists, submissions);
        }
    }
}

TEST_F(RenderCoreTest, UnsupportedCommandsAndExplicitCallbackErrorsPreventSubmission)
{
    CreateTestShaderProgram(device, "validation");

    TestBuffer* source = Buffer();

    TestBuffer* target = Buffer();

    for (int scenario = 0; scenario < 7; ++scenario)
    {
        SCOPED_TRACE(scenario);

        RenderGraph graph(device->GetRDGContext(), "callback_contract");

        graph.Begin();

        graph.AddTransferPass("valid_earlier_pass").CopyBuffer(source, target, {0, 0, 4});

        if (scenario == 0)
        {
            RDGGraphicsPassDesc desc{};

            desc.SetShaderProgramName("validation");

            graph.AddGraphicsPass(desc).RecordPassCommands(
                [source, target](RDGPassCmdEncoder& encoder) { encoder.CopyBuffer(source, target, {0, 0, 4}); });
        }
        else
        {
            RDGComputePassDesc desc{};

            desc.SetShaderProgramName("validation");

            graph.AddComputePass(desc).RecordPassCommands([&graph, scenario, target](RDGPassCmdEncoder& encoder) {
                switch (scenario)
                {
                    case 1: encoder.Draw(3, 1); break;
                    case 2: encoder.DispatchIndirect(target, 0); break;
                    case 3:
                        encoder.Dispatch(1, 1, 1);
                        encoder.Dispatch(1, 1, 1);
                        break;

                    case 4:
                        encoder.Fail(RDGErrorCode::eCallback, "callback failure");
                        encoder.Dispatch(1, 1, 1);
                        break;

                    case 5:
                        graph.Begin();
                        graph.Begin();
                        break;

                    case 6: encoder.SetShaderValue("missing", uint32_t(42)); break;
                }
            });
        }

        graph.End();

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(graph.GetExecutionState(), RDGExecutionState::eInvalid);

        if (scenario == 4)
        {
            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eCallback);

            EXPECT_NE(graph.GetResult().message.find("callback failure"), std::string::npos);
        }

        EXPECT_EQ(rhi->finalizedLists, 0u);

        EXPECT_EQ(rhi->graphics.drawCount, 0u);

        EXPECT_EQ(rhi->graphics.dispatchCount, 0u);

        EXPECT_TRUE(rhi->graphics.bufferCopies.empty());

        EXPECT_TRUE(rhi->transfer.bufferCopies.empty());

        EXPECT_EQ(target->bytes[0], 0xCD);
    }

    device->DestroyBuffer(source);

    device->DestroyBuffer(target);
}

TEST_F(RenderCoreTest, GraphicsShaderCannotBeUsedByAComputePass)
{
    ShaderProgram* program = CreateTestShaderProgram(device, "geometry_only");

    static_cast<TestShader*>(program->GetShader())->EnableGeometryStage();

    RenderGraph graph(device->GetRDGContext(), "wrong_shader_stage");

    graph.Begin();

    RDGComputePassDesc desc{};

    desc.SetShaderProgramName("geometry_only");

    graph.AddComputePass(desc);

    EXPECT_FALSE(graph.End());

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eShader);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->pipelineCount, 0u);

    EXPECT_EQ(rhi->finalizedLists, 0u);
}

TEST(RenderCoreUtilities, CommandRollbackDestroysOnlyAppendedCommands)
{
    struct TrackedCommand : RHICommand
    {
        explicit TrackedCommand(uint32_t& count) : destroyed(count) {}

        ~TrackedCommand() override
        {
            ++destroyed;
        }

        void Execute(RHICommandList&) override {}

        uint32_t& destroyed;
    };

    uint32_t originalDestroyed = 0;

    uint32_t appendedDestroyed = 0;

    RHICommandList list;

    list.AllocateCmdTyped<TrackedCommand>(originalDestroyed);

    const RHICommandList::CommandCheckpoint checkpoint = list.GetCommandCheckpoint();

    list.AllocateCmdTyped<TrackedCommand>(appendedDestroyed);

    list.AllocateCmdTyped<TrackedCommand>(appendedDestroyed);

    EXPECT_EQ(list.GetCommandCount(), 3u);

    list.RollbackCommands(checkpoint);

    EXPECT_EQ(list.GetCommandCount(), 1u);

    EXPECT_EQ(originalDestroyed, 0u);

    EXPECT_EQ(appendedDestroyed, 2u);

    // The restored tail remains usable, and reset must not destroy rolled-back commands twice.
    list.AllocateCmdTyped<TrackedCommand>(appendedDestroyed);

    EXPECT_EQ(list.GetCommandCount(), 2u);

    list.Reset();

    EXPECT_EQ(list.GetCommandCount(), 0u);

    EXPECT_EQ(originalDestroyed, 1u);

    EXPECT_EQ(appendedDestroyed, 3u);
}

TEST_F(RenderCoreTest, CompilerChecksPreserveNamedShaderDiagnostics)
{
    for (bool graphics : {false, true})
    {
        RenderGraph graph(device->GetRDGContext(), "compiler_diagnostics");

        ASSERT_TRUE(graph.Begin());

        RDGPassCompiler compiler(&device->GetRDGContext(), &graph);

        if (graphics)
        {
            RDGGraphicsPassDesc desc;

            desc.SetShaderProgramName("missing{shader}");

            EXPECT_EQ(compiler.CompileGraphicsPass(desc), nullptr);
        }
        else
        {
            RDGComputePassDesc desc;

            desc.SetShaderProgramName("missing{shader}");

            EXPECT_EQ(compiler.CompileDispatchPass(desc), nullptr);
        }

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eShader);

        EXPECT_EQ(graph.GetResult().message, "Invalid shader program 'missing{shader}'");
    }
}

TEST_F(RenderCoreTest, ResultChecksPreserveFormattedAndFirstDiagnostics)
{
    RDGResult result;

    EXPECT_TRUE(result.Check(true, RDGErrorCode::eBinding, "A literal diagnostic longer than short-string storage"));

    EXPECT_TRUE(result.Check(true, RDGErrorCode::eBinding, std::string("An existing owned diagnostic")));

    EXPECT_TRUE(result.CheckFormat(true, RDGErrorCode::eAllocation, "Failed to materialize resource '{}'", "unchanged"));

    EXPECT_TRUE(result.message.empty());

    EXPECT_FALSE(result.CheckFormat(false, RDGErrorCode::eAllocation, "Failed to materialize resource '{}'", "volume{1}"));

    EXPECT_EQ(result.code, RDGErrorCode::eAllocation);

    EXPECT_EQ(result.message, "Failed to materialize resource 'volume{1}'");

    EXPECT_FALSE(result.Check(true, RDGErrorCode::eBinding, "Later successful check"));

    EXPECT_FALSE(result.CheckFormat(false, RDGErrorCode::eBinding, "Later failure '{}'", "ignored"));

    EXPECT_EQ(result.code, RDGErrorCode::eAllocation);

    EXPECT_EQ(result.message, "Failed to materialize resource 'volume{1}'");
}

TEST_F(RenderCoreTest, EncoderNamedChecksPreserveExactDiagnostics)
{
    ShaderProgram* program = CreateTestShaderProgram(device, "diagnostic_shader");

    RDGDispatchPass pass;

    pass.pPipeline = device->GetOrCreateComputePipeline(program->GetShader());

    ASSERT_NE(pass.pPipeline, nullptr);

    TestBuffer* buffer     = Buffer();

    const char* messages[] = {"DispatchIndirect requires UseIndirectBuffer for its argument buffer",
                              "DispatchIndirect argument range is out of bounds or misaligned",
                              "Invalid shader value binding 'missing{value}'"};

    for (uint32_t scenario = 0; scenario < std::size(messages); ++scenario)
    {
        SCOPED_TRACE(scenario);

        RHICommandList commands;

        RDGComputePassDesc desc;

        if (scenario == 1)
        {
            desc.indirectBuffers.push_back(buffer);
        }

        RDGPassCmdEncoder encoder(&commands, &pass, nullptr, &desc);

        if (scenario < 2)
        {
            encoder.DispatchIndirect(buffer, scenario);
        }
        else
        {
            encoder.SetShaderValue("missing{value}", uint32_t(1));
        }

        EXPECT_EQ(encoder.GetResult().code, scenario == 1 ? RDGErrorCode::eRange : RDGErrorCode::eBinding);

        EXPECT_EQ(encoder.GetResult().message, messages[scenario]);

        EXPECT_EQ(commands.GetCommandCount(), 0u);
    }

    device->DestroyBuffer(buffer);
}

TEST_F(RenderCoreTest, EncoderFailureStopsCommandsAndRetainsFirstError)
{
    for (bool explicitFailure : {false, true})
    {
        SCOPED_TRACE(explicitFailure);

        RHICommandList list;

        RDGDispatchPass pass;

        RDGComputePassDesc desc;

        desc.independentDispatches = true;

        RDGPassCmdEncoder encoder(&list, &pass, nullptr, &desc, &device->GetGPUInfo());

        encoder.Dispatch(1, 1, 1);

        ASSERT_TRUE(encoder.GetResult());

        ASSERT_EQ(list.GetCommandCount(), 1u);

        if (explicitFailure)
        {
            EXPECT_FALSE(encoder.Fail(RDGErrorCode::eCallback, "application failure"));
        }
        else
        {
            encoder.Draw(3, 1);
        }

        const RDGResult first = encoder.GetResult();

        EXPECT_EQ(first.code, explicitFailure ? RDGErrorCode::eCallback : RDGErrorCode::eUnsupportedCommand);

        EXPECT_EQ(first.message, explicitFailure ? "application failure" : "Draw is not supported in this pass");

        encoder.Dispatch(1, 1, 1);

        encoder.DispatchIndirect(nullptr, 0);

        encoder.DrawIndexed(3, 1, 0, 0, 0);

        encoder.DrawIndexedIndirect(nullptr, 0, 1, 20);

        encoder.SetViewport(0, 0, 1, 1);

        encoder.SetScissor(0, 0, 1, 1);

        encoder.SetShaderValue("missing", uint32_t(1));

        encoder.SetPushConstants(uint32_t(1));

        encoder.CopyBuffer(nullptr, nullptr, {0, 0, 4});

        encoder.CopyTexture(nullptr, nullptr, {});

        encoder.CopyBufferToTexture(nullptr, nullptr, {});

        encoder.ClearTexture(nullptr, {}, {});

        encoder.GenerateMipmaps(nullptr);

        EXPECT_FALSE(encoder.Fail(RDGErrorCode::eBinding, "later failure"));

        EXPECT_EQ(encoder.GetResult().code, first.code);

        EXPECT_EQ(encoder.GetResult().message, first.message);

        EXPECT_EQ(list.GetCommandCount(), 1u);

        RDGPassCmdEncoder next(&list, &pass, nullptr, &desc, &device->GetGPUInfo());

        next.Dispatch(1, 1, 1);

        EXPECT_TRUE(next.GetResult());

        EXPECT_EQ(list.GetCommandCount(), 2u);
    }
}

TEST_F(RenderCoreTest, ShaderRemovalBeforeCompilationFailsBeforeMaterialization)
{
    CreateTestShaderProgram(device, "removed");

    RenderGraph graph(device->GetRDGContext(), "shader_removed");

    graph.Begin();

    RDGGraphicsPassDesc desc{};

    desc.SetShaderProgramName("removed");

    desc.AddColorOutput(DataFormat::eR8G8B8A8UNORM, 8, 8, "output");

    graph.AddGraphicsPass(desc);

    graph.End();

    device->GetShaderProgramManager().Destroy();

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eShader);

    EXPECT_EQ(rhi->textureCreations, 0u);

    EXPECT_EQ(rhi->finalizedLists, 0u);
}

TEST_F(RenderCoreTest, InvalidTextureViewRangesAndResourceManagerLifecycleAreRejected)
{
    CreateTestShaderProgram(device, "validation");

    RHITexture* texture = Texture();

    RHITextureViewCreateInfo viewInfo{};

    viewInfo.format       = texture->GetFormat();

    viewInfo.type         = RHITextureType::e2D;

    viewInfo.baseMipLevel = 1;

    RHITextureView* view  = texture->CreateView(viewInfo);

    RenderGraph graph(device->GetRDGContext(), "invalid_view");

    graph.Begin();

    RDGComputePassDesc desc{};

    desc.SetShaderProgramName("validation");

    desc.BindSampledTexture("texture", nullptr, view);

    graph.AddComputePass(desc);

    EXPECT_FALSE(graph.End());

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eRange);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    ASSERT_TRUE(graph.Begin());

    ASSERT_TRUE(graph.End());

    EXPECT_FALSE(graph.GetResourceManager()->ImportTexture(texture));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->finalizedLists, 0u);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, ReusedShaderRecorderCannotModifyTheNextBuild)
{
    CreateTestShaderProgram(device, "validation");

    RenderGraph graph(device->GetRDGContext(), "stale_recorder");

    graph.Begin();

    RDGComputePassDesc desc{};

    desc.SetShaderProgramName("validation");

    RDGShaderPassCmdRecorder recorder = graph.AddComputePass(desc);

    graph.End();

    graph.Begin();

    graph.AddComputePass(desc);

    recorder.RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });

    EXPECT_FALSE(graph.End());

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->finalizedLists, 0u);
}

static void RecordAllocationFailureGraph(RenderGraph& graph, RDGTexture& output)
{
    graph.Begin();

    RDGComputePassDesc compute{};

    compute.SetShaderProgramName("validation");

    graph.AddComputePass(compute);

    RDGGraphicsPassDesc graphics{};

    graphics.SetShaderProgramName("validation");

    output = graph.GetResourceManager()->CreateTexture(LogicalTexture());

    graphics.AddColorOutput(output);

    graph.AddGraphicsPass(graphics);

    graph.End();
}

TEST_F(RenderCoreTest, FailedMaterializationAndPipelineCreationReleasePartialResources)
{
    CreateTestShaderProgram(device, "validation");

    RenderGraph graph(device->GetRDGContext(), "allocation_failure");

    RDGTexture output;

    rhi->failTextureCreationAt = 1;

    RecordAllocationFailureGraph(graph, output);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eAllocation);

    EXPECT_EQ(rhi->pipelineCount, 0u);

    EXPECT_EQ(rhi->finalizedLists, 0u);

    rhi->failPipelineCreationAt = 2;

    RecordAllocationFailureGraph(graph, output);

    ASSERT_TRUE(output);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eAllocation);

    EXPECT_EQ(DescribeResource(graph.GetResourceManager(), output).physicalStableId,
              0u); // Returned to the owned pool on failure.

    EXPECT_EQ(rhi->finalizedLists, 0u);

    RHIRenderingLayout* layout = device->GetRDGContext().AcquireRenderingLayout();

    EXPECT_EQ(layout, rhi->lastPipelineLayout);

    device->GetRDGContext().ReleaseRenderingLayout(layout);

    ASSERT_EQ(rhi->createdPipelines.size(), 1u);

    RHIPipeline* cachedCompute = rhi->createdPipelines[0];

    device->NextFrame();

    device->NextFrame();

    EXPECT_EQ(cachedCompute->GetRefCount(), 1u); // Only the pipeline cache retains it.

    const uint32_t textureCreations = rhi->textureCreations;

    RecordAllocationFailureGraph(graph, output);

    EXPECT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->textureCreations, textureCreations); // Partial allocation is reusable.

    EXPECT_TRUE(graph.GetResult());
}

static void RecordSubmissionGraph(RenderGraph&        graph,
                                  RHIBuffer*          source,
                                  RHIBuffer*          target,
                                  RHITexture*         texture,
                                  bool                graphics,
                                  RDGExtractedBuffer& extracted)
{
    EXPECT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer input         = resources->ImportHostWrittenBuffer(source);

    const RDGBuffer output        = resources->CreateBuffer(LogicalBuffer());

    graph.AddTransferPass("write").CopyBuffer(source, target, {0, 0, 64});

    graph.AddTransferPass("extract").CopyBuffer(input, output, {0, 0, 64});

    if (graphics)
    {
        graph.AddTransferPass("graphics").ClearTexture(texture, {});
    }

    extracted = resources->QueueBufferExtraction(output);

    EXPECT_TRUE(graph.End());
}

TEST_F(RenderCoreTest, RejectedSubmissionKeepsStatePrivateAndDoesNotPublishExtractionsOrMetrics)
{
    for (const bool graphics : {false, true})
    {
        SCOPED_TRACE(graphics);

        TestBuffer* source  = Buffer();

        TestBuffer* target  = Buffer();

        RHITexture* texture = Texture();

        std::fill(source->bytes.begin(), source->bytes.end(), uint8_t(73));

        std::fill(target->bytes.begin(), target->bytes.end(), uint8_t(17));

        ResourceStateTracker& tracker = RDGSubmissionTestAccess::Tracker(*device);

        tracker.UpdateBufferState(target, RHIAccessMode::eRead,
                                  RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferSrcBuffer),
                                  RHIFlags<RHIPipelineStageFlagBits>(RHIPipelineStageFlagBits::eTransfer));

        RDGResourceContent contents;

        contents.status = RDGContentStatus::eUndefined;

        tracker.SetContents(target, contents);

        const RDGBufferResourceState previousState = tracker.GetBufferState(target);

        RDGMetrics& metrics                        = device->GetRDGMetrics();

        RDGMetricsOptions options                  = metrics.GetOptions();

        options.logging.sampleEvery                = 1;

        options.logging.minInterval                = std::chrono::milliseconds(0);

        metrics.Configure(options);

        std::vector<RDGMetricsSnapshot> samples;

        metrics.SetSink([&](const RDGMetricsSnapshot& sample) { samples.push_back(sample); });

        RenderGraph graph(device->GetRDGContext(), "submission_commit");

        RDGExtractedBuffer extracted;

        RecordSubmissionGraph(graph, source, target, texture, graphics, extracted);

        rhi->beforeSubmission = [&] {
            EXPECT_FALSE(extracted);

            EXPECT_TRUE(samples.empty());

            EXPECT_EQ(tracker.GetContents(target).status, RDGContentStatus::eUndefined);

            EXPECT_EQ(tracker.GetBufferState(target).accessMode, previousState.accessMode);
        };

        const std::array<uint64_t, 3> submitted = rhi->submitted;

        rhi->failSubmissionAt                   = rhi->submissionAttempts + 1;

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eSubmissionRejected);

        EXPECT_EQ(rhi->submitted, submitted);

        EXPECT_EQ(target->bytes, std::vector<uint8_t>(64, 17));

        EXPECT_EQ(tracker.GetContents(target).status, RDGContentStatus::eUndefined);

        EXPECT_EQ(int64_t(tracker.GetBufferState(target).usage), int64_t(previousState.usage));

        EXPECT_TRUE(samples.empty());

        EXPECT_FALSE(extracted);

        RecordSubmissionGraph(graph, source, target, texture, graphics, extracted);

        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;

        EXPECT_EQ(target->bytes, source->bytes);

        ASSERT_TRUE(extracted);

        EXPECT_EQ(static_cast<TestBuffer*>(extracted.Get())->bytes, source->bytes);

        EXPECT_EQ(tracker.GetContents(target).status, RDGContentStatus::eDefined);

        EXPECT_EQ(samples.size(), 1u);

        rhi->beforeSubmission = {};

        metrics.SetSink({});

        device->DestroyBuffer(source);

        device->DestroyBuffer(target);

        device->DestroyTexture(texture);
    }
}

TEST_F(RenderCoreTest, RejectedUploadsRetainOwnedBytesAndRetryWithoutDuplicateCommands)
{
    StagingBufferManager manager(*device, 64, 64);

    StagingUploadQueue queue(device, &manager);

    TestBuffer* target = Buffer(64);

    std::array<uint8_t, 64> payload{};

    payload.fill(91);

    queue.EnqueueBuffer(target, 0, payload.size(), payload.data());

    rhi->failSubmissionAt = rhi->submissionAttempts + 1;

    EXPECT_FALSE(queue.Flush());

    EXPECT_TRUE(queue.HasPending());

    EXPECT_EQ(target->bytes, std::vector<uint8_t>(64, 0xCD));

    EXPECT_TRUE(rhi->transfer.bufferCopies.empty());

    EXPECT_EQ(rhi->submitted[static_cast<size_t>(RHICommandContextType::eTransfer)], 0u);

    payload.fill(12);

    ASSERT_TRUE(queue.Flush());

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(target->bytes, std::vector<uint8_t>(64, 91));

    EXPECT_EQ(rhi->transfer.bufferCopies.size(), 1u);

    const std::array<uint64_t, 3> submitted = rhi->submitted;

    EXPECT_TRUE(queue.Flush());

    EXPECT_EQ(rhi->FlushAllGPUCommands(), RHISubmissionResult::eSuccess);

    EXPECT_EQ(rhi->submitted, submitted);

    queue.Destroy();

    manager.Destroy();

    device->DestroyBuffer(target);
}

TEST_F(RenderCoreTest, RecordingWithoutSubmissionDoesNotPublishExtractionOwnership)
{
    TestBuffer* source = Buffer();

    RenderGraph graph(device->GetRDGContext(), "record_only_extraction");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer output        = resources->CreateBuffer(LogicalBuffer());

    graph.AddTransferPass("copy").CopyBuffer(resources->ImportHostWrittenBuffer(source), output, {0, 0, 64});

    RDGExtractedBuffer extracted = resources->QueueBufferExtraction(output);

    ASSERT_TRUE(graph.End());

    RDGExecutor executor(&device->GetRDGContext());

    RHICommandList commands;

    ASSERT_TRUE(executor.Execute(&graph, &commands));

    EXPECT_GT(commands.GetCommandCount(), 0u);

    EXPECT_FALSE(extracted);

    EXPECT_EQ(rhi->finalizedLists, 0u);

    commands.Reset();

    device->DestroyBuffer(source);
}

static void RecordUploadConsumer(RenderGraph& graph, RHIBuffer* source, uint32_t& callbacks)
{
    EXPECT_TRUE(graph.Begin());

    RDGComputePassDesc pass = IntentPass();

    pass.BindStorageBuffer("read_buffer", source);

    graph.AddComputePass(pass).RecordPassCommands([&](RDGPassCmdEncoder&) { ++callbacks; });

    EXPECT_TRUE(graph.End());
}

TEST_F(RenderCoreTest, FailedUploadSubmissionPreventsDependentConsumerRecording)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* source = Buffer();

    std::array<uint8_t, 64> payload{};

    payload.fill(37);

    device->UpdateBuffer(source, payload.size(), payload.data());

    RenderGraph graph(device->GetRDGContext(), "upload_consumer");

    uint32_t callbacks = 0;

    RecordUploadConsumer(graph, source, callbacks);

    rhi->failSubmissionAt = rhi->submissionAttempts + 1;

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eSubmission);

    EXPECT_EQ(callbacks, 0u);

    EXPECT_EQ(rhi->finalizedLists, 1u);

    RecordUploadConsumer(graph, source, callbacks);

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(callbacks, 1u);

    EXPECT_EQ(source->bytes, std::vector<uint8_t>(64, 37));

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, FatalSubmissionBlocksFurtherExecutionAndPreservesAcceptedRetirementGates)
{
    TestBuffer* source  = Buffer();

    TestBuffer* target  = Buffer();

    RHITexture* texture = Texture();

    target->AddReference(); // Observer survives both owner and graph retirement.

    RenderGraph graph(device->GetRDGContext(), "partial_submission");

    ASSERT_TRUE(graph.Begin());

    graph.GetResourceManager()->ImportHostWrittenBuffer(source);

    graph.AddTransferPass("write").CopyBuffer(source, target, {0, 0, 64}).ClearTexture(texture, {});

    ASSERT_TRUE(graph.End());

    rhi->failSubmissionAt    = rhi->submissionAttempts + 1;

    rhi->submissionFailure   = RHISubmissionResult::eFatal;

    rhi->submitBeforeFailure = true;

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eSubmission);

    EXPECT_EQ(rhi->submitted[0], 1u);

    EXPECT_EQ(RDGSubmissionTestAccess::Tracker(*device).GetBufferState(target).accessMode, RHIAccessMode::eNone);

    const uint32_t attempts     = rhi->submissionAttempts;

    const RenderFrameSlot frame = device->GetFrameState().GetFrameSlot();

    device->NextFrame();

    EXPECT_EQ(device->GetFrameState().GetFrameSlot(), frame);

    ASSERT_TRUE(graph.Begin());

    graph.AddTransferPass("retry").CopyBuffer(source, target, {0, 0, 64});

    ASSERT_TRUE(graph.End());

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->submissionAttempts, attempts);

    ASSERT_TRUE(graph.Reset());

    device->DestroyBuffer(target);

    device->CollectCompletedResources();

    EXPECT_GT(target->GetRefCount(), 1u);

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_GT(target->GetRefCount(), 1u); // Uncertain work stays retained until device teardown.

    target->ReleaseReference();

    device->DestroyBuffer(source);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, FailedTransferCompletionKeepsCancelledStagingInFlight)
{
    StagingBufferManager manager(*device, 64, 64);

    StagingUploadQueue queue(device, &manager);

    TestBuffer* target = Buffer();

    std::array<uint8_t, 64> payload{};

    queue.EnqueueBuffer(target, 0, payload.size(), payload.data());

    rhi->failSubmissionWait = true;

    EXPECT_FALSE(queue.Flush());

    EXPECT_TRUE(queue.HasPending());

    const size_t transfer = static_cast<size_t>(RHICommandContextType::eTransfer);

    EXPECT_EQ(rhi->submitted[transfer], 1u);

    EXPECT_EQ(rhi->completed[transfer], 0u);

    queue.Destroy();

    StagingAllocation allocation;

    EXPECT_EQ(manager.Allocate(64, 4, &allocation), StagingFlushAction::eFlush);

    rhi->failSubmissionWait = false;

    rhi->completed          = rhi->submitted;

    EXPECT_EQ(manager.Allocate(64, 4, &allocation), StagingFlushAction::eFlush);

    const uint32_t attempts = rhi->submissionAttempts;

    RenderGraph graph(device->GetRDGContext(), "blocked_after_wait_failure");

    ASSERT_TRUE(graph.Begin());

    graph.AddTransferPass("write").CopyBuffer(target, target, {0, 32, 4});

    ASSERT_TRUE(graph.End());

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eSubmission);

    EXPECT_EQ(rhi->submissionAttempts, attempts);

    manager.Destroy();

    device->DestroyBuffer(target);
}

static void RecordPresentationGraph(RenderGraph* graph, RHIBuffer* source, RHIBuffer* target)
{
    EXPECT_TRUE(graph->Begin());

    graph->GetResourceManager()->ImportHostWrittenBuffer(source);

    graph->AddTransferPass("frame").CopyBuffer(source, target, {0, 0, 64});

    EXPECT_TRUE(graph->End());
}

TEST_F(RenderCoreTest, FrameAndPresentationShareOneSubmissionAndRejectTogether)
{
    TestViewport viewport;

    viewport.color     = Texture();

    TestBuffer* source = Buffer();

    TestBuffer* target = Buffer();

    RenderGraph* graph = device->GetCurrentFrameRDG();

    RecordPresentationGraph(graph, source, target);

    const uint32_t before = rhi->submissionAttempts;

    ASSERT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eSubmitted);

    EXPECT_EQ(rhi->submissionAttempts, before + 1);

    EXPECT_EQ(viewport.presents, 1u);

    EXPECT_EQ(rhi->submitted[0], 1u);

    device->NextFrame();

    RecordPresentationGraph(graph, source, target);

    rhi->failSubmissionAt = rhi->submissionAttempts + 1;

    EXPECT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eDeclined);

    EXPECT_EQ(rhi->submissionAttempts, before + 2);

    EXPECT_EQ(viewport.preparePresents, 2u);

    EXPECT_EQ(viewport.presents, 1u);

    EXPECT_EQ(rhi->submitted[0], 1u);

    EXPECT_FALSE(device->AreSubmissionsBlocked());

    RecordPresentationGraph(graph, source, target);

    EXPECT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eSubmitted);

    EXPECT_EQ(rhi->submissionAttempts, before + 3);

    EXPECT_EQ(viewport.presents, 2u);

    device->DestroyBuffer(source);

    device->DestroyBuffer(target);

    device->DestroyTexture(viewport.color);

    viewport.ReleaseForTeardown();

    device->Destroy();
}

TEST_F(RenderCoreTest, BufferImageCopiesSelectQueuesUsingMipGranularity)
{
    struct Case
    {
        uint32_t granularity, mip;
        int32_t  offset, size;
        bool     graphics;
        bool     volume{false};
    };

    const Case cases[] = {{4, 0, 1, 4, true},       {4, 0, 4, 4, false},       {4, 0, 4, 6, false},      {0, 0, 0, 10, false},
                          {0, 0, 0, 4, true},       {4, 1, 4, 1, false},       {4, 0, 0, 3, true},       {0, 1, 0, 5, false},
                          {4, 0, 1, 4, true, true}, {4, 0, 4, 6, false, true}, {0, 1, 0, 5, false, true}};

    for (const bool logical : {false, true})
    {
        for (const Case& test : cases)
        {
            SCOPED_TRACE(logical);

            SCOPED_TRACE(test.granularity);

            SCOPED_TRACE(test.offset);

            SCOPED_TRACE(test.size);

            rhi->transferCopy.minImageTransferGranularity.fill(test.granularity);

            TestBuffer* buffer = Buffer(4096);

            RHITextureCreateInfo info{};

            info.format = DataFormat::eR8G8B8A8UNORM;

            info.type   = test.volume ? RHITextureType::e3D : RHITextureType::e2D;

            info.usageFlags.SetFlag(RHITextureUsageFlagBits::eTransferDst);

            // Use a fresh texture for every case so earlier graphics use cannot affect routing.
            info.width = info.height = 10;

            info.depth               = test.volume ? 10 : 1;

            info.mipmaps             = 2;

            RHITexture* texture      = rhi->CreateTexture(info);

            RHIBufferTextureCopyRegion region{};

            region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

            region.textureSubresources.mipmap = test.mip;

            region.textureOffset              = {test.offset, test.offset, test.volume ? test.offset : 0};

            region.textureSize                = {test.size, test.size, test.volume ? test.size : 1};

            rhi->graphics.textureCopies.clear();

            rhi->transfer.textureCopies.clear();

            RenderGraph graph(device->GetRDGContext(), "copy_granularity");

            ASSERT_TRUE(graph.Begin());

            RDGResourceManager* resources = graph.GetResourceManager();

            const RDGBuffer input         = resources->ImportHostWrittenBuffer(buffer);

            if (logical)
            {
                graph.AddTransferPass("copy").CopyBufferToTexture(input, resources->ImportTexture(texture), region);
            }
            else
            {
                graph.AddTransferPass("copy").CopyBufferToTexture(buffer, texture, region);
            }

            ASSERT_TRUE(graph.End());

            ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;

            EXPECT_EQ(rhi->graphics.textureCopies.size(), test.graphics ? 1u : 0u);

            EXPECT_EQ(rhi->transfer.textureCopies.size(), test.graphics ? 0u : 1u);

            device->DestroyBuffer(buffer);

            device->DestroyTexture(texture);
        }
    }
}

TEST_F(RenderCoreTest, ImageCopiesCheckBothQueueBoxesAndKeepLegalTransferCopies)
{
    rhi->transferCopy.minImageTransferGranularity = {4, 4, 4};

    for (const bool logical : {false, true})
    {
        for (uint32_t scenario = 0; scenario < 3; ++scenario)
        {
            SCOPED_TRACE(logical);

            SCOPED_TRACE(scenario);

            RHITexture* source      = Texture();

            RHITexture* destination = Texture();

            RHITextureCopyRegion region{};

            region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

            region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

            region.size = {4, 4, 1};

            if (scenario == 0)
            {
                region.srcOffset.x = 1;
            }

            if (scenario == 1)
            {
                region.dstOffset.x = 1;
            }

            rhi->graphics.imageCopies.clear();

            rhi->transfer.imageCopies.clear();

            RenderGraph graph(device->GetRDGContext(), "image_copy_granularity");

            ASSERT_TRUE(graph.Begin());

            RDGResourceManager* resources = graph.GetResourceManager();

            if (logical)
            {
                graph.AddTransferPass("copy").CopyTexture(resources->ImportTexture(source),
                                                          resources->ImportTexture(destination), MakeVecView(&region, 1));
            }
            else
            {
                graph.AddTransferPass("copy").CopyTexture(source, destination, MakeVecView(&region, 1));
            }

            ASSERT_TRUE(graph.End());

            ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;

            EXPECT_EQ(rhi->graphics.imageCopies.size(), scenario == 2 ? 0u : 1u);

            EXPECT_EQ(rhi->transfer.imageCopies.size(), scenario == 2 ? 1u : 0u);

            device->DestroyTexture(source);

            device->DestroyTexture(destination);
        }
    }
}

TEST_F(RenderCoreTest, ByteOffsetCopiesUseActualTransferQueueFlags)
{
    for (const bool logical : {false, true})
    {
        for (uint32_t scenario = 0; scenario < 3; ++scenario)
        {
            SCOPED_TRACE(logical);

            SCOPED_TRACE(scenario);

            TearDown();

            InitializeDevice(nullptr, 2, RHIExecutionMode::eInline, AsyncComputeMode::eDisabled,
                             {false, false, {0, 1, scenario == 2 ? 0u : 2u}});

            rhi->transferCopy.compute = scenario == 1;

            TestBuffer* buffer        = Buffer();

            RHITextureCreateInfo info{};

            info.format = DataFormat::eR8UNORM;

            info.usageFlags.SetFlag(RHITextureUsageFlagBits::eTransferDst);

            RHITexture* texture = rhi->CreateTexture(info);

            RHIBufferTextureCopyRegion region{};

            region.bufferOffset = 1;

            region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

            region.textureSize = {1, 1, 1};

            rhi->graphics.textureCopies.clear();

            rhi->transfer.textureCopies.clear();

            RenderGraph graph(device->GetRDGContext(), "queue_flags");

            ASSERT_TRUE(graph.Begin());

            RDGResourceManager* resources = graph.GetResourceManager();

            const RDGBuffer input         = resources->ImportHostWrittenBuffer(buffer);

            if (logical)
            {
                graph.AddTransferPass("copy").CopyBufferToTexture(input, resources->ImportTexture(texture), region);
            }
            else
            {
                graph.AddTransferPass("copy").CopyBufferToTexture(buffer, texture, region);
            }

            ASSERT_TRUE(graph.End());

            ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;

            // A shared transfer context records onto a graphics-capable physical queue.
            EXPECT_EQ(rhi->graphics.textureCopies.size(), scenario == 0 ? 1u : 0u);

            EXPECT_EQ(rhi->transfer.textureCopies.size(), scenario == 0 ? 0u : 1u);

            device->DestroyBuffer(buffer);

            device->DestroyTexture(texture);
        }
    }
}

TEST_F(RenderCoreTest, DepthStencilUploadsUseGraphicsAndValidateIndividualAspects)
{
    for (const bool logical : {false, true})
    {
        for (DataFormat const format : {DataFormat::eD16UNORM, DataFormat::eD32SFloat, DataFormat::eS8UInt,
                                        DataFormat::eD16UNORMS8UInt, DataFormat::eD24UNORMS8UInt, DataFormat::eD32SFloatS8UInt})
        {
            for (RHITextureAspectFlagBits const aspect : {RHITextureAspectFlagBits::eDepth, RHITextureAspectFlagBits::eStencil})
            {
                if ((FormatIsDepthOnly(format) && aspect == RHITextureAspectFlagBits::eStencil)
                    || (FormatIsStencilOnly(format) && aspect == RHITextureAspectFlagBits::eDepth))
                {
                    continue;
                }

                SCOPED_TRACE(uint32_t(format));

                const uint32_t bytes = aspect == RHITextureAspectFlagBits::eStencil                               ? 1
                                     : (format == DataFormat::eD16UNORM || format == DataFormat::eD16UNORMS8UInt) ? 2
                                                                                                                  : 4;

                TestBuffer* buffer   = Buffer(4 + bytes);

                RHITextureCreateInfo info{};

                info.format = format;

                info.usageFlags.SetFlag(RHITextureUsageFlagBits::eTransferDst);

                RHITexture* texture = rhi->CreateTexture(info);

                RHIBufferTextureCopyRegion region{};

                region.bufferOffset = 4;

                region.textureSubresources.aspect.SetFlag(aspect);

                region.textureSize = {1, 1, 1};

                rhi->graphics.textureCopies.clear();

                rhi->transfer.textureCopies.clear();

                // Even a compute-capable transfer queue needs graphics for depth/stencil uploads.
                rhi->transferCopy.compute = true;

                RenderGraph graph(device->GetRDGContext(), "depth_stencil_upload");

                ASSERT_TRUE(graph.Begin());

                RDGResourceManager* resources = graph.GetResourceManager();

                const RDGBuffer input         = resources->ImportHostWrittenBuffer(buffer);

                if (logical)
                {
                    graph.AddTransferPass("copy").CopyBufferToTexture(input, resources->ImportTexture(texture), region);
                }
                else
                {
                    graph.AddTransferPass("copy").CopyBufferToTexture(buffer, texture, region);
                }

                ASSERT_TRUE(graph.End());

                ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;

                EXPECT_EQ(rhi->graphics.textureCopies.size(), 1u);

                EXPECT_TRUE(rhi->transfer.textureCopies.empty());

                device->DestroyBuffer(buffer);

                device->DestroyTexture(texture);
            }
        }
    }
}

TEST_F(RenderCoreTest, BufferImageCopiesRejectMisalignmentCombinedAspectsAndInvalidDimensions)
{
    for (const bool logical : {false, true})
    {
        for (uint32_t scenario = 0; scenario < 7; ++scenario)
        {
            SCOPED_TRACE(logical);

            SCOPED_TRACE(scenario);

            TestBuffer* buffer = Buffer(256);

            RHITextureCreateInfo info{};

            info.type   = RHITextureType::e2D;

            info.format = DataFormat::eR8G8B8A8UNORM;

            info.usageFlags.SetFlag(RHITextureUsageFlagBits::eTransferDst);

            RHIBufferTextureCopyRegion region{};

            region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

            region.textureSize = {1, 1, 1};

            switch (scenario)
            {
                case 0: region.bufferOffset = 1; break;
                case 1:
                    info.format         = DataFormat::eR8G8B8UNORM;
                    region.bufferOffset = 4;
                    break;

                case 2:
                    info.format                       = DataFormat::eD24UNORMS8UInt;
                    region.textureSubresources.aspect = RHITextureSubresourceRange::DepthStencil().aspect;
                    break;

                case 3:
                    info.format                       = DataFormat::eD16UNORM;
                    region.bufferOffset               = 2;
                    region.textureSubresources.aspect = RHITextureSubresourceRange::Depth().aspect;
                    break;

                case 4:
                    info.type            = RHITextureType::e1D;
                    info.height          = 2;
                    region.textureSize.y = 2;
                    break;

                case 5:
                    info.depth           = 2;
                    region.textureSize.z = 2;
                    break;

                case 6:
                    info.type                             = RHITextureType::e3D;
                    info.arrayLayers                      = 2;
                    region.textureSubresources.layerCount = 2;
                    break;
            }

            RHITexture* texture = rhi->CreateTexture(info);

            RenderGraph graph(device->GetRDGContext(), "invalid_buffer_image_copy");

            ASSERT_TRUE(graph.Begin());

            RDGResourceManager* resources = graph.GetResourceManager();

            if (logical)
            {
                graph.AddTransferPass("copy").CopyBufferToTexture(resources->ImportHostWrittenBuffer(buffer),
                                                                  resources->ImportTexture(texture), region);
            }
            else
            {
                graph.AddTransferPass("copy").CopyBufferToTexture(buffer, texture, region);
            }

            EXPECT_FALSE(graph.End());

            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eRange);

            EXPECT_FALSE(device->ExecuteRenderGraph(graph));

            device->DestroyBuffer(buffer);

            device->DestroyTexture(texture);
        }
    }

    EXPECT_EQ(rhi->finalizedLists, 0u);
}

TEST_F(RenderCoreTest, CopyFormatAndSampleFailuresRejectRawAndLogicalDeclarations)
{
    for (const bool logical : {false, true})
    {
        for (uint32_t scenario = 0; scenario < 5; ++scenario)
        {
            SCOPED_TRACE(logical);

            SCOPED_TRACE(scenario);

            RHITexture* source        = Texture();

            RHITextureCreateInfo info = source->GetBaseInfo();

            if (scenario == 0)
            {
                info.format = DataFormat::eR16SFloat;
            }

            if (scenario == 1)
            {
                info.samples = SampleCount::e2;
            }

            RHITexture* destination            = rhi->CreateTexture(info);

            TestBuffer* buffer                 = Buffer();

            rhi->copyCapabilities[info.format] = {scenario != 2, scenario < 3, true, true, true};

            RHITextureCopyRegion region{};

            region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

            region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

            region.size = {1, 1, 1};

            RenderGraph graph(device->GetRDGContext(), "invalid_copy_capabilities");

            ASSERT_TRUE(graph.Begin());

            RDGResourceManager* resources = graph.GetResourceManager();

            if (scenario == 4)
            {
                RHIBufferTextureCopyRegion upload{};

                upload.textureSubresources = region.dstSubresources;

                upload.textureSize         = region.size;

                if (logical)
                {
                    graph.AddTransferPass("copy").CopyBufferToTexture(resources->ImportHostWrittenBuffer(buffer),
                                                                      resources->ImportTexture(destination), upload);
                }
                else
                {
                    graph.AddTransferPass("copy").CopyBufferToTexture(buffer, destination, upload);
                }
            }
            else if (logical)
            {
                graph.AddTransferPass("copy").CopyTexture(resources->ImportTexture(source),
                                                          resources->ImportTexture(destination), MakeVecView(&region, 1));
            }
            else
            {
                graph.AddTransferPass("copy").CopyTexture(source, destination, MakeVecView(&region, 1));
            }

            EXPECT_FALSE(graph.End());

            EXPECT_EQ(graph.GetResult().code, scenario < 2 ? RDGErrorCode::eRange : RDGErrorCode::eBinding);

            EXPECT_FALSE(device->ExecuteRenderGraph(graph));

            rhi->copyCapabilities.clear();

            device->DestroyBuffer(buffer);

            device->DestroyTexture(source);

            device->DestroyTexture(destination);
        }
    }

    EXPECT_TRUE(rhi->graphics.imageCopies.empty());

    EXPECT_TRUE(rhi->transfer.imageCopies.empty());

    EXPECT_EQ(rhi->finalizedLists, 0u);
}

TEST_F(RenderCoreTest, LinearMipGenerationRejectsUnsupportedFormatsBeforeMaterialization)
{
    for (const bool logical : {false, true})
    {
        for (uint32_t scenario = 0; scenario < 7; ++scenario)
        {
            SCOPED_TRACE(logical);

            SCOPED_TRACE(scenario);

            RDGTextureDesc desc = LogicalTexture(3);

            if (scenario == 5)
            {
                desc.texFormat.sampleCount = SampleCount::e2;
            }

            if (scenario == 6)
            {
                desc.texFormat.format = DataFormat::eD32SFloat;
            }

            RHITextureCopyCapabilities& caps = rhi->copyCapabilities[desc.texFormat.format];

            caps                             = {scenario != 0, scenario != 1, scenario != 2, scenario != 3, scenario != 4};

            RenderGraph graph(device->GetRDGContext(), "unsupported_mip_blits");

            ASSERT_TRUE(graph.Begin());

            RHITexture* texture = nullptr;

            if (logical)
            {
                const uint32_t creations = rhi->textureCreations;

                graph.AddTransferPass("mips").GenerateMipmaps(graph.GetResourceManager()->CreateTexture(desc));

                EXPECT_EQ(rhi->textureCreations, creations);
            }
            else
            {
                RHITextureCreateInfo info{};

                info.type    = RHITextureType::e2D;

                info.format  = desc.texFormat.format;

                info.samples = desc.texFormat.sampleCount;

                info.width = info.height = 8;

                info.mipmaps             = 3;

                info.usageFlags.SetFlags(RHITextureUsageFlagBits::eTransferSrc, RHITextureUsageFlagBits::eTransferDst);

                texture = rhi->CreateTexture(info);

                graph.AddTransferPass("mips").GenerateMipmaps(texture);
            }

            const uint32_t creations = rhi->textureCreations;

            EXPECT_FALSE(graph.End());

            EXPECT_EQ(graph.GetResult().code, scenario < 5 ? RDGErrorCode::eBinding : RDGErrorCode::eRange);

            EXPECT_FALSE(device->ExecuteRenderGraph(graph));

            EXPECT_EQ(rhi->textureCreations, creations);

            if (texture != nullptr)
            {
                device->DestroyTexture(texture);
            }
        }
    }

    EXPECT_TRUE(rhi->graphics.blits.empty());

    EXPECT_EQ(rhi->finalizedLists, 0u);
}

TEST_F(RenderCoreTest, UnsupportedUploadCapabilitiesDoNotFlushEarlierPendingWork)
{
    StagingBufferManager manager(*device, 32, 32);

    StagingUploadQueue queue(device, &manager);

    TestBuffer* buffer        = Buffer(32);

    RHITexture* texture       = Texture(3);

    const uint32_t references = texture->GetRefCount();

    std::array<uint8_t, 32> payload{};

    payload.fill(61);

    queue.EnqueueBuffer(buffer, 0, payload.size(), payload.data());

    RHIBufferTextureCopyRegion region{};

    region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.textureSize = {1, 1, 1};

    for (uint32_t scenario = 0; scenario < 2; ++scenario)
    {
        rhi->copyCapabilities[texture->GetBaseInfo().format] = {true, scenario != 0, true, true, false};

        queue.EnqueueTexture(texture, MakeVecView(&region, 1), payload.size(), payload.data(), scenario == 1);

        EXPECT_TRUE(queue.HasPending());

        EXPECT_EQ(texture->GetRefCount(), references);

        EXPECT_EQ(rhi->finalizedLists, 0u);
    }

    rhi->copyCapabilities.clear();

    queue.Flush();

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(buffer->bytes, (std::vector<uint8_t>(payload.begin(), payload.end())));

    EXPECT_TRUE(rhi->graphics.textureCopies.empty());

    EXPECT_TRUE(rhi->transfer.textureCopies.empty());

    queue.Destroy();

    manager.Destroy();

    device->DestroyBuffer(buffer);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, TextureStagingRebasingPreservesTexelAlignmentAndPayloadOffsets)
{
    const std::pair<DataFormat, uint32_t> formats[] = {{DataFormat::eR8G8B8UNORM, 3},
                                                       {DataFormat::eR16G16B16SFloat, 6},
                                                       {DataFormat::eR32G32B32SFloat, 12},
                                                       {DataFormat::eR64G64B64SFloat, 24},
                                                       {DataFormat::eR64G64B64A64SFloat, 32}};

    for (const std::pair<DataFormat, uint32_t> formatSize : formats)
    {
        for (const uint32_t payloadOffset : {0u, formatSize.second})
        {
            SCOPED_TRACE(uint32_t(formatSize.first));

            SCOPED_TRACE(payloadOffset);

            StagingBufferManager manager(*device, 256, 256);

            StagingUploadQueue queue(device, &manager);

            StagingAllocation prefix;

            ASSERT_EQ(manager.Allocate(16, 16, &prefix), StagingFlushAction::eNone);

            RHITextureCreateInfo info{};

            info.type   = RHITextureType::e2D;

            info.format = formatSize.first;

            info.usageFlags.SetFlag(RHITextureUsageFlagBits::eTransferDst);

            RHITexture* texture = rhi->CreateTexture(info);

            RHIBufferTextureCopyRegion region{};

            region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

            region.textureSize  = {1, 1, 1};

            region.bufferOffset = payloadOffset;

            std::vector<uint8_t> payload(payloadOffset + formatSize.second, 73);

            queue.EnqueueTexture(texture, MakeVecView(&region, 1), payload.size(), payload.data());

            ASSERT_TRUE(queue.HasPending());

            rhi->graphics.textureCopies.clear();

            rhi->transfer.textureCopies.clear();

            queue.Flush();

            EXPECT_FALSE(queue.HasPending());

            const bool graphics = payloadOffset % 4 != 0;

            const std::vector<RHIBufferTextureCopyRegion>& copies =
                graphics ? rhi->graphics.textureCopies : rhi->transfer.textureCopies;

            ASSERT_EQ(copies.size(), 1u);

            const uint64_t baseOffset = formatSize.second == 32 ? 32 : 48;

            EXPECT_EQ(copies[0].bufferOffset, baseOffset + payloadOffset);

            EXPECT_EQ(copies[0].bufferOffset % formatSize.second, 0u);

            const std::vector<uint8_t>& staged = static_cast<TestBuffer*>(prefix.pBuffer)->bytes;

            EXPECT_EQ(std::vector<uint8_t>(staged.begin() + baseOffset, staged.begin() + baseOffset + payload.size()), payload);

            queue.Destroy();

            manager.Release(prefix, {});

            manager.Destroy();

            device->DestroyTexture(texture);
        }
    }
}

TEST_F(RenderCoreTest, TextureUploadsRejectTruncatedPayloadBeforeStaging)
{
    StagingBufferManager manager(*device, 1024, 1024);

    StagingUploadQueue queue(device, &manager);

    RHITexture* texture       = Texture();

    const uint32_t references = texture->GetRefCount();

    RHIBufferTextureCopyRegion region{};

    region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.textureSize = {8, 8, 1};

    std::array<uint8_t, 4> truncated{1, 2, 3, 4};

    queue.EnqueueTexture(texture, MakeVecView(&region, 1), truncated.size(), truncated.data());

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(texture->GetRefCount(), references);

    queue.Flush();

    EXPECT_EQ(rhi->finalizedLists, 0u);

    EXPECT_TRUE(rhi->transfer.textureCopies.empty());

    EXPECT_TRUE(rhi->graphics.textureCopies.empty());

    // The full 256-byte payload fits exactly. The rejected request consumed no staging space.
    std::array<uint8_t, 256> complete{};

    queue.EnqueueTexture(texture, MakeVecView(&region, 1), complete.size(), complete.data());

    queue.Flush();

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(rhi->transfer.textureCopies.size(), 1u);

    if (!rhi->transfer.textureCopies.empty())
    {
        EXPECT_EQ(rhi->transfer.textureCopies[0].bufferOffset, 0u);
    }

    queue.Destroy();

    manager.Destroy();

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, InvalidTextureUploadDoesNotFlushOrChangeEarlierPendingUploads)
{
    StagingBufferManager manager(*device, 32, 32);

    StagingUploadQueue queue(device, &manager);

    TestBuffer* buffer  = Buffer(32);

    RHITexture* texture = Texture();

    std::array<uint8_t, 32> earlier{};

    earlier.fill(71);

    queue.EnqueueBuffer(buffer, 0, earlier.size(), earlier.data());

    EXPECT_TRUE(queue.HasPending());

    const uint32_t references = texture->GetRefCount();

    std::array<RHIBufferTextureCopyRegion, 2> regions{};

    for (RHIBufferTextureCopyRegion& region : regions)
    {
        region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.textureSize = {1, 1, 1};
    }

    regions[1].bufferOffset = 4;

    regions[1].textureSize  = {2, 1, 1};

    std::array<uint8_t, 8> truncated{};

    // Region 0 fits; region 1 exceeds the payload. Staging it would force the earlier flush.
    queue.EnqueueTexture(texture, regions, truncated.size(), truncated.data());

    EXPECT_EQ(rhi->finalizedLists, 0u);

    EXPECT_EQ(texture->GetRefCount(), references);

    EXPECT_TRUE(queue.HasPending());

    queue.Flush();

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(buffer->bytes, (std::vector<uint8_t>(earlier.begin(), earlier.end())));

    EXPECT_EQ(rhi->transfer.bufferCopies.size(), 1u);

    EXPECT_TRUE(rhi->transfer.textureCopies.empty());

    EXPECT_TRUE(rhi->graphics.textureCopies.empty());

    queue.Destroy();

    manager.Destroy();

    device->DestroyBuffer(buffer);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, TextureUploadPayloadBoundsIncludeOffsetsMipsLayersAndDepth)
{
    for (uint32_t scenario = 0; scenario < 4; ++scenario)
    {
        SCOPED_TRACE(scenario);

        StagingBufferManager manager(*device, 1024, 1024);

        StagingUploadQueue queue(device, &manager);

        // An outstanding prefix forces a nonzero staging offset for the accepted upload.
        StagingAllocation prefix;

        ASSERT_EQ(manager.Allocate(16, 16, &prefix), StagingFlushAction::eNone);

        RHITextureCreateInfo info{};

        info.format = DataFormat::eR8G8B8A8UNORM;

        info.type   = RHITextureType::e2D;

        info.width = info.height = 8;

        info.usageFlags.SetFlag(RHITextureUsageFlagBits::eTransferDst);

        RHIBufferTextureCopyRegion region{};

        region.bufferOffset = 16;

        region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.textureSize = {8, 8, 1};

        uint32_t copyBytes = 0;

        switch (scenario)
        {
            case 0:
                info.mipmaps                          = 2;
                info.arrayLayers                      = 2;
                region.textureSubresources.mipmap     = 1;
                region.textureSubresources.layerCount = 2;
                region.textureSize                    = {4, 4, 1};
                copyBytes                             = 128; // Two 4x4 RGBA8 layers at mip 1.
                break;

            case 1:
                info.type  = RHITextureType::e3D;
                info.width = info.height = info.depth = 4;
                region.textureOffset                  = {1, 1, 1};
                region.textureSize                    = {2, 2, 2};
                copyBytes                             = 32; // Eight RGBA8 texels in a partial 3D box.
                break;

            case 2:
                info.format = DataFormat::eR8UNORM;
                copyBytes   = 64; // 8x8 single-byte texels.
                break;

            case 3:
                info.format        = DataFormat::eR32G32B32A32SFloat;
                region.textureSize = {2, 2, 1};
                copyBytes          = 64; // Four 16-byte texels.
                break;
        }

        RHITexture* texture       = rhi->CreateTexture(info);

        const uint32_t references = texture->GetRefCount();

        std::vector<uint8_t> payload(16 + copyBytes, uint8_t(29 + scenario));

        queue.EnqueueTexture(texture, MakeVecView(&region, 1), payload.size() - 1, payload.data());

        EXPECT_FALSE(queue.HasPending());

        EXPECT_EQ(texture->GetRefCount(), references);

        queue.EnqueueTexture(texture, MakeVecView(&region, 1), payload.size(), payload.data());

        EXPECT_TRUE(queue.HasPending());

        // StageBytes owns a snapshot at offset 16, independently of the copy's payload offset.
        const std::vector<uint8_t>& staged = static_cast<TestBuffer*>(prefix.pBuffer)->bytes;

        EXPECT_EQ(std::vector<uint8_t>(staged.begin() + 16, staged.begin() + 16 + payload.size()), payload);

        std::fill(payload.begin(), payload.end(), 0xFF);

        rhi->transfer.textureCopies.clear();

        queue.Flush();

        EXPECT_FALSE(queue.HasPending());

        EXPECT_EQ(rhi->transfer.textureCopies.size(), 1u);

        if (!rhi->transfer.textureCopies.empty())
        {
            EXPECT_EQ(rhi->transfer.textureCopies[0].bufferOffset, 32u);
        }

        EXPECT_EQ(staged[32], uint8_t(29 + scenario));

        queue.Destroy();

        manager.Release(prefix, {});

        manager.Destroy();

        device->DestroyTexture(texture);
    }
}

TEST_F(RenderCoreTest, TextureUploadsRejectMalformedRegionsBeforeStaging)
{
    StagingBufferManager manager(*device, 1024, 1024);

    StagingUploadQueue queue(device, &manager);

    RHITexture* texture       = Texture();

    const uint32_t references = texture->GetRefCount();

    std::array<uint8_t, 256> payload{};

    RHIBufferTextureCopyRegion valid{};

    valid.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    valid.textureSize = {8, 8, 1};

    for (uint32_t scenario = 0; scenario < 8; ++scenario)
    {
        SCOPED_TRACE(scenario);

        RHIBufferTextureCopyRegion region = valid;

        switch (scenario)
        {
            case 0: region.bufferOffset = UINT64_MAX; break;
            case 1: region.bufferOffset = payload.size(); break;
            case 2: region.textureSize.x = 0; break;
            case 3: region.textureSize.y = -1; break;
            case 4: region.textureSubresources.mipmap = UINT32_MAX; break;
            case 5: region.textureSubresources.layerCount = UINT32_MAX; break;
            case 6: region.textureOffset.z = 1; break;
            case 7: region.textureSubresources.aspect.Clear(); break;
        }

        queue.EnqueueTexture(texture, MakeVecView(&region, 1), payload.size(), payload.data());

        EXPECT_FALSE(queue.HasPending());

        EXPECT_EQ(texture->GetRefCount(), references);
    }

    queue.EnqueueTexture(nullptr, MakeVecView(&valid, 1), payload.size(), payload.data());

    queue.EnqueueTexture(texture, {nullptr, 1}, payload.size(), payload.data());

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(texture->GetRefCount(), references);

    queue.Flush();

    EXPECT_EQ(rhi->finalizedLists, 0u);

    queue.Destroy();

    manager.Destroy();

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, TextureUploadsCopyRegionsAndGenerateEachMip)
{
    device->GetRDGMetrics().SetSink({});

    StagingBufferManager manager(*device, 32, 512);

    StagingUploadQueue queue(device, &manager);

    RHITexture* texture = Texture(4);

    RHIBufferTextureCopyRegion region{};

    region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.textureSize = {8, 8, 1};

    std::vector<uint8_t> data(8 * 8 * 4);

    queue.EnqueueTexture(texture, MakeVecView(&region, 1), data.size(), data.data(), true);

    region.textureSize = {1, 1, 1};

    queue.Flush();

    const RDGMetricsSnapshot& sample = device->GetRDGMetrics().GetLastSnapshot();

    EXPECT_TRUE(sample.validated);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eUnknownImportState)], 0u);

    ASSERT_EQ(rhi->graphics.textureCopies.size(), 1u);

    EXPECT_EQ(rhi->graphics.textureCopies[0].textureSize.x, 8);

    EXPECT_EQ(rhi->graphics.blits.size(), 3u);

    std::vector<uint32_t> transitionedMips;

    for (RHITextureTransition const& transition : rhi->graphics.textureTransitions)
    {
        if (transition.newUsage == RHITextureUsage::eTransferSrc)
        {
            EXPECT_EQ(transition.subResourceRange.levelCount, 1u);

            transitionedMips.push_back(transition.subResourceRange.baseMipLevel);
        }
    }

    EXPECT_EQ(transitionedMips, (std::vector<uint32_t>{0, 1, 2, 3}));

    queue.Destroy();

    manager.Destroy();

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, TextureCopyDeclaresSourceAsRead)
{
    RHITexture* source      = Texture();

    RHITexture* destination = Texture();

    RHITextureCopyRegion region{};

    region.size = {1, 1, 1};

    region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    RenderGraph graph(device->GetRDGContext(), "texture_copy");

    graph.Begin();

    graph.AddTransferPass("copy").CopyTexture(source, destination, MakeVecView(&region, 1));

    graph.End();

    device->ExecuteRenderGraph(graph);

    bool found = false;

    for (RHITextureTransition const& transition : rhi->transfer.textureTransitions)
    {
        if (transition.pTexture == source)
        {
            found = true;

            EXPECT_EQ(transition.newAccessMode, RHIAccessMode::eRead);

            EXPECT_EQ(transition.newUsage, RHITextureUsage::eTransferSrc);
        }
    }

    EXPECT_TRUE(found);

    device->DestroyTexture(source);

    device->DestroyTexture(destination);
}

TEST_F(RenderCoreTest, GraphicsAndComputePassesCompileBindingsAndTransientOutputs)
{
    CreateTestShaderProgram(device, "test");

    TestBuffer* vertex     = Buffer();

    std::string outputText = "output";

    const NameID outputName(outputText);

    const NameID sampledBinding("texture");

    RenderGraph graph(device->GetRDGContext(), "shader_passes");

    graph.Begin();

    RDGGraphicsPassDesc graphics{};

    graphics.SetShaderProgramName("test");

    graphics.SetPassTag("graphics");

    graphics.SetRenderArea(0, 0, 8, 8);

    graphics.BindVertexBuffer(vertex);

    graphics.AddColorOutput(DataFormat::eR8G8B8A8UNORM, 8, 8, outputName);

    graph.AddGraphicsPass(std::move(graphics)).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Draw(3, 1); });

    RDGComputePassDesc compute{};

    compute.SetShaderProgramName("test");

    compute.SetPassTag("compute");

    compute.BindSampledTexture(sampledBinding, nullptr, outputName);

    outputText.clear();

    graph.AddComputePass(std::move(compute)).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });

    graph.End();

    device->ExecuteRenderGraph(graph);

    EXPECT_EQ(rhi->graphics.drawCount, 1u);

    EXPECT_EQ(rhi->graphics.dispatchCount, 1u);

    EXPECT_EQ(rhi->graphics.vertexBufferCount, 1u);

    EXPECT_EQ(rhi->graphics.renderingCount, 1u);

    EXPECT_EQ(rhi->pipelineCount, 2u);

    ASSERT_FALSE(rhi->graphics.boundResources.empty());

    EXPECT_NE(rhi->graphics.boundResources.back(), nullptr);

    graph.Begin();

    graph.End();

    device->DestroyBuffer(vertex);
}

TEST_F(RenderCoreTest, AttachmentClearToLoadBarriersCoverBlendAndDepthTestReads)
{
    CreateTestShaderProgram(device, "attachment_access");

    RHITextureCreateInfo colorInfo{};

    colorInfo.format = DataFormat::eR8G8B8A8UNORM;

    colorInfo.type   = RHITextureType::e2D;

    colorInfo.width = colorInfo.height = 8;

    colorInfo.usageFlags.SetFlag(RHITextureUsageFlagBits::eColorAttachment);

    RHITexture* color              = rhi->CreateTexture(colorInfo);

    RHITextureCreateInfo depthInfo = colorInfo;

    depthInfo.format               = DataFormat::eD32SFloat;

    depthInfo.usageFlags.Clear();

    depthInfo.usageFlags.SetFlag(RHITextureUsageFlagBits::eDepthStencilAttachment);

    RHITexture* depth = rhi->CreateTexture(depthInfo);

    RenderGraph graph(device->GetRDGContext(), "attachment_clear_load");

    graph.Begin();

    RDGGraphicsPassDesc clear{};

    clear.SetShaderProgramName("attachment_access");

    clear.SetPassTag("clear");

    clear.SetRenderArea(0, 0, 8, 8);

    clear.pipelineStates.colorBlendState.AddAttachment();

    clear.pipelineStates.depthStencilState =
        RHIGfxPipelineDepthStencilState::Create(true, true, RHIDepthCompareOperator::eLess);

    clear.AddColorOutput(color, RHIRenderTargetLoadOp::eClear);

    clear.AddDepthStencilOutput(depth, RHIRenderTargetLoadOp::eClear);

    graph.AddGraphicsPass(clear).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Draw(3, 1); });

    RDGGraphicsPassDesc load = clear;

    load.SetPassTag("load_blend_depth_test");

    load.colorOutputs[0].loadOp                            = RHIRenderTargetLoadOp::eLoad;

    load.depthStencilOutput.loadOp                         = RHIRenderTargetLoadOp::eLoad;

    load.pipelineStates.depthStencilState.enableDepthWrite = false;

    RHIGfxPipelineColorBlendState::Attachment& blend       = load.pipelineStates.colorBlendState.attachments[0];

    blend.enableBlend                                      = true;

    blend.srcColorBlendFactor                              = RHIBlendFactor::eSrcAlpha;

    blend.dstColorBlendFactor                              = RHIBlendFactor::eOneMinusSrcAlpha;

    graph.AddGraphicsPass(std::move(load)).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Draw(3, 1); });

    graph.End();

    device->ExecuteRenderGraph(graph);

    ASSERT_EQ(rhi->graphics.renderingLayouts.size(), 2u);

    const RHIRenderingLayout& loadLayout = rhi->graphics.renderingLayouts[1];

    EXPECT_EQ(loadLayout.colorRenderTargets[0].loadOp, RHIRenderTargetLoadOp::eLoad);

    EXPECT_EQ(loadLayout.depthStencilRenderTarget.loadOp, RHIRenderTargetLoadOp::eLoad);

    uint32_t loadTransitions = 0;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHITextureTransition& transition : batch.textures)
        {
            // Skip the initial undefined-layout transitions into the clear pass.
            if (transition.oldUsage == RHITextureUsage::eNone)
            {
                continue;
            }

            ASSERT_TRUE(transition.pTexture == color || transition.pTexture == depth);

            const bool isColor = transition.pTexture == color;

            const RHITextureUsage expectedUsage =
                isColor ? RHITextureUsage::eColorAttachment : RHITextureUsage::eDepthStencilAttachment;

            EXPECT_EQ(transition.oldUsage, expectedUsage);

            EXPECT_EQ(transition.newUsage, expectedUsage);

            const RHIFlags<RHIAccessFlagBits> access =
                RHITextureUsageToAccessFlagBits(transition.newUsage, transition.newAccessMode);

            EXPECT_TRUE(access.HasFlag(isColor ? RHIAccessFlagBits::eColorAttachmentRead
                                               : RHIAccessFlagBits::eDepthStencilAttachmentRead));

            const RHIFlags<RHIAccessFlagBits> sourceAccess =
                RHITextureUsageToAccessFlagBits(transition.oldUsage, transition.oldAccessMode);

            EXPECT_TRUE(sourceAccess.HasFlag(isColor ? RHIAccessFlagBits::eColorAttachmentWrite
                                                     : RHIAccessFlagBits::eDepthStencilAttachmentWrite));

            if (isColor)
            {
                EXPECT_TRUE(access.HasFlag(RHIAccessFlagBits::eColorAttachmentWrite));

                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eColorAttachmentOutput));

                EXPECT_TRUE(batch.destination.HasFlag(RHIPipelineStageFlagBits::eColorAttachmentOutput));
            }
            else
            {
                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eLateFragmentTests));

                EXPECT_TRUE(batch.destination.HasFlag(RHIPipelineStageFlagBits::eEarlyFragmentTests));

                EXPECT_TRUE(batch.destination.HasFlag(RHIPipelineStageFlagBits::eLateFragmentTests));
            }

            ++loadTransitions;
        }
    }

    EXPECT_EQ(loadTransitions, 2u);

    graph.Begin();

    graph.End();

    device->DestroyTexture(color);

    device->DestroyTexture(depth);
}

TEST_F(RenderCoreTest, PipelineCacheHashesStateAndDefersEviction)
{
    ShaderProgram* program = CreateTestShaderProgram(device, "cache");

    RHIRenderingLayout layout{};

    RHIGfxPipelineStates states{};

    RHIPipeline* first = device->GetOrCreateGfxPipeline(states, program->GetShader(), &layout, {{1, 2}, {3, 4}});

    const RHIShaderCreateInfo specialized = first->GetShader()->GetCreateInfo();
    const auto                constant =
        std::ranges::find(specialized.specializationConstants, 1u, &RHIShaderCreateInfo::Specialization::first);
    ASSERT_NE(constant, specialized.specializationConstants.end());
    EXPECT_EQ(constant->second, 2);

    EXPECT_TRUE(program->GetShader()->GetCreateInfo().specializationConstants.empty());

    EXPECT_EQ(first, device->GetOrCreateGfxPipeline(states, program->GetShader(), &layout, {{3, 4}, {1, 2}}));

    const uint64_t firstId = first->GetStableId();

    for (uint32_t i = 0; i < 260; ++i)
    {
        states.rasterizationState.lineWidth = static_cast<float>(i + 2);

        EXPECT_NE(first, device->GetOrCreateGfxPipeline(states, program->GetShader(), &layout, {}));
    }

    EXPECT_FALSE(destroyed.contains(firstId));

    device->NextFrame();

    device->NextFrame();

    EXPECT_TRUE(destroyed.contains(firstId));
}

TEST_F(RenderCoreTest, RecordedShaderParametersOwnTheirBytes)
{
    RHICommandList* commands = RHICommandList::Create(rhi->GetCommandContext(RHICommandContextType::eGraphics));
    {
        RHIBatchedShaderParameters parameters;

        RHIShaderResourceDescriptor descriptor{};

        const uint32_t value = 0x12345678;

        parameters.AddValueParam(descriptor, value);

        commands->SetShaderParameters(parameters);
    }

    commands->Execute();

    ASSERT_EQ(rhi->graphics.values.size(), 1u);

    uint32_t result = 0;

    std::memcpy(&result, rhi->graphics.values[0].data(), sizeof(result));

    EXPECT_EQ(result, 0x12345678u);

    commands->Reset();

    ZEN_DELETE(commands);
}

TEST_F(RenderCoreTest, RecordedPushConstantsSnapshotEachDraw)
{
    RHICommandList* commands = RHICommandList::Create(rhi->GetCommandContext(RHICommandContextType::eGraphics));

    std::array<uint32_t, 2> constants{0, 7};

    commands->SetPushConstants(nullptr, reinterpret_cast<const uint8_t*>(constants.data()), sizeof(constants), 0);

    constants = {1, 19};

    commands->SetPushConstants(nullptr, reinterpret_cast<const uint8_t*>(constants.data()), sizeof(constants), 0);

    constants.fill(0xFFFFFFFF);

    commands->Execute();

    commands->Reset();

    ZEN_DELETE(commands);

    ASSERT_EQ(rhi->graphics.pushConstants.size(), 2u);

    const std::array<uint32_t, 2> expected[] = {{0, 7}, {1, 19}};

    for (uint32_t i = 0; i < 2; ++i)
    {
        ASSERT_EQ(rhi->graphics.pushConstants[i].size(), sizeof(constants));

        std::array<uint32_t, 2> recorded{};

        std::memcpy(recorded.data(), rhi->graphics.pushConstants[i].data(), sizeof(recorded));

        EXPECT_EQ(recorded, expected[i]);
    }
}

TEST_F(RenderCoreTest, TextureViewUsesRequestedBaseMip)
{
    RHITexture* texture = Texture(4);

    TextureViewFormat format{};

    format.format        = texture->GetFormat();

    format.dimension     = TextureDimension::e2D;

    format.baseMipLevel  = 2;

    RHITextureView* view = device->CreateTextureView(texture, format, "mip_two");

    EXPECT_EQ(view->GetSubResourceRange().baseMipLevel, 2u);

    EXPECT_EQ(view->GetSubResourceRange().levelCount, 1u);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, BufferReaderStagesSurviveGraphBoundariesAndForceGraphicsQueue)
{
    CreateTestShaderProgram(device, "readers");

    TestBuffer* vertex  = Buffer();

    TestBuffer* scratch = Buffer();

    RenderGraph graphics(device->GetRDGContext(), "graphics_reader");

    graphics.Begin();

    RDGGraphicsPassDesc desc{};

    desc.SetShaderProgramName("readers");

    desc.BindVertexBuffer(vertex);

    graphics.AddGraphicsPass(std::move(desc));

    graphics.End();

    device->ExecuteRenderGraph(graphics);

    rhi->graphics.bufferTransitions.clear();

    rhi->graphics.barrierSources.clear();

    const uint64_t transferSerial = rhi->submitted[2];

    RenderGraph copies(device->GetRDGContext(), "read_then_write");

    copies.Begin();

    copies.AddTransferPass("read").CopyBuffer(vertex, scratch, {0, 0, 4});

    copies.AddTransferPass("write").CopyBuffer(scratch, vertex, {0, 0, 4});

    copies.End();

    device->ExecuteRenderGraph(copies);

    EXPECT_EQ(rhi->submitted[2], transferSerial);

    bool vertexRead = false, transferRead = false;

    for (RHIBufferTransition const& transition : rhi->graphics.bufferTransitions)
    {
        if (transition.pBuffer == vertex && transition.newUsage == RHIBufferUsage::eTransferDst)
        {
            vertexRead   |= transition.oldUsage == RHIBufferUsage::eVertexBuffer;

            transferRead |= transition.oldUsage == RHIBufferUsage::eTransferSrc;
        }
    }

    EXPECT_TRUE(vertexRead);

    EXPECT_TRUE(transferRead);

    EXPECT_TRUE(rhi->graphics.barrierSources.back().HasFlag(RHIPipelineStageFlagBits::eVertexInput));

    device->DestroyBuffer(vertex);

    device->DestroyBuffer(scratch);
}

TEST_F(RenderCoreTest, TransferOperationsWithinOnePassAreOrdered)
{
    TestBuffer* first  = Buffer();

    TestBuffer* second = Buffer();

    first->bytes[0]    = 57;

    RenderGraph graph(device->GetRDGContext(), "dependent_copies");

    graph.Begin();

    graph.AddTransferPass("copy_chain").CopyBuffer(first, second, {0, 0, 4}).CopyBuffer(second, first, {0, 4, 4});

    graph.End();

    device->ExecuteRenderGraph(graph);

    EXPECT_EQ(first->bytes[4], 57);

    ASSERT_EQ(rhi->transfer.memoryBarriers.size(), 1u);

    EXPECT_TRUE(rhi->transfer.memoryBarriers[0].srcAccess.HasFlag(RHIAccessFlagBits::eTransferWrite));

    EXPECT_TRUE(rhi->transfer.memoryBarriers[0].dstAccess.HasFlag(RHIAccessFlagBits::eTransferRead));

    device->DestroyBuffer(first);

    device->DestroyBuffer(second);
}

TEST_F(RenderCoreTest, CompiledPassKeepsEvictedPipelineAliveUntilGraphReset)
{
    ShaderProgram* program = CreateTestShaderProgram(device, "pinned");

    RenderGraph graph(device->GetRDGContext(), "pinned_pipeline");

    graph.Begin();

    RDGComputePassDesc desc{};

    desc.SetShader(program->GetShader());

    graph.AddComputePass(std::move(desc)).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });

    graph.End();

    device->ExecuteRenderGraph(graph);

    RHIPipeline* pipeline = device->GetOrCreateComputePipeline(program->GetShader());

    const uint64_t id     = pipeline->GetStableId();

    // A directly supplied RHI shader is independent of engine name replacement.
    device->GetShaderProgramManager().Destroy();

    RHIRenderingLayout layout{};

    RHIGfxPipelineStates states{};

    for (uint32_t i = 0; i < 260; ++i)
    {
        states.rasterizationState.lineWidth = static_cast<float>(i + 1);

        device->GetOrCreateGfxPipeline(states, pipeline->GetShader(), &layout, {});
    }

    device->NextFrame();

    device->NextFrame();

    EXPECT_FALSE(destroyed.contains(id));

    device->ExecuteRenderGraph(graph);

    EXPECT_EQ(rhi->graphics.dispatchCount, 2u);

    graph.Begin();

    graph.End();

    device->NextFrame();

    device->NextFrame();

    EXPECT_TRUE(destroyed.contains(id));
}

TEST(RenderCoreUtilities, NameIdsRetrieveAndInternDistinctRecords)
{
    const NameID first("render_core_first");

    const NameID second("render_core_second");

    EXPECT_EQ(first.ToString(), "render_core_first");

    EXPECT_EQ(second.ToString(), "render_core_second");

    EXPECT_EQ(first, NameID("render_core_first"));

    EXPECT_NE(first, second);

    EXPECT_TRUE(NameID().ToString().empty());
}

TEST_F(RenderCoreTest, InternedNamesSurviveCallerStorageAndGraphReset)
{
    std::string shaderText = "interned_shader";

    const NameID shaderName(shaderText);

    ShaderProgram* program = CreateTestShaderProgram(device, shaderName);

    shaderText.assign("changed_shader");

    EXPECT_EQ(device->GetShaderProgramManager().RequestShaderProgram("interned_shader"), program);

    EXPECT_EQ(program->GetName(), shaderName);

    EXPECT_EQ(program->GetShader()->GetCreateInfo().name, std::string_view(shaderName));

    std::string resourceText = "interned_buffer";

    const NameID resourceName(resourceText);

    RHIBuffer* buffer = device->CreateStorageBuffer(64, nullptr, resourceName);

    ASSERT_NE(buffer, nullptr);

    resourceText.clear();

    EXPECT_EQ(buffer->GetResourceTag(), resourceName);

    RDGMetrics& metrics         = device->GetRDGMetrics();

    RDGMetricsOptions options   = metrics.GetOptions();

    options.logging.enabled     = true;

    options.logging.sampleEvery = 1;

    options.logging.minInterval = std::chrono::milliseconds(0);

    metrics.Configure(options);

    metrics.SetSink({});

    RenderGraph graph(device->GetRDGContext(), "interned_graph");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer imported      = resources->ImportBuffer(buffer);

    EXPECT_EQ(DescribeResource(resources, imported).name, resourceName);

    RDGComputePassDesc pass;

    pass.SetShaderProgramName(shaderName);

    pass.SetPassTag(NameID(std::string("interned_pass")));

    std::string bindingText = "read_buffer";

    const NameID bindingName(bindingText);

    pass.BindStorageBuffer(bindingName, imported);

    bindingText.clear();

    graph.AddComputePass(std::move(pass)).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    const RDGMetricsSnapshot snapshot = metrics.GetLastSnapshot();

    ASSERT_EQ(snapshot.nodes.size(), 1u);

    ASSERT_FALSE(snapshot.diagnostics.empty());

    EXPECT_EQ(snapshot.diagnostics[0].resourceName, resourceName);

    ASSERT_TRUE(graph.Reset());

    EXPECT_EQ(snapshot.graph, NameID("interned_graph"));

    EXPECT_EQ(snapshot.nodes[0].name, NameID("interned_pass"));

    EXPECT_NE(RDGMetrics::Format(snapshot).find("interned_buffer"), std::string::npos);

    device->DestroyBuffer(buffer);
}

TEST(RenderCoreUtilities, VectorRemainsUsableAfterAssigningEmptyStorage)
{
    HeapVector<int> vector{1, 2, 3};

    const HeapVector<int> empty;

    vector = empty;

    EXPECT_TRUE(vector.empty());

    vector.push_back(42);

    EXPECT_EQ(vector[0], 42);
}

TEST_F(RenderCoreTest, PassValuesSnapshotDataAndSupportUpdatingReusableDescriptions)
{
    CreateTestShaderProgram(device, "uniforms");

    const NameID valueName("value");

    RDGComputePassDesc desc{};

    desc.SetShaderProgramName("uniforms");

    std::array<uint32_t, 2> value{7, 11};

    desc.BindValue(valueName, value);

    RenderGraph graph(device->GetRDGContext(), "uniform_snapshots");

    graph.Begin();

    graph.AddComputePass(desc);

    value = {19, 23};

    desc.BindValue(valueName, value);

    graph.AddComputePass(desc);

    desc.BindValue(valueName, uint32_t(29));

    graph.AddComputePass(desc);

    graph.End();

    device->ExecuteRenderGraph(graph);

    ASSERT_EQ(rhi->graphics.values.size(), 3u);

    for (size_t i = 0; i < 3; ++i)
    {
        uint32_t recorded;

        std::memcpy(&recorded, rhi->graphics.values[i].data(), sizeof(recorded));

        EXPECT_EQ(recorded, (std::array<uint32_t, 3>{7, 19, 29})[i]);
    }

    EXPECT_EQ(rhi->graphics.values[2].size(), sizeof(uint32_t));
}

TEST_F(RenderCoreTest, ComputeWritesTransitionToIndirectDrawAndDispatchReads)
{
    CreateTestShaderProgram(device, "indirect");

    TestBuffer* buffer = Buffer();

    TestBuffer* index  = Buffer();

    RenderGraph graph(device->GetRDGContext(), "indirect_commands");

    graph.Begin();

    RDGComputePassDesc producer{};

    producer.SetShaderProgramName("indirect");

    producer.BindStorageBuffer("buffer", buffer);

    graph.AddComputePass(producer);

    RDGComputePassDesc dispatch{};

    dispatch.SetShaderProgramName("indirect");

    dispatch.UseIndirectBuffer(buffer);

    graph.AddComputePass(dispatch).RecordPassCommands(
        [buffer](RDGPassCmdEncoder& encoder) { encoder.DispatchIndirect(buffer, 0); });

    graph.AddComputePass(producer);

    RDGGraphicsPassDesc draw{};

    draw.SetShaderProgramName("indirect");

    draw.BindIndexBuffer(index);

    draw.UseIndirectBuffer(buffer);

    graph.AddGraphicsPass(draw).RecordPassCommands(
        [buffer](RDGPassCmdEncoder& encoder) { encoder.DrawIndexedIndirect(buffer, 0, 1, 20); });

    graph.End();

    device->ExecuteRenderGraph(graph);

    uint32_t barriers = 0;

    for (RHIBufferTransition const& transition : rhi->graphics.bufferTransitions)
    {
        if (transition.pBuffer == buffer && transition.oldUsage == RHIBufferUsage::eStorageBuffer
            && transition.newUsage == RHIBufferUsage::eIndirectBuffer)
        {
            EXPECT_EQ(transition.oldAccessMode, RHIAccessMode::eReadWrite);

            EXPECT_EQ(transition.newAccessMode, RHIAccessMode::eRead);

            ++barriers;
        }
    }

    EXPECT_EQ(barriers, 2u);

    EXPECT_EQ(rhi->graphics.indirectDraws, std::vector<RHIBuffer*>{buffer});

    EXPECT_EQ(rhi->graphics.indirectDispatches, std::vector<RHIBuffer*>{buffer});

    device->DestroyBuffer(buffer);

    device->DestroyBuffer(index);
}

static void AddVoxelDraw(const RDGGraphicsPassDesc& draw, RHIBuffer* arguments, RenderGraph& graph)
{
    graph.AddGraphicsPass(draw).RecordPassCommands(
        [arguments](RDGPassCmdEncoder& encoder) { encoder.DrawIndexedIndirect(arguments, 0, 1, 20); });
}

static void CheckVoxelMetrics(const RDGMetrics& metrics)
{
    const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

    for (RDGMetricIssue issue : {RDGMetricIssue::eMissingBarrier, RDGMetricIssue::eStageCoverage,
                                 RDGMetricIssue::eAccessCoverage, RDGMetricIssue::eUnknownImportState})
    {
        EXPECT_EQ(sample.issues[size_t(issue)], 0u) << RDGMetrics::Format(sample);
    }

    ASSERT_FALSE(sample.nodes.empty());

    EXPECT_EQ(sample.nodes.back().name, "VoxelDraw2");

    EXPECT_EQ(sample.nodes.back().writes, 0u);
}

TEST_F(RenderCoreTest, ReflectedVoxelDrawReadsKeepInitializationAndSkipSteadyBarriers)
{
    RHIShaderCreateInfo preDrawInfo;

    preDrawInfo.stageFlags.SetFlag(RHIShaderStageFlagBits::eCompute);

    preDrawInfo.spirvFileName[ToUnderlying(RHIShaderStage::eCompute)] = "VoxelGI/voxel_pre_draw.comp.spv";

    RHIShaderCreateInfo drawInfo;

    drawInfo.stageFlags.SetFlags(RHIShaderStageFlagBits::eVertex, RHIShaderStageFlagBits::eFragment);

    drawInfo.spirvFileName[ToUnderlying(RHIShaderStage::eVertex)]   = "VoxelGI/voxel_vis.vert.spv";

    drawInfo.spirvFileName[ToUnderlying(RHIShaderStage::eFragment)] = "VoxelGI/voxel_vis.frag.spv";

    RegisterReflectedShader(*rhi, "reflected_pre_draw", std::move(preDrawInfo));
    CreateTestShaderProgram(device, "reflected_pre_draw");

    RegisterReflectedShader(*rhi, "reflected_draw", std::move(drawInfo));
    CreateTestShaderProgram(device, "reflected_draw");

    RDGMetrics& metrics         = device->GetRDGMetrics();

    RDGMetricsOptions options   = metrics.GetOptions();

    options.logging.sampleEvery = 1;

    options.logging.minInterval = std::chrono::milliseconds(0);

    metrics.Configure(options);

    metrics.SetSink({});

    TestBuffer* positions = Buffer();

    TestBuffer* colors    = Buffer();

    TestBuffer* arguments = Buffer();

    TestBuffer* indices   = Buffer();

    RHITexture* albedo    = Texture();

    const std::array<uint8_t, 64> zeros{};

    device->UpdateBuffer(arguments, zeros.size(), zeros.data());

    device->UpdateBuffer(indices, zeros.size(), zeros.data());

    RDGComputePassDesc preDraw{};

    preDraw.SetShaderProgramName("reflected_pre_draw");

    preDraw.SetPassTag("VoxelPreDrawComp");

    preDraw.BindStorageImage("voxelTexture", albedo->GetDefaultView());

    preDraw.BindStorageBuffer("InstancePositionBuffer", positions);

    preDraw.BindStorageBuffer("InstanceColorBuffer", colors);

    preDraw.BindStorageBuffer("IndirectBuffer", arguments);

    RDGGraphicsPassDesc draw{};

    draw.SetShaderProgramName("reflected_draw");

    draw.SetPassTag("VoxelDraw2");

    draw.BindStorageBuffer("InstanceBuffer", positions);

    draw.BindStorageBuffer("InstanceColorBuffer", colors);

    draw.BindIndexBuffer(indices);

    draw.UseIndirectBuffer(arguments);

    RenderGraph voxelization(device->GetRDGContext(), "reflected_voxelization");

    voxelization.Begin();

    voxelization.AddTransferPass("reset").ClearTexture(albedo, Color(0.0f));

    voxelization.AddComputePass(preDraw).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });

    AddVoxelDraw(draw, arguments, voxelization);

    voxelization.End();

    device->ExecuteRenderGraph(voxelization);

    CheckVoxelMetrics(metrics);

    bool colorVisibility = false;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHIBufferTransition& barrier : batch.buffers)
        {
            if (barrier.pBuffer == colors && barrier.newAccessMode == RHIAccessMode::eRead)
            {
                EXPECT_EQ(barrier.oldAccessMode, RHIAccessMode::eReadWrite);

                EXPECT_EQ(barrier.oldUsage, RHIBufferUsage::eStorageBuffer);

                EXPECT_EQ(barrier.newUsage, RHIBufferUsage::eStorageBuffer);

                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eComputeShader));

                EXPECT_TRUE(batch.destination.HasFlag(RHIPipelineStageFlagBits::eFragmentShader));

                colorVisibility = true;
            }
        }
    }

    EXPECT_TRUE(colorVisibility);

    RenderGraph steady(device->GetRDGContext(), "reflected_steady_draw");

    steady.Begin();

    AddVoxelDraw(draw, arguments, steady);

    steady.End();

    for (int frame = 0; frame < 3; ++frame)
    {
        rhi->graphics.bufferTransitions.clear();

        device->ExecuteRenderGraph(steady);

        EXPECT_TRUE(rhi->graphics.bufferTransitions.empty());

        CheckVoxelMetrics(metrics);
    }

    rhi->graphics.barrierBatches.clear();

    device->ExecuteRenderGraph(voxelization);

    CheckVoxelMetrics(metrics);

    bool orderedOverwrite = false;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHIBufferTransition& barrier : batch.buffers)
        {
            if (barrier.pBuffer == colors && barrier.newAccessMode == RHIAccessMode::eReadWrite)
            {
                EXPECT_EQ(barrier.oldAccessMode, RHIAccessMode::eRead);

                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eFragmentShader));

                EXPECT_TRUE(batch.destination.HasFlag(RHIPipelineStageFlagBits::eComputeShader));

                orderedOverwrite = true;
            }
        }
    }

    EXPECT_TRUE(orderedOverwrite);

    EXPECT_EQ(rhi->graphics.indirectDraws.size(), 5u);

    for (TestBuffer* buffer : {positions, colors, arguments, indices})
    {
        device->DestroyBuffer(buffer);
    }

    device->DestroyTexture(albedo);
}

TEST_F(RenderCoreTest, RendererTextureBindingsUseViewsAndCanBeRebuilt)
{
    CreateTestShaderProgram(device, "textures");

    RHITexture* first   = Texture();

    RHITexture* second  = Texture();

    RHISampler* sampler = device->CreateSampler({});

    RDGComputePassDesc desc{};

    desc.SetShaderProgramName("textures");

    desc.BindValue("value", uint32_t(42));

    BindSceneTextureArray(desc, sampler, {first->GetDefaultView(), second->GetDefaultView()});

    RenderGraph graph(device->GetRDGContext(), "texture_bindings");

    ASSERT_TRUE(graph.Begin());

    graph.AddComputePass(desc);

    ClearPassResourceBindings(desc);

    BindSceneTextureArray(desc, sampler, {second->GetDefaultView()});

    graph.AddComputePass(desc);

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->graphics.boundResources, (std::vector<RHIResource*>{first->GetDefaultView(), second->GetDefaultView(),
                                                                       sampler, second->GetDefaultView(), sampler}));

    EXPECT_EQ(rhi->graphics.values.size(), 2u);

    device->DestroyTexture(first);

    device->DestroyTexture(second);
}

TEST(RenderCoreBindlessCapacityTest, SceneCheckFollowsTheTextureArraySlotLayout)
{
    RHIBindlessHeapCapacities capacities;

    capacities.Set(RHIBindlessHeapType::eTexture2D, 4);

    capacities.Set(RHIBindlessHeapType::eSampler, 3);

    // Four textures fill slots 0-3; two scene samplers follow the fallback sampler in slot zero.
    EXPECT_TRUE(GetSceneBindlessCapacityError(capacities, 4, 2).empty());

    EXPECT_NE(GetSceneBindlessCapacityError(capacities, 5, 2).find("5 textures"), std::string::npos);

    EXPECT_NE(GetSceneBindlessCapacityError(capacities, 4, 3).find("3 samplers"), std::string::npos);

    // Without heaps, even an empty scene has no slot for the fallback sampler.
    EXPECT_FALSE(GetSceneBindlessCapacityError(RHIBindlessHeapCapacities{{0, 0, 0}}, 0, 0).empty());
}

TEST(RenderCoreSceneInputTest, BufferLimitsRejectContentBeforeAllocationOrCountNarrowing)
{
    RHIGPUInfo gpu;

    gpu.storageBufferAlignment = 256;

    gpu.maxStorageBufferRange  = 4096;

    sg::Scene scene;

    EXPECT_TRUE(RenderScene::GetResourceError(gpu, scene, 3, 3).empty());

    EXPECT_NE(RenderScene::GetResourceError(gpu, scene, 4096 / sizeof(asset::Vertex) + 1, 3).find("vertices"),
              std::string::npos);

    EXPECT_NE(RenderScene::GetResourceError(gpu, scene, 3, 1025).find("indices"), std::string::npos);

    EXPECT_FALSE(RenderScene::GetResourceError(gpu, scene, UINT64_MAX, 3).empty());

    EXPECT_NE(RenderScene::GetResourceError(gpu, scene, 3, uint64_t(UINT32_MAX) + 1).find("indices"), std::string::npos);

    scene.GetAssetData().vertexTexCoords.resize(1);

    scene.GetAssetData().vertexTexCoords[0].resize(256);

    EXPECT_NE(RenderScene::GetResourceError(gpu, scene, 3, 3).find("texture coordinates"), std::string::npos);

    scene.GetAssetData().vertexTexCoords.clear();

    gpu.maxStorageBufferRange = UINT32_MAX;

    // Vertex/index creation does not pad; storage allocations must leave room for alignment.
    EXPECT_TRUE(RenderScene::GetResourceError(gpu, scene, 3, UINT32_MAX / 4).empty());

    scene.GetAssetData().vertexTexCoords.resize(1);

    scene.GetAssetData().vertexTexCoords[0].resize(256);

    gpu.storageBufferAlignment = 4096;

    const uint64_t vertices    = ((uint64_t(UINT32_MAX) - 4095) / sizeof(Vec2) - 1) / 256;

    EXPECT_NE(RenderScene::GetResourceError(gpu, scene, vertices + 1, 3).find("texture coordinates"), std::string::npos);

    EXPECT_TRUE(RenderScene::GetResourceError(gpu, scene, vertices, 3).empty());
}

TEST(RenderCoreSceneInputTest, StoragePayloadValidationIncludesAllocationPadding)
{
    RHIGPUInfo gpu;

    gpu.maxStorageBufferRange  = UINT32_MAX;

    gpu.storageBufferAlignment = 256;

    uint64_t bytes             = 0;

    EXPECT_EQ(ValidateGIStorageBuffer(UINT32_MAX - 255, 1, gpu, bytes), GIResourceStatus::eSuccess);

    EXPECT_EQ(bytes, uint64_t(UINT32_MAX) - 255);

    EXPECT_EQ(ValidateGIStorageBuffer(UINT32_MAX - 254, 1, gpu, bytes), GIResourceStatus::eBufferSize);

    EXPECT_EQ(ValidateGIStorageBuffer(UINT64_MAX, 16, gpu, bytes), GIResourceStatus::eOverflow);

    EXPECT_EQ(ValidateGIStorageBuffer(1, 0, gpu, bytes), GIResourceStatus::eInvalidInput);

    gpu.maxStorageBufferRange = 63;

    EXPECT_EQ(ValidateGIStorageBuffer(4, 16, gpu, bytes), GIResourceStatus::eDescriptorRange);
}

TEST(RenderCoreSceneInputTest, RadianceCacheShrinksToZeroBeforeMemoryPressure)
{
    RHIGPUInfo gpu;
    gpu.maxStorageBufferRange  = UINT32_MAX;
    gpu.storageBufferAlignment = 256;
    RHIGPUMemoryStats memory;
    const Vec3        extent(10);
    const uint32_t    strides[] = {8, 16, 16};
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, extent, 0, strides), 0u);
    memory.budgetAvailable  = true;
    memory.heapCount        = 1;
    memory.heaps[0]         = {uint64_t(8) << 30, uint64_t(4) << 30, uint64_t(8) << 30, true};
    const uint32_t capacity = PlanGIRadianceCache(memory, gpu, extent, 0, strides);
    EXPECT_GT(capacity, 0u);
    EXPECT_EQ(capacity & (capacity - 1u), 0u);
    memory.heaps[0].usageBytes = memory.heaps[0].budgetBytes;
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, extent, uint64_t(capacity) * 40, strides), 0u);
    memory.heaps[0].usageBytes = memory.heaps[0].budgetBytes - memory.heaps[0].budgetBytes / 10 - 4 * 768;
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, extent, 0, strides), 16u);
    memory.heaps[0].usageBytes += 1;
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, extent, 0, strides), 0u);
}

TEST(RenderCoreSceneInputTest, LiveRadianceCacheKeepsItsSizeUntilMemoryPressure)
{
    // A later plan grants less once the frame's other resources exist; the live cache still fits and must not be cleared.
    EXPECT_EQ(ChooseGIRadianceCacheCapacity(2097152u, 524288u, false, false), 2097152u);
    EXPECT_EQ(ChooseGIRadianceCacheCapacity(2097152u, 524288u, false, true), 524288u);
    // Less free headroom than the cache's own size gives up the live size before pressure arrives.
    EXPECT_EQ(ChooseGIRadianceCacheCapacity(2097152u, 262144u, false, false), 262144u);
    EXPECT_EQ(ChooseGIRadianceCacheCapacity(0u, 524288u, false, false), 524288u);
}

TEST(RenderCoreSceneInputTest, WorldRadianceCacheBudgetIncludesPathsFacesAndAlignedRecords)
{
    RHIGPUInfo gpu;
    gpu.maxStorageBufferRange  = UINT32_MAX;
    gpu.storageBufferAlignment = 256;
    RHIGPUMemoryStats memory;
    memory.budgetAvailable          = true;
    memory.heapCount                = 1;
    memory.heaps[0]                 = {uint64_t(8) << 30, 0, uint64_t(8) << 30, true};

    constexpr uint32_t strides[]    = {8, 96, 96, 12};
    constexpr uint64_t fixedBytes   = WorldCacheLightingBytes + 129600u * 64u;
    const uint64_t     alignedFixed = (fixedBytes + 255u) / 256u * 256u;
    const uint64_t     reserve      = memory.heaps[0].budgetBytes - memory.heaps[0].budgetBytes / 10;
    // At 16 cells, the key and state buffers need 256 bytes each and the
    // accumulated and resolved directional buffers need 1536 bytes each.
    memory.heaps[0].usageBytes = reserve - 4 * (alignedFixed + 3584u);
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, Vec3(10), 0, strides, fixedBytes), 16u);
    ++memory.heaps[0].usageBytes;
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, Vec3(10), 0, strides, fixedBytes), 8u);
    memory.heaps[0].usageBytes = reserve - 4 * fixedBytes;
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, Vec3(10), 0, strides, fixedBytes), 0u);
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, Vec3(10), 0, {}, 0), 0u);

    memory.heaps[0].usageBytes = 0;
    const Vec3 extent(1.0f, .55f, .65f);
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, extent, 0, strides, fixedBytes, 600, 6), 1u << 22);
    EXPECT_EQ(PlanGIRadianceCache(memory, gpu, extent, 0, strides, fixedBytes, 600, 8), 1u << 23);

    // At the keep boundary the live world cache and the new directional atlas share one allowance.
    // Charging the atlas against headroom crosses the next lower power of two.
    constexpr uint32_t faceStrides[]  = {8u, 192u, 192u, 12u};
    constexpr uint64_t liveWorldBytes = 847251856ull;
    constexpr uint64_t probeBytes     = 40ull << 20;
    constexpr uint32_t liveCells      = 1u << 21;
    memory.heaps[0].usageBytes        = reserve - (4ull << 20);
    const uint32_t uncredited = PlanGIRadianceCache(memory, gpu, extent, liveWorldBytes, faceStrides, fixedBytes, 600, 6);
    const uint32_t shared =
        PlanGIRadianceCache(memory, gpu, extent, liveWorldBytes + probeBytes, faceStrides, fixedBytes, 600, 6);
    EXPECT_EQ(uncredited, liveCells / 8u);
    EXPECT_EQ(shared, liveCells / 4u);
    EXPECT_EQ(ChooseGIRadianceCacheCapacity(liveCells, shared, false, memory.IsUnderPressure()), liveCells);
}

TEST(RenderCoreSceneInputTest, BindlessCapacityErrorPrecedesBufferErrors)
{
    RHIGPUInfo gpu;

    gpu.bindlessHeapCapacities.Set(RHIBindlessHeapType::eTexture2D, 1);

    sg::Scene scene;

    scene.AddComponent(MakeUnique<sg::Texture>("first"));

    scene.AddComponent(MakeUnique<sg::Texture>("second"));

    EXPECT_NE(RenderScene::GetResourceError(gpu, scene, UINT64_MAX, UINT64_MAX).find("2 textures"), std::string::npos);
}

TEST(RenderCoreBindlessCapacityTest, OptionsRejectEmptyHeapsAndKeepTheEarlierRequest)
{
    RHIDeviceDesc options;

    const RHIBindlessHeapCapacities previous = options.BindlessHeapCapacities();

    RHIBindlessHeapCapacities empty          = previous;

    empty.Set(RHIBindlessHeapType::eTextureCube, 0);

    EXPECT_FALSE(options.SetBindlessHeapCapacities(empty));

    EXPECT_EQ(options.BindlessHeapCapacities().slots, previous.slots);

    RHIBindlessHeapCapacities larger = previous;

    larger.Set(RHIBindlessHeapType::eTexture2D, previous.Get(RHIBindlessHeapType::eTexture2D) + 1);

    EXPECT_TRUE(options.SetBindlessHeapCapacities(larger));

    EXPECT_EQ(options.BindlessHeapCapacities().Get(RHIBindlessHeapType::eTexture2D),
              previous.Get(RHIBindlessHeapType::eTexture2D) + 1);
}

TEST_F(RenderCoreTest, MetricsCountActualTransitionsAndResetOnRebuild)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    RDGMetricsOptions options;

    options.logging.sampleEvery  = 1;

    options.logging.minInterval  = std::chrono::milliseconds(0);

    options.includeTransferNodes = true;

    options.nodeTimings          = true;

    metrics.Configure(options);

    std::vector<RDGMetricsSnapshot> samples;

    metrics.SetSink([&](const RDGMetricsSnapshot& sample) { samples.push_back(sample); });

    TestBuffer* source      = Buffer();

    TestBuffer* destination = Buffer();

    RenderGraph graph(device->GetRDGContext(), "metrics_copy");

    graph.Begin();

    graph.AddTransferPass("first").CopyBuffer(source, destination, {0, 0, 4});

    graph.AddTransferPass("second").CopyBuffer(destination, source, {0, 4, 4});

    graph.End();

    device->ExecuteRenderGraph(graph);

    ASSERT_EQ(samples.size(), 1u);

    const RDGMetricsSnapshot& sample = samples.back();

    EXPECT_EQ(sample.nodeCount, 2u);

    EXPECT_EQ(sample.resources, 2u);

    EXPECT_EQ(sample.importedResources, 2u);

    EXPECT_EQ(sample.dependencyEdges, 1u);

    ASSERT_EQ(graph.GetDependencies().size(), 2u); // Preserve reasons for both allocations.

    EXPECT_NE(graph.GetDependencies()[0].resourceId, graph.GetDependencies()[1].resourceId);

    EXPECT_NE(graph.GetDependencies()[0].reason, graph.GetDependencies()[1].reason);

    EXPECT_EQ(sample.dependencyHazards, 2u);

    ASSERT_EQ(sample.nodes.size(), 2u);

    EXPECT_EQ(sample.nodes[0].name, "first");

    EXPECT_EQ(sample.nodes[1].order, 1u);

    EXPECT_EQ(sample.totals.barrierCalls, rhi->transfer.barrierSources.size());

    EXPECT_EQ(sample.totals.bufferTransitions, rhi->transfer.bufferTransitions.size());

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eMissingBarrier)], 0u);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eOrdering)], 0u);

    EXPECT_GT(sample.nodes[0].recordCPUUs, 0);

    EXPECT_TRUE(sample.nodeTimingsEnabled);

    EXPECT_EQ(RDGMetrics::Format(sample).find("record_cpu_us=disabled"), std::string::npos);

    device->ExecuteRenderGraph(graph);

    EXPECT_EQ(samples.size(), 2u);

    EXPECT_EQ(samples.back().nodes.front().order, 0u);

    options.nodeTimings = false;

    metrics.Configure(options);

    graph.Begin();

    graph.AddTransferPass("rebuilt").CopyBuffer(source, destination, {0, 0, 4});

    graph.End();

    device->ExecuteRenderGraph(graph);

    EXPECT_EQ(samples.size(), 3u);

    EXPECT_EQ(samples.back().nodeCount, 1u);

    EXPECT_EQ(samples.back().dependencyEdges, 0u);

    EXPECT_EQ(samples.back().nodes.front().order, 0u);

    EXPECT_EQ(samples.back().nodes.front().name, "rebuilt");

    EXPECT_FALSE(samples.back().nodeTimingsEnabled);

    EXPECT_NE(RDGMetrics::Format(samples.back()).find("record_cpu_us=disabled"), std::string::npos);

    // Formatting a retained timed sample must not depend on the current collector options.
    EXPECT_TRUE(samples.front().nodeTimingsEnabled);

    EXPECT_EQ(RDGMetrics::Format(samples.front()).find("record_cpu_us=disabled"), std::string::npos);

    device->DestroyBuffer(source);

    device->DestroyBuffer(destination);
}

TEST_F(RenderCoreTest, GPUProfilingRecordsRealGraphReplayAndUnsupportedBackend)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    RDGMetricsOptions options;

    options.logging.sampleEvery  = 1;

    options.logging.minInterval  = std::chrono::milliseconds(0);

    options.includeTransferNodes = true;

    options.gpuTimings           = true;

    metrics.Configure(options);

    metrics.SetSink({});

    HeapVector<RDGMetricsSnapshot> samples;

    metrics.SetGPUSink([&](const RDGMetricsSnapshot& sample) { samples.push_back(sample); });

    TestBuffer* source      = Buffer();

    TestBuffer* destination = Buffer();
    {
        RenderGraph graph(device->GetRDGContext(), "profile_replay");

        ASSERT_TRUE(graph.Begin());

        graph.AddTransferPass("profile_copy").CopyBuffer(source, destination, {0, 0, 4});

        ASSERT_TRUE(graph.End());

        for (uint64_t frame : {41u, 42u})
        {
            metrics.SetFrameIndex(frame);

            ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        }
    }

    EXPECT_TRUE(samples.empty());

    EXPECT_EQ(metrics.GetPendingGPUCaptureCount(), 2u);

    metrics.CollectGPUResults();

    ASSERT_EQ(samples.size(), 2u);

    for (size_t index = 0; index < samples.size(); ++index)
    {
        EXPECT_EQ(samples[index].frameIndex, 41u + index);

        EXPECT_EQ(samples[index].execution, 1u + index);

        EXPECT_EQ(samples[index].graph, "profile_replay");

        ASSERT_EQ(samples[index].nodes.size(), 1u);

        EXPECT_EQ(samples[index].nodes[0].name, "profile_copy");

        EXPECT_EQ(samples[index].nodes[0].gpuStatus, RHIGPUTimingStatus::eUnsupported);

        EXPECT_EQ(samples[index].nodes[0].gpuUs, 0);
    }

    EXPECT_EQ(metrics.GetPendingGPUCaptureCount(), 0u);

    metrics.CollectGPUResults();

    EXPECT_EQ(samples.size(), 2u);

    metrics.SetGPUSink({});

    device->DestroyBuffer(source);

    device->DestroyBuffer(destination);
}

TEST_F(RenderCoreTest, MetricsSummarizeBroadRangesAndKeepDiagnosticDetailsAvailable)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    for (bool includeOptimizations : {false, true})
    {
        RDGMetricsOptions options;

        options.includeTransferNodes       = true;

        options.maxDiagnosticDetails       = 2;

        options.includeOptimizationDetails = includeOptimizations;

        metrics.Configure(options);

        metrics.SetSink({});

        RHITexture* source            = Texture(3);

        RHITexture* destination       = Texture(3);

        TestBuffer* externalBuffer    = Buffer();

        TestBuffer* bufferDestination = Buffer();

        RenderGraph graph(device->GetRDGContext(), "broad_range_details");

        graph.Begin();

        graph.AddTransferPass("clear_source").ClearTexture(source, Color(0.f));

        RHITextureCopyRegion region{};

        region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.size = {8, 8, 1};

        for (uint32_t copy = 0; copy < 4; ++copy)
        {
            graph.AddTransferPass("copy_mip").CopyTexture(source, destination, MakeVecView(&region, 1));
        }

        // This diagnostic occurs after enough broad ranges to fill the detail budget.
        graph.AddTransferPass("external_read").CopyBuffer(externalBuffer, bufferDestination, {0, 0, 64});

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

        EXPECT_GT(sample.issues[size_t(RDGMetricIssue::eBroadTextureRange)], options.maxDiagnosticDetails);

        EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eUnknownImportState)], 1u);

        EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eMissingBarrier)], 0u);

        ASSERT_EQ(sample.diagnostics.size(), includeOptimizations ? 2u : 1u);

        EXPECT_TRUE(std::any_of(sample.diagnostics.begin(), sample.diagnostics.end(), [](const RDGMetricDiagnostic& detail) {
            return detail.issue == RDGMetricIssue::eUnknownImportState && detail.nodeName == "external_read";
        }));

        const std::string report = RDGMetrics::Format(sample);

        EXPECT_NE(report.find("optimization_candidates(broad_texture_range="), std::string::npos);

        EXPECT_NE(report.find("diagnostic=unknown_import_state"), std::string::npos);

        EXPECT_EQ(report.find("diagnostic=broad_texture_range"), std::string::npos);

        EXPECT_EQ(report.find("\n  optimization=broad_texture_range") != std::string::npos, includeOptimizations);

        EXPECT_EQ(sample.omittedDiagnostics > 0, includeOptimizations);

        device->DestroyTexture(source);

        device->DestroyTexture(destination);

        device->DestroyBuffer(externalBuffer);

        device->DestroyBuffer(bufferDestination);
    }
}

TEST_F(RenderCoreTest, MetricsThrottleShortLivedTransferGraphsAndBoundDetails)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    RDGMetricsOptions options;

    options.logging.sampleEvery  = 1;

    options.logging.minInterval  = std::chrono::hours(1);

    options.maxDiagnosticDetails = 0;

    metrics.Configure(options);

    std::vector<RDGMetricsSnapshot> samples;

    metrics.SetSink([&](const RDGMetricsSnapshot& sample) { samples.push_back(sample); });

    TestBuffer* source      = Buffer();

    TestBuffer* destination = Buffer();

    for (uint32_t i = 0; i < 20; ++i)
    {
        RenderGraph graph(device->GetRDGContext(), NameID("upload_" + std::to_string(i)));

        graph.Begin();

        graph.AddTransferPass("copy").CopyBuffer(source, destination, {0, 0, 4});

        graph.End();

        device->ExecuteRenderGraph(graph);
    }

    ASSERT_EQ(samples.size(), 1u);

    EXPECT_TRUE(samples[0].nodes.empty());

    EXPECT_EQ(samples[0].omittedNodes, 1u);

    EXPECT_TRUE(samples[0].diagnostics.empty());

    EXPECT_GT(samples[0].omittedDiagnostics, 0u);

    metrics.RequestCapture(true);

    RenderGraph graph(device->GetRDGContext(), "last_upload");

    graph.Begin();

    graph.AddTransferPass("copy").CopyBuffer(source, destination, {0, 0, 4});

    graph.End();

    device->ExecuteRenderGraph(graph);

    ASSERT_EQ(samples.size(), 2u);

    EXPECT_EQ(samples.back().windowExecutions, 20u);

    EXPECT_EQ(samples.back().windowNodes, 20u);

    // Transfer traffic must not consume the frame stream's first sample.
    CreateTestShaderProgram(device, "metrics_empty");

    graph.Begin();

    RDGComputePassDesc compute{};

    compute.SetShaderProgramName("metrics_empty");

    compute.SetPassTag("compute");

    graph.AddComputePass(std::move(compute));

    graph.End();

    device->ExecuteRenderGraph(graph);

    ASSERT_EQ(samples.size(), 3u);

    EXPECT_FALSE(samples.back().transferOnly);

    ASSERT_EQ(samples.back().nodes.size(), 1u);

    EXPECT_EQ(samples.back().nodes.front().name, "compute");

    device->DestroyBuffer(source);

    device->DestroyBuffer(destination);
}

TEST_F(RenderCoreTest, MetricsCountBarriersInsideTransfersAndMipGeneration)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    RDGMetricsOptions options;

    options.includeTransferNodes = true;

    options.maxNodeDetails       = 1;

    metrics.Configure(options);

    metrics.SetSink({});

    RHITexture* texture = Texture(3);

    RenderGraph graph(device->GetRDGContext(), "metrics_mips");

    graph.Begin();

    graph.AddTransferPass("mips").ClearTexture(texture, {}).GenerateMipmaps(texture);

    graph.AddTransferPass("clear").ClearTexture(texture, {});

    graph.End();

    device->ExecuteRenderGraph(graph);

    const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

    EXPECT_EQ(sample.totals.internalMemoryTransitions, 1u);

    EXPECT_EQ(sample.totals.internalTextureTransitions, 4u);

    EXPECT_EQ(sample.totals.barrierCalls, rhi->graphics.barrierSources.size());

    EXPECT_EQ(sample.totals.textureTransitions + sample.totals.internalTextureTransitions,
              rhi->graphics.textureTransitions.size());

    EXPECT_EQ(sample.totals.internalMemoryTransitions, rhi->graphics.memoryBarriers.size());

    EXPECT_EQ(sample.nodes.size(), 1u);

    EXPECT_EQ(sample.omittedNodes, 1u);

    EXPECT_EQ(sample.nodes.front().internalTextureTransitions, 4u);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, WriterVisibilityReachesLaterReaderUsagesInOneGraph)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    metrics.SetSink({});

    CreateTestShaderProgram(device, "metrics_readers");

    TestBuffer* source  = Buffer();

    TestBuffer* shared  = Buffer();

    TestBuffer* scratch = Buffer();

    RenderGraph graph(device->GetRDGContext(), "reader_visibility");

    graph.Begin();

    graph.AddTransferPass("writer").CopyBuffer(source, shared, {0, 0, 4});

    graph.AddTransferPass("transfer_reader").CopyBuffer(shared, scratch, {0, 0, 4});

    RDGGraphicsPassDesc graphics{};

    graphics.SetShaderProgramName("metrics_readers");

    graphics.SetPassTag("vertex_reader");

    graphics.BindVertexBuffer(shared);

    graph.AddGraphicsPass(std::move(graphics));

    graph.End();

    device->ExecuteRenderGraph(graph);

    const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eMissingBarrier)], 0u) << RDGMetrics::Format(sample);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eStageCoverage)], 0u);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eAccessCoverage)], 0u);

    bool synchronized = false;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHIBufferTransition& barrier : batch.buffers)
        {
            if (barrier.pBuffer == shared && barrier.newUsage == RHIBufferUsage::eVertexBuffer)
            {
                EXPECT_TRUE(barrier.additionalSrcAccess.HasFlag(RHIAccessFlagBits::eTransferWrite));

                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eTransfer));

                EXPECT_EQ(int64_t(batch.destination), int64_t(RHIPipelineStageFlagBits::eVertexInput));

                synchronized = true;
            }
        }
    }

    EXPECT_TRUE(synchronized);

    EXPECT_EQ(sample.nodes.size(), 1u); // Transfer details suppressed; totals still include them.

    EXPECT_EQ(sample.nodeCount, 3u);

    device->DestroyBuffer(source);

    device->DestroyBuffer(shared);

    device->DestroyBuffer(scratch);
}

static void CheckBufferReader(TestRHI* rhi, RenderDevice* device, RHIBuffer* shared, int kind, bool needsBarrier)
{
    rhi->graphics.barrierBatches.clear();

    RenderGraph graph(device->GetRDGContext(), "read_buffer");

    graph.Begin();

    if (kind == 3)
    {
        RDGComputePassDesc desc{};

        desc.SetShaderProgramName("read_compute");

        desc.BindStorageBuffer("buffer", shared);

        graph.AddComputePass(desc);
    }
    else
    {
        RDGGraphicsPassDesc desc{};

        desc.SetShaderProgramName("read_fragment");

        if (kind == 0)
        {
            desc.BindStorageBuffer("buffer", shared);
        }
        else if (kind == 1)
        {
            desc.BindVertexBuffer(shared);
        }
        else
        {
            desc.BindIndexBuffer(shared);
        }

        graph.AddGraphicsPass(desc);
    }

    graph.End();

    device->ExecuteRenderGraph(graph);

    uint32_t barriers = 0;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHIBufferTransition& barrier : batch.buffers)
        {
            if (barrier.pBuffer == shared)
            {
                ++barriers;

                EXPECT_TRUE(barrier.additionalSrcAccess.HasFlag(RHIAccessFlagBits::eTransferWrite));

                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eTransfer));

                EXPECT_EQ(int64_t(batch.destination), int64_t(kind == 3   ? RHIPipelineStageFlagBits::eComputeShader
                                                              : kind == 0 ? RHIPipelineStageFlagBits::eFragmentShader
                                                                          : RHIPipelineStageFlagBits::eVertexInput));

                EXPECT_EQ(barrier.newUsage, kind == 1   ? RHIBufferUsage::eVertexBuffer
                                            : kind == 2 ? RHIBufferUsage::eIndexBuffer
                                                        : RHIBufferUsage::eStorageBuffer);
            }
        }
    }

    EXPECT_EQ(barriers != 0, needsBarrier) << "reader kind=" << kind;
}

TEST_F(RenderCoreTest, BufferVisibilityPersistsAndNewWritesResetCoverageWithoutMetrics)
{
    RDGMetricsOptions options = device->GetRDGMetrics().GetOptions();

    options.logging.enabled   = false;

    device->GetRDGMetrics().Configure(options);

    ShaderProgram* fragment = CreateTestShaderProgram(device, "read_fragment");

    ShaderProgram* compute  = CreateTestShaderProgram(device, "read_compute");

    static_cast<TestShader*>(fragment->GetShader())->SetDescriptorReadOnly("buffer");

    static_cast<TestShader*>(fragment->GetShader())->SetDescriptorStages("buffer", RHIShaderStageFlagBits::eFragment);

    static_cast<TestShader*>(compute->GetShader())->SetDescriptorReadOnly("buffer");

    static_cast<TestShader*>(compute->GetShader())->SetDescriptorStages("buffer", RHIShaderStageFlagBits::eCompute);

    TestBuffer* source = Buffer();

    TestBuffer* shared = Buffer();

    RenderGraph upload(device->GetRDGContext(), "write_buffer");

    upload.Begin();

    upload.AddTransferPass("write").CopyBuffer(source, shared, {0, 0, 4});

    upload.End();

    device->ExecuteRenderGraph(upload);

    CheckBufferReader(rhi, device, shared, 0, true); // Fragment storage read.

    CheckBufferReader(rhi, device, shared, 1, true); // A new access and stage.

    CheckBufferReader(rhi, device, shared, 2,
                      true); // Index read needs its own access scope at the same vertex-input stage.

    CheckBufferReader(rhi, device, shared, 3,
                      true); // Shader reads were only visible to fragment, not compute.

    for (int kind = 0; kind < 4; ++kind)
    {
        CheckBufferReader(rhi, device, shared, kind, false);
    }

    // Re-executing a compiled graph must refresh barriers against all intervening readers.
    rhi->graphics.barrierBatches.clear();

    const uint64_t transferSerial = rhi->submitted[2];

    device->ExecuteRenderGraph(upload);

    EXPECT_EQ(rhi->submitted[2], transferSerial);

    bool orderedReaders = false;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHIBufferTransition& barrier : batch.buffers)
        {
            if (barrier.pBuffer == shared && barrier.newUsage == RHIBufferUsage::eTransferDst)
            {
                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eVertexInput));

                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eFragmentShader));

                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eComputeShader));

                orderedReaders = true;
            }
        }
    }

    EXPECT_TRUE(orderedReaders);

    CheckBufferReader(rhi, device, shared, 3, true);

    CheckBufferReader(rhi, device, shared, 3, false);

    CheckBufferReader(rhi, device, shared, 0, true);

    device->DestroyBuffer(source);

    device->DestroyBuffer(shared);
}

static void CheckTextureReader(TestRHI*          rhi,
                               RenderDevice*     device,
                               const RDGMetrics& metrics,
                               RHITexture*       texture,
                               bool              isCompute,
                               bool              needsBarrier,
                               RHITextureUsage   oldUsage)
{
    rhi->graphics.barrierBatches.clear();

    RenderGraph graph(device->GetRDGContext(), "sample_image");

    graph.Begin();

    if (isCompute)
    {
        RDGComputePassDesc desc{};

        desc.SetShaderProgramName("texture_compute");

        desc.BindSampledTexture("texture", nullptr, texture->GetDefaultView());

        graph.AddComputePass(desc);
    }
    else
    {
        RDGGraphicsPassDesc desc{};

        desc.SetShaderProgramName("texture_fragment");

        desc.BindSampledTexture("texture", nullptr, texture->GetDefaultView());

        graph.AddGraphicsPass(desc);
    }

    graph.End();

    device->ExecuteRenderGraph(graph);

    uint32_t count = 0;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHITextureTransition& barrier : batch.textures)
        {
            if (barrier.pTexture == texture)
            {
                ++count;

                EXPECT_EQ(barrier.oldUsage, oldUsage);

                EXPECT_EQ(barrier.newUsage, RHITextureUsage::eSampled);

                EXPECT_TRUE(barrier.additionalSrcAccess.HasFlag(RHIAccessFlagBits::eTransferWrite));

                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eTransfer));

                EXPECT_EQ(int64_t(batch.destination), int64_t(isCompute ? RHIPipelineStageFlagBits::eComputeShader
                                                                        : RHIPipelineStageFlagBits::eFragmentShader));
            }
        }
    }

    EXPECT_EQ(count, needsBarrier ? 1u : 0u);

    const RDGMetricsSnapshot& report = metrics.GetLastSnapshot();

    for (RDGMetricIssue issue : {RDGMetricIssue::eMissingBarrier, RDGMetricIssue::eStageCoverage,
                                 RDGMetricIssue::eAccessCoverage, RDGMetricIssue::eLayoutMismatch})
    {
        EXPECT_EQ(report.issues[size_t(issue)], 0u) << RDGMetrics::Format(report);
    }
}

TEST_F(RenderCoreTest, TextureVisibilityPreservesCurrentLayoutAcrossGraphs)
{
    RDGMetrics& metrics         = device->GetRDGMetrics();

    RDGMetricsOptions options   = metrics.GetOptions();

    options.logging.sampleEvery = 1;

    options.logging.minInterval = std::chrono::milliseconds(0);

    metrics.Configure(options);

    metrics.SetSink({});

    ShaderProgram* fragment = CreateTestShaderProgram(device, "texture_fragment");

    ShaderProgram* compute  = CreateTestShaderProgram(device, "texture_compute");

    static_cast<TestShader*>(fragment->GetShader())->SetDescriptorStages("texture", RHIShaderStageFlagBits::eFragment);

    static_cast<TestShader*>(compute->GetShader())->SetDescriptorStages("texture", RHIShaderStageFlagBits::eCompute);

    RHITexture* texture = Texture();

    RHITexture* copy    = Texture();

    RenderGraph clear(device->GetRDGContext(), "clear_image");

    clear.Begin();

    clear.AddTransferPass("write").ClearTexture(texture, {});

    clear.End();

    device->ExecuteRenderGraph(clear);

    CheckTextureReader(rhi, device, metrics, texture, false, true, RHITextureUsage::eTransferDst);

    CheckTextureReader(rhi, device, metrics, texture, true, true, RHITextureUsage::eSampled);

    CheckTextureReader(rhi, device, metrics, texture, true, false, RHITextureUsage::eSampled);

    CheckTextureReader(rhi, device, metrics, texture, false, false, RHITextureUsage::eSampled);

    RenderGraph transfer(device->GetRDGContext(), "read_image");

    transfer.Begin();

    RHITextureCopyRegion region{};

    region.size = {1, 1, 1};

    region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    transfer.AddTransferPass("copy").CopyTexture(texture, copy, MakeVecView(&region, 1));

    transfer.End();

    device->ExecuteRenderGraph(transfer);

    CheckTextureReader(rhi, device, metrics, texture, false, true, RHITextureUsage::eTransferSrc);

    // A layout change invalidates the previous layout's compute visibility.
    CheckTextureReader(rhi, device, metrics, texture, true, true, RHITextureUsage::eSampled);

    CheckTextureReader(rhi, device, metrics, texture, true, false, RHITextureUsage::eSampled);

    device->ExecuteRenderGraph(clear);

    CheckTextureReader(rhi, device, metrics, texture, true, true, RHITextureUsage::eTransferDst);

    CheckTextureReader(rhi, device, metrics, texture, false, true, RHITextureUsage::eSampled);

    device->DestroyTexture(texture);

    device->DestroyTexture(copy);
}

TEST_F(RenderCoreTest, MetricsDoNotAssignDepthStagesToGeometryAndSampledBindings)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    metrics.SetSink({});

    ShaderProgram* program = CreateTestShaderProgram(device, "metric_stages");

    static_cast<TestShader*>(program->GetShader())->SetDescriptorStages("texture", RHIShaderStageFlagBits::eFragment);

    ShaderProgram* geometry = CreateTestShaderProgram(device, "metric_stages_geometry");

    static_cast<TestShader*>(geometry->GetShader())->EnableGeometryStage();

    static_cast<TestShader*>(geometry->GetShader())->SetDescriptorStages("texture", RHIShaderStageFlagBits::eFragment);

    TestBuffer* source  = Buffer();

    TestBuffer* vertex  = Buffer();

    TestBuffer* index   = Buffer();

    RHITexture* texture = Texture();

    RHITextureCreateInfo depthInfo{};

    depthInfo.format = DataFormat::eD32SFloat;

    depthInfo.width = depthInfo.height = 8;

    RHITexture* depth                  = rhi->CreateTexture(depthInfo);

    RenderGraph graph(device->GetRDGContext(), "mixed_stage_readers");

    graph.Begin();

    graph.AddTransferPass("vertices").CopyBuffer(source, vertex, {0, 0, 4});

    graph.AddTransferPass("indices").CopyBuffer(source, index, {0, 0, 4});

    graph.AddTransferPass("texture").ClearTexture(texture, {});

    RDGGraphicsPassDesc reader{};

    reader.SetShaderProgramName("metric_stages");

    reader.SetPassTag("without_depth");

    reader.BindVertexBuffer(vertex);

    reader.BindIndexBuffer(index);

    reader.BindSampledTexture("texture", nullptr, texture->GetDefaultView());

    graph.AddGraphicsPass(reader);

    reader.SetPassTag("with_depth");

    reader.SetShaderProgramName("metric_stages_geometry");

    reader.AddDepthStencilOutput(depth);

    graph.AddGraphicsPass(reader);

    graph.End();

    device->ExecuteRenderGraph(graph);

    const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eMissingBarrier)], 0u) << RDGMetrics::Format(sample);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eStageCoverage)], 0u);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eAccessCoverage)], 0u);

    device->DestroyBuffer(source);

    device->DestroyBuffer(vertex);

    device->DestroyBuffer(index);

    device->DestroyTexture(texture);

    device->DestroyTexture(depth);
}

TEST_F(RenderCoreTest, MetricsDoNotAssignIndirectStagesToComputeTextures)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    metrics.SetSink({});

    ShaderProgram* program = CreateTestShaderProgram(device, "metric_indirect");

    static_cast<TestShader*>(program->GetShader())->SetDescriptorStages("texture", RHIShaderStageFlagBits::eCompute);

    RHITexture* texture  = Texture();

    TestBuffer* source   = Buffer();

    TestBuffer* indirect = Buffer();

    RenderGraph graph(device->GetRDGContext(), "indirect_readers");

    graph.Begin();

    graph.AddTransferPass("arguments").CopyBuffer(source, indirect, {0, 0, 12});

    graph.AddTransferPass("texture").ClearTexture(texture, {});

    RDGComputePassDesc reader{};

    reader.SetShaderProgramName("metric_indirect");

    reader.SetPassTag("direct");

    reader.BindSampledTexture("texture", nullptr, texture->GetDefaultView());

    graph.AddComputePass(reader).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });

    reader.SetPassTag("indirect");

    reader.UseIndirectBuffer(indirect);

    graph.AddComputePass(reader).RecordPassCommands(
        [indirect](RDGPassCmdEncoder& encoder) { encoder.DispatchIndirect(indirect, 0); });

    graph.End();

    device->ExecuteRenderGraph(graph);

    const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eMissingBarrier)], 0u) << RDGMetrics::Format(sample);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eStageCoverage)], 0u);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eAccessCoverage)], 0u);

    device->DestroyTexture(texture);

    device->DestroyBuffer(source);

    device->DestroyBuffer(indirect);
}

TEST_F(RenderCoreTest, MetricsRetainUnsampledUploadsAndReadersAcrossGraphs)
{
    RDGMetrics& metrics         = device->GetRDGMetrics();

    RDGMetricsOptions options   = metrics.GetOptions();

    options.logging.sampleEvery = 1;

    options.logging.minInterval = std::chrono::hours(1);

    metrics.Configure(options);

    std::vector<RDGMetricsSnapshot> samples;

    metrics.SetSink([&](const RDGMetricsSnapshot& sample) { samples.push_back(sample); });

    CreateTestShaderProgram(device, "metric_cross_graph");

    TestBuffer* source  = Buffer();

    TestBuffer* shared  = Buffer();

    TestBuffer* scratch = Buffer();

    // Consume the transfer stream's first report before uploading the resource under test.
    RenderGraph prime(device->GetRDGContext(), "prime");

    prime.Begin();

    prime.AddTransferPass("prime").CopyBuffer(source, scratch, {0, 0, 4});

    prime.End();

    device->ExecuteRenderGraph(prime);

    ASSERT_EQ(samples.size(), 1u);

    const std::array<uint8_t, 4> bytes{1, 2, 3, 4};

    device->UpdateBuffer(shared, bytes.size(), bytes.data());

    RenderGraph transferReader(device->GetRDGContext(), "unsampled_reader");

    transferReader.Begin();

    transferReader.AddTransferPass("transfer_reader").CopyBuffer(shared, scratch, {0, 0, 4});

    transferReader.End();

    // Flushes the upload through a separate, unsampled transfer graph before this reader.
    device->ExecuteRenderGraph(transferReader);

    EXPECT_EQ(samples.size(), 1u);

    EXPECT_EQ(metrics.GetLastSnapshot().graph, "prime");

    RenderGraph graphics(device->GetRDGContext(), "captured_reader");

    graphics.Begin();

    RDGGraphicsPassDesc reader{};

    reader.SetShaderProgramName("metric_cross_graph");

    reader.SetPassTag("vertex_reader");

    reader.BindVertexBuffer(shared);

    graphics.AddGraphicsPass(reader);

    graphics.End();

    device->ExecuteRenderGraph(graphics);

    ASSERT_EQ(samples.size(), 2u);

    const RDGMetricsSnapshot& sample = samples.back();

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eMissingBarrier)], 0u) << RDGMetrics::Format(sample);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eStageCoverage)], 0u);

    EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eAccessCoverage)], 0u);

    bool synchronized = false;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHIBufferTransition& barrier : batch.buffers)
        {
            if (barrier.pBuffer == shared && barrier.newUsage == RHIBufferUsage::eVertexBuffer)
            {
                EXPECT_TRUE(barrier.additionalSrcAccess.HasFlag(RHIAccessFlagBits::eTransferWrite));

                EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eTransfer));

                EXPECT_TRUE(batch.destination.HasFlag(RHIPipelineStageFlagBits::eVertexInput));

                synchronized = true;
            }
        }
    }

    EXPECT_TRUE(synchronized);

    device->DestroyBuffer(source);

    device->DestroyBuffer(shared);

    device->DestroyBuffer(scratch);
}

TEST_F(RenderCoreTest, MetricsDiscardHistoryForExternalUpdatesAndInvalidation)
{
    CreateTestShaderProgram(device, "metric_external");

    RDGExecutor executor(&device->GetRDGContext());

    RDGMetrics& metrics         = executor.GetMetrics();

    RDGMetricsOptions options   = metrics.GetOptions();

    options.logging.sampleEvery = 1;

    options.logging.minInterval = std::chrono::milliseconds(0);

    metrics.Configure(options);

    metrics.SetSink({});

    RHICommandList commands;

    TestBuffer* shared            = Buffer();

    ResourceStateTracker& tracker = executor.GetResourceStateTracker();

    RenderGraph graph(device->GetRDGContext(), "external_reader");

    graph.Begin();

    RDGGraphicsPassDesc reader{};

    reader.SetShaderProgramName("metric_external");

    reader.BindVertexBuffer(shared);

    graph.AddGraphicsPass(reader);

    graph.End();

    for (int write = 0; write < 2; ++write)
    {
        tracker.UpdateBufferState(shared, RHIAccessMode::eReadWrite,
                                  RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
                                  RHIFlags<RHIPipelineStageFlagBits>(RHIPipelineStageFlagBits::eTransfer));

        executor.Execute(&graph, &commands);

        commands.Reset();

        const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

        EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eMissingBarrier)], 0u);

        EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eStageCoverage)], 0u);

        EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eAccessCoverage)], 0u);
    }

    tracker.RemoveResourceState(shared->GetStableId(), true);

    executor.Execute(&graph, &commands);

    commands.Reset();

    EXPECT_EQ(metrics.GetLastSnapshot().issues[size_t(RDGMetricIssue::eUnknownImportState)], 1u);

    device->DestroyBuffer(shared);
}

TEST_F(RenderCoreTest, MetricsResetHistoryAcrossValidationDisablement)
{
    CreateTestShaderProgram(device, "metric_disabled_gap");

    RDGMetrics& metrics = device->GetRDGMetrics();

    metrics.SetSink({});

    TestBuffer* source  = Buffer();

    TestBuffer* shared  = Buffer();

    TestBuffer* scratch = Buffer();

    RenderGraph first(device->GetRDGContext(), "old_transfer_visibility");

    first.Begin();

    first.AddTransferPass("write").CopyBuffer(source, shared, {0, 0, 4});

    first.AddTransferPass("read").CopyBuffer(shared, scratch, {0, 0, 4});

    first.End();

    device->ExecuteRenderGraph(first);

    RDGMetricsOptions options = metrics.GetOptions();

    options.validate          = false;

    metrics.Configure(options);

    RenderGraph replacement(device->GetRDGContext(), "unobserved_replacement");

    replacement.Begin();

    replacement.AddTransferPass("new_write").CopyBuffer(source, shared, {0, 0, 4});

    RDGGraphicsPassDesc reader{};

    reader.SetShaderProgramName("metric_disabled_gap");

    reader.BindVertexBuffer(shared);

    replacement.AddGraphicsPass(reader);

    replacement.End();

    device->ExecuteRenderGraph(replacement);

    EXPECT_FALSE(metrics.GetLastSnapshot().validated);

    options.validate = true;

    metrics.Configure(options);

    RenderGraph last(device->GetRDGContext(), "new_vertex_visibility");

    last.Begin();

    last.AddGraphicsPass(reader);

    last.End();

    device->ExecuteRenderGraph(last);

    EXPECT_TRUE(metrics.GetLastSnapshot().validated);

    EXPECT_EQ(metrics.GetLastSnapshot().issues[size_t(RDGMetricIssue::eMissingBarrier)], 0u);

    device->DestroyBuffer(source);

    device->DestroyBuffer(shared);

    device->DestroyBuffer(scratch);
}

TEST_F(RenderCoreTest, DisabledMetricsLeaveExecutionAndLastSampleUntouched)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    RDGMetricsOptions options;

    options.logging.enabled = false;

    metrics.Configure(options);

    uint32_t callbacks = 0;

    metrics.SetSink([&](const RDGMetricsSnapshot&) { ++callbacks; });

    metrics.RequestCapture(true);

    TestBuffer* source      = Buffer();

    TestBuffer* destination = Buffer();

    source->bytes[0]        = 42;

    RenderGraph graph(device->GetRDGContext(), "disabled_metrics");

    graph.Begin();

    graph.AddTransferPass("copy").CopyBuffer(source, destination, {0, 0, 4});

    graph.End();

    device->ExecuteRenderGraph(graph);

    EXPECT_EQ(destination->bytes[0], 42);

    EXPECT_EQ(callbacks, 0u);

    EXPECT_EQ(metrics.GetLastSnapshot().execution, 0u);

    device->DestroyBuffer(source);

    device->DestroyBuffer(destination);
}
