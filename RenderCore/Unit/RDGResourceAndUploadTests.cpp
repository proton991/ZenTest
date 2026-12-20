#include "RenderCoreUnitFixture.h"

TEST_F(RenderCoreTest, ResourceValuesKeepVersionsImmutableAndShareAllocationMetadata)
{
    TestBuffer* source = Buffer();

    std::fill(source->bytes.begin(), source->bytes.end(), uint8_t(91));

    RenderGraph graph(device->GetRDGContext(), "resource_values");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer input         = resources->ImportHostWrittenBuffer(source);

    EXPECT_EQ(input, resources->ImportBuffer(source));

    EXPECT_EQ(DescribeResource(resources, input).lifeCycle, RDGResourceLifeCycle::eImported);

    EXPECT_EQ(DescribeResource(resources, input).physicalStableId, source->GetStableId());

    const RDGBuffer initialBuffer   = resources->InitialVersion(resources->CreateBuffer(LogicalBuffer()));

    const RDGBuffer firstBuffer     = resources->CreateVersion(initialBuffer);

    const RDGResource savedBuffer   = firstBuffer;

    const RDGBuffer lastBuffer      = resources->CreateVersion(firstBuffer);

    const RDGTexture initialTexture = resources->InitialVersion(resources->CreateTexture(LogicalTexture()));

    const RDGTexture firstTexture   = resources->CreateVersion(initialTexture);

    const RDGTexture savedTexture   = firstTexture;

    const RDGTexture lastTexture    = resources->CreateVersion(firstTexture);

    EXPECT_EQ(DescribeResource(resources, initialBuffer).version, 0);

    EXPECT_EQ(DescribeResource(resources, savedBuffer).version, 1);

    EXPECT_EQ(DescribeResource(resources, lastBuffer).version, 2);

    EXPECT_EQ(DescribeResource(resources, initialTexture).version, 0);

    EXPECT_EQ(DescribeResource(resources, savedTexture).version, 1);

    EXPECT_EQ(DescribeResource(resources, lastTexture).version, 2);

    const RDGResourceInfo before = DescribeResource(resources, savedBuffer);

    EXPECT_EQ(before.physicalStableId, 0u);

    EXPECT_EQ(before.lifeCycle, RDGResourceLifeCycle::eTransient);

    RDGBufferDesc oldBufferDesc;

    RDGTextureDesc oldTextureDesc;

    ASSERT_TRUE(resources->GetBufferDesc(firstBuffer, oldBufferDesc));

    ASSERT_TRUE(resources->GetTextureDesc(firstTexture, oldTextureDesc));

    graph.AddTransferPass("first_buffer").CopyBuffer(input, firstBuffer, {0, 0, 64});

    graph.AddTransferPass("last_buffer").CopyBuffer(input, lastBuffer, {0, 0, 64});

    graph.AddTransferPass("first_texture").ClearTexture(firstTexture, Color(0.f));

    graph.AddTransferPass("last_texture").ClearTexture(lastTexture, Color(1.f));

    RDGExtractedBuffer bufferOutput   = resources->QueueBufferExtraction(lastBuffer);

    RDGExtractedTexture textureOutput = resources->QueueTextureExtraction(lastTexture);

    RDGBufferDesc currentBufferDesc;

    RDGTextureDesc currentTextureDesc;

    ASSERT_TRUE(resources->GetBufferDesc(firstBuffer, currentBufferDesc));

    ASSERT_TRUE(resources->GetTextureDesc(lastTexture, currentTextureDesc));

    EXPECT_FALSE(oldBufferDesc.usageFlags.HasFlag(RHIBufferUsageFlagBits::eTransferDstBuffer));

    EXPECT_TRUE(currentBufferDesc.usageFlags.HasFlag(RHIBufferUsageFlagBits::eTransferDstBuffer));

    EXPECT_FALSE(oldTextureDesc.usageFlags.HasFlag(RHITextureUsageFlagBits::eTransferDst));

    EXPECT_TRUE(currentTextureDesc.usageFlags.HasFlag(RHITextureUsageFlagBits::eTransferDst));

    EXPECT_EQ(DescribeResource(resources, savedBuffer).lifeCycle, RDGResourceLifeCycle::ePersistent);

    ASSERT_TRUE(graph.End());

    for (uint32_t replay = 0; replay < 2; ++replay)
    {
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ASSERT_TRUE(bufferOutput);

        ASSERT_TRUE(textureOutput);

        EXPECT_EQ(static_cast<TestBuffer*>(bufferOutput.Get())->bytes, source->bytes);

        for (const RDGResource value : {RDGResource(initialBuffer), savedBuffer, RDGResource(lastBuffer)})
        {
            EXPECT_EQ(DescribeResource(resources, value).physicalStableId, bufferOutput.Get()->GetStableId());

            EXPECT_EQ(DescribeResource(resources, value).type, RDGResourceType::eBuffer);
        }

        for (const RDGTexture value : {initialTexture, savedTexture, lastTexture})
        {
            EXPECT_EQ(DescribeResource(resources, value).physicalStableId, textureOutput.Get()->GetStableId());

            EXPECT_EQ(DescribeResource(resources, value).type, RDGResourceType::eTexture);
        }

        EXPECT_EQ(DescribeResource(resources, savedBuffer).version, 1);

        EXPECT_EQ(DescribeResource(resources, savedTexture).version, 1);

        EXPECT_TRUE(graph.GetWarnings().empty());
    }

    // Returned descriptions remain snapshots; editing one cannot modify the graph's allocation.
    currentBufferDesc.size             = 1;

    currentTextureDesc.texFormat.width = 1;

    ASSERT_TRUE(resources->GetBufferDesc(lastBuffer, currentBufferDesc));

    ASSERT_TRUE(resources->GetTextureDesc(savedTexture, currentTextureDesc));

    EXPECT_EQ(currentBufferDesc.size, 64u);

    EXPECT_EQ(currentTextureDesc.texFormat.width, 8u);

    EXPECT_EQ(before.physicalStableId, 0u);

    EXPECT_EQ(before.lifeCycle, RDGResourceLifeCycle::eTransient);

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, ResourceQueriesRejectReusedBuildSlotsWithoutChangingOutput)
{
    RenderGraph graph(device->GetRDGContext(), "reused_resource_storage");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGTexture staleTexture = resources->CreateVersion(resources->CreateTexture(LogicalTexture()));

    const RDGBuffer staleBuffer   = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

    const RDGResource staleValue  = staleBuffer;

    RDGTextureDesc textureDesc    = LogicalTexture();

    textureDesc.name              = "replacement_texture";

    textureDesc.texFormat.width   = 16;

    RDGBufferDesc bufferDesc      = LogicalBuffer();

    bufferDesc.name               = "replacement_buffer";

    bufferDesc.size               = 128;

    for (uint32_t build = 0; build < 4; ++build)
    {
        // Reset reuses the arena and first allocation/version slots in the same manager.
        ASSERT_TRUE(graph.Reset());

        ASSERT_TRUE(graph.Begin());

        const RDGTexture currentTexture = resources->CreateVersion(resources->CreateTexture(textureDesc));

        const RDGBuffer currentBuffer   = resources->CreateVersion(resources->CreateBuffer(bufferDesc));

        EXPECT_NE(staleTexture, currentTexture);

        EXPECT_NE(staleBuffer, currentBuffer);

        ASSERT_TRUE(resources->IsValid(currentTexture));

        ASSERT_TRUE(resources->IsValid(currentBuffer));

        RDGResourceInfo info = DescribeResource(resources, currentBuffer);

        EXPECT_FALSE(resources->GetResourceInfo(staleValue, info));

        EXPECT_EQ(info.name, bufferDesc.name);

        EXPECT_EQ(info.version, 1);

        EXPECT_FALSE(resources->GetTextureDesc(staleTexture, textureDesc));

        EXPECT_EQ(textureDesc.name, NameID("replacement_texture"));

        EXPECT_EQ(textureDesc.texFormat.width, 16u);

        EXPECT_FALSE(resources->GetBufferDesc(staleBuffer, bufferDesc));

        EXPECT_EQ(bufferDesc.name, NameID("replacement_buffer"));

        EXPECT_EQ(bufferDesc.size, 128u);

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

        EXPECT_EQ(DescribeResource(resources, currentTexture).name, textureDesc.name);

        EXPECT_EQ(DescribeResource(resources, currentBuffer).name, bufferDesc.name);

        EXPECT_FALSE(graph.End());

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));
    }

    EXPECT_EQ(rhi->textureCreations, 0u);

    EXPECT_EQ(rhi->finalizedLists, 0u);
}

TEST_F(RenderCoreTest, LogicalBuffersBindCopyAndExtractWithoutExposingPhysicalAllocation)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* source = Buffer();

    std::fill(source->bytes.begin(), source->bytes.end(), uint8_t(42));

    RenderGraph graph(device->GetRDGContext(), "logical_buffers");

    graph.Begin();

    RDGResourceManager* resources = graph.GetResourceManager();

    RDGBuffer input               = resources->ImportHostWrittenBuffer(source);

    RDGBuffer scratch             = resources->CreateBuffer(LogicalBuffer());

    EXPECT_EQ(DescribeResource(resources, scratch).physicalStableId, 0u);

    graph.AddTransferPass("initialize").CopyBuffer(input, scratch, {0, 0, 64});

    RDGComputePassDesc read = IntentPass();

    read.BindStorageBuffer("read_buffer", scratch, RDGContentGuarantee::eNone);

    read.BindUniformBuffer("value", scratch);

    graph.AddComputePass(read).RecordPassCommands([](RDGPassCmdEncoder& e) { e.Dispatch(1, 1, 1); });

    RDGExtractedBuffer output = resources->QueueBufferExtraction(scratch);

    ASSERT_TRUE(graph.End());

    RDGExecutor executor(&device->GetRDGContext());

    ASSERT_TRUE(executor.Prepare(&graph));

    EXPECT_FALSE(output); // Prepare does not publish ownership.

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    ASSERT_TRUE(output);

    EXPECT_EQ(static_cast<TestBuffer*>(output.Get())->bytes[63], 42);

    EXPECT_TRUE(output.Get()->GetUsageFlags().HasFlag(RHIBufferUsageFlagBits::eUniformBuffer));

    const uint64_t id   = output.Get()->GetStableId();

    const uint32_t refs = output.Get()->GetRefCount();

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(output.Get()->GetStableId(), id);

    EXPECT_GT(output.Get()->GetRefCount(), refs); // Both in-flight batches retain their resources.

    graph.Reset();

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(id));

    EXPECT_EQ(output.Get()->GetRefCount(), 1u);

    RDGExtractedBuffer moved = std::move(output);

    EXPECT_FALSE(output);

    EXPECT_EQ(moved.Get()->GetStableId(), id);

    moved.Reset();

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(id));

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, TransientStorageRequiresInitializationAndFullWriteIsExplicit)
{
    CreateTestShaderProgram(device, "intent");

    for (const bool readsPredecessor : {false, true})
    {
        for (RDGContentGuarantee const contents :
             {RDGContentGuarantee::eNone, RDGContentGuarantee::eDiscard, RDGContentGuarantee::eFullWrite})
        {
            RenderGraph graph(device->GetRDGContext(), "storage_initialization");

            graph.Begin();

            RDGBuffer buffer         = graph.GetResourceManager()->CreateBuffer(LogicalBuffer());

            RDGComputePassDesc write = IntentPass("write");

            write.BindStorageBuffer(readsPredecessor ? "buffer" : "write_buffer", buffer, contents);

            graph.AddComputePass(write);

            RDGComputePassDesc read = IntentPass("read");

            read.BindStorageBuffer("read_buffer", buffer);

            graph.AddComputePass(read);

            ASSERT_TRUE(graph.End());

            const bool success = device->ExecuteRenderGraph(graph);

            EXPECT_EQ(success, !readsPredecessor && contents == RDGContentGuarantee::eFullWrite);

            if (!success)
            {
                EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
            }
        }
    }

    RenderGraph simultaneous(device->GetRDGContext(), "simultaneous_bindings");

    simultaneous.Begin();

    RDGBuffer buffer        = simultaneous.GetResourceManager()->CreateBuffer(LogicalBuffer());

    RDGComputePassDesc desc = IntentPass();

    desc.BindStorageBuffer("write_buffer", buffer, RDGContentGuarantee::eFullWrite);

    desc.BindUniformBuffer("value", buffer);

    simultaneous.AddComputePass(desc);

    ASSERT_TRUE(simultaneous.End());

    EXPECT_FALSE(device->ExecuteRenderGraph(simultaneous));

    EXPECT_EQ(simultaneous.GetResult().code, RDGErrorCode::eUninitialized);
}

TEST_F(RenderCoreTest, LogicalAttachmentsValidateLoadStoreAndPartialClearContents)
{
    CreateTestShaderProgram(device, "intent");

    for (int scenario = 0; scenario < 5; ++scenario)
    {
        RenderGraph graph(device->GetRDGContext(), "attachment_contents");

        graph.Begin();

        RDGTexture texture = graph.GetResourceManager()->CreateTexture(LogicalTexture());

        RDGGraphicsPassDesc draw;

        draw.SetShaderProgramName("intent");

        draw.SetRenderArea(0, 0, scenario == 3 ? 4 : 8, 8);

        draw.AddColorOutput(texture,
                            scenario == 0   ? RHIRenderTargetLoadOp::eLoad
                            : scenario == 4 ? RHIRenderTargetLoadOp::eNone
                                            : RHIRenderTargetLoadOp::eClear,
                            scenario == 2 ? RHIRenderTargetStoreOp::eNone : RHIRenderTargetStoreOp::eStore, scenario == 4);

        graph.AddGraphicsPass(draw);

        RDGComputePassDesc read = IntentPass("sample");

        read.BindSampledTexture("texture", nullptr, texture);

        graph.AddComputePass(read);

        ASSERT_TRUE(graph.End());

        const uint32_t allocations = rhi->textureCreations;

        EXPECT_EQ(device->ExecuteRenderGraph(graph), scenario == 1 || scenario == 4);

        if (scenario == 0 || scenario == 2 || scenario == 3)
        {
            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);

            EXPECT_EQ(rhi->textureCreations, allocations);
        }
    }
}

TEST_F(RenderCoreTest, PartialAttachmentClearPreservesPreviouslyDefinedContents)
{
    CreateTestShaderProgram(device, "intent");

    for (bool depth : {false, true})
    {
        for (RHIRenderTargetLoadOp load : {RHIRenderTargetLoadOp::eClear, RHIRenderTargetLoadOp::eNone})
        {
            RenderGraph graph(device->GetRDGContext(), "partial_clear_after_initialization");

            graph.Begin();

            RDGTextureDesc desc = LogicalTexture();

            if (depth)
            {
                desc.texFormat.format = DataFormat::eD32SFloat;
            }

            RDGTexture texture = graph.GetResourceManager()->CreateTexture(desc);

            for (bool partial : {false, true})
            {
                RDGGraphicsPassDesc pass;

                pass.SetShaderProgramName("intent");

                pass.SetRenderArea(0, 0, partial ? 4 : 8, 8);

                if (depth)
                {
                    pass.AddDepthStencilOutput(texture, partial ? load : RHIRenderTargetLoadOp::eClear);
                }
                else
                {
                    pass.AddColorOutput(texture, partial ? load : RHIRenderTargetLoadOp::eClear);
                }

                graph.AddGraphicsPass(pass);
            }

            RDGComputePassDesc sample = IntentPass();

            sample.BindSampledTexture("texture", nullptr, texture);

            graph.AddComputePass(sample);

            ASSERT_TRUE(graph.End());

            EXPECT_EQ(device->ExecuteRenderGraph(graph), load == RHIRenderTargetLoadOp::eClear);

            if (load == RHIRenderTargetLoadOp::eNone)
            {
                EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
            }
        }
    }
}

TEST_F(RenderCoreTest, UnknownContentWarningsSurviveRebuildWithoutRepeatingLogs)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* buffer = Buffer();

    std::ostringstream output;

    // spdlog's public logger/sink APIs require std::shared_ptr.
    std::shared_ptr<spdlog::logger> logger =
        std::make_shared<spdlog::logger>("content_warning_test", std::make_shared<spdlog::sinks::ostream_sink_mt>(output));

    struct RestoreLogger
    {
        std::shared_ptr<spdlog::logger> previous{spdlog::default_logger()};

        ~RestoreLogger()
        {
            spdlog::set_default_logger(previous);
        }
    } restore;

    spdlog::set_default_logger(logger);

    RenderGraph graph(device->GetRDGContext(), "warning_rebuild");

    for (uint32_t frame = 0; frame < 3; ++frame)
    {
        graph.Begin();

        RDGComputePassDesc read = IntentPass();

        read.BindStorageBuffer("read_buffer", buffer, RDGContentGuarantee::eNone);

        graph.AddComputePass(read);

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ASSERT_EQ(graph.GetWarnings().size(), 1u);

        EXPECT_NE(graph.GetWarnings()[0].message.find("buffer #"), std::string::npos);
    }

    std::string log    = output.str();

    const size_t first = log.find("RDG [12]");

    ASSERT_NE(first, std::string::npos);

    EXPECT_EQ(log.find("RDG [12]", first + 1), std::string::npos);

    // A new external write/invalidation starts a new diagnostic lifetime.
    device->InvalidateExternalBufferState(buffer);

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_NE(output.str().find("RDG [12]", first + 1), std::string::npos);

    device->DestroyBuffer(buffer);
}

TEST_F(RenderCoreTest, LogicalViewsTrackMipInitializationAndRejectExpiredResources)
{
    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "view_contents");

    graph.Begin();

    RDGResourceManager* resources    = graph.GetResourceManager();

    RDGTexture texture               = resources->CreateTexture(LogicalTexture(3));

    RHITextureSubresourceRange range = RHITextureSubresourceRange::Color();

    range.baseMipLevel               = 1;

    RDGTextureViewDesc view{range};

    ASSERT_TRUE(resources->IsValid(texture, view));

    RDGComputePassDesc writer = IntentPass("write_mip_one");

    writer.BindStorageImage("write_image", texture, view, RDGContentGuarantee::eFullWrite);

    graph.AddComputePass(writer);

    RDGComputePassDesc reader = IntentPass("read_mip_one");

    reader.BindSampledTexture("texture", nullptr, texture, view);

    graph.AddComputePass(reader);

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    ASSERT_FALSE(rhi->graphics.boundResources.empty());

    RHITextureView* bound = static_cast<RHITextureView*>(rhi->graphics.boundResources.back());

    EXPECT_EQ(bound->GetSubResourceRange().baseMipLevel, 1u);

    EXPECT_EQ(bound->GetSubResourceRange().levelCount, 1u);

    graph.Begin();

    EXPECT_FALSE(resources->IsValid(texture, view));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

    graph.Reset();

    graph.Begin();

    texture = resources->CreateTexture(LogicalTexture(3));

    view    = RDGTextureViewDesc{range};

    writer  = IntentPass();

    writer.BindStorageImage("write_image", texture, view, RDGContentGuarantee::eFullWrite);

    graph.AddComputePass(writer);

    reader = IntentPass();

    reader.BindSampledTexture("texture", nullptr, texture); // Mips zero and two remain undefined.

    graph.AddComputePass(reader);

    ASSERT_TRUE(graph.End());

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
}

TEST_F(RenderCoreTest, TextureExtractionRetainsOneOwnerAndNeverReturnsToTransientPool)
{
    rhi->submissionQueueCapabilities.queueIds[2] = 2;

    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "extract_texture");

    graph.Begin();

    RDGResourceManager* resources = graph.GetResourceManager();

    RDGTexture texture            = resources->CreateTexture(LogicalTexture());

    graph.AddTransferPass("clear").ClearTexture(texture, Color(0.f));

    RDGExtractedTexture output = resources->QueueTextureExtraction(texture);

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    ASSERT_TRUE(output);

    const uint64_t id = output.Get()->GetStableId();

    bool sampled      = false;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHITextureTransition& transition : batch.textures)
        {
            sampled |= transition.pTexture == output.Get() && transition.newUsage == RHITextureUsage::eSampled;
        }
    }

    EXPECT_TRUE(sampled);

    graph.Begin();

    texture = resources->CreateTexture(LogicalTexture());

    graph.AddTransferPass("new_clear").NeverCull().ClearTexture(texture, Color(1.f));

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_NE(DescribeResource(resources, texture).physicalStableId, id);

    graph.Reset();

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_EQ(output.Get()->GetRefCount(), 1u);
    {
        RenderGraph reader(device->GetRDGContext(), "extracted_import");

        reader.Begin();

        RDGTexture input        = reader.GetResourceManager()->ImportTexture(output.Get());

        RDGComputePassDesc desc = IntentPass();

        desc.BindSampledTexture("texture", nullptr, input);

        reader.AddComputePass(desc);

        ASSERT_TRUE(reader.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(reader));

        EXPECT_TRUE(reader.GetWarnings().empty());
    }

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    const size_t graphics = rhi->Index(RHICommandContextType::eGraphics);

    const size_t transfer = rhi->Index(RHICommandContextType::eTransfer);

    ++rhi->submitted[graphics];

    ++rhi->submitted[transfer];

    device->FlushRHIThread(); // Publish simulated native acceptance through the facade.

    output.Reset();

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(id));

    rhi->completed[graphics] = rhi->submitted[graphics];

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(id));

    rhi->completed[transfer] = rhi->submitted[transfer];

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(id));
}

TEST_F(RenderCoreTest, ExtractionFailureCancellationAndDuplicateOwnershipDoNotPublish)
{
    CreateTestShaderProgram(device, "intent");

    for (int scenario = 0; scenario < 4; ++scenario)
    {
        RenderGraph graph(device->GetRDGContext(), "extract_failure");

        graph.Begin();

        RDGResourceManager* resources = graph.GetResourceManager();

        RDGTexture texture            = resources->CreateTexture(LogicalTexture());

        if (scenario != 0)
        {
            graph.AddTransferPass("clear").ClearTexture(texture, Color(0.f));
        }

        RDGExtractedTexture output = resources->QueueTextureExtraction(texture);

        if (scenario == 1)
        {
            RDGComputePassDesc desc = IntentPass();

            graph.AddComputePass(desc).RecordPassCommands(
                [](RDGPassCmdEncoder& encoder) { encoder.Fail(RDGErrorCode::eCallback, "cancel extraction"); });
        }

        if (scenario == 2)
        {
            RDGExtractedTexture duplicate = resources->QueueTextureExtraction(texture);

            EXPECT_FALSE(graph.End());

            EXPECT_FALSE(duplicate);
        }
        else
        {
            ASSERT_TRUE(graph.End());
        }

        if (scenario == 3)
        {
            RDGExecutor executor(&device->GetRDGContext());

            ASSERT_TRUE(executor.Prepare(&graph));

            graph.Reset(); // Prepared allocations and unpublished tickets retire safely.
        }
        else
        {
            EXPECT_FALSE(device->ExecuteRenderGraph(graph));
        }

        EXPECT_FALSE(output);

        graph.Reset();
    }
}

TEST_F(RenderCoreTest, PooledPhysicalHistoryDoesNotInitializeANewLogicalResource)
{
    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "pool_contents");

    graph.Begin();

    RDGResourceManager* resources = graph.GetResourceManager();

    RDGTexture texture            = resources->CreateTexture(LogicalTexture());

    graph.AddTransferPass("clear").ClearTexture(texture, Color(0.f));

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    const uint64_t id = DescribeResource(resources, texture).physicalStableId;

    graph.Begin();

    texture                 = resources->CreateTexture(LogicalTexture());

    RDGComputePassDesc read = IntentPass();

    read.BindSampledTexture("texture", nullptr, texture);

    graph.AddComputePass(read);

    ASSERT_TRUE(graph.End());

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);

    EXPECT_FALSE(destroyed.contains(id));
}

TEST_F(RenderCoreTest, ImportsDistinguishUnknownUndefinedAndDefinedContents)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* buffer = Buffer();

    for (RDGImportContents const contract :
         {RDGImportContents::eUnknown, RDGImportContents::eUndefined, RDGImportContents::eDefined})
    {
        RenderGraph graph(device->GetRDGContext(), "import_contract");

        graph.Begin();

        RDGBuffer handle        = graph.GetResourceManager()->ImportBuffer(buffer, contract);

        RDGComputePassDesc desc = IntentPass();

        desc.BindStorageBuffer("read_buffer", handle, RDGContentGuarantee::eNone);

        graph.AddComputePass(desc);

        ASSERT_TRUE(graph.End());

        EXPECT_EQ(device->ExecuteRenderGraph(graph), contract != RDGImportContents::eUndefined);

        if (contract == RDGImportContents::eUnknown)
        {
            ASSERT_EQ(graph.GetWarnings().size(), 1u);

            EXPECT_EQ(graph.GetWarnings()[0].code, RDGErrorCode::eUnknownContents);
        }

        if (contract == RDGImportContents::eUndefined)
        {
            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
        }

        if (contract == RDGImportContents::eDefined)
        {
            EXPECT_TRUE(graph.GetWarnings().empty());
        }
    }

    RenderGraph conflicting(device->GetRDGContext(), "conflicting_import");

    conflicting.Begin();

    conflicting.GetResourceManager()->ImportBuffer(buffer, RDGImportContents::eDefined);

    EXPECT_FALSE(conflicting.GetResourceManager()->ImportBuffer(buffer, RDGImportContents::eUndefined));

    EXPECT_FALSE(conflicting.End());

    device->DestroyBuffer(buffer);
}

TEST_F(RenderCoreTest, ExternalTextureStateDrivesFirstBarrierWithoutPrepareSideEffects)
{
    CreateTestShaderProgram(device, "intent");

    RHITexture* texture = Texture();

    RenderGraph graph(device->GetRDGContext(), "external_state");

    graph.Begin();

    RDGTextureImportState initial;

    initial.contents   = RDGImportContents::eDefined;

    initial.accessMode = RHIAccessMode::eReadWrite;

    initial.usage      = RHITextureUsage::eTransferDst;

    initial.stages.SetFlag(RHIPipelineStageFlagBits::eTransfer);

    RDGTexture handle       = graph.GetResourceManager()->ImportTexture(texture, initial);

    RDGComputePassDesc desc = IntentPass();

    desc.BindSampledTexture("texture", nullptr, handle);

    graph.AddComputePass(desc);

    ASSERT_TRUE(graph.End());

    RDGExecutor executor(&device->GetRDGContext());

    ASSERT_TRUE(executor.Prepare(&graph));

    EXPECT_EQ(executor.GetResourceStateTracker().GetTextureState(texture).usage, RHITextureUsage::eNone);

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    bool correct = false;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHITextureTransition& transition : batch.textures)
        {
            correct |= transition.pTexture == texture && transition.oldUsage == RHITextureUsage::eTransferDst
                    && transition.newUsage == RHITextureUsage::eSampled;
        }
    }

    EXPECT_TRUE(correct);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, DiscardedContentsPersistAcrossGraphsAndCallbackFailureRollsBackValidity)
{
    CreateTestShaderProgram(device, "intent");

    RHITexture* texture = Texture();
    {
        RenderGraph discard(device->GetRDGContext(), "discard");

        discard.Begin();

        RDGGraphicsPassDesc desc;

        desc.SetShaderProgramName("intent");

        desc.SetRenderArea(0, 0, 8, 8);

        desc.AddColorOutput(texture, RHIRenderTargetLoadOp::eClear, RHIRenderTargetStoreOp::eNone);

        discard.AddGraphicsPass(desc);

        ASSERT_TRUE(discard.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(discard));
    }

    {
        RenderGraph failed(device->GetRDGContext(), "failed_clear");

        failed.Begin();

        failed.AddTransferPass("clear").ClearTexture(texture, Color(0.f));

        RDGComputePassDesc desc = IntentPass();

        failed.AddComputePass(desc).RecordPassCommands(
            [](RDGPassCmdEncoder& encoder) { encoder.Fail(RDGErrorCode::eCallback, "fail"); });

        ASSERT_TRUE(failed.End());

        EXPECT_FALSE(device->ExecuteRenderGraph(failed));
    }

    RenderGraph reader(device->GetRDGContext(), "read_discarded");

    reader.Begin();

    RDGComputePassDesc desc = IntentPass();

    desc.BindSampledTexture("texture", nullptr, reader.GetResourceManager()->ImportTexture(texture));

    reader.AddComputePass(desc);

    ASSERT_TRUE(reader.End());

    EXPECT_FALSE(device->ExecuteRenderGraph(reader));

    EXPECT_EQ(reader.GetResult().code, RDGErrorCode::eUninitialized);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, PartialUploadsCannotInitializeUntouchedBufferBytesOrTextureMips)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* source  = Buffer(256);

    RHITexture* texture = Texture(3);

    for (bool fullBase : {false, true})
    {
        RenderGraph graph(device->GetRDGContext(), "partial_upload");

        graph.Begin();

        graph.GetResourceManager()->ImportHostWrittenBuffer(source);

        graph.GetResourceManager()->ImportTexture(texture, RDGImportContents::eUndefined);

        RHIBufferTextureCopyRegion region{};

        region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.textureSubresources.layerCount = 1;

        region.textureSize                    = {fullBase ? 8 : 4, 8, 1};

        graph.AddTransferPass("upload_base").CopyBufferToTexture(source, texture, region);

        graph.AddTransferPass("mip_chain").GenerateMipmaps(texture);

        RDGComputePassDesc read = IntentPass();

        read.BindSampledTexture("texture", nullptr, texture->GetDefaultView());

        graph.AddComputePass(read);

        ASSERT_TRUE(graph.End());

        EXPECT_EQ(device->ExecuteRenderGraph(graph), fullBase);

        if (!fullBase)
        {
            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
        }
    }

    RenderGraph bufferGraph(device->GetRDGContext(), "partial_buffer");

    bufferGraph.Begin();

    RDGBuffer src = bufferGraph.GetResourceManager()->ImportHostWrittenBuffer(source);

    RDGBuffer dst = bufferGraph.GetResourceManager()->CreateBuffer(LogicalBuffer());

    bufferGraph.AddTransferPass("partial").CopyBuffer(src, dst, {0, 0, 32});

    RDGComputePassDesc read = IntentPass();

    read.BindStorageBuffer("read_buffer", dst, RDGContentGuarantee::eNone);

    bufferGraph.AddComputePass(read);

    ASSERT_TRUE(bufferGraph.End());

    EXPECT_FALSE(device->ExecuteRenderGraph(bufferGraph));

    EXPECT_EQ(bufferGraph.GetResult().code, RDGErrorCode::eUninitialized);

    device->DestroyBuffer(source);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, ChunkedBufferUploadsTrackCoverageAcrossFlushes)
{
    CreateTestShaderProgram(device, "intent");

    StagingBufferManager staging(*device, 16, 16);

    StagingUploadQueue uploads(device, &staging);

    TestBuffer* buffer = Buffer();

    std::array<uint8_t, 64> bytes;

    for (uint32_t i = 0; i < bytes.size(); ++i)
    {
        bytes[i] = uint8_t(i);
    }

    uploads.EnqueueBuffer(buffer, 0, bytes.size(), bytes.data());

    uploads.Flush();

    EXPECT_FALSE(uploads.HasPending());

    EXPECT_EQ(buffer->bytes, (std::vector<uint8_t>(bytes.begin(), bytes.end())));

    RenderGraph graph(device->GetRDGContext(), "uploaded_chunks");

    graph.Begin();

    RDGComputePassDesc pass = IntentPass();

    pass.BindStorageBuffer("read_buffer", buffer, RDGContentGuarantee::eNone);

    graph.AddComputePass(pass);

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_TRUE(graph.GetWarnings().empty());

    uploads.Destroy();

    staging.Destroy();

    device->DestroyBuffer(buffer);
}

TEST_F(RenderCoreTest, BufferCopyCoverageTracksHolesAndExactSourceBytes)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* source = Buffer();

    for (uint32_t scenario = 0; scenario < 3; ++scenario)
    {
        RenderGraph graph(device->GetRDGContext(), "copy_coverage");

        graph.Begin();

        RDGResourceManager* resources = graph.GetResourceManager();

        RDGBuffer input               = resources->ImportHostWrittenBuffer(source);

        RDGBuffer scratch             = resources->CreateBuffer(LogicalBuffer());

        // Nonsequential writes leave a hole at [16, 32).
        graph.AddTransferPass("upper").CopyBuffer(input, scratch, {32, 32, 32});

        graph.AddTransferPass("lower").CopyBuffer(input, scratch, {0, 0, 16});

        if (scenario == 2)
        {
            graph.AddTransferPass("bridge").CopyBuffer(input, scratch, {16, 16, 16});
        }

        RDGBufferDesc outputDesc = LogicalBuffer();

        outputDesc.size          = scenario == 2 ? 64 : 16;

        RDGBuffer output         = resources->CreateBuffer(outputDesc);

        graph.AddTransferPass("read_selected_bytes")
            .CopyBuffer(scratch, output, {scenario == 1 ? 16u : 0u, 0, outputDesc.size});

        RDGComputePassDesc read = IntentPass();

        read.BindStorageBuffer("read_buffer", output, RDGContentGuarantee::eNone);

        graph.AddComputePass(read);

        ASSERT_TRUE(graph.End());

        EXPECT_EQ(device->ExecuteRenderGraph(graph), scenario != 1);

        if (scenario == 1)
        {
            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
        }
        else
        {
            EXPECT_TRUE(graph.GetWarnings().empty());
        }
    }

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, BufferTextureUploadsReadOnlyTheirDeclaredFootprint)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* initialized = Buffer(256);

    TestBuffer* partial     = Buffer(512);

    RHITexture* texture     = Texture();

    for (uint64_t offset : {0u, 128u})
    {
        RenderGraph graph(device->GetRDGContext(), "buffer_texture_footprint");

        graph.Begin();

        graph.GetResourceManager()->ImportHostWrittenBuffer(initialized);

        graph.GetResourceManager()->ImportBuffer(partial, RDGImportContents::eUndefined);

        graph.AddTransferPass("write_middle").CopyBuffer(initialized, partial, {0, 128, 256});

        RHIBufferTextureCopyRegion region{};

        region.bufferOffset = offset;

        region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.textureSize = {8, 8, 1};

        graph.AddTransferPass("upload_texture").CopyBufferToTexture(partial, texture, region);

        RDGComputePassDesc read = IntentPass();

        read.BindSampledTexture("texture", nullptr, texture->GetDefaultView());

        graph.AddComputePass(read);

        ASSERT_TRUE(graph.End());

        EXPECT_EQ(device->ExecuteRenderGraph(graph), offset == 128);

        if (offset == 0)
        {
            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
        }
        else
        {
            EXPECT_TRUE(graph.GetWarnings().empty());
        }
    }

    device->DestroyBuffer(initialized);

    device->DestroyBuffer(partial);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, PartialUnknownCopiesInvalidateOnlyOverwrittenBytes)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* known       = Buffer();

    TestBuffer* unknown     = Buffer();

    TestBuffer* destination = Buffer();

    RenderGraph writer(device->GetRDGContext(), "partial_unknown_overwrite");

    writer.Begin();

    writer.GetResourceManager()->ImportHostWrittenBuffer(known);

    writer.AddTransferPass("initialize").CopyBuffer(known, destination, {0, 0, 64});

    writer.AddTransferPass("unknown_middle").CopyBuffer(unknown, destination, {0, 16, 16});

    ASSERT_TRUE(writer.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(writer));

    for (uint64_t offset : {0u, 16u, 32u})
    {
        RenderGraph reader(device->GetRDGContext(), "verify_coverage_after_overwrite");

        reader.Begin();

        RDGResourceManager* resources = reader.GetResourceManager();

        RDGBuffer input               = resources->ImportBuffer(destination);

        RDGBufferDesc desc            = LogicalBuffer();

        desc.size                     = 16;

        RDGBuffer output              = resources->CreateBuffer(desc);

        reader.AddTransferPass("slice").CopyBuffer(input, output, {offset, 0, 16});

        RDGExtractedBuffer extracted = resources->QueueBufferExtraction(output);

        ASSERT_TRUE(reader.End());

        EXPECT_EQ(device->ExecuteRenderGraph(reader), offset != 16);

        if (offset == 16)
        {
            EXPECT_EQ(reader.GetResult().code, RDGErrorCode::eExport);
        }
        else
        {
            EXPECT_TRUE(reader.GetWarnings().empty());
        }
    }

    writer.Begin();

    writer.GetResourceManager()->ImportHostWrittenBuffer(known);

    writer.AddTransferPass("repair_middle").CopyBuffer(known, destination, {0, 16, 16});

    RDGComputePassDesc read = IntentPass();

    read.BindStorageBuffer("read_buffer", destination, RDGContentGuarantee::eNone);

    writer.AddComputePass(read);

    ASSERT_TRUE(writer.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(writer));

    EXPECT_TRUE(writer.GetWarnings().empty());

    device->DestroyBuffer(known);

    device->DestroyBuffer(unknown);

    device->DestroyBuffer(destination);
}

TEST_F(RenderCoreTest, ProducedElementReadsRequireProducerAndDoNotDefineUnusedCapacity)
{
    CreateTestShaderProgram(device, "intent");

    for (uint32_t scenario = 0; scenario < 5; ++scenario)
    {
        RenderGraph graph(device->GetRDGContext(), "produced_elements");

        graph.Begin();

        RDGBuffer buffer = graph.GetResourceManager()->CreateBuffer(LogicalBuffer());

        if (scenario != 1)
        {
            RDGComputePassDesc producer = IntentPass("emit_elements");

            producer.BindStorageBuffer("write_buffer", buffer, RDGContentGuarantee::eProducedElements);

            graph.AddComputePass(producer);
        }

        if (scenario == 3)
        {
            RDGComputePassDesc discard = IntentPass("discard_elements");

            discard.BindStorageBuffer("write_buffer", buffer, RDGContentGuarantee::eDiscard);

            graph.AddComputePass(discard);
        }

        RDGComputePassDesc consumer = IntentPass("consume_elements");

        consumer.BindStorageBuffer("read_buffer", buffer,
                                   scenario == 2 ? RDGContentGuarantee::eNone : RDGContentGuarantee::eConsumeProducedElements);

        graph.AddComputePass(consumer);

        RDGExtractedBuffer extracted =
            scenario == 4 ? graph.GetResourceManager()->QueueBufferExtraction(buffer) : RDGExtractedBuffer{};

        ASSERT_TRUE(graph.End());

        EXPECT_EQ(device->ExecuteRenderGraph(graph), scenario == 0);

        if (scenario != 0)
        {
            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
        }
        else
        {
            EXPECT_TRUE(graph.GetWarnings().empty());
        }
    }

    RenderGraph textureGraph(device->GetRDGContext(), "invalid_stream_texture");

    textureGraph.Begin();

    RDGTexture texture      = textureGraph.GetResourceManager()->CreateTexture(LogicalTexture());

    RDGComputePassDesc pass = IntentPass();

    pass.BindStorageImage("write_image", texture, RDGContentGuarantee::eProducedElements);

    textureGraph.AddComputePass(pass);

    EXPECT_FALSE(textureGraph.End());

    EXPECT_EQ(textureGraph.GetResult().code, RDGErrorCode::eBinding);
}

TEST_F(RenderCoreTest, ProducedElementContractsCommitOnlyAfterSuccessfulRecording)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* buffer = Buffer();

    for (bool fail : {true, false})
    {
        RenderGraph producer(device->GetRDGContext(), "stream_producer");

        producer.Begin();

        RDGComputePassDesc pass = IntentPass();

        pass.BindStorageBuffer("write_buffer", buffer, RDGContentGuarantee::eProducedElements);

        producer.AddComputePass(pass).RecordPassCommands([fail](RDGPassCmdEncoder& encoder) {
            if (fail)
            {
                encoder.Fail(RDGErrorCode::eCallback, "reject stream producer");
            }
        });

        ASSERT_TRUE(producer.End());

        EXPECT_EQ(device->ExecuteRenderGraph(producer), !fail);

        RenderGraph consumer(device->GetRDGContext(), "stream_consumer");

        consumer.Begin();

        RDGComputePassDesc read = IntentPass();

        read.BindStorageBuffer("read_buffer", buffer, RDGContentGuarantee::eConsumeProducedElements);

        consumer.AddComputePass(read);

        ASSERT_TRUE(consumer.End());

        EXPECT_EQ(device->ExecuteRenderGraph(consumer), !fail);

        if (!fail)
        {
            EXPECT_TRUE(consumer.GetWarnings().empty());

            device->InvalidateExternalBufferState(buffer);

            EXPECT_FALSE(device->ExecuteRenderGraph(consumer));

            EXPECT_EQ(consumer.GetResult().code, RDGErrorCode::eUninitialized);
        }
    }

    device->DestroyBuffer(buffer);
}

TEST_F(RenderCoreTest, ImportedCapabilitiesAreValidatedInsteadOfExpanded)
{
    CreateTestShaderProgram(device, "intent");

    RHIBufferCreateInfo bufferInfo{};

    bufferInfo.size = 64;

    bufferInfo.usageFlags.SetFlag(RHIBufferUsageFlagBits::eTransferSrcBuffer);

    RHIBuffer* buffer = rhi->CreateBuffer(bufferInfo);

    RHITextureCreateInfo textureInfo{};

    textureInfo.format = DataFormat::eR8G8B8A8UNORM;

    textureInfo.usageFlags.SetFlag(RHITextureUsageFlagBits::eSampled);

    RHITexture* texture = rhi->CreateTexture(textureInfo);

    RenderGraph graph(device->GetRDGContext(), "capabilities");

    graph.Begin();

    RDGComputePassDesc desc = IntentPass();

    desc.BindStorageBuffer("buffer", graph.GetResourceManager()->ImportBuffer(buffer));

    graph.AddComputePass(desc);

    EXPECT_FALSE(graph.End());

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eBinding);

    graph.Begin();

    desc = IntentPass();

    desc.BindStorageImage("write_image", graph.GetResourceManager()->ImportTexture(texture), RDGContentGuarantee::eFullWrite);

    graph.AddComputePass(desc);

    EXPECT_FALSE(graph.End());

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eBinding);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    device->DestroyBuffer(buffer);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, RecordedGraphRetainsImportsBeforeCompilationAndReleasesOnReset)
{
    rhi->submissionQueueCapabilities.queueIds[2] = 2;

    TestBuffer* source                           = Buffer();

    TestBuffer* target                           = Buffer();

    source->bytes[0]                             = 37;

    const uint64_t sourceId                      = source->GetStableId();

    const uint64_t targetId                      = target->GetStableId();

    RenderGraph graph(device->GetRDGContext(), "retained_imports");

    ASSERT_TRUE(graph.Begin());

    graph.AddTransferPass("copy").CopyBuffer(source, target, {0, 0, 4});

    graph.AddTransferPass("repeat").CopyBuffer(source, target, {0, 4, 4});

    ASSERT_TRUE(graph.End());

    EXPECT_EQ(source->GetRefCount(), 2u); // One graph reference despite multiple declarations.

    device->DestroyBuffer(source);

    device->DestroyBuffer(target);

    device->CollectCompletedResources();

    ASSERT_FALSE(destroyed.contains(sourceId));

    ASSERT_FALSE(destroyed.contains(targetId));

    EXPECT_EQ(source->GetRefCount(), 1u);

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(target->bytes[0], 37);

    EXPECT_EQ(target->bytes[4], 37);

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    const size_t graphics = rhi->Index(RHICommandContextType::eGraphics);

    const size_t transfer = rhi->Index(RHICommandContextType::eTransfer);

    ASSERT_NE(graphics, transfer);

    // Include both queues in retirement and prove that completion of only one is insufficient.
    rhi->submitted[graphics] = std::max(rhi->submitted[graphics], rhi->completed[graphics]) + 1;

    rhi->submitted[transfer] = std::max(rhi->submitted[transfer], rhi->completed[transfer]) + 1;

    device->FlushRHIThread(); // Publish simulated native acceptance through the facade.

    ASSERT_TRUE(graph.Reset());

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(sourceId));

    rhi->completed[graphics] = rhi->submitted[graphics];

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(targetId));

    rhi->completed[transfer] = rhi->submitted[transfer];

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(sourceId));

    EXPECT_TRUE(destroyed.contains(targetId));

    EXPECT_TRUE(graph.Reset());
}

TEST_F(RenderCoreTest, ExecutorWithoutRetirementDeviceRejectsRecording)
{
    TestBuffer* source = Buffer();

    TestBuffer* target = Buffer();

    RenderGraph graph(device->GetRDGContext(), "missing_retirement_device");

    graph.Begin();

    graph.AddTransferPass("copy").CopyBuffer(source, target, {0, 0, 4});

    ASSERT_TRUE(graph.End());

    RDGExecutor executor;

    RHICommandList list;

    EXPECT_FALSE(executor.Execute(&graph, &list));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

    EXPECT_EQ(list.GetCommandCount(), 0u);

    graph.Reset();

    EXPECT_EQ(source->GetRefCount(), 1u);

    device->DestroyBuffer(source);

    device->DestroyBuffer(target);
}

TEST_F(RenderCoreTest, OwnerRetirementPreservesHazardsForGraphReplay)
{
    TearDown();

    InitializeDevice(nullptr, 2, RHIExecutionMode::eInline, AsyncComputeMode::eDisabled, {false, false, {0, 1, 0}});

    CreateTestShaderProgram(device, "retained_writer");

    TestBuffer* buffer = Buffer();

    const uint64_t id  = buffer->GetStableId();

    RenderGraph graph(device->GetRDGContext(), "retained_writer");

    graph.Begin();

    RDGComputePassDesc desc;

    desc.SetShaderProgramName("retained_writer");

    desc.BindStorageBuffer("buffer", buffer);

    graph.AddComputePass(desc).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    device->DestroyBuffer(buffer);

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    ASSERT_FALSE(destroyed.contains(id));

    rhi->graphics.barrierBatches.clear();

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    bool previousWriter = false;

    for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
    {
        for (const RHIBufferTransition& transition : batch.buffers)
        {
            previousWriter |= transition.pBuffer == buffer && transition.oldAccessMode == RHIAccessMode::eReadWrite;
        }
    }

    EXPECT_TRUE(previousWriter);

    graph.Reset();

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(id));
}

TEST_F(RenderCoreTest, GraphRetainsViewsBackingTexturesAndSamplers)
{
    CreateTestShaderProgram(device, "sample_import");

    RHITexture* texture = Texture(2);

    TextureViewFormat format{};

    format.format            = texture->GetFormat();

    format.baseMipLevel      = 1;

    format.mipmaps           = 1;

    RHITextureView* view     = device->CreateTextureView(texture, format, "retained_view");

    RHISampler* sampler      = rhi->CreateSampler({});

    const uint64_t textureId = texture->GetStableId();

    const uint64_t viewId    = view->GetStableId();

    const uint64_t samplerId = sampler->GetStableId();

    RenderGraph graph(device->GetRDGContext(), "retained_views");

    graph.Begin();

    RDGComputePassDesc desc;

    desc.SetShaderProgramName("sample_import");

    desc.BindSampledTexture("texture", sampler, view);

    graph.AddComputePass(desc);

    ASSERT_TRUE(graph.End());

    EXPECT_EQ(view->GetRefCount(), 2u);

    EXPECT_EQ(texture->GetRefCount(), 2u);

    sampler->ReleaseReference();

    device->DestroyTexture(texture);

    device->CollectCompletedResources();

    ASSERT_FALSE(destroyed.contains(textureId));

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(view->GetTexture(), texture);

    graph.Reset();

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(textureId));

    EXPECT_TRUE(destroyed.contains(viewId));

    EXPECT_TRUE(destroyed.contains(samplerId));
}

TEST_F(RenderCoreTest, ResourceValuesRejectReuseAndForeignGraphsBeforeDereference)
{
    CreateTestShaderProgram(device, "handle_validation");

    RHITexture* texture = Texture();

    RenderGraph first(device->GetRDGContext(), "first"), second(device->GetRDGContext(), "second");

    first.Begin();

    RDGTexture old = first.GetResourceManager()->ImportTexture(texture);

    ASSERT_TRUE(old);

    ASSERT_TRUE(first.End());

    first.Begin();

    RDGTexture current = first.GetResourceManager()->ImportTexture(texture);

    EXPECT_NE(old, current);

    RDGComputePassDesc desc;

    desc.SetShaderProgramName("handle_validation");

    desc.BindSampledTexture("texture", nullptr, old);

    first.AddComputePass(desc);

    EXPECT_FALSE(first.End());

    EXPECT_EQ(first.GetResult().code, RDGErrorCode::eLifecycle);

    EXPECT_FALSE(device->ExecuteRenderGraph(first));

    second.Begin();

    desc.resourceBindings.clear();

    desc.BindSampledTexture("texture", nullptr, current);

    second.AddComputePass(desc);

    EXPECT_FALSE(second.End());

    EXPECT_EQ(second.GetResult().code, RDGErrorCode::eLifecycle);

    ASSERT_TRUE(first.Reset());

    ASSERT_TRUE(first.Begin());

    current = first.GetResourceManager()->ImportTexture(texture);

    desc.resourceBindings.clear();

    desc.BindSampledTexture("texture", nullptr, current);

    first.AddComputePass(desc);

    ASSERT_TRUE(first.End());

    EXPECT_TRUE(device->ExecuteRenderGraph(first));

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, ResourceValuesRejectDestroyedGraphAtSameAddress)
{
    alignas(RenderGraph) std::byte storage[sizeof(RenderGraph)];

    RHITexture* texture = Texture();

    RenderGraph* first  = new (storage) RenderGraph(device->GetRDGContext(), "first_lifetime");

    first->Begin();

    const RDGTexture stale = first->GetResourceManager()->ImportTexture(texture);

    first->~RenderGraph();

    RenderGraph* second = new (storage) RenderGraph(device->GetRDGContext(), "second_lifetime");

    second->Begin();

    const RDGTexture current = second->GetResourceManager()->ImportTexture(texture);

    EXPECT_NE(stale, current);

    EXPECT_FALSE(second->GetResourceManager()->IsValid(stale));

    EXPECT_EQ(second->GetResult().code, RDGErrorCode::eLifecycle);

    second->~RenderGraph();

    device->DestroyTexture(texture);
}


TEST_F(RenderCoreTest, StagingBlocksWaitForBothQueuesAndUnsubmittedAllocations)
{
    StagingBufferManager manager(*device, 16, 16);

    StagingAllocation first, second;

    ASSERT_EQ(manager.Allocate(5, 4, &first), StagingFlushAction::eNone);

    ASSERT_EQ(manager.Allocate(5, 4, &second), StagingFlushAction::eNone);

    EXPECT_EQ(second.offset, 8u);

    manager.Release(first, {{{3, 0, 2}}});

    rhi->completed = {3, 0, 2};

    StagingAllocation blocked;

    EXPECT_EQ(manager.Allocate(16, 4, &blocked), StagingFlushAction::eFlush);

    manager.Release(second, {{{4, 0, 2}}});

    EXPECT_EQ(manager.Allocate(16, 4, &blocked), StagingFlushAction::eFlush);

    rhi->completed[0] = 4;

    EXPECT_EQ(manager.Allocate(16, 4, &blocked), StagingFlushAction::eNone);

    EXPECT_EQ(blocked.offset, 0u);

    manager.Release(blocked, {});

    manager.Destroy();
}

TEST_F(RenderCoreTest, StagingHandlesOversizeRequests)
{
    StagingBufferManager manager(*device, 16, 32);

    StagingAllocation allocation;

    ASSERT_EQ(manager.Allocate(80, 16, &allocation), StagingFlushAction::eNone);

    EXPECT_GE(allocation.pBuffer->GetRequiredSize(), 80u);

    manager.Release(allocation, {});

    manager.Destroy();
}

TEST_F(RenderCoreTest, StagingReleaseStopsInvalidAllocationsAndPreservesReuse)
{
    StagingBufferManager manager(*device, 16, 16);

    StagingBufferManager other(*device, 16, 16);

    StagingAllocation allocation, foreign;

    ASSERT_EQ(manager.Allocate(16, 4, &allocation), StagingFlushAction::eNone);

    ASSERT_EQ(other.Allocate(16, 4, &foreign), StagingFlushAction::eNone);

    std::ostringstream output;

    const std::shared_ptr<spdlog::logger> previous = spdlog::default_logger();

    const std::shared_ptr<spdlog::logger> logger =
        std::make_shared<spdlog::logger>("staging_release_test", std::make_shared<spdlog::sinks::ostream_sink_mt>(output));

    spdlog::set_default_logger(logger);

    manager.Release(allocation, {{{3, 0, 2}}});

    const std::string validLog = output.str();

    EXPECT_DEATH(manager.Release(allocation, {}), "Staging allocation released twice");

    EXPECT_DEATH(manager.Release(foreign, {}), "Staging allocation does not belong");

    spdlog::set_default_logger(previous);

    EXPECT_TRUE(validLog.empty()) << validLog;

    StagingAllocation reused;

    EXPECT_EQ(manager.Allocate(16, 4, &reused), StagingFlushAction::eFlush);

    rhi->completed = {3, 0, 2};

    EXPECT_EQ(manager.Allocate(16, 4, &reused), StagingFlushAction::eNone);

    if (reused.pBuffer != nullptr)
    {
        manager.Release(reused, {});
    }

    other.Release(foreign, {});

    manager.Destroy();

    other.Destroy();
}

TEST_F(RenderCoreTest, UploadsSnapshotInputAndFlushUnderPoolPressure)
{
    StagingBufferManager manager(*device, 16, 16);

    StagingUploadQueue queue(device, &manager);

    TestBuffer* buffer = Buffer();

    std::vector<uint8_t> input(40);

    for (size_t i = 0; i < input.size(); ++i)
    {
        input[i] = static_cast<uint8_t>(i);
    }

    std::vector<uint8_t> expected = input;

    queue.EnqueueBuffer(buffer, 4, input.size(), input.data());

    std::fill(input.begin(), input.end(), 0xFF);

    EXPECT_TRUE(queue.HasPending());

    queue.Flush();

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(std::vector<uint8_t>(buffer->bytes.begin() + 4, buffer->bytes.begin() + 44), expected);

    EXPECT_GT(rhi->submitted[2], 0u);

    EXPECT_EQ(rhi->completed[2], rhi->submitted[2]);

    queue.Destroy();

    manager.Destroy();

    device->DestroyBuffer(buffer);
}

TEST_F(RenderCoreTest, RejectedUploadDestroyReleasesEveryChunkAndTextureOwner)
{
    rhi->submitted          = {7, 0, 5};

    rhi->failSubmissionWait = true;

    device->NextFrame();

    device->NextFrame();

    StagingBufferManager manager(*device, 16, 80);

    StagingUploadQueue queue(device, &manager);

    RHITexture* texture              = Texture();

    TestBuffer* buffer               = Buffer(64);

    const uint32_t textureReferences = texture->GetRefCount();

    const uint64_t bufferId          = buffer->GetStableId();

    RHIBufferTextureCopyRegion region{};

    region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.textureSize = {1, 1, 1};

    std::array<uint8_t, 4> pixel{1, 2, 3, 4};

    queue.EnqueueTexture(texture, MakeVecView(&region, 1), pixel.size(), pixel.data());

    std::array<uint8_t, 64> bytes{};

    EXPECT_DEATH(queue.EnqueueBuffer(buffer, 4, bytes.size(), bytes.data()), "Buffer upload is out of bounds");

    // Reject valid uploads at the frame completion gate. Cancellation must release
    // the texture owner and every buffer chunk without violating enqueue invariants.
    queue.EnqueueBuffer(buffer, 0, bytes.size(), bytes.data());

    EXPECT_EQ(buffer->GetRefCount(), 5u);

    queue.Flush();

    EXPECT_TRUE(queue.HasPending());

    EXPECT_EQ(rhi->finalizedLists, 0u);

    EXPECT_EQ(buffer->bytes, (std::vector<uint8_t>(64, 0xCD)));

    device->DestroyBuffer(buffer);

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(bufferId));

    queue.Destroy();

    EXPECT_FALSE(queue.HasPending());

    // Graph imports also retain the older frame's completion requirements.
    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(bufferId));

    EXPECT_EQ(texture->GetRefCount(), textureReferences);

    EXPECT_EQ(rhi->finalizedLists, 0u);

    queue.Destroy();

    device->CollectCompletedResources();

    EXPECT_EQ(texture->GetRefCount(), textureReferences);

    // All five staging allocations are reusable, without increasing the pool budget.
    StagingAllocation reuse;

    EXPECT_EQ(manager.Allocate(80, 16, &reuse), StagingFlushAction::eNone);

    if (reuse.pBuffer != nullptr)
    {
        manager.Release(reuse, {});
    }

    manager.Destroy();

    device->DestroyTexture(texture);

    rhi->failSubmissionWait = false;

    device->NextFrame();
}

TEST_F(RenderCoreTest, CancelledUploadsPreserveSharedStagingUsersAndBothCompletionGates)
{
    StagingBufferManager manager(*device, 64, 64);

    StagingAllocation submitted, unrelated;

    ASSERT_EQ(manager.Allocate(16, 16, &submitted), StagingFlushAction::eNone);

    manager.Release(submitted, {{{7, 0, 5}}});

    ASSERT_EQ(manager.Allocate(16, 16, &unrelated), StagingFlushAction::eNone);

    // Reject otherwise valid uploads at execution, while older work on both queues is pending.
    rhi->submitted          = {7, 0, 5};

    rhi->failSubmissionWait = true;

    device->NextFrame();

    device->NextFrame();

    StagingUploadQueue queue(device, &manager);

    TestBuffer* buffer       = Buffer(16);

    RHITexture* texture      = Texture();

    const uint64_t bufferId  = buffer->GetStableId();

    const uint64_t textureId = texture->GetStableId();

    std::array<uint8_t, 16> bytes{};

    RHIBufferTextureCopyRegion region{};

    region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.textureSize = {1, 1, 1};

    queue.EnqueueBuffer(buffer, 0, bytes.size(), bytes.data());

    queue.EnqueueTexture(texture, MakeVecView(&region, 1), 4, bytes.data());
    region.textureOffset = {1, 0, 0};
    ASSERT_TRUE(queue.TryEnqueueStreamingTexture(texture, MakeVecView(&region, 1), 4, bytes.data()));

    queue.Flush();

    EXPECT_TRUE(queue.HasPending());

    device->DestroyBuffer(buffer);

    device->DestroyTexture(texture);

    queue.Destroy();

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(rhi->finalizedLists, 0u);

    EXPECT_EQ(rhi->deviceIdleWaits, 0u);

    rhi->completed = {7, 0, 4};

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(bufferId));

    EXPECT_FALSE(destroyed.contains(textureId));

    StagingAllocation reuse;

    EXPECT_EQ(manager.Allocate(64, 16, &reuse), StagingFlushAction::eFlush);

    rhi->completed[2] = 5;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(bufferId));

    EXPECT_TRUE(destroyed.contains(textureId));

    // Cancellation cannot release another caller's unsubmitted allocation in the same block.
    EXPECT_EQ(manager.Allocate(64, 16, &reuse), StagingFlushAction::eFlush);

    manager.Release(unrelated, {});

    EXPECT_EQ(manager.Allocate(64, 16, &reuse), StagingFlushAction::eNone);

    EXPECT_EQ(reuse.pBuffer, submitted.pBuffer);

    EXPECT_EQ(reuse.offset, 0u);

    if (reuse.pBuffer != nullptr)
    {
        manager.Release(reuse, {});
    }

    queue.Destroy();

    EXPECT_EQ(rhi->finalizedLists, 0u);

    rhi->failSubmissionWait = false;

    device->NextFrame();

    manager.Destroy();
}

TEST_F(RenderCoreTest, FailedUploadFlushRetainsSnapshotsForRetryAndDestroyStillFlushesValidWork)
{
    TearDown();

    InitializeDevice(nullptr, 2, RHIExecutionMode::eInline, AsyncComputeMode::eDisabled, {false, false, {0, 1, 0}});

    rhi->submitted          = {1, 0, 1};

    rhi->failSubmissionWait = true;

    device->NextFrame();

    device->NextFrame();

    StagingBufferManager manager(*device, 512, 512);

    StagingUploadQueue queue(device, &manager);

    TestBuffer* buffer  = Buffer(16);

    RHITexture* texture = Texture();

    std::array<uint8_t, 16> bytes{};

    bytes.fill(37);

    const std::array<uint8_t, 16> expected = bytes;

    std::array<uint8_t, 256> pixels{};

    RHIBufferTextureCopyRegion region{};

    region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.textureSize = {8, 8, 1};

    queue.EnqueueBuffer(buffer, 0, bytes.size(), bytes.data());

    queue.EnqueueTexture(texture, MakeVecView(&region, 1), pixels.size(), pixels.data());

    bytes.fill(0xFF);

    queue.Flush();

    EXPECT_TRUE(queue.HasPending());

    const uint32_t bufferReferences  = buffer->GetRefCount();

    const uint32_t textureReferences = texture->GetRefCount();

    queue.Flush();

    EXPECT_TRUE(queue.HasPending());

    EXPECT_EQ(buffer->GetRefCount(), bufferReferences);

    EXPECT_EQ(texture->GetRefCount(), textureReferences);

    EXPECT_EQ(rhi->finalizedLists, 0u);

    rhi->failSubmissionWait = false;

    device->NextFrame();

    queue.Flush();

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(buffer->bytes, (std::vector<uint8_t>(expected.begin(), expected.end())));

    EXPECT_EQ(rhi->transfer.textureCopies.size(), 1u);

    // Shared native queues still have independent logical completion serials.
    EXPECT_GT(buffer->GetRefCount(), 1u);

    ASSERT_TRUE(device->GetRHI().WaitForCompletion(RHICommandContextType::eTransfer, rhi->submitted[2]));

    queue.ReclaimResources();

    device->CollectCompletedResources();

    EXPECT_EQ(buffer->GetRefCount(), 1u);

    EXPECT_EQ(texture->GetRefCount(), 1u);

    // A final valid upload still submits during Destroy, including the shared-queue wait path.
    bytes.fill(73);

    queue.EnqueueBuffer(buffer, 0, bytes.size(), bytes.data());

    queue.Destroy();

    EXPECT_FALSE(queue.HasPending());

    EXPECT_EQ(buffer->bytes, (std::vector<uint8_t>(bytes.begin(), bytes.end())));

    EXPECT_EQ(rhi->deviceIdleWaits, 1u);

    device->CollectCompletedResources();

    EXPECT_EQ(buffer->GetRefCount(), 1u);

    EXPECT_EQ(texture->GetRefCount(), 1u);

    const uint32_t finalized = rhi->finalizedLists;

    queue.Destroy();

    EXPECT_EQ(rhi->finalizedLists, finalized);

    EXPECT_EQ(rhi->deviceIdleWaits, 1u);

    manager.Destroy();

    device->DestroyBuffer(buffer);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, MetricsRecognizeHostWrittenStagingUploads)
{
    RDGMetrics& metrics         = device->GetRDGMetrics();

    RDGMetricsOptions options   = metrics.GetOptions();

    options.logging.sampleEvery = 1;

    options.logging.minInterval = std::chrono::milliseconds(0);

    metrics.Configure(options);

    metrics.SetSink({});

    StagingBufferManager manager(*device, 8, 16);

    StagingUploadQueue queue(device, &manager);

    const std::array<uint8_t, 4> bytes{1, 2, 3, 4};

    // The two copies share a CPU-filled source, matching the reported startup graph.
    // Later batches reuse the completed staging block, including after a history reset.
    for (int batch = 0; batch < 3; ++batch)
    {
        if (batch == 2)
        {
            options.validate = false;

            metrics.Configure(options);

            options.validate = true;

            metrics.Configure(options);
        }

        TestBuffer* first  = Buffer();

        TestBuffer* second = Buffer();

        queue.EnqueueBuffer(first, 0, bytes.size(), bytes.data());

        queue.EnqueueBuffer(second, 0, bytes.size(), bytes.data());

        const uint64_t serial = rhi->submitted[2];

        queue.Flush();

        const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

        EXPECT_EQ(sample.graph, "staging_upload");

        EXPECT_TRUE(sample.validated);

        EXPECT_EQ(sample.nodeCount, 2u);

        EXPECT_EQ(sample.resources, 3u);

        EXPECT_EQ(sample.totals.barrierCalls, 0u);

        EXPECT_EQ(sample.omittedDiagnostics, 0u) << RDGMetrics::Format(sample);

        for (uint32_t count : sample.issues)
        {
            EXPECT_EQ(count, 0u) << RDGMetrics::Format(sample);
        }

        EXPECT_GT(rhi->submitted[2], serial);

        EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(), first->bytes.begin()));

        EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(), second->bytes.begin()));

        device->DestroyBuffer(first);

        device->DestroyBuffer(second);
    }

    queue.Destroy();

    manager.Destroy();
}

TEST_F(RenderCoreTest, BufferInitializationZeroFillsPaddingWithoutReadingPastCallerData)
{
    CreateTestShaderProgram(device, "intent");

    const std::array<uint8_t, 3> input{1, 2, 3};

    for (RHIBuffer* buffer : {device->CreateUniformBuffer(input.size(), input.data(), "uniform"),
                              device->CreateStorageBuffer(input.size(), input.data(), "storage"),
                              device->CreateIndirectBuffer(input.size(), input.data(), "indirect")})
    {
        device->NextFrame();

        TestBuffer* actual = static_cast<TestBuffer*>(buffer);

        EXPECT_EQ(buffer->GetRequiredSize(), 16u);

        EXPECT_TRUE(std::equal(input.begin(), input.end(), actual->bytes.begin()));

        EXPECT_TRUE(
            std::all_of(actual->bytes.begin() + input.size(), actual->bytes.end(), [](uint8_t value) { return value == 0; }));

        RenderGraph reader(device->GetRDGContext(), "padded_buffer_read");

        reader.Begin();

        RDGComputePassDesc read = IntentPass();

        if (buffer->GetUsageFlags().HasFlag(RHIBufferUsageFlagBits::eUniformBuffer))
        {
            read.BindUniformBuffer("value", reader.GetResourceManager()->ImportBuffer(buffer));
        }
        else
        {
            read.BindStorageBuffer("read_buffer", buffer, RDGContentGuarantee::eNone);
        }

        reader.AddComputePass(read);

        ASSERT_TRUE(reader.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(reader));

        EXPECT_TRUE(reader.GetWarnings().empty());
    }
}

TEST_F(RenderCoreTest, DeferredBufferDestructionUsesCompletionSerials)
{
    TearDown();

    InitializeDevice(nullptr, 2, RHIExecutionMode::eInline, AsyncComputeMode::eDisabled, {false, false, {0, 1, 0}});

    std::array<uint8_t, 4> bytes{};

    RHIBuffer* buffer = device->CreateVertexBuffer(bytes.size(), bytes.data());

    const uint64_t id = buffer->GetStableId();

    device->DestroyBuffer(buffer);

    EXPECT_EQ(rhi->submitted[2], 0u);

    EXPECT_EQ(rhi->submitted[0], 0u);

    EXPECT_FALSE(destroyed.contains(id));

    device->NextFrame();

    EXPECT_GT(rhi->submitted[2], 0u);

    EXPECT_FALSE(destroyed.contains(id));

    device->NextFrame();

    EXPECT_TRUE(destroyed.contains(id));
}

#include "Modules/AsyncUploadTests.inl"
#include "Modules/QueuedUploadTests.inl"
#include "Modules/FrameBufferRingTests.inl"
#include "Modules/ResourceStateTrackerTests.inl"
#include "Modules/StagingStatisticsTests.inl"
