#include "RenderCoreUnitFixture.h"


static void AddEmptyReader(RenderGraph& graph, std::vector<NameID>& names)
{
    RDGGraphicsPassDesc desc;

    desc.SetShaderProgramName("readers");

    desc.SetPassTag("empty");

    graph.AddGraphicsPass(std::move(desc));

    names.emplace_back("empty");
}

TEST_F(RenderCoreTest, InterleavedAccessRecordingPreservesPassSlicesThroughReplayAndRebuild)
{
    CreateTestShaderProgram(device, "readers");

    RDGMetrics& metrics = device->GetRDGMetrics();

    RDGMetricsOptions options;

    options.logging.sampleEvery  = 1;

    options.logging.minInterval  = std::chrono::milliseconds(0);

    options.includeTransferNodes = true;

    options.maxNodeDetails       = 128;

    metrics.Configure(options);

    metrics.SetSink({});

    constexpr uint32_t copies = 32;

    std::array<TestBuffer*, copies + 1> buffers;

    for (TestBuffer*& buffer : buffers)
    {
        buffer = Buffer();
    }

    RenderGraph graph(device->GetRDGContext(), "interleaved_slices");

    for (uint32_t build = 0; build < 2; ++build)
    {
        ASSERT_TRUE(graph.Begin());

        for (TestBuffer* buffer : buffers)
        {
            graph.GetResourceManager()->ImportBuffer(buffer, RDGImportContents::eDefined);
        }

        std::vector<NameID> names;

        AddEmptyReader(graph, names);
        {
            std::vector<std::unique_ptr<RDGTransferPassCmdRecorder>> recorders;

            for (uint32_t i = 0; i < copies; ++i)
            {
                names.push_back("copy_" + std::to_string(i));

                recorders.emplace_back(new RDGTransferPassCmdRecorder(graph.AddTransferPass(names.back())));

                if (i % 4 == 0)
                {
                    AddEmptyReader(graph, names);
                }
            }

            // Fill non-tail passes in reverse order and merge repeated accesses in each pass.
            for (uint32_t i = copies; i-- > 0;)
            {
                recorders[i]->CopyBuffer(buffers[i], buffers[i + 1], {0, 0, 4});

                recorders[i]->CopyBuffer(buffers[i], buffers[i + 1], {4, 4, 4});
            }
        }

        ASSERT_TRUE(graph.End());

        for (uint32_t replay = 0; replay < 2; ++replay)
        {
            for (uint32_t i = 0; i < 8; ++i)
            {
                buffers[0]->bytes[i] = uint8_t(20 * build + 10 * replay + i);
            }

            ASSERT_TRUE(device->ExecuteRenderGraph(graph));

            EXPECT_TRUE(std::equal(buffers[0]->bytes.begin(), buffers[0]->bytes.begin() + 8, buffers.back()->bytes.begin()));

            const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

            ASSERT_EQ(sample.nodes.size(), names.size());

            EXPECT_EQ(sample.totals.reads, copies);

            EXPECT_EQ(sample.totals.writes, copies);

            EXPECT_EQ(sample.dependencyEdges, copies - 1);

            for (uint32_t i = 0; i < names.size(); ++i)
            {
                ASSERT_GE(sample.nodes[i].id, 0);

                ASSERT_LT(size_t(sample.nodes[i].id), names.size());

                EXPECT_EQ(sample.nodes[i].name, names[sample.nodes[i].id]);

                EXPECT_EQ(sample.nodes[i].order, i);
            }

            EXPECT_EQ(sample.issues[size_t(RDGMetricIssue::eOrdering)], 0u);

            EXPECT_TRUE(graph.GetWarnings().empty());
        }
    }

    ASSERT_TRUE(graph.Begin());

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(metrics.GetLastSnapshot().nodeCount, 0u);

    for (TestBuffer* buffer : buffers)
    {
        device->DestroyBuffer(buffer);
    }
}

TEST_F(RenderCoreTest, CompatibleBufferReadersRetainAllWriterDependencies)
{
    CreateTestShaderProgram(device, "readers");

    RDGMetrics& metrics = device->GetRDGMetrics();

    RDGMetricsOptions options;

    options.logging.sampleEvery = 1;

    options.logging.minInterval = std::chrono::milliseconds(0);

    metrics.Configure(options);

    metrics.SetSink({});

    TestBuffer* shared         = Buffer();

    TestBuffer* source         = Buffer();

    constexpr uint32_t readers = 256;

    RenderGraph graph(device->GetRDGContext(), "reader_frontier");

    for (const bool initialWriter : {false, true})
    {
        ASSERT_TRUE(graph.Begin());

        graph.GetResourceManager()->ImportBuffer(shared, RDGImportContents::eDefined);

        graph.GetResourceManager()->ImportBuffer(source, RDGImportContents::eDefined);

        if (initialWriter)
        {
            graph.AddTransferPass("initial_writer").CopyBuffer(source, shared, {0, 0, 64});
        }

        for (uint32_t i = 0; i < readers; ++i)
        {
            RDGGraphicsPassDesc desc;

            desc.SetShaderProgramName("readers");

            desc.BindVertexBuffer(shared);

            if (i % 2)
            {
                desc.BindIndexBuffer(shared); // Different read scopes are still compatible.
            }

            graph.AddGraphicsPass(std::move(desc));
        }

        graph.AddTransferPass("next_writer").CopyBuffer(source, shared, {0, 0, 64});

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

        EXPECT_EQ(sample.dependencyEdges, initialWriter ? 2 * readers + 1 : readers);

        EXPECT_EQ(sample.reorderedNodes, 0u);

        for (RDGMetricIssue const issue : {RDGMetricIssue::eOrdering, RDGMetricIssue::eMissingBarrier,
                                           RDGMetricIssue::eStageCoverage, RDGMetricIssue::eAccessCoverage})
        {
            EXPECT_EQ(sample.issues[size_t(issue)], 0u) << RDGMetrics::Format(sample);
        }

        bool keptBothScopes = false;

        for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
        {
            bool vertex = false, index = false;

            for (const RHIBufferTransition& transition : batch.buffers)
            {
                if (transition.pBuffer == shared && transition.newUsage == RHIBufferUsage::eTransferDst)
                {
                    vertex |= transition.oldUsage == RHIBufferUsage::eVertexBuffer;

                    index  |= transition.oldUsage == RHIBufferUsage::eIndexBuffer;
                }
            }

            keptBothScopes |= vertex && index;
        }

        EXPECT_TRUE(keptBothScopes);

        rhi->graphics.barrierBatches.clear();
    }

    device->DestroyBuffer(shared);

    device->DestroyBuffer(source);
}

static void AddTextureReaders(RenderGraph& graph, RHITexture* shared, uint32_t readers)
{
    for (uint32_t i = 0; i < readers; ++i)
    {
        RDGComputePassDesc desc;

        desc.SetShaderProgramName("texture_compute");

        desc.BindSampledTexture("texture", nullptr, shared->GetDefaultView());

        graph.AddComputePass(std::move(desc));
    }
}

TEST_F(RenderCoreTest, TextureReaderGroupsFlushAtLayoutChangesAndWrites)
{
    ShaderProgram* shader = CreateTestShaderProgram(device, "texture_compute");

    static_cast<TestShader*>(shader->GetShader())->SetDescriptorStages("texture", RHIShaderStageFlagBits::eCompute);

    RDGMetrics& metrics = device->GetRDGMetrics();

    RDGMetricsOptions options;

    options.logging.sampleEvery  = 1;

    options.logging.minInterval  = std::chrono::milliseconds(0);

    options.includeTransferNodes = true;

    options.maxNodeDetails       = 128;

    metrics.Configure(options);

    metrics.SetSink({});

    RHITexture* shared         = Texture();

    RHITexture* destination    = Texture();

    constexpr uint32_t readers = 32;

    RenderGraph graph(device->GetRDGContext(), "texture_reader_groups");

    ASSERT_TRUE(graph.Begin());

    graph.AddTransferPass("initialize").ClearTexture(shared, {});

    AddTextureReaders(graph, shared, readers);

    RHITextureCopyRegion region{};

    region.size = {8, 8, 1};

    region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    graph.AddTransferPass("transfer_reader").CopyTexture(shared, destination, MakeVecView(&region, 1));

    graph.AddTransferPass("overwrite").ClearTexture(shared, {});

    AddTextureReaders(graph, shared, readers);

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    const RDGMetricsSnapshot& sample = metrics.GetLastSnapshot();

    EXPECT_EQ(sample.dependencyEdges, 3 * readers + 3);

    ASSERT_EQ(sample.nodes.size(), 2 * readers + 3);

    EXPECT_EQ(sample.reorderedNodes, 0u);

    for (RDGMetricIssue const issue :
         {RDGMetricIssue::eOrdering, RDGMetricIssue::eMissingBarrier, RDGMetricIssue::eStageCoverage,
          RDGMetricIssue::eAccessCoverage, RDGMetricIssue::eLayoutMismatch})
    {
        EXPECT_EQ(sample.issues[size_t(issue)], 0u) << RDGMetrics::Format(sample);
    }

    EXPECT_TRUE(graph.GetWarnings().empty());

    device->DestroyTexture(shared);

    device->DestroyTexture(destination);
}

TEST_F(RenderCoreTest, VersionsScheduleLaterProducersAndProtectScratchReaders)
{
    CaptureVersionGraph(device);

    TestBuffer* input1  = Buffer();

    TestBuffer* input2  = Buffer();

    TestBuffer* result1 = Buffer();

    TestBuffer* result2 = Buffer();

    std::fill(input1->bytes.begin(), input1->bytes.end(), uint8_t(11));

    std::fill(input2->bytes.begin(), input2->bytes.end(), uint8_t(77));

    RenderGraph graph(device->GetRDGContext(), "versioned_scratch");

    for (uint32_t build = 0; build < 2; ++build)
    {
        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        const RDGBuffer source1       = resources->ImportHostWrittenBuffer(input1);

        const RDGBuffer source2       = resources->ImportHostWrittenBuffer(input2);

        const RDGBuffer output1       = resources->ImportBuffer(result1);

        const RDGBuffer output2       = resources->ImportBuffer(result2);

        const RDGBuffer base          = resources->CreateBuffer(LogicalBuffer());

        const RDGBuffer first         = resources->CreateVersion(base);

        const RDGBuffer second        = resources->CreateVersion(first);

        ASSERT_TRUE(first);

        ASSERT_TRUE(second);

        EXPECT_NE(first, second);

        graph.AddTransferPass("consume_first").CopyBuffer(first, output1, {0, 0, 64});

        graph.AddTransferPass("consume_second").CopyBuffer(second, output2, {0, 0, 64});

        graph.AddTransferPass("produce_second").CopyBuffer(source2, second, {0, 0, 64});

        graph.AddTransferPass("produce_first").CopyBuffer(source1, first, {0, 0, 64});

        RDGExtractedBuffer extracted = resources->QueueBufferExtraction(second);

        ASSERT_TRUE(graph.End());

        for (uint32_t replay = 0; replay < 2; ++replay)
        {
            device->GetRDGMetrics().RequestCapture(true);

            ASSERT_TRUE(device->ExecuteRenderGraph(graph));

            EXPECT_EQ(result1->bytes, input1->bytes);

            EXPECT_EQ(result2->bytes, input2->bytes);

            ASSERT_TRUE(extracted);

            EXPECT_EQ(static_cast<TestBuffer*>(extracted.Get())->bytes, input2->bytes);

            EXPECT_EQ(DescribeResource(resources, first).physicalStableId, extracted.Get()->GetStableId());

            EXPECT_EQ(DescribeResource(resources, second).physicalStableId, extracted.Get()->GetStableId());

            EXPECT_EQ(CapturedOrder(device), (std::vector<int32_t>{3, 0, 2, 1, 4}));

            EXPECT_TRUE(graph.GetWarnings().empty());
        }

        bool war = false, waw = false, producer = false;

        for (RDGDependency const& edge : graph.GetDependencies())
        {
            EXPECT_EQ(edge.bufferSize, 64u);

            war      |= edge.source == RDG_ID(0) && edge.destination == RDG_ID(2)
                     && edge.reason == RDGDependencyReason::eWriteAfterRead && edge.version == 1;

            waw      |= edge.source == RDG_ID(3) && edge.destination == RDG_ID(2)
                     && edge.reason == RDGDependencyReason::eWriteAfterWrite && edge.version == 2;

            producer |= edge.source == RDG_ID(3) && edge.destination == RDG_ID(0)
                     && edge.reason == RDGDependencyReason::eVersionProducer && edge.version == 1;
        }

        EXPECT_TRUE(war);

        EXPECT_TRUE(waw);

        EXPECT_TRUE(producer);
    }

    ASSERT_TRUE(graph.Reset());

    EXPECT_TRUE(graph.GetDependencies().empty());

    for (TestBuffer* buffer : {input1, input2, result1, result2})
    {
        device->DestroyBuffer(buffer);
    }
}

TEST_F(RenderCoreTest, VersionsConnectAttachmentsCopiesViewsAndLoadPredecessors)
{
    CaptureVersionGraph(device);

    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "versioned_texture");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGTexture first        = resources->CreateVersion(resources->CreateTexture(LogicalTexture()));

    const RDGTexture second       = resources->CreateVersion(first);

    const RDGTexture copied       = resources->CreateTexture(LogicalTexture());

    const RDGTextureViewDesc view{RHITextureSubresourceRange::Color()};

    RHITextureCopyRegion region{};

    region.size = {8, 8, 1};

    region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    graph.AddTransferPass("copy_first").NeverCull().CopyTexture(first, copied, MakeVecView(&region, 1));

    RDGGraphicsPassDesc load;

    load.SetShaderProgramName("intent");

    load.SetPassTag("load_second");

    load.SetRenderArea(0, 0, 8, 8);

    load.AddColorOutput(second, RHIRenderTargetLoadOp::eLoad);

    graph.AddGraphicsPass(load);

    RDGComputePassDesc sample = IntentPass("sample_second");

    sample.BindSampledTexture("texture", nullptr, second, view);

    graph.AddComputePass(sample);

    RDGGraphicsPassDesc clear;

    clear.SetShaderProgramName("intent");

    clear.SetPassTag("produce_first");

    clear.SetRenderArea(0, 0, 8, 8);

    clear.AddColorOutput(first);

    graph.AddGraphicsPass(clear);

    RDGExtractedTexture extracted = resources->QueueTextureExtraction(second);

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(CapturedOrder(device), (std::vector<int32_t>{3, 0, 1, 2, 4}));

    ASSERT_TRUE(extracted);

    EXPECT_EQ(DescribeResource(resources, first).physicalStableId, extracted.Get()->GetStableId());

    EXPECT_TRUE(graph.GetWarnings().empty());

    EXPECT_EQ(rhi->graphics.renderingLayouts.size(), 2u);
}

TEST_F(RenderCoreTest, VersionFailuresRejectMissingDuplicateAndCyclicProducersBeforeAllocation)
{
    CreateTestShaderProgram(device, "intent");

    for (uint32_t kind = 0; kind < 3; ++kind)
    {
        SCOPED_TRACE(kind);

        RenderGraph graph(device->GetRDGContext(), "invalid_versions");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        RDGBufferDesc desc            = LogicalBuffer();

        desc.name                     = "scratch_a";

        const RDGBuffer a             = resources->CreateVersion(resources->CreateBuffer(desc));

        RDGComputePassDesc first      = IntentPass("first");

        if (kind == 0)
        {
            first.BindStorageBuffer("read_buffer", a, RDGContentGuarantee::eNone);
        }
        else
        {
            first.BindStorageBuffer("write_buffer", a, RDGContentGuarantee::eFullWrite);
        }

        if (kind == 2)
        {
            desc.name         = "scratch_b";

            const RDGBuffer b = resources->CreateVersion(resources->CreateBuffer(desc));

            first.BindUniformBuffer("value", b);

            RDGComputePassDesc second = IntentPass("second");

            second.BindStorageBuffer("write_buffer", b, RDGContentGuarantee::eFullWrite);

            second.BindUniformBuffer("value", a);

            graph.AddComputePass(first);

            graph.AddComputePass(second);
        }
        else
        {
            graph.AddComputePass(first);

            if (kind == 1)
            {
                first.SetPassTag("second");

                graph.AddComputePass(first);
            }
        }

        ASSERT_TRUE(graph.End());

        const uint32_t pipelines                = rhi->pipelineCount;

        const std::array<uint64_t, 3> submitted = rhi->submitted;

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(graph.GetResult().code, kind == 0   ? RDGErrorCode::eMissingProducer
                                          : kind == 1 ? RDGErrorCode::eDuplicateProducer
                                                      : RDGErrorCode::eDependencyCycle);

        EXPECT_EQ(DescribeResource(resources, a).physicalStableId, 0u);

        EXPECT_EQ(rhi->pipelineCount, pipelines);

        EXPECT_EQ(rhi->submitted, submitted);

        EXPECT_NE(graph.GetResult().message.find("scratch_a"), std::string::npos);

        if (kind != 0)
        {
            EXPECT_NE(graph.GetResult().message.find("first"), std::string::npos);

            EXPECT_NE(graph.GetResult().message.find("second"), std::string::npos);
        }

        if (kind == 2)
        {
            EXPECT_NE(graph.GetResult().message.find("scratch_b"), std::string::npos);

            EXPECT_NE(graph.GetResult().message.find("producer"), std::string::npos);

            EXPECT_NE(graph.GetResult().message.find("v1"), std::string::npos);
        }
    }
}

TEST_F(RenderCoreTest, InitialVersionsAndAutomaticImportsKeepOldContents)
{
    CaptureVersionGraph(device);

    TestBuffer* shared    = Buffer();

    TestBuffer* source    = Buffer();

    TestBuffer* oldResult = Buffer();

    TestBuffer* newResult = Buffer();

    std::fill(source->bytes.begin(), source->bytes.end(), uint8_t(91));

    for (const bool versionInitial : {false, true})
    {
        std::fill(shared->bytes.begin(), shared->bytes.end(), uint8_t(13));

        RenderGraph graph(device->GetRDGContext(), "initial_contents_order");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        const RDGBuffer base          = resources->ImportBuffer(shared, RDGImportContents::eDefined);

        const RDGBuffer initial       = versionInitial ? resources->InitialVersion(base) : base;

        const RDGBuffer target        = versionInitial ? resources->CreateVersion(initial) : base;

        const RDGBuffer input         = resources->ImportHostWrittenBuffer(source);

        const RDGBuffer output1       = resources->ImportBuffer(oldResult);

        const RDGBuffer output2       = resources->ImportBuffer(newResult);

        const RDGBuffer future        = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

        graph.AddTransferPass("old_read").CopyBuffer(initial, output1, {0, 0, 64});

        graph.AddTransferPass("overwrite").CopyBuffer(future, target, {0, 0, 64});

        graph.AddTransferPass("new_read").CopyBuffer(target, output2, {0, 0, 64});

        graph.AddTransferPass("late_producer").CopyBuffer(input, future, {0, 0, 64});

        ASSERT_TRUE(graph.End());

        device->GetRDGMetrics().RequestCapture(true);

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(CapturedOrder(device), (std::vector<int32_t>{0, 3, 1, 2}));

        EXPECT_EQ(oldResult->bytes[0], 13);

        EXPECT_EQ(newResult->bytes[0], 91);
    }

    for (TestBuffer* buffer : {shared, source, oldResult, newResult})
    {
        device->DestroyBuffer(buffer);
    }
}

TEST_F(RenderCoreTest, VersionDeclarationsRejectBranchesMixedAccessesAndSamePassAmbiguity)
{
    CreateTestShaderProgram(device, "intent");

    for (uint32_t kind = 0; kind < 5; ++kind)
    {
        SCOPED_TRACE(kind);

        RenderGraph graph(device->GetRDGContext(), "ambiguous_versions");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        const RDGBuffer base          = resources->CreateBuffer(LogicalBuffer());

        const RDGBuffer initial       = resources->InitialVersion(base);

        const RDGBuffer first         = resources->CreateVersion(initial);

        RDGComputePassDesc pass       = IntentPass();

        if (kind == 0)
        {
            EXPECT_FALSE(resources->CreateVersion(initial));
        }
        else if (kind == 1) // Initial contents are never a writable version.
        {
            pass.BindStorageBuffer("write_buffer", initial, RDGContentGuarantee::eFullWrite);

            graph.AddComputePass(pass);
        }
        else
        {
            pass.BindStorageBuffer("write_buffer", first, RDGContentGuarantee::eFullWrite);

            if (kind == 2)
            {
                pass.BindUniformBuffer("value", base);
            }

            if (kind == 3)
            {
                pass.BindUniformBuffer("value", first); // Reads its own output.
            }

            graph.AddComputePass(pass);

            if (kind == 4)
            {
                const RDGBuffer second = resources->CreateVersion(first);

                // One pass cannot produce two values of the same allocation.
                const RDGBuffer input               = resources->CreateBuffer(LogicalBuffer());

                RDGTransferPassCmdRecorder recorder = graph.AddTransferPass("two_versions");

                recorder.CopyBuffer(input, second, {0, 32, 16});

                recorder.CopyBuffer(input, first, {0, 48, 16});
            }

            if (graph.GetResult())
            {
                ASSERT_TRUE(graph.End());

                EXPECT_FALSE(device->ExecuteRenderGraph(graph));
            }
        }

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eVersion);
    }
}

TEST_F(RenderCoreTest, VersionExtractionMustSelectTheFinalValueAndResourcesExpire)
{
    TestBuffer* source = Buffer();

    RenderGraph graph(device->GetRDGContext(), "version_lifetimes");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer input         = resources->ImportHostWrittenBuffer(source);

    const RDGBuffer first         = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

    RDGExtractedBuffer extracted  = resources->QueueBufferExtraction(first);

    const RDGBuffer second        = resources->CreateVersion(first); // Also invalidates an earlier extraction request.

    graph.AddTransferPass("one").CopyBuffer(input, first, {0, 0, 64});

    graph.AddTransferPass("two").CopyBuffer(input, second, {0, 0, 64});

    EXPECT_FALSE(graph.End());

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eExport);

    EXPECT_FALSE(extracted);

    ASSERT_TRUE(graph.Begin());

    EXPECT_FALSE(resources->IsValid(second));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

    RenderGraph foreign(device->GetRDGContext(), "foreign_version");

    ASSERT_TRUE(foreign.Begin());

    EXPECT_FALSE(foreign.GetResourceManager()->IsValid(first));

    EXPECT_EQ(foreign.GetResult().code, RDGErrorCode::eLifecycle);

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, VersionReadModifyWriteStillRequiresInitializedPredecessor)
{
    CreateTestShaderProgram(device, "intent");

    for (const bool initialize : {false, true})
    {
        RenderGraph graph(device->GetRDGContext(), "version_rmw");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        const RDGBuffer first         = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

        const RDGBuffer target        = initialize ? resources->CreateVersion(first) : first;

        RDGComputePassDesc read       = IntentPass("consumer");

        read.BindStorageBuffer("read_buffer", target, RDGContentGuarantee::eNone);

        graph.AddComputePass(read);

        RDGComputePassDesc rmw = IntentPass("rmw");

        rmw.BindStorageBuffer("buffer", target, RDGContentGuarantee::eNone);

        graph.AddComputePass(rmw);

        if (initialize)
        {
            RDGComputePassDesc write = IntentPass("initialize");

            write.BindStorageBuffer("write_buffer", first, RDGContentGuarantee::eFullWrite);

            graph.AddComputePass(write);
        }

        ASSERT_TRUE(graph.End());

        EXPECT_EQ(device->ExecuteRenderGraph(graph), initialize);

        if (!initialize)
        {
            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
        }
    }
}

TEST_F(RenderCoreTest, VersionAliasesCannotBypassOverlappingCopyValidation)
{
    RenderGraph graph(device->GetRDGContext(), "version_copy_alias");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer initial       = resources->InitialVersion(resources->CreateBuffer(LogicalBuffer()));

    const RDGBuffer next          = resources->CreateVersion(initial);

    graph.AddTransferPass("overlap").CopyBuffer(initial, next, {0, 0, 16});

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eRange);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));
}

TEST_F(RenderCoreTest, TextureReadersChangeLayoutsInVersionScheduledOrder)
{
    CaptureVersionGraph(device);

    CreateTestShaderProgram(device, "intent");

    RHITexture* texture = Texture();

    RHITexture* copy    = Texture();

    RenderGraph graph(device->GetRDGContext(), "version_layout_order");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGTexture image        = resources->ImportTexture(texture, RDGImportContents::eDefined);

    const RDGTexture destination  = resources->ImportTexture(copy);

    const RDGBuffer future        = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

    RHITextureCopyRegion region{};

    region.size = {8, 8, 1};

    region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    const RDGBuffer bufferCopy = resources->CreateBuffer(LogicalBuffer());

    graph.AddTransferPass("delayed_transfer_read")
        .CopyTexture(image, destination, MakeVecView(&region, 1))
        .CopyBuffer(future, bufferCopy, {0, 0, 64});

    RDGComputePassDesc delayed = IntentPass("delayed_layout_change");

    delayed.BindSampledTexture("texture", nullptr, image);

    graph.AddComputePass(delayed);

    RDGComputePassDesc reader = IntentPass("same_layout_reader");

    reader.BindSampledTexture("texture", nullptr, image);

    graph.AddComputePass(reader);

    RDGComputePassDesc producer = IntentPass("future_producer");

    producer.BindStorageBuffer("write_buffer", future, RDGContentGuarantee::eFullWrite);

    graph.AddComputePass(producer);

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(CapturedOrder(device), (std::vector<int32_t>{1, 2, 3, 0}));

    ASSERT_EQ(graph.GetDependencies().size(), 1u);

    EXPECT_EQ(graph.GetDependencies()[0].source, RDG_ID(3));

    EXPECT_EQ(graph.GetDependencies()[0].destination, RDG_ID(0));

    EXPECT_EQ(graph.GetDependencies()[0].version, 1);

    device->DestroyTexture(texture);

    device->DestroyTexture(copy);
}

TEST_F(RenderCoreTest, VersionSchedulesMatchValueOracleAcrossShuffledDeclarations)
{
    CaptureVersionGraph(device);

    std::mt19937 random(0x3b2026);

    std::array<TestBuffer*, 3> inputs;

    std::array<TestBuffer*, 6> outputs;

    for (uint32_t i = 0; i < inputs.size(); ++i)
    {
        inputs[i] = Buffer();

        std::fill(inputs[i]->bytes.begin(), inputs[i]->bytes.end(), uint8_t(31 * (i + 1)));
    }

    for (TestBuffer*& output : outputs)
    {
        output = Buffer();
    }

    RenderGraph graph(device->GetRDGContext(), "shuffled_versions");

    for (uint32_t trial = 0; trial < 48; ++trial)
    {
        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        std::array<RDGBuffer, 3> versions;

        RDGBuffer previous = resources->CreateBuffer(LogicalBuffer());

        for (RDGBuffer& version : versions)
        {
            version  = resources->CreateVersion(previous);

            previous = version;
        }

        std::array<RDGBuffer, 3> sources;

        std::array<RDGBuffer, 6> destinations;

        for (uint32_t i = 0; i < inputs.size(); ++i)
        {
            sources[i] = resources->ImportHostWrittenBuffer(inputs[i]);
        }

        for (uint32_t i = 0; i < outputs.size(); ++i)
        {
            destinations[i] = resources->ImportBuffer(outputs[i]);
        }

        // Each value has one producer followed semantically by two independent consumers.
        std::array<uint32_t, 9> declarations;

        std::iota(declarations.begin(), declarations.end(), 0);

        std::shuffle(declarations.begin(), declarations.end(), random);

        for (uint32_t op : declarations)
        {
            const uint32_t value = op / 3;

            if (op % 3 == 0)
            {
                graph.AddTransferPass("writer").CopyBuffer(sources[value], versions[value], {0, 0, 64});
            }
            else
            {
                graph.AddTransferPass("reader").CopyBuffer(versions[value], destinations[2 * value + op % 3 - 1], {0, 0, 64});
            }
        }

        ASSERT_TRUE(graph.End());

        device->GetRDGMetrics().RequestCapture(true);

        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << "trial=" << trial;

        for (uint32_t i = 0; i < outputs.size(); ++i)
        {
            EXPECT_EQ(outputs[i]->bytes, inputs[i / 2]->bytes);
        }

        const std::vector<int32_t> order = CapturedOrder(device);

        ASSERT_EQ(order.size(), declarations.size());

        std::array<uint32_t, 9> position;

        for (uint32_t i = 0; i < order.size(); ++i)
        {
            position[declarations[order[i]]] = i;
        }

        for (uint32_t value = 0; value < versions.size(); ++value)
        {
            EXPECT_LT(position[3 * value], position[3 * value + 1]);

            EXPECT_LT(position[3 * value], position[3 * value + 2]);

            if (value != 2)
            {
                EXPECT_LT(position[3 * value + 1], position[3 * value + 3]);

                EXPECT_LT(position[3 * value + 2], position[3 * value + 3]);
            }
        }
    }

    for (TestBuffer* buffer : inputs)
    {
        device->DestroyBuffer(buffer);
    }

    for (TestBuffer* buffer : outputs)
    {
        device->DestroyBuffer(buffer);
    }
}

TEST_F(RenderCoreTest, VersionTransferPassCannotReadPredecessorAfterOverwritingIt)
{
    TestBuffer* source = Buffer();

    TestBuffer* result = Buffer();

    RenderGraph graph(device->GetRDGContext(), "version_transfer_alias");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer initial       = resources->InitialVersion(resources->CreateBuffer(LogicalBuffer()));

    const RDGBuffer next          = resources->CreateVersion(initial);

    const RDGBuffer input         = resources->ImportHostWrittenBuffer(source);

    const RDGBuffer output        = resources->ImportBuffer(result);

    graph.AddTransferPass("overwrite_then_read_old")
        .CopyBuffer(input, next, {0, 0, 64})
        .CopyBuffer(initial, output, {0, 0, 64});

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eVersion);

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    device->DestroyBuffer(source);

    device->DestroyBuffer(result);
}

TEST_F(RenderCoreTest, VersionedCallbackFailureDoesNotPublishExtractionOrCommitContents)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* source = Buffer();

    RenderGraph graph(device->GetRDGContext(), "version_failure_rollback");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer input         = resources->ImportHostWrittenBuffer(source);

    const RDGBuffer version       = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

    RDGComputePassDesc read       = IntentPass("failing_consumer");

    read.BindStorageBuffer("read_buffer", version, RDGContentGuarantee::eNone);

    graph.AddComputePass(read).RecordPassCommands(
        [](RDGPassCmdEncoder& encoder) { encoder.Fail(RDGErrorCode::eCallback, "version consumer failed"); });

    graph.AddTransferPass("late_producer").CopyBuffer(input, version, {0, 0, 64});

    RDGExtractedBuffer output = resources->QueueBufferExtraction(version);

    ASSERT_TRUE(graph.End());

    const std::array<uint64_t, 3> submitted = rhi->submitted;

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eCallback);

    EXPECT_FALSE(output);

    EXPECT_EQ(rhi->submitted, submitted);

    EXPECT_EQ(DescribeResource(resources, version).physicalStableId, 0u);

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, CompatibleTextureReadersCanReorderForAnotherVersionsProducer)
{
    CaptureVersionGraph(device);

    CreateTestShaderProgram(device, "intent");

    RHITexture* texture = Texture();

    RHITexture* copy    = Texture();

    RenderGraph graph(device->GetRDGContext(), "compatible_version_readers");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGTexture image        = resources->ImportTexture(texture, RDGImportContents::eDefined);

    const RDGTexture destination  = resources->ImportTexture(copy);

    const RDGBuffer value         = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

    RHITextureCopyRegion region{};

    region.size = {8, 8, 1};

    region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    graph.AddTransferPass("transfer_layout").CopyTexture(image, destination, MakeVecView(&region, 1));

    RDGComputePassDesc consumer = IntentPass("sample_and_consume");

    consumer.BindSampledTexture("texture", nullptr, image);

    consumer.BindUniformBuffer("value", value);

    graph.AddComputePass(consumer);

    RDGComputePassDesc producer = IntentPass("sample_and_produce");

    producer.BindSampledTexture("texture", nullptr, image);

    producer.BindStorageBuffer("write_buffer", value, RDGContentGuarantee::eFullWrite);

    graph.AddComputePass(producer);

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(CapturedOrder(device), (std::vector<int32_t>{0, 2, 1}));

    device->DestroyTexture(texture);

    device->DestroyTexture(copy);
}

TEST_F(RenderCoreTest, ReadyWorkDoesNotPrioritizeLowerNodeIds)
{
    CaptureVersionGraph(device);

    TestBuffer* input  = Buffer();

    TestBuffer* output = Buffer();

    std::fill(input->bytes.begin(), input->bytes.end(), uint8_t(43));

    RenderGraph graph(device->GetRDGContext(), "ready_work_queue");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer source        = resources->ImportHostWrittenBuffer(input);

    const RDGBuffer result        = resources->ImportBuffer(output);

    const RDGBuffer value         = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

    graph.AddTransferPass("consumer").CopyBuffer(value, result, {0, 0, 64}); // ID 0

    graph.AddTransferPass("producer").CopyBuffer(source, value, {0, 0, 64}); // ID 1

    graph.AddTransferPass("independent").NeverCull(); // ID 2 is already ready when ID 0 becomes ready.

    ASSERT_TRUE(graph.End());

    device->GetRDGMetrics().RequestCapture(true);

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(CapturedOrder(device), (std::vector<int32_t>{1, 2, 0}));

    EXPECT_EQ(output->bytes, input->bytes);

    device->DestroyBuffer(input);

    device->DestroyBuffer(output);
}

TEST_F(RenderCoreTest, AutomaticAndExplicitDeclarationsProduceTheSameVersionDependencies)
{
    CaptureVersionGraph(device);

    TestBuffer* input        = Buffer();

    TestBuffer* firstResult  = Buffer();

    TestBuffer* secondResult = Buffer();

    std::fill(input->bytes.begin(), input->bytes.end(), uint8_t(62));

    std::vector<std::array<int32_t, 5>> expected;

    for (const bool explicitVersions : {false, true})
    {
        RenderGraph graph(device->GetRDGContext(), "unified_version_dependencies");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        const RDGBuffer source        = resources->ImportHostWrittenBuffer(input);

        const RDGBuffer firstOutput   = resources->ImportBuffer(firstResult);

        const RDGBuffer secondOutput  = resources->ImportBuffer(secondResult);

        const RDGBuffer base          = resources->CreateBuffer(LogicalBuffer());

        const RDGBuffer first         = explicitVersions ? resources->CreateVersion(base) : base;

        const RDGBuffer second        = explicitVersions ? resources->CreateVersion(first) : base;

        graph.AddTransferPass("produce_first").CopyBuffer(source, first, {0, 0, 64});

        graph.AddTransferPass("read_first").CopyBuffer(first, firstOutput, {0, 0, 64});

        graph.AddTransferPass("produce_second").CopyBuffer(source, second, {0, 0, 64});

        graph.AddTransferPass("read_second").CopyBuffer(second, secondOutput, {0, 0, 64});

        RDGExtractedBuffer extracted = resources->QueueBufferExtraction(second);

        ASSERT_TRUE(graph.End());

        device->GetRDGMetrics().RequestCapture(true);

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(firstResult->bytes, input->bytes);

        EXPECT_EQ(secondResult->bytes, input->bytes);

        ASSERT_TRUE(extracted);

        CapturedOrder(device);

        std::vector<std::array<int32_t, 5>> dependencies;

        for (RDGDependency const& edge : graph.GetDependencies())
        {
            EXPECT_GE(edge.version, 0);

            dependencies.push_back({edge.source, edge.destination, edge.resourceId, edge.version, int32_t(edge.reason)});
        }

        std::sort(dependencies.begin(), dependencies.end());

        if (!explicitVersions)
        {
            expected = dependencies;
        }
        else
        {
            EXPECT_EQ(dependencies, expected);
        }
    }

    for (TestBuffer* buffer : {input, firstResult, secondResult})
    {
        device->DestroyBuffer(buffer);
    }
}

TEST_F(RenderCoreTest, DifferentTextureLayoutsCannotCreateAFalseVersionCycle)
{
    CaptureVersionGraph(device);

    CreateTestShaderProgram(device, "intent");

    RHITexture* texture = Texture();

    RHITexture* copy    = Texture();

    for (const bool explicitImage : {false, true})
    {
        RenderGraph graph(device->GetRDGContext(), "read_layouts_are_not_value_dependencies");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        const RDGTexture base         = resources->ImportTexture(texture, RDGImportContents::eDefined);

        const RDGTexture image        = explicitImage ? resources->InitialVersion(base) : base;

        const RDGTexture destination  = resources->ImportTexture(copy);

        const RDGBuffer future        = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

        const RDGBuffer output        = resources->CreateBuffer(LogicalBuffer());

        RHITextureCopyRegion region{};

        region.size = {8, 8, 1};

        region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        graph.AddTransferPass("transfer_consumer")
            .CopyTexture(image, destination, MakeVecView(&region, 1))
            .CopyBuffer(future, output, {0, 0, 64});

        RDGComputePassDesc producer = IntentPass("sampled_producer");

        producer.BindSampledTexture("texture", nullptr, image);

        producer.BindStorageBuffer("write_buffer", future, RDGContentGuarantee::eFullWrite);

        graph.AddComputePass(producer);

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(CapturedOrder(device), (std::vector<int32_t>{1, 0}));

        ASSERT_EQ(graph.GetDependencies().size(), 1u);

        EXPECT_EQ(graph.GetDependencies()[0].reason, RDGDependencyReason::eVersionProducer);

        const RDGMetricsSnapshot& sample = device->GetRDGMetrics().GetLastSnapshot();

        for (RDGMetricIssue const issue :
             {RDGMetricIssue::eStageCoverage, RDGMetricIssue::eLayoutMismatch, RDGMetricIssue::eRangeCoverage})
        {
            EXPECT_EQ(sample.issues[size_t(issue)], 0u) << RDGMetrics::Format(sample);
        }

        EXPECT_TRUE(graph.GetWarnings().empty());
    }

    device->DestroyTexture(texture);

    device->DestroyTexture(copy);
}

static void AddAutomaticReader(RenderGraph& graph, RDGBuffer base)
{
    RDGComputePassDesc reader = IntentPass("automatic_reader");

    reader.BindUniformBuffer("value", base);

    graph.AddComputePass(reader);
}

TEST_F(RenderCoreTest, AutomaticDeclarationsCannotSilentlySelectAnExplicitVersion)
{
    CreateTestShaderProgram(device, "intent");

    for (const bool automaticFirst : {false, true})
    {
        RenderGraph graph(device->GetRDGContext(), "ambiguous_value_selection");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        const RDGBuffer base          = resources->CreateBuffer(LogicalBuffer());

        if (automaticFirst)
        {
            AddAutomaticReader(graph, base);
        }

        const RDGBuffer value     = resources->CreateVersion(base);

        RDGComputePassDesc writer = IntentPass("explicit_writer");

        writer.BindStorageBuffer("write_buffer", value, RDGContentGuarantee::eFullWrite);

        graph.AddComputePass(writer);

        if (!automaticFirst)
        {
            AddAutomaticReader(graph, base);
        }

        const uint32_t pipelines = rhi->pipelineCount;

        EXPECT_FALSE(graph.End());

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eVersion);

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(rhi->pipelineCount, pipelines);

        EXPECT_EQ(DescribeResource(resources, base).physicalStableId, 0u);
    }
}

TEST_F(RenderCoreTest, LogicalShaderArraysPreserveVersionsViewsAndElementIndices)
{
    TestShader* shader = static_cast<TestShader*>(CreateTestShaderProgram(device, "intent")->GetShader());

    shader->SetDescriptorArray("write_image", 2);

    shader->SetDescriptorArray("read_buffer", 2);

    shader->SetDescriptorArray("value", 2, 16);

    TestBuffer* input = Buffer();

    std::fill(input->bytes.begin(), input->bytes.end(), uint8_t(57));

    RenderGraph graph(device->GetRDGContext(), "logical_arrays");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    RDGBuffer source              = resources->ImportHostWrittenBuffer(input);

    std::array<RDGTexture, 2> textures;

    std::array<RDGBuffer, 2> buffers;

    std::array<RDGTextureViewDesc, 2> views;

    for (uint32_t i = 0; i < 2; ++i)
    {
        textures[i]                      = resources->CreateVersion(resources->CreateTexture(LogicalTexture(3)));

        buffers[i]                       = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

        RHITextureSubresourceRange range = RHITextureSubresourceRange::Color();

        range.baseMipLevel               = i + 1;

        views[i]                         = RDGTextureViewDesc{range};
    }

    const std::array<RDGTexture, 2> savedTextures = textures;

    const std::array<RDGBuffer, 2> savedBuffers   = buffers;

    RDGComputePassDesc read                       = IntentPass("array_consumer");

    read.BindSampledTexture("uTextureArray", nullptr, MakeVecView(textures), MakeVecView(views));

    read.BindStorageBuffer("read_buffer", MakeVecView(buffers));

    read.BindUniformBuffer("value", MakeVecView(savedBuffers));

    graph.AddComputePass(std::move(read));

    RDGComputePassDesc write = IntentPass("array_producer");

    write.BindStorageImage("write_image", MakeVecView(textures), RDGContentGuarantee::eFullWrite, MakeVecView(views));

    graph.AddComputePass(std::move(write));

    for (RDGBuffer buffer : buffers)
    {
        graph.AddTransferPass("buffer_producer").CopyBuffer(source, buffer, {0, 0, 64});
    }

    // The graph owns copies, including the individual view descriptors.
    textures.fill({});

    buffers.fill({});

    views.fill({});

    ASSERT_TRUE(graph.End());

    for (uint32_t replay = 0; replay < 2; ++replay)
    {
        rhi->graphics.boundResources.clear();

        rhi->graphics.boundArrayIndices.clear();

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ASSERT_EQ(rhi->graphics.boundResources.size(), 8u);

        for (uint32_t i = 0; i < 8; ++i)
        {
            EXPECT_EQ(rhi->graphics.boundArrayIndices[i], i % 2);
        }

        for (uint32_t i = 0; i < 2; ++i)
        {
            RHITextureView* writerView = static_cast<RHITextureView*>(rhi->graphics.boundResources[i]);

            EXPECT_EQ(writerView, rhi->graphics.boundResources[2 + i]);

            EXPECT_EQ(writerView->GetSubResourceRange().baseMipLevel, i + 1);

            EXPECT_EQ(writerView->GetTexture()->GetStableId(), DescribeResource(resources, savedTextures[i]).physicalStableId);

            EXPECT_EQ(rhi->graphics.boundResources[4 + i], rhi->graphics.boundResources[6 + i]);

            EXPECT_EQ(rhi->graphics.boundResources[4 + i]->GetStableId(),
                      DescribeResource(resources, savedBuffers[i]).physicalStableId);

            EXPECT_EQ(static_cast<TestBuffer*>(rhi->graphics.boundResources[4 + i])->bytes, input->bytes);
        }

        EXPECT_TRUE(graph.GetWarnings().empty());
    }

    device->DestroyBuffer(input);
}

TEST_F(RenderCoreTest, LogicalArraysAndViewDescriptorsRejectMalformedSelectionsBeforeAllocation)
{
    CreateTestShaderProgram(device, "intent");

    for (uint32_t scenario = 0; scenario < 7; ++scenario)
    {
        RenderGraph graph(device->GetRDGContext(), "invalid_resource_array");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        std::array<RDGTexture, 2> textures{resources->CreateTexture(LogicalTexture(3)),
                                           resources->CreateTexture(LogicalTexture(3))};

        std::array<RDGTextureViewDesc, 2> views;

        RDGComputePassDesc pass = IntentPass();

        if (scenario == 0)
        {
            pass.BindStorageBuffer("read_buffer", VectorView<RDGBuffer>{});
        }
        else if (scenario == 1)
        {
            std::array<RDGBuffer, 2> buffers{resources->CreateBuffer(LogicalBuffer()),
                                             resources->CreateBuffer(LogicalBuffer())};

            pass.BindStorageBuffer("read_buffer", MakeVecView(buffers)); // Reflected count is one.
        }
        else
        {
            if (scenario == 2)
            {
                textures[1] = {};
            }

            if (scenario == 3)
            {
                views[1] = RDGTextureViewDesc{RHITextureSubresourceRange{}}; // Explicitly empty is not full.
            }

            if (scenario == 4 || scenario == 5)
            {
                RHITextureSubresourceRange range = RHITextureSubresourceRange::Color();

                if (scenario == 4)
                {
                    range.baseMipLevel = 3;
                }
                else
                {
                    range.baseArrayLayer = 1;
                }

                views[1] = RDGTextureViewDesc{range};
            }

            pass.BindSampledTexture("uTextureArray", nullptr, MakeVecView(textures),
                                    MakeVecView(views.data(), scenario == 6 ? 1 : 2));
        }

        graph.AddComputePass(std::move(pass));

        EXPECT_FALSE(graph.End());

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));
    }

    EXPECT_EQ(rhi->textureCreations, 0u);

    EXPECT_EQ(rhi->finalizedLists, 0u);
}

TEST_F(RenderCoreTest, LogicalGeometryAndIndirectCommandsConsumeLaterProducedVersions)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* input          = Buffer();

    const uint32_t arguments[] = {1, 1, 1, 0, 0};

    std::fill(input->bytes.begin(), input->bytes.end(), uint8_t(0));

    std::memcpy(input->bytes.data(), arguments, sizeof(arguments));

    RenderGraph graph(device->GetRDGContext(), "logical_geometry_indirect");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer source        = resources->ImportHostWrittenBuffer(input);

    const RDGBuffer value         = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

    RDGGraphicsPassDesc draw;

    draw.SetShaderProgramName("intent");

    draw.BindVertexBuffer(value);

    draw.BindIndexBuffer(value, DataFormat::eR32UInt, 4);

    draw.UseIndirectBuffer(value);

    graph.AddGraphicsPass(std::move(draw)).RecordPassCommands([value](RDGPassCmdEncoder& encoder) {
        encoder.DrawIndexed(1, 1, 0, 0, 0);

        encoder.DrawIndexedIndirect(value, 0, 1, 20);
    });

    RDGComputePassDesc dispatch = IntentPass();

    dispatch.UseIndirectBuffer(value);

    graph.AddComputePass(std::move(dispatch)).RecordPassCommands([value](RDGPassCmdEncoder& encoder) {
        encoder.DispatchIndirect(value, 0);
    });

    graph.AddTransferPass("argument_producer").CopyBuffer(source, value, {0, 0, 64});

    RDGExtractedBuffer extracted = resources->QueueBufferExtraction(value);

    ASSERT_TRUE(graph.End());

    for (uint32_t replay = 0; replay < 2; ++replay)
    {
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ASSERT_TRUE(extracted);

        EXPECT_EQ(rhi->graphics.vertexBuffers.back(), extracted.Get());

        EXPECT_EQ(rhi->graphics.indirectDraws.back(), extracted.Get());

        EXPECT_EQ(rhi->graphics.indirectDispatches.back(), extracted.Get());

        EXPECT_EQ(static_cast<TestBuffer*>(extracted.Get())->bytes, input->bytes);

        EXPECT_TRUE(graph.GetWarnings().empty());
    }

    device->DestroyBuffer(input);
}

TEST_F(RenderCoreTest, LogicalIndirectCallbacksCannotSubstituteAnUndeclaredVersion)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* source = Buffer();

    for (uint32_t scenario = 0; scenario < 3; ++scenario)
    {
        RenderGraph graph(device->GetRDGContext(), "indirect_version_mismatch");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        RDGBuffer first               = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

        const RDGBuffer saved         = first;

        if (scenario == 2)
        {
            ASSERT_TRUE(graph.Reset());

            ASSERT_TRUE(graph.Begin());

            first = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));
        }

        const RDGBuffer second  = resources->CreateVersion(first);

        const RDGBuffer input   = resources->ImportHostWrittenBuffer(source);

        RDGComputePassDesc pass = IntentPass();

        if (scenario != 0)
        {
            pass.UseIndirectBuffer(first);
        }

        graph.AddComputePass(std::move(pass))
            .RecordPassCommands([selected = scenario == 2 ? saved : second](RDGPassCmdEncoder& encoder) {
                encoder.DispatchIndirect(selected, 0);
            });

        graph.AddTransferPass("first").CopyBuffer(input, first, {0, 0, 64});

        graph.AddTransferPass("second").CopyBuffer(input, second, {0, 0, 64});

        ASSERT_TRUE(graph.End());

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eBinding);
    }

    EXPECT_EQ(rhi->finalizedLists, 0u);

    EXPECT_TRUE(rhi->graphics.indirectDispatches.empty());

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, LogicalUploadsAndMipGenerationPreservePredecessorContents)
{
    TestBuffer* input = Buffer(256);

    std::fill(input->bytes.begin(), input->bytes.end(), uint8_t(73));

    RenderGraph graph(device->GetRDGContext(), "logical_upload_mips");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer source        = resources->ImportHostWrittenBuffer(input);

    const RDGTexture uploaded     = resources->CreateVersion(resources->CreateTexture(LogicalTexture(3)));

    const RDGTexture mipped       = resources->CreateVersion(uploaded);

    RHIBufferTextureCopyRegion region;

    region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

    region.textureSize = {8, 8, 1};

    graph.AddTransferPass("mips").GenerateMipmaps(mipped); // Declared before its base-mip producer.

    graph.AddTransferPass("upload").CopyBufferToTexture(source, uploaded, region);

    RDGTextureDesc required;

    ASSERT_TRUE(resources->GetTextureDesc(mipped, required));

    EXPECT_TRUE(required.usageFlags.HasFlag(RHITextureUsageFlagBits::eTransferSrc));

    EXPECT_TRUE(required.usageFlags.HasFlag(RHITextureUsageFlagBits::eTransferDst));

    RDGExtractedTexture extracted = resources->QueueTextureExtraction(mipped);

    ASSERT_TRUE(graph.End());

    for (uint32_t replay = 0; replay < 2; ++replay)
    {
        rhi->graphics.blits.clear();

        rhi->graphics.textureCopies.clear();

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ASSERT_TRUE(extracted);

        EXPECT_EQ(rhi->graphics.textureCopies.size(), 1u);

        EXPECT_EQ(rhi->graphics.blits.size(), 2u);

        EXPECT_EQ(DescribeResource(resources, uploaded).physicalStableId, extracted.Get()->GetStableId());

        EXPECT_TRUE(graph.GetWarnings().empty());
    }

    device->DestroyBuffer(input);
}

TEST_F(RenderCoreTest, LogicalUploadsAndMipGenerationRejectMissingOrPartialSources)
{
    TestBuffer* input = Buffer(256);

    for (uint32_t scenario = 0; scenario < 4; ++scenario)
    {
        RenderGraph graph(device->GetRDGContext(), "invalid_logical_upload");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        const RDGBuffer source        = scenario == 0 ? resources->ImportBuffer(input, RDGImportContents::eUndefined)
                                                      : resources->ImportHostWrittenBuffer(input);

        const RDGTexture uploaded     = resources->CreateVersion(resources->CreateTexture(LogicalTexture(3)));

        RHIBufferTextureCopyRegion region;

        region.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.textureSize  = {scenario == 2 ? 4 : 8, 8, 1};

        region.bufferOffset = scenario == 1 ? 4 : 0;

        if (scenario != 3)
        {
            graph.AddTransferPass("upload").CopyBufferToTexture(source, uploaded, region);
        }

        const RDGTexture mipped = scenario == 3 ? uploaded : resources->CreateVersion(uploaded);

        graph.AddTransferPass("mips").NeverCull().GenerateMipmaps(mipped);

        if (scenario == 1)
        {
            EXPECT_FALSE(graph.End());

            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eRange);
        }
        else
        {
            ASSERT_TRUE(graph.End());

            EXPECT_FALSE(device->ExecuteRenderGraph(graph));

            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);
        }
    }

    EXPECT_EQ(rhi->textureCreations, 0u);

    EXPECT_EQ(rhi->finalizedLists, 0u);

    device->DestroyBuffer(input);
}

TEST_F(RenderCoreTest, MipGenerationRejectsImportedTexturesWithoutTransferSourceUsage)
{
    RHITextureCreateInfo info{};

    info.format = DataFormat::eR8G8B8A8UNORM;

    info.width = info.height = 8;

    info.mipmaps             = 3;

    info.usageFlags.SetFlag(RHITextureUsageFlagBits::eTransferDst);

    RHITexture* texture = rhi->CreateTexture(info);

    for (const bool logical : {false, true})
    {
        RenderGraph graph(device->GetRDGContext(), "mips_missing_source_usage");

        ASSERT_TRUE(graph.Begin());

        RDGTransferPassCmdRecorder pass = graph.AddTransferPass("mips");

        if (logical)
        {
            pass.GenerateMipmaps(graph.GetResourceManager()->ImportTexture(texture));
        }
        else
        {
            pass.GenerateMipmaps(texture);
        }

        EXPECT_FALSE(graph.End());

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eBinding);

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));
    }

    EXPECT_TRUE(rhi->graphics.blits.empty());

    EXPECT_EQ(rhi->finalizedLists, 0u);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, ContentGuaranteesCannotContradictReflectedAccess)
{
    CreateTestShaderProgram(device, "intent");

    for (const std::pair<NameID, RDGContentGuarantee> bindingGuarantee :
         {std::pair{"read_buffer", RDGContentGuarantee::eFullWrite}, std::pair{"read_buffer", RDGContentGuarantee::eDiscard},
          std::pair{"read_buffer", RDGContentGuarantee::eProducedElements},
          std::pair{"write_buffer", RDGContentGuarantee::eConsumeProducedElements},
          std::pair{"buffer", RDGContentGuarantee::eConsumeProducedElements},
          std::pair{"buffer", static_cast<RDGContentGuarantee>(255)}})
    {
        RenderGraph graph(device->GetRDGContext(), "invalid_content_guarantee");

        ASSERT_TRUE(graph.Begin());

        RDGBuffer buffer        = graph.GetResourceManager()->CreateBuffer(LogicalBuffer());

        RDGComputePassDesc pass = IntentPass();

        pass.BindStorageBuffer(bindingGuarantee.first, buffer, bindingGuarantee.second);

        graph.AddComputePass(std::move(pass));

        EXPECT_FALSE(graph.End());

        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eBinding);

        EXPECT_FALSE(device->ExecuteRenderGraph(graph));
    }

    EXPECT_EQ(rhi->finalizedLists, 0u);
}

TEST_F(RenderCoreTest, ViewDescriptorsPreserveVersionSchedulingAndReuseNativeViews)
{
    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "versioned_view_descriptors");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources    = graph.GetResourceManager();

    const RDGTexture first           = resources->CreateVersion(resources->CreateTexture(LogicalTexture(3)));

    const RDGTexture second          = resources->CreateVersion(first);

    RHITextureSubresourceRange range = RHITextureSubresourceRange::Color();

    range.baseMipLevel               = 1;

    const RDGTextureViewDesc view{range};

    for (RDGTexture const texture : {first, second})
    {
        RDGComputePassDesc read = IntentPass();

        read.BindSampledTexture("texture", nullptr, texture, view);

        graph.AddComputePass(std::move(read));
    }

    for (RDGTexture const texture : {second, first})
    {
        RDGComputePassDesc write = IntentPass();

        write.BindStorageImage("write_image", texture, view, RDGContentGuarantee::eFullWrite);

        graph.AddComputePass(std::move(write));
    }

    ASSERT_TRUE(graph.End());

    RHIResource* previousView = nullptr;

    for (uint32_t replay = 0; replay < 2; ++replay)
    {
        rhi->graphics.boundResources.clear();

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ASSERT_EQ(rhi->graphics.boundResources.size(), 4u);

        if (previousView != nullptr)
        {
            EXPECT_EQ(previousView, rhi->graphics.boundResources[0]);
        }

        previousView = rhi->graphics.boundResources[0];

        for (RHIResource* bound : rhi->graphics.boundResources)
        {
            EXPECT_EQ(bound, previousView);
        }

        EXPECT_TRUE(graph.GetWarnings().empty());
    }
}

TEST_F(RenderCoreTest, PendingExtractionTicketsCanMoveOrBeDroppedBeforePublication)
{
    TestBuffer* source = Buffer();

    std::fill(source->bytes.begin(), source->bytes.end(), uint8_t(61));

    for (const bool texture : {false, true})
    {
        for (const bool dropTicket : {false, true})
        {
            SCOPED_TRACE(texture);

            SCOPED_TRACE(dropTicket);

            RenderGraph graph(device->GetRDGContext(), "pending_extraction_owner");

            ASSERT_TRUE(graph.Begin());

            RDGResourceManager* resources = graph.GetResourceManager();

            RDGResource value;

            RDGExtractedBuffer bufferOwner;

            RDGExtractedTexture textureOwner;

            if (texture)
            {
                const RDGTexture output = resources->CreateVersion(resources->CreateTexture(LogicalTexture()));

                value                   = output;

                graph.AddTransferPass("clear").ClearTexture(output, Color(0.f));

                RDGExtractedTexture pending = resources->QueueTextureExtraction(output);

                textureOwner                = std::move(pending);

                EXPECT_FALSE(pending);
            }
            else
            {
                const RDGBuffer input  = resources->ImportHostWrittenBuffer(source);

                const RDGBuffer output = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

                value                  = output;

                graph.AddTransferPass("copy").CopyBuffer(input, output, {0, 0, 64});

                RDGExtractedBuffer pending = resources->QueueBufferExtraction(output);

                bufferOwner                = std::move(pending);

                EXPECT_FALSE(pending);
            }

            ASSERT_TRUE(graph.End());

            RDGExecutor executor(&device->GetRDGContext());

            ASSERT_TRUE(executor.Prepare(&graph));

            EXPECT_FALSE(bufferOwner);

            EXPECT_FALSE(textureOwner); // Preparation must not publish either moved ticket.

            if (dropTicket)
            {
                bufferOwner.Reset();

                textureOwner.Reset();
            }

            ASSERT_TRUE(device->ExecuteRenderGraph(graph));

            const uint64_t id = DescribeResource(resources, value).physicalStableId;

            ASSERT_NE(id, 0u);

            if (!dropTicket)
            {
                if (texture)
                {
                    ASSERT_TRUE(textureOwner);

                    EXPECT_EQ(textureOwner.Get()->GetStableId(), id);
                }
                else
                {
                    ASSERT_TRUE(bufferOwner);

                    EXPECT_EQ(static_cast<TestBuffer*>(bufferOwner.Get())->bytes, source->bytes);
                }
            }

            bufferOwner.Reset();

            textureOwner.Reset();

            rhi->completed = rhi->submitted;

            device->CollectCompletedResources();

            EXPECT_FALSE(destroyed.contains(id)); // The recorded graph remains a replay owner.

            ASSERT_TRUE(device->ExecuteRenderGraph(graph));

            EXPECT_EQ(DescribeResource(resources, value).physicalStableId, id);

            ASSERT_TRUE(graph.Reset());

            rhi->completed = rhi->submitted;

            device->CollectCompletedResources();

            EXPECT_TRUE(destroyed.contains(id));
        }
    }

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, ImportedExtractionsSurviveOriginalGraphAndOwnerRelease)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* source = Buffer();

    std::fill(source->bytes.begin(), source->bytes.end(), uint8_t(37));

    RDGExtractedBuffer bufferOwner;

    RDGExtractedTexture textureOwner;
    {
        RenderGraph producer(device->GetRDGContext(), "extraction_producer");

        ASSERT_TRUE(producer.Begin());

        RDGResourceManager* resources = producer.GetResourceManager();

        const RDGBuffer input         = resources->ImportHostWrittenBuffer(source);

        const RDGBuffer buffer        = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

        const RDGTexture texture      = resources->CreateVersion(resources->CreateTexture(LogicalTexture(2)));

        producer.AddTransferPass("produce_buffer").CopyBuffer(input, buffer, {0, 0, 64});

        producer.AddTransferPass("produce_texture").ClearTexture(texture, Color(0.f));

        bufferOwner = resources->QueueBufferExtraction(
            buffer, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferSrcBuffer));

        textureOwner = resources->QueueTextureExtraction(texture);

        ASSERT_TRUE(producer.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(producer));
    }

    ASSERT_TRUE(bufferOwner);

    ASSERT_TRUE(textureOwner);

    const uint64_t bufferId  = bufferOwner.Get()->GetStableId();

    const uint64_t textureId = textureOwner.Get()->GetStableId();

    TestBuffer* result       = Buffer();

    RenderGraph consumer(device->GetRDGContext(), "extraction_consumer");

    ASSERT_TRUE(consumer.Begin());

    RDGResourceManager* resources = consumer.GetResourceManager();

    const RDGBuffer buffer        = resources->ImportBuffer(bufferOwner.Get());

    const RDGTexture texture      = resources->ImportTexture(textureOwner.Get());

    EXPECT_EQ(buffer, resources->ImportBuffer(bufferOwner.Get()));

    EXPECT_EQ(texture, resources->ImportTexture(textureOwner.Get()));

    consumer.AddTransferPass("read_buffer").CopyBuffer(buffer, resources->ImportBuffer(result), {0, 0, 64});

    RDGComputePassDesc pass          = IntentPass();

    RHITextureSubresourceRange range = RHITextureSubresourceRange::Color();

    range.baseMipLevel               = 1;

    pass.BindSampledTexture("texture", nullptr, texture, RDGTextureViewDesc{range});

    consumer.AddComputePass(std::move(pass));

    ASSERT_TRUE(consumer.End());

    bufferOwner.Reset();

    textureOwner.Reset();

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(bufferId));

    EXPECT_FALSE(destroyed.contains(textureId));

    RHIResource* nativeView = nullptr;

    for (uint32_t replay = 0; replay < 2; ++replay)
    {
        std::fill(result->bytes.begin(), result->bytes.end(), uint8_t(0));

        rhi->graphics.boundResources.clear();

        ASSERT_TRUE(device->ExecuteRenderGraph(consumer));

        EXPECT_EQ(result->bytes, source->bytes);

        ASSERT_EQ(rhi->graphics.boundResources.size(), 1u);

        if (nativeView)
        {
            EXPECT_EQ(rhi->graphics.boundResources[0], nativeView);
        }

        nativeView = rhi->graphics.boundResources[0];

        EXPECT_EQ(static_cast<RHITextureView*>(nativeView)->GetSubResourceRange().baseMipLevel, 1u);

        EXPECT_TRUE(consumer.GetWarnings().empty());
    }

    ASSERT_TRUE(consumer.Reset());

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(bufferId));

    EXPECT_TRUE(destroyed.contains(textureId));

    device->DestroyBuffer(result);

    device->DestroyBuffer(source);
}

TEST_F(RenderCoreTest, FailedReplayPreservesPreviouslyPublishedExtractionAndContents)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* source = Buffer();

    std::fill(source->bytes.begin(), source->bytes.end(), uint8_t(23));

    RenderGraph graph(device->GetRDGContext(), "published_extraction_failed_replay");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGBuffer input         = resources->ImportHostWrittenBuffer(source);

    const RDGBuffer value         = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

    graph.AddTransferPass("producer").CopyBuffer(input, value, {0, 0, 64});

    bool failReplay           = false;

    RDGComputePassDesc reader = IntentPass();

    reader.BindStorageBuffer("read_buffer", value);

    graph.AddComputePass(std::move(reader)).RecordPassCommands([&](RDGPassCmdEncoder& encoder) {
        if (failReplay)
        {
            encoder.Fail(RDGErrorCode::eCallback, "reject replay");
        }
    });

    RDGExtractedBuffer owner =
        resources->QueueBufferExtraction(value, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferSrcBuffer));

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    ASSERT_TRUE(owner);

    TestBuffer* published                   = static_cast<TestBuffer*>(owner.Get());

    const uint64_t id                       = published->GetStableId();

    const std::vector<uint8_t> oldBytes     = published->bytes;

    const std::array<uint64_t, 3> submitted = rhi->submitted;

    std::fill(source->bytes.begin(), source->bytes.end(), uint8_t(89));

    failReplay = true;

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eCallback);

    EXPECT_EQ(rhi->submitted, submitted);

    EXPECT_EQ(owner.Get(), published);

    EXPECT_EQ(published->bytes, oldBytes);

    ASSERT_TRUE(graph.Reset());

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(id));

    RenderGraph readerGraph(device->GetRDGContext(), "read_last_successful_result");

    ASSERT_TRUE(readerGraph.Begin());

    TestBuffer* result = Buffer();

    readerGraph.AddTransferPass("copy").CopyBuffer(owner.Get(), result, {0, 0, 64});

    ASSERT_TRUE(readerGraph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(readerGraph));

    EXPECT_EQ(result->bytes, oldBytes);

    EXPECT_TRUE(readerGraph.GetWarnings().empty());

    ASSERT_TRUE(readerGraph.Reset());

    owner.Reset();

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(id));

    device->DestroyBuffer(source);

    device->DestroyBuffer(result);
}

TEST_F(RenderCoreTest, DeadPassesDoNotAllocateRunCallbacksOrKeepUnusedReadersAlive)
{
    CaptureVersionGraph(device);

    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "dead_passes");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    TestBuffer* source            = Buffer();

    TestBuffer* output            = Buffer();

    std::fill(source->bytes.begin(), source->bytes.end(), uint8_t(17));

    const RDGBuffer input        = resources->ImportHostWrittenBuffer(source);

    const RDGBuffer value        = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

    const RDGBuffer second       = resources->CreateVersion(value);

    const RDGBuffer unused       = resources->CreateBuffer(LogicalBuffer());

    const RDGTexture deadTexture = resources->CreateTexture(LogicalTexture());

    graph.AddTransferPass("first").CopyBuffer(input, value, {0, 0, 64});

    graph.AddTransferPass("dead_reader").CopyBuffer(value, unused, {0, 0, 64});

    graph.AddTransferPass("second").CopyBuffer(input, second, {0, 0, 64});

    graph.AddTransferPass("observable").CopyBuffer(second, resources->ImportBuffer(output), {0, 0, 64});

    graph.AddTransferPass("dead_clear").ClearTexture(deadTexture, Color(0.f));

    bool deadCallback       = false;

    RDGComputePassDesc dead = IntentPass("dead_shader");

    dead.allowCulling       = true;

    dead.BindStorageImage("write_image", deadTexture, {}, RDGContentGuarantee::eFullWrite);

    graph.AddComputePass(dead).RecordPassCommands([&](RDGPassCmdEncoder&) { deadCallback = true; });

    bool retainedCallback = false;

    graph.AddComputePass(IntentPass("side_effect")).RecordPassCommands([&](RDGPassCmdEncoder&) { retainedCallback = true; });

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_FALSE(deadCallback);

    EXPECT_TRUE(retainedCallback);

    EXPECT_EQ(output->bytes, source->bytes);

    EXPECT_EQ(graph.GetCompileStats().culledPassCount, 3u);

    EXPECT_EQ(graph.GetCompileStats().passCount, 4u);

    EXPECT_EQ(graph.GetCompileStats().liveResourceCount, 3u);

    EXPECT_EQ(DescribeResource(resources, unused).physicalStableId, 0u);

    EXPECT_EQ(DescribeResource(resources, deadTexture).physicalStableId, 0u);

    EXPECT_EQ(rhi->textureCreations, 0u);

    for (RDGDependency const& edge : graph.GetDependencies())
    {
        EXPECT_TRUE(edge.source != RDG_ID(1) && edge.destination != RDG_ID(1));
    }

    EXPECT_TRUE(graph.GetWarnings().empty());

    for (const uint32_t issue : device->GetRDGMetrics().GetLastSnapshot().issues)
    {
        EXPECT_EQ(issue, 0u);
    }

    device->DestroyBuffer(source);

    device->DestroyBuffer(output);
}

TEST_F(RenderCoreTest, NonOverlappingBuffersReuseStorageAndReplayWithIndependentLogicalContents)
{
    CaptureVersionGraph(device);

    TestBuffer* input  = Buffer();

    TestBuffer* tail   = Buffer();

    TestBuffer* middle = Buffer();

    TestBuffer* output = Buffer();

    std::fill(input->bytes.begin(), input->bytes.end(), uint8_t(17));

    std::fill(tail->bytes.begin(), tail->bytes.end(), uint8_t(29));

    for (const bool reuse : {false, true})
    {
        RenderGraph graph(device->GetRDGContext(), "reuse_buffers");

        ASSERT_TRUE(graph.SetOptimizations(true, reuse));

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        // Creation order deliberately differs from lifetime order.
        const RDGBuffer b      = resources->CreateBuffer(LogicalBuffer());

        const RDGBuffer a      = resources->CreateBuffer(LogicalBuffer());

        const RDGBuffer source = resources->ImportHostWrittenBuffer(input);

        const RDGBuffer extra  = resources->ImportHostWrittenBuffer(tail);

        const RDGBuffer bridge = resources->ImportBuffer(middle);

        const RDGBuffer result = resources->ImportBuffer(output);

        graph.AddTransferPass("a_write").CopyBuffer(source, a, {0, 0, 64});

        graph.AddTransferPass("a_read").CopyBuffer(a, bridge, {0, 0, 64});

        graph.AddTransferPass("b_write").CopyBuffer(bridge, b, {0, 0, 32}).CopyBuffer(extra, b, {32, 32, 32});

        graph.AddTransferPass("b_read").CopyBuffer(b, result, {0, 0, 64});

        ASSERT_TRUE(graph.End());

        uint64_t id = 0;

        for (uint32_t replay = 0; replay < 3; ++replay)
        {
            device->GetRDGMetrics().RequestCapture(true);

            ASSERT_TRUE(device->ExecuteRenderGraph(graph));

            const uint64_t aId = DescribeResource(resources, a).physicalStableId;

            const uint64_t bId = DescribeResource(resources, b).physicalStableId;

            EXPECT_EQ(aId == bId, reuse);

            if (id)
            {
                EXPECT_EQ(aId, id);
            }

            id = aId;

            EXPECT_EQ(middle->bytes, input->bytes);

            for (uint32_t i = 0; i < 64; ++i)
            {
                EXPECT_EQ(output->bytes[i], i < 32 ? 17 : 29);
            }

            EXPECT_EQ(graph.GetCompileStats().reusedAllocationCount, reuse ? 1u : 0u);

            EXPECT_EQ(resources->GetPoolStats().assignedCount, reuse ? 1u : 2u);

            EXPECT_EQ(resources->GetPoolStats().assignedBytes, reuse ? 64u : 128u);

            EXPECT_TRUE(graph.GetWarnings().empty());

            for (const uint32_t issue : device->GetRDGMetrics().GetLastSnapshot().issues)
            {
                EXPECT_EQ(issue, 0u);
            }
        }

        ASSERT_TRUE(graph.Reset());

        EXPECT_EQ(resources->GetPoolStats().availableCount, reuse ? 1u : 2u);

        ASSERT_TRUE(resources->TrimPool(true));

        rhi->completed = rhi->submitted;

        device->CollectCompletedResources();

        EXPECT_TRUE(destroyed.contains(id));
    }

    for (TestBuffer* buffer : {input, tail, middle, output})
    {
        device->DestroyBuffer(buffer);
    }
}

TEST_F(RenderCoreTest, PoolBudgetDoesNotReuseAllocationsBeforeEveryQueueCompletes)
{
    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "bounded_pool");

    RDGResourceManager* resources = graph.GetResourceManager();

    ASSERT_TRUE(resources->SetPoolConfig({64, 120}));

    uint64_t firstId = 0;

    for (const uint64_t size : {64u, 32u, 32u})
    {
        ASSERT_TRUE(graph.Begin());

        RDGBufferDesc desc      = LogicalBuffer();

        desc.size               = size;

        const RDGBuffer buffer  = resources->CreateBuffer(desc);

        RDGComputePassDesc pass = IntentPass();

        pass.BindStorageBuffer("write_buffer", buffer, RDGContentGuarantee::eFullWrite);

        graph.AddComputePass(pass);

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        const uint64_t id = DescribeResource(resources, buffer).physicalStableId;

        if (size == 64)
        {
            firstId = id;
        }

        // Conservatively protect retirement against both submitted queues.
        ++rhi->submitted[rhi->Index(RHICommandContextType::eTransfer)];

        device->FlushRHIThread(); // Publish the simulated transfer submission.

        ASSERT_TRUE(graph.Reset());

        const RDGPoolStats stats = resources->GetPoolStats();

        EXPECT_LE(stats.availableBytes, 64u);

        EXPECT_EQ(stats.assignedCount, 0u);

        EXPECT_FALSE(destroyed.contains(firstId));
    }

    RDGPoolStats stats = resources->GetPoolStats();

    EXPECT_EQ(stats.hits, 0u);

    EXPECT_EQ(stats.misses, 3u);

    EXPECT_EQ(stats.evictions, 1u);

    EXPECT_EQ(stats.availableBytes, 64u);

    EXPECT_EQ(stats.retiringBytes, 64u);

    ASSERT_EQ(resources->GetPoolBuckets().size(), 1u);

    EXPECT_EQ(resources->GetPoolBuckets()[0].bufferSize, 32u);

    rhi->completed[rhi->Index(RHICommandContextType::eGraphics)] = rhi->submitted[rhi->Index(RHICommandContextType::eGraphics)];

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(firstId));

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(firstId));

    EXPECT_EQ(resources->GetPoolStats().retiringBytes, 0u);

    ASSERT_TRUE(resources->SetPoolConfig({64, 0}));

    ASSERT_TRUE(graph.Begin());

    ASSERT_TRUE(graph.Reset());

    EXPECT_EQ(resources->GetPoolStats().availableCount, 0u);
}

TEST_F(RenderCoreTest, TextureViewCacheStaysBoundedAcrossResizeAndKeepsPooledViews)
{
    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "view_cache_resize");

    ASSERT_TRUE(graph.SetOptimizations(false, false));

    RDGResourceManager* resources = graph.GetResourceManager();

    ASSERT_TRUE(resources->SetPoolConfig({4096, 120}));

    uint64_t firstView = 0;

    for (uint32_t frame = 0; frame < 24; ++frame)
    {
        ASSERT_TRUE(graph.Begin());

        RDGTextureDesc desc  = LogicalTexture(2);

        desc.texFormat.width = desc.texFormat.height = std::max(1u, frame) * 8;

        const RDGTexture texture                     = resources->CreateTexture(desc);

        graph.AddTransferPass("clear_view_cache_texture").ClearTexture(texture, Color(0.f));

        RHITextureSubresourceRange range = RHITextureSubresourceRange::Color();

        range.baseMipLevel               = 1;

        RDGComputePassDesc read          = IntentPass();

        read.BindSampledTexture("texture", nullptr, texture, RDGTextureViewDesc{range});

        graph.AddComputePass(read);

        ASSERT_TRUE(graph.End());

        rhi->graphics.boundResources.clear();

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ASSERT_EQ(rhi->graphics.boundResources.size(), 1u);

        const uint64_t view = rhi->graphics.boundResources[0]->GetStableId();

        if (frame == 0)
        {
            firstView = view;
        }
        else if (frame == 1)
        {
            EXPECT_EQ(view, firstView);

            EXPECT_EQ(resources->GetPoolStats().hits, 1u);
        }

        EXPECT_EQ(resources->GetPoolStats().cachedViewCount,
                  resources->GetPoolStats().assignedCount + resources->GetPoolStats().availableCount);

        ASSERT_TRUE(graph.Reset());

        EXPECT_EQ(resources->GetPoolStats().cachedViewCount, resources->GetPoolStats().availableCount);

        EXPECT_LE(resources->GetPoolStats().cachedViewCount, 3u);

        rhi->completed = rhi->submitted;

        device->CollectCompletedResources();
    }

    ASSERT_TRUE(resources->TrimPool(true));

    EXPECT_EQ(resources->GetPoolStats().cachedViewCount, 0u);
}

TEST_F(RenderCoreTest, TextureViewCacheDropsImportsBeforeDeferredOwnerRelease)
{
    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "view_cache_imports");

    ASSERT_TRUE(graph.SetOptimizations(false, false));

    RDGResourceManager* resources = graph.GetResourceManager();

    for (uint32_t frame = 0; frame < 12; ++frame)
    {
        RHITexture* physical     = Texture(2);

        const uint64_t textureId = physical->GetStableId();

        ASSERT_TRUE(graph.Begin());

        const RDGTexture texture = resources->ImportTexture(physical, RDGImportContents::eUnknown);

        graph.AddTransferPass("clear_import").ClearTexture(texture, Color(0.f));

        RHITextureSubresourceRange range = RHITextureSubresourceRange::Color();

        range.baseMipLevel               = 1;

        RDGComputePassDesc read          = IntentPass();

        read.BindSampledTexture("texture", nullptr, texture, RDGTextureViewDesc{range});

        graph.AddComputePass(read);

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        EXPECT_EQ(resources->GetPoolStats().cachedViewCount, 1u);

        physical->ReleaseReference();

        ASSERT_TRUE(graph.Reset());

        EXPECT_EQ(resources->GetPoolStats().cachedViewCount, 0u);

        EXPECT_FALSE(destroyed.contains(textureId));

        rhi->completed = rhi->submitted;

        device->CollectCompletedResources();

        EXPECT_TRUE(destroyed.contains(textureId));
    }
}

TEST_F(RenderCoreTest, TextureViewCacheDropsExtractionWithoutReleasingItsOwner)
{
    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "view_cache_extraction");

    ASSERT_TRUE(graph.SetOptimizations(false, false));

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    const RDGTexture texture      = resources->CreateTexture(LogicalTexture(2));

    graph.AddTransferPass("clear_extraction").ClearTexture(texture, Color(0.f));

    RHITextureSubresourceRange range = RHITextureSubresourceRange::Color();

    range.baseMipLevel               = 1;

    RDGComputePassDesc read          = IntentPass();

    read.BindSampledTexture("texture", nullptr, texture, RDGTextureViewDesc{range});

    graph.AddComputePass(read);

    RDGExtractedTexture extracted = resources->QueueTextureExtraction(texture);

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    ASSERT_NE(extracted.Get(), nullptr);

    const uint64_t textureId = extracted.Get()->GetStableId();

    EXPECT_EQ(resources->GetPoolStats().cachedViewCount, 1u);

    ASSERT_TRUE(graph.Reset());

    EXPECT_EQ(resources->GetPoolStats().cachedViewCount, 0u);

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_FALSE(destroyed.contains(textureId));

    extracted.Reset();

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(textureId));
}

TEST_F(RenderCoreTest, TexturePoolAccountsMipsLayersSamplesAndBoundsResizeFamilies)
{
    RenderGraph graph(device->GetRDGContext(), "texture_budget");

    RDGResourceManager* resources = graph.GetResourceManager();

    ASSERT_TRUE(resources->SetPoolConfig({4096, 120}));

    for (uint32_t extent = 8; extent <= 96; extent += 8)
    {
        ASSERT_TRUE(graph.Begin());

        RDGTextureDesc desc  = LogicalTexture(3);

        desc.texFormat.width = desc.texFormat.height = extent;

        const RDGTexture texture                     = resources->CreateTexture(desc);

        graph.AddTransferPass("observable_clear").NeverCull().ClearTexture(texture, Color(0.f));

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        if (extent == 8)
        {
            EXPECT_EQ(resources->GetPoolStats().assignedBytes, 336u);
        }

        ASSERT_TRUE(graph.Reset());

        rhi->completed = rhi->submitted;

        device->CollectCompletedResources();

        EXPECT_LE(resources->GetPoolStats().availableBytes, 4096u);

        EXPECT_LE(resources->GetPoolStats().descriptorCount, 3u);
    }

    ASSERT_TRUE(resources->TrimPool(true));

    EXPECT_TRUE(resources->GetPoolBuckets().empty());

    ASSERT_TRUE(graph.Begin());

    RDGTextureDesc desc        = LogicalTexture();

    desc.texFormat.arrayLayers = 6;

    desc.texFormat.sampleCount = SampleCount::e4;

    RDGTexture texture         = resources->CreateTexture(desc);

    graph.AddTransferPass("account_layers_samples").NeverCull().ClearTexture(texture, Color(0.f));

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(resources->GetPoolStats().assignedBytes, 8u * 8u * 4u * 6u * 4u);

    ASSERT_TRUE(resources->TrimPool(true));

    EXPECT_NE(DescribeResource(resources, texture).physicalStableId,
              0u); // Active is never trimmed.
}

TEST_F(RenderCoreTest, IdlePoolTrimKeepsTheNewestBuildWorkingSet)
{
    RenderGraph graph(device->GetRDGContext(), "idle_pool_trim");

    RDGResourceManager* resources = graph.GetResourceManager();

    const uint32_t extents[]      = {8, 16, 16};

    for (uint32_t frame = 0; frame < 3; ++frame)
    {
        ASSERT_TRUE(graph.Begin());

        RDGTextureDesc desc  = LogicalTexture();

        desc.texFormat.width = desc.texFormat.height = extents[frame];

        const RDGTexture texture                     = resources->CreateTexture(desc);

        graph.AddTransferPass("idle_trim_clear").NeverCull().ClearTexture(texture, Color(0.f));

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ASSERT_TRUE(graph.Reset());

        rhi->completed = rhi->submitted;

        device->CollectCompletedResources();

        if (frame == 1)
        {
            // The first extent is no longer used. Memory pressure retires only that entry.
            EXPECT_EQ(resources->GetPoolStats().availableCount, 2u);

            ASSERT_TRUE(resources->TrimIdlePoolEntries());

            EXPECT_EQ(resources->GetPoolStats().availableCount, 1u);

            // Sustained pressure keeps the working set instead of rebuilding it each frame.
            ASSERT_TRUE(resources->TrimIdlePoolEntries());

            EXPECT_EQ(resources->GetPoolStats().availableCount, 1u);
        }
    }

    // The retained target serves the next frame without a new allocation.
    EXPECT_EQ(resources->GetPoolStats().misses, 2u);

    EXPECT_EQ(resources->GetPoolStats().hits, 1u);
}

TEST_F(RenderCoreTest, PoolPrefersStableLogicalUsesAcrossOptionalPassesAndFallsBackForNewNames)
{
    RenderGraph graph(device->GetRDGContext(), "stable_pool_bindings");
    ASSERT_TRUE(graph.SetOptimizations(true, false));
    RDGResourceManager* resources = graph.GetResourceManager();
    RHIBuffer*          input     = Buffer();
    uint64_t            textureIds[2]{};
    uint64_t            bufferIds[2]{};
    for (uint32_t frame = 0; frame < 6; ++frame)
    {
        SCOPED_TRACE(frame);
        ASSERT_TRUE(graph.Begin());
        RDGTexture      textures[2];
        RDGBuffer       buffers[2];
        const RDGBuffer source = resources->ImportHostWrittenBuffer(input);
        for (uint32_t i = 0; i < 2; ++i)
        {
            const uint32_t index = frame % 2 == 0 ? i : 1 - i;
            if (frame != 2 || index == 0)
            {
                RDGTextureDesc texture = LogicalTexture();
                RDGBufferDesc  buffer  = LogicalBuffer();
                texture.name           = frame == 5 ? "new_texture" : index == 0 ? "texture_a" : "texture_b";
                buffer.name            = frame == 5 ? "new_buffer" : index == 0 ? "buffer_a" : "buffer_b";
                textures[index]        = resources->CreateTexture(texture);
                buffers[index]         = resources->CreateBuffer(buffer);
                graph.AddTransferPass("clear").NeverCull().ClearTexture(textures[index], Color(0.f));
                graph.AddTransferPass("copy").NeverCull().CopyBuffer(source, buffers[index], {0, 0, 64});
            }
        }
        ASSERT_TRUE(graph.End());
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        for (uint32_t i = 0; i < 2; ++i)
        {
            if (textures[i])
            {
                const uint64_t textureId = DescribeResource(resources, textures[i]).physicalStableId;
                const uint64_t bufferId  = DescribeResource(resources, buffers[i]).physicalStableId;
                if (frame == 0)
                {
                    textureIds[i] = textureId;
                    bufferIds[i]  = bufferId;
                }
                else if (frame < 5)
                {
                    EXPECT_EQ(textureId, textureIds[i]);
                    EXPECT_EQ(bufferId, bufferIds[i]);
                }
                else
                {
                    EXPECT_TRUE(textureId == textureIds[0] || textureId == textureIds[1]);
                    EXPECT_TRUE(bufferId == bufferIds[0] || bufferId == bufferIds[1]);
                }
            }
        }
        rhi->completed = rhi->submitted;
        device->CollectCompletedResources();
        ASSERT_TRUE(graph.Reset());
    }
    EXPECT_EQ(resources->GetPoolStats().misses, 4u);
    device->DestroyBuffer(input);
}

TEST_F(RenderCoreTest, RetiredWorkingSetsKeepTheirPhaseWithoutForcingNewAllocations)
{
    RHIBuffer* input = Buffer();

    for (const uint32_t warmupSlots : {1u, 3u})
    {
        SCOPED_TRACE(warmupSlots);

        RenderGraph graph(device->GetRDGContext(), "stable_pool_phase");

        RDGResourceManager* resources = graph.GetResourceManager();

        ASSERT_TRUE(resources->SetPoolConfig({4096, 120, 3}));

        uint64_t textureIds[3]{};

        uint64_t bufferIds[3]{};

        for (uint32_t frame = 0; frame < 9; ++frame)
        {
            SCOPED_TRACE(frame);

            ASSERT_TRUE(graph.Begin());

            RDGTextureDesc textureDesc = LogicalTexture();

            textureDesc.name           = "phase_texture";

            RDGBufferDesc bufferDesc   = LogicalBuffer();

            bufferDesc.name            = "phase_buffer";

            const RDGTexture texture   = resources->CreateTexture(textureDesc);

            const RDGBuffer buffer     = resources->CreateBuffer(bufferDesc);

            const RDGBuffer source     = resources->ImportHostWrittenBuffer(input);

            graph.AddTransferPass("fill_phase")
                .NeverCull()
                .ClearTexture(texture, Color(0.f))
                .CopyBuffer(source, buffer, {0, 0, 64});

            ASSERT_TRUE(graph.End());

            ASSERT_TRUE(device->ExecuteRenderGraph(graph));

            const uint64_t textureId = DescribeResource(resources, texture).physicalStableId;

            const uint64_t bufferId  = DescribeResource(resources, buffer).physicalStableId;

            if (frame < warmupSlots)
            {
                textureIds[frame] = textureId;

                bufferIds[frame]  = bufferId;
            }
            else
            {
                EXPECT_EQ(textureId, textureIds[frame % warmupSlots]);

                EXPECT_EQ(bufferId, bufferIds[frame % warmupSlots]);
            }

            if (frame + 1 >= warmupSlots)
            {
                // Several working sets can complete together. Their bindings must
                // remain stable even when the most recently used one is available.
                rhi->completed = rhi->submitted;

                device->CollectCompletedResources();
            }

            ASSERT_TRUE(graph.Reset());
        }

        // With immediate completion, the wrong-phase entry is still reusable;
        // phase preference must not allocate one working set per retained build.
        EXPECT_EQ(resources->GetPoolStats().misses, 2u * warmupSlots);

        EXPECT_EQ(resources->GetPoolStats().evictions, 0u);
    }

    device->DestroyBuffer(input);
}

TEST_F(RenderCoreTest, SteadyPoolKeepsEveryFrameSlotWorkingSetAboveTheBudget)
{
    // Two same-sized targets per frame, like the G-buffer's RGBA8 pair. The budget holds
    // one slot's pair and half of another, as the default budget did for the 2048Â² G-buffer.
    constexpr uint64_t slotBytes   = 2 * 8 * 8 * 4;

    constexpr uint32_t frameCount  = 8;

    constexpr uint64_t targetCount = 2;

    struct Case
    {
        uint32_t slots;
        uint64_t steadyBuilds;
        bool     pressure; // Trim idle entries before every build, as RenderDevice does under memory pressure.
    };

    for (const Case& test : {Case{2, 0, false}, Case{2, 2, false}, Case{3, 0, true}, Case{3, 3, true}})
    {
        SCOPED_TRACE(testing::Message() << "slots=" << test.slots << " steady=" << test.steadyBuilds);

        RenderGraph graph(device->GetRDGContext(), "steady_pool");

        RDGResourceManager* resources = graph.GetResourceManager();

        ASSERT_TRUE(resources->SetPoolConfig({slotBytes + slotBytes / 2, 120, test.steadyBuilds}));

        rhi->completed = rhi->submitted;

        device->CollectCompletedResources();

        const std::array<uint64_t, 3> initial = rhi->submitted;

        HeapVector<std::array<uint64_t, 3>> frames;

        for (uint32_t frame = 0; frame < frameCount; ++frame)
        {
            if (test.pressure)
            {
                ASSERT_TRUE(resources->TrimIdlePoolEntries());
            }

            ASSERT_TRUE(graph.Begin());

            RDGTextureDesc albedo    = LogicalTexture();

            albedo.name              = "steady_albedo";

            RDGTextureDesc roughness = LogicalTexture();

            roughness.name           = "steady_roughness";

            graph.AddTransferPass("fill_slot_targets")
                .NeverCull()
                .ClearTexture(resources->CreateTexture(albedo), Color(0.f))
                .ClearTexture(resources->CreateTexture(roughness), Color(0.f));

            ASSERT_TRUE(graph.End());

            ASSERT_TRUE(device->ExecuteRenderGraph(graph));

            frames.push_back(rhi->submitted);

            // The newest slots - 1 frames stay in flight while the next frame is built.
            rhi->completed = frame + 1 >= test.slots ? frames[frame + 1 - test.slots] : initial;

            device->CollectCompletedResources();
        }

        const RDGPoolStats stats = resources->GetPoolStats();

        if (test.steadyBuilds == 0)
        {
            // Today's budget-only policy recreates part of the working set every frame.
            EXPECT_GT(stats.misses, test.slots * targetCount);

            EXPECT_GT(stats.evictions, 0u);
        }
        else
        {
            // One set per slot during warm-up, then every frame reuses a pooled set.
            EXPECT_EQ(stats.misses, test.slots * targetCount);

            EXPECT_EQ(stats.hits, (frameCount - test.slots) * targetCount);

            EXPECT_EQ(stats.evictions, 0u);

            EXPECT_EQ(stats.allocatedBytes, test.slots * slotBytes);

            EXPECT_GT(stats.allocatedBytes, resources->GetPoolConfig().budgetBytes);
        }

        rhi->completed = rhi->submitted;

        device->CollectCompletedResources();
    }
}

TEST_F(RenderCoreTest, SteadyPoolTrimsOlderAllocationsByBudgetAndIdleAge)
{
    // Build 0 also uses a 16 Ã— 16 target (1024 bytes); later builds use only the 8 Ã— 8 one.
    for (const bool budgetLimited : {true, false})
    {
        SCOPED_TRACE(budgetLimited);

        RenderGraph graph(device->GetRDGContext(), "steady_pool_ageing");

        RDGResourceManager* resources = graph.GetResourceManager();

        ASSERT_TRUE(resources->SetPoolConfig({budgetLimited ? 256u : 4096u, 3, 2}));

        // Available entries after each Begin, which pools and trims the previous build.
        const uint32_t expected[2][6] = {{0, 2, 2, 1, 1, 1}, {0, 2, 2, 2, 2, 1}};

        for (uint32_t frame = 0; frame < 6; ++frame)
        {
            SCOPED_TRACE(frame);

            ASSERT_TRUE(graph.Begin());

            const RDGPoolStats stats = resources->GetPoolStats();

            EXPECT_EQ(stats.availableCount, expected[budgetLimited ? 0 : 1][frame]);

            if (frame == 1)
            {
                // Within the steady window the idle target is kept above the budget.
                EXPECT_EQ(stats.availableBytes, 256u + 1024u);
            }

            const RDGTexture texture = resources->CreateTexture(LogicalTexture());

            if (frame == 0)
            {
                RDGTextureDesc large  = LogicalTexture();

                large.texFormat.width = large.texFormat.height = 16;

                graph.AddTransferPass("fill_targets")
                    .NeverCull()
                    .ClearTexture(texture, Color(0.f))
                    .ClearTexture(resources->CreateTexture(large), Color(0.f));
            }
            else
            {
                graph.AddTransferPass("fill_target").NeverCull().ClearTexture(texture, Color(0.f));
            }

            ASSERT_TRUE(graph.End());

            ASSERT_TRUE(device->ExecuteRenderGraph(graph));

            rhi->completed = rhi->submitted;

            device->CollectCompletedResources();
        }

        // Budget-limited: evicted once it leaves the window. Otherwise: once it exceeds the idle age.
        EXPECT_EQ(resources->GetPoolStats().evictions, 1u);

        EXPECT_EQ(resources->GetPoolStats().misses, 2u);
    }
}

TEST_F(RenderCoreTest, FullTrimAndResizeReleaseTheFrameGraphsSteadyWorkingSet)
{
    RenderGraph* graph            = device->GetCurrentFrameRDG();

    RDGResourceManager* resources = graph->GetResourceManager();

    // The frame graph keeps one build per frame slot; the fixture device has two slots.
    EXPECT_EQ(resources->GetPoolConfig().steadyBuilds, 2u);

    EXPECT_EQ(resources->GetPoolConfig().budgetBytes, RDGPoolConfig{}.budgetBytes);

    EXPECT_EQ(resources->GetPoolConfig().maxIdleBuilds, RDGPoolConfig{}.maxIdleBuilds);

    // Without a budget, everything still pooled is held only by the steady window.
    ASSERT_TRUE(resources->SetPoolConfig({0, 120, 2}));

    for (const bool resize : {false, true})
    {
        SCOPED_TRACE(resize);

        for (uint32_t frame = 0; frame < 3; ++frame)
        {
            ASSERT_TRUE(graph->Begin());

            graph->AddTransferPass("fill_target")
                .NeverCull()
                .ClearTexture(resources->CreateTexture(LogicalTexture()), Color(0.f));

            ASSERT_TRUE(graph->End());

            ASSERT_TRUE(device->ExecuteRenderGraph(*graph));

            rhi->completed = rhi->submitted;

            device->CollectCompletedResources();
        }

        ASSERT_TRUE(graph->Reset());

        EXPECT_EQ(resources->GetPoolStats().availableCount, 1u);

        if (resize)
        {
            device->InvalidateRDGPassCompilerForResize();
        }
        else
        {
            ASSERT_TRUE(resources->TrimPool(true));
        }

        EXPECT_EQ(resources->GetPoolStats().availableCount, 0u);

        EXPECT_TRUE(resources->GetPoolBuckets().empty());
    }
}

TEST_F(RenderCoreTest, OverlapDescriptorMismatchAndExtractionPreventStorageReuse)
{
    TestBuffer* input        = Buffer();

    TestBuffer* bridgeBuffer = Buffer();

    TestBuffer* output       = Buffer();

    std::fill(input->bytes.begin(), input->bytes.end(), uint8_t(47));

    for (uint32_t scenario = 0; scenario < 3; ++scenario)
    {
        RenderGraph graph(device->GetRDGContext(), "reuse_exclusions");

        ASSERT_TRUE(graph.Begin());

        RDGResourceManager* resources = graph.GetResourceManager();

        RDGBufferDesc desc            = LogicalBuffer();

        const RDGBuffer a             = resources->CreateBuffer(desc);

        if (scenario == 1)
        {
            desc.usageFlags.SetFlag(RHIBufferUsageFlagBits::eUniformBuffer);
        }

        const RDGBuffer b      = resources->CreateBuffer(desc);

        const RDGBuffer source = resources->ImportHostWrittenBuffer(input);

        const RDGBuffer bridge = resources->ImportBuffer(bridgeBuffer);

        graph.AddTransferPass("a_write").CopyBuffer(source, a, {0, 0, 64});

        if (scenario == 0)
        {
            graph.AddTransferPass("same_pass_overlap").CopyBuffer(a, b, {0, 0, 64});
        }
        else
        {
            graph.AddTransferPass("a_read").CopyBuffer(a, bridge, {0, 0, 64});

            graph.AddTransferPass("b_write").CopyBuffer(bridge, b, {0, 0, 64});
        }

        graph.AddTransferPass("b_read").CopyBuffer(b, resources->ImportBuffer(output), {0, 0, 64});

        RDGExtractedBuffer owner;

        if (scenario == 2)
        {
            owner = resources->QueueBufferExtraction(
                b, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferSrcBuffer));
        }

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        EXPECT_NE(DescribeResource(resources, a).physicalStableId, DescribeResource(resources, b).physicalStableId);

        EXPECT_EQ(graph.GetCompileStats().reusedAllocationCount, 0u);

        EXPECT_EQ(resources->GetPoolStats().assignedCount, 2u);

        EXPECT_EQ(output->bytes, input->bytes);

        ASSERT_TRUE(graph.Reset());

        EXPECT_EQ(resources->GetPoolStats().availableCount, scenario == 2 ? 1u : 2u);

        ASSERT_TRUE(resources->TrimPool(true));

        rhi->completed = rhi->submitted;

        device->CollectCompletedResources();

        if (scenario == 2)
        {
            ASSERT_TRUE(owner);

            EXPECT_EQ(static_cast<TestBuffer*>(owner.Get())->bytes, input->bytes);
        }
    }

    for (TestBuffer* buffer : {input, bridgeBuffer, output})
    {
        device->DestroyBuffer(buffer);
    }
}

TEST_F(RenderCoreTest, TextureReusePreservesPhysicalBarriersViewsAndFailureRetirement)
{
    CaptureVersionGraph(device);

    CreateTestShaderProgram(device, "intent");

    RHITexture* bridgeTexture = Texture(2);

    RenderGraph graph(device->GetRDGContext(), "reuse_texture");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    RDGTextureDesc desc           = LogicalTexture(2);

    desc.usageFlags.SetFlags(RHITextureUsageFlagBits::eTransferSrc, RHITextureUsageFlagBits::eTransferDst);

    const RDGTexture b      = resources->CreateTexture(desc);

    const RDGTexture a      = resources->CreateTexture(desc);

    const RDGTexture bridge = resources->ImportTexture(bridgeTexture);

    RHITextureCopyRegion regions[2]{};

    for (uint32_t mip = 0; mip < 2; ++mip)
    {
        RHITextureCopyRegion& region = regions[mip];

        region.srcSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.dstSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);

        region.srcSubresources.mipmap = region.dstSubresources.mipmap = mip;

        region.size                                                   = {int32_t(8 >> mip), int32_t(8 >> mip), 1};
    }

    RHITextureSubresourceRange range = RHITextureSubresourceRange::Color();

    range.baseMipLevel               = 1;

    graph.AddTransferPass("a_write").ClearTexture(a, Color(0.f));

    RDGComputePassDesc readA = IntentPass("a_view");

    readA.BindSampledTexture("texture", nullptr, a, RDGTextureViewDesc{range});

    graph.AddComputePass(readA);

    graph.AddTransferPass("a_read").CopyTexture(a, bridge, MakeVecView(regions, 2));

    graph.AddTransferPass("b_write").CopyTexture(bridge, b, MakeVecView(regions, 2));

    RDGComputePassDesc readB = IntentPass("b_view");

    readB.BindSampledTexture("texture", nullptr, b, RDGTextureViewDesc{range});

    bool fail = false;

    graph.AddComputePass(readB).RecordPassCommands([&](RDGPassCmdEncoder& encoder) {
        if (fail)
        {
            encoder.Fail(RDGErrorCode::eCallback, "reject reused texture replay");
        }
    });

    ASSERT_TRUE(graph.End());

    uint64_t id       = 0;

    RHIResource* view = nullptr;

    for (uint32_t replay = 0; replay < 2; ++replay)
    {
        rhi->graphics.boundResources.clear();

        rhi->graphics.barrierBatches.clear();

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        id = DescribeResource(resources, a).physicalStableId;

        EXPECT_EQ(id, DescribeResource(resources, b).physicalStableId);

        EXPECT_EQ(graph.GetCompileStats().reusedAllocationCount, 1u);

        ASSERT_EQ(rhi->graphics.boundResources.size(), 2u);

        EXPECT_EQ(rhi->graphics.boundResources[0], rhi->graphics.boundResources[1]);

        if (view)
        {
            EXPECT_EQ(rhi->graphics.boundResources[0], view);
        }

        view              = rhi->graphics.boundResources[0];

        bool reuseBarrier = false;

        for (TestContext::BarrierBatch const& batch : rhi->graphics.barrierBatches)
        {
            for (const RHITextureTransition& transition : batch.textures)
            {
                reuseBarrier |= transition.pTexture->GetStableId() == id && transition.oldUsage == RHITextureUsage::eTransferSrc
                             && transition.newUsage == RHITextureUsage::eTransferDst;
            }
        }

        EXPECT_TRUE(reuseBarrier);

        EXPECT_TRUE(graph.GetWarnings().empty());

        const std::array<uint32_t, static_cast<size_t>(RDGMetricIssue::eCount)>& issues =
            device->GetRDGMetrics().GetLastSnapshot().issues;

        for (size_t i = 0; i < issues.size(); ++i)
        {
            if (i != size_t(RDGMetricIssue::eBroadTextureRange))
            {
                EXPECT_EQ(issues[i], 0u);
            }
        }
    }

    const std::array<uint64_t, 3> submitted = rhi->submitted;

    fail                                    = true;

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eCallback);

    EXPECT_EQ(rhi->submitted, submitted);

    EXPECT_EQ(resources->GetPoolStats().availableCount, 1u);

    EXPECT_EQ(resources->GetPoolStats().assignedCount, 0u);

    ASSERT_TRUE(graph.Reset());

    ASSERT_TRUE(resources->TrimPool(true));

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(id));

    device->DestroyTexture(bridgeTexture);
}

TEST_F(RenderCoreTest, NewLogicalOccupantsCannotInheritInitializationAndGraphsKeepOneExecutionTracker)
{
    TestBuffer* input  = Buffer();

    TestBuffer* output = Buffer();

    RenderGraph graph(device->GetRDGContext(), "logical_contents_and_tracker");

    ASSERT_TRUE(graph.Begin());

    RDGResourceManager* resources = graph.GetResourceManager();

    RDGBuffer value               = resources->CreateBuffer(LogicalBuffer());

    graph.AddTransferPass("initialize").CopyBuffer(resources->ImportHostWrittenBuffer(input), value, {0, 0, 64});

    graph.AddTransferPass("read").CopyBuffer(value, resources->ImportBuffer(output), {0, 0, 64});

    ASSERT_TRUE(graph.End());

    ASSERT_TRUE(device->ExecuteRenderGraph(graph));

    ASSERT_TRUE(graph.Reset());

    EXPECT_EQ(resources->GetPoolStats().availableCount, 1u);

    ASSERT_TRUE(graph.Begin());

    value = resources->CreateBuffer(LogicalBuffer());

    graph.AddTransferPass("uninitialized_read").CopyBuffer(value, resources->ImportBuffer(output), {0, 0, 64});

    ASSERT_TRUE(graph.End());

    const std::array<uint64_t, 3> submitted = rhi->submitted;

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eUninitialized);

    EXPECT_EQ(rhi->submitted, submitted);

    ASSERT_TRUE(graph.Reset());

    ASSERT_TRUE(graph.Begin());

    value = resources->CreateBuffer(LogicalBuffer());

    graph.AddTransferPass("initialize").CopyBuffer(resources->ImportHostWrittenBuffer(input), value, {0, 0, 64});

    graph.AddTransferPass("read").CopyBuffer(value, resources->ImportBuffer(output), {0, 0, 64});

    ASSERT_TRUE(graph.End());

    RDGExecutor foreign(&device->GetRDGContext());

    RHICommandList list;

    EXPECT_FALSE(foreign.Execute(&graph, &list));

    EXPECT_EQ(list.GetCommandCount(), 0u);

    EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eLifecycle);

    EXPECT_EQ(rhi->submitted, submitted);

    device->DestroyBuffer(input);

    device->DestroyBuffer(output);
}

TEST_F(RenderCoreTest, ShuffledLiveChainsMatchByteOracleWithCullingAndReuseEnabledOrDisabled)
{
    constexpr uint32_t steps = 12;

    TestBuffer* input        = Buffer();

    TestBuffer* bridgeBuffer = Buffer();

    std::fill(input->bytes.begin(), input->bytes.end(), uint8_t(73));

    std::array<TestBuffer*, steps> outputs;

    for (TestBuffer*& output : outputs)
    {
        output = Buffer();
    }

    for (uint32_t seed = 0; seed < 16; ++seed)
    {
        for (const bool optimize : {false, true})
        {
            SCOPED_TRACE(seed);

            SCOPED_TRACE(optimize);

            std::fill(bridgeBuffer->bytes.begin(), bridgeBuffer->bytes.end(), uint8_t(19));

            RenderGraph graph(device->GetRDGContext(), "shuffled_lifetimes");

            ASSERT_TRUE(graph.SetOptimizations(optimize, optimize));

            ASSERT_TRUE(graph.Begin());

            RDGResourceManager* resources = graph.GetResourceManager();

            const RDGBuffer source        = resources->ImportHostWrittenBuffer(input);

            RDGBuffer previous            = resources->InitialVersion(resources->ImportHostWrittenBuffer(bridgeBuffer));

            std::array<RDGBuffer, steps> scratch, bridge, predecessors;

            for (uint32_t step = 0; step < steps; ++step)
            {
                scratch[step]      = resources->CreateVersion(resources->CreateBuffer(LogicalBuffer()));

                predecessors[step] = previous;

                bridge[step]       = resources->CreateVersion(previous);

                previous           = bridge[step];
            }

            std::vector<uint32_t> declarations(3 * steps);

            std::iota(declarations.begin(), declarations.end(), 0u);

            std::mt19937 random(seed);

            std::shuffle(declarations.begin(), declarations.end(), random);

            for (uint32_t const declaration : declarations)
            {
                const uint32_t step = declaration / 3;

                if (declaration % 3 == 0)
                {
                    graph.AddTransferPass("produce")
                        .CopyBuffer(predecessors[step], scratch[step], {0, 0, 32})
                        .CopyBuffer(source, scratch[step], {32, 32, 32});
                }
                else if (declaration % 3 == 1)
                {
                    graph.AddTransferPass("consume")
                        .CopyBuffer(scratch[step], bridge[step], {0, 0, 64})
                        .CopyBuffer(scratch[step], resources->ImportBuffer(outputs[step]), {0, 0, 64});
                }
                else
                {
                    graph.AddTransferPass("dead").CopyBuffer(source, resources->CreateBuffer(LogicalBuffer()), {0, 0, 64});
                }
            }

            ASSERT_TRUE(graph.End());

            for (uint32_t replay = 0; replay < 2; ++replay)
            {
                ASSERT_TRUE(device->ExecuteRenderGraph(graph));

                for (const TestBuffer* output : outputs)
                {
                    for (uint32_t i = 0; i < 64; ++i)
                    {
                        EXPECT_EQ(output->bytes[i], i < 32 ? 19 : 73);
                    }
                }

                EXPECT_EQ(graph.GetCompileStats().culledPassCount, optimize ? steps : 0u);

                EXPECT_EQ(resources->GetPoolStats().assignedCount, optimize ? 1u : 2u * steps);

                EXPECT_TRUE(graph.GetWarnings().empty());
            }
        }
    }

    for (TestBuffer* output : outputs)
    {
        device->DestroyBuffer(output);
    }

    device->DestroyBuffer(input);

    device->DestroyBuffer(bridgeBuffer);
}

class RDGPoolFrameCountTest : public RenderCoreTest, public testing::WithParamInterface<uint32_t>
{
    void SetUp() override
    {
        InitializeDevice(nullptr, GetParam());
    }
};

TEST_P(RDGPoolFrameCountTest, ZeroBudgetRetirementProtectsEveryFrameSlot)
{
    CreateTestShaderProgram(device, "intent");

    RenderGraph graph(device->GetRDGContext(), "pool_frame_slots");

    RDGResourceManager* resources = graph.GetResourceManager();

    ASSERT_TRUE(resources->SetPoolConfig({0, 0}));

    std::vector<uint64_t> ids;

    for (uint32_t frame = 0; frame < GetParam(); ++frame)
    {
        ASSERT_TRUE(graph.Begin());

        const RDGTexture texture = resources->CreateTexture(LogicalTexture());

        graph.AddTransferPass("keep").NeverCull().ClearTexture(texture, Color(0.f));

        // Keep execution on graphics, so dedicated-transfer fallback waits do not complete
        // the deliberately outstanding serials whose retirement gates this test exercises.
        graph.AddComputePass(IntentPass("graphics_queue"));

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        ids.push_back(DescribeResource(resources, texture).physicalStableId);

        ++rhi->submitted[rhi->Index(RHICommandContextType::eTransfer)];

        device->FlushRHIThread(); // Publish the simulated transfer submission.

        ASSERT_TRUE(graph.Reset());

        EXPECT_EQ(resources->GetPoolStats().availableBytes, 0u);

        if (frame + 1 < GetParam())
        {
            device->NextFrame(); // Stop before wrapping into an occupied slot and waiting for it.
        }
    }

    device->CollectCompletedResources();

    for (uint64_t id : ids)
    {
        EXPECT_FALSE(destroyed.contains(id));
    }

    rhi->completed[rhi->Index(RHICommandContextType::eGraphics)] = rhi->submitted[rhi->Index(RHICommandContextType::eGraphics)];

    device->CollectCompletedResources();

    for (uint64_t id : ids)
    {
        EXPECT_FALSE(destroyed.contains(id));
    }

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    for (uint64_t id : ids)
    {
        EXPECT_TRUE(destroyed.contains(id));
    }
}

INSTANTIATE_TEST_SUITE_P(FramesInFlight, RDGPoolFrameCountTest, testing::Values(2u, 3u, 4u));

TEST_P(RDGPoolFrameCountTest, FrameSlotWaitIncludesComputeAndLeavesNewerSubmissionsPending)
{
    TestBuffer* oldest      = Buffer();

    TestBuffer* newer       = Buffer();

    const uint64_t oldestId = oldest->GetStableId();

    const uint64_t newerId  = newer->GetStableId();

    for (uint32_t frame = 0; frame < GetParam(); ++frame)
    {
        rhi->submitted = {uint64_t(frame + 1), uint64_t(frame + 100), uint64_t(frame + 1)};

        if (frame == 0)
        {
            device->DestroyBuffer(oldest);
        }

        if (frame == 1)
        {
            device->DestroyBuffer(newer);
        }

        device->NextFrame();
    }

    EXPECT_EQ(rhi->deviceIdleWaits, 0u);

    const SmallVector<uint64_t, 3> expectedCompleted{1, 100, 1};

    EXPECT_TRUE(std::equal(rhi->completed.begin(), rhi->completed.end(), expectedCompleted.begin(), expectedCompleted.end()));

    ASSERT_EQ(rhi->submissionWaits.size(), 3u);

    EXPECT_EQ(rhi->submissionWaits[0], (std::pair{RHICommandContextType::eGraphics, uint64_t(1)}));

    EXPECT_EQ(rhi->submissionWaits[1], (std::pair{RHICommandContextType::eAsyncCompute, uint64_t(100)}));

    EXPECT_EQ(rhi->submissionWaits[2], (std::pair{RHICommandContextType::eTransfer, uint64_t(1)}));

    EXPECT_TRUE(destroyed.contains(oldestId));

    EXPECT_FALSE(destroyed.contains(newerId));
}

TEST_P(RDGPoolFrameCountTest, SharedQueueWaitUsesTheOldestSlotsHighestSerial)
{
    TearDown();

    InitializeDevice(nullptr, GetParam(), RHIExecutionMode::eInline, AsyncComputeMode::eDisabled, {false, false, {0, 1, 0}});

    constexpr uint64_t base = uint64_t(1) << 32;

    for (uint32_t frame = 0; frame < GetParam(); ++frame)
    {
        rhi->submitted[0] = base + frame + 1;

        device->NextFrame();
    }

    EXPECT_EQ(rhi->deviceIdleWaits, 0u);

    EXPECT_EQ(rhi->completed[0], base + 1);

    ASSERT_EQ(rhi->submissionWaits.size(), 1u);

    EXPECT_EQ(rhi->submissionWaits[0].second, base + 1);
}

TEST_P(RDGPoolFrameCountTest, FailedFrameWaitDoesNotBeginOrRetireTheSlot)
{
    TestBuffer* buffer = Buffer();

    const uint64_t id  = buffer->GetStableId();

    rhi->submitted     = {1, 0, 1};

    device->DestroyBuffer(buffer);

    rhi->failSubmissionWait = true;

    for (uint32_t frame = 0; frame < GetParam(); ++frame)
    {
        device->NextFrame();
    }

    EXPECT_EQ(rhi->frameBegins, GetParam());

    EXPECT_FALSE(destroyed.contains(id));

    EXPECT_EQ(rhi->deviceIdleWaits, 0u);

    EXPECT_EQ(rhi->completed, (std::array<uint64_t, 3>{}));

    RenderGraph graph(device->GetRDGContext(), "blocked_frame");

    ASSERT_TRUE(graph.Begin());

    ASSERT_TRUE(graph.End());

    EXPECT_FALSE(device->ExecuteRenderGraph(graph));

    EXPECT_EQ(rhi->finalizedLists, 0u);

    rhi->failSubmissionWait     = false;

    const RenderFrameSlot frame = device->GetFrameState().GetFrameSlot();

    device->NextFrame();

    EXPECT_EQ(device->GetFrameState().GetFrameSlot(), frame);

    EXPECT_EQ(rhi->frameBegins, GetParam() + 1);

    EXPECT_TRUE(destroyed.contains(id));

    EXPECT_TRUE(device->ExecuteRenderGraph(graph));
}

TEST_F(RenderCoreTest, StagingWaitsForItsOwnBlocksAndKeepsUnsubmittedAllocations)
{
    StagingBufferManager manager(*device, 16, 32);

    StagingAllocation submitted, unsubmitted, reuse;

    ASSERT_EQ(manager.Allocate(16, 4, &submitted), StagingFlushAction::eNone);

    ASSERT_EQ(manager.Allocate(16, 4, &unsubmitted), StagingFlushAction::eNone);

    manager.Release(submitted, {{{2, 0, 3}}});

    rhi->submitted = {10, 100, 20};

    ASSERT_TRUE(device->ResolveStagingFlushAction(StagingFlushAction::eFlush, &manager));

    EXPECT_EQ(rhi->completed, (std::array<uint64_t, 3>{2, 0, 3}));

    EXPECT_EQ(rhi->deviceIdleWaits, 0u);

    ASSERT_EQ(manager.Allocate(16, 4, &reuse), StagingFlushAction::eNone);

    EXPECT_EQ(reuse.pBuffer, submitted.pBuffer);

    StagingAllocation blocked;

    EXPECT_EQ(manager.Allocate(16, 4, &blocked), StagingFlushAction::eFlush);

    manager.Release(unsubmitted, {});

    manager.Release(reuse, {});

    manager.Destroy();
}

TEST_F(RenderCoreTest, FailedStagingWaitDoesNotReuseTheBlock)
{
    StagingBufferManager manager(*device, 16, 16);

    StagingAllocation allocation, blocked;

    ASSERT_EQ(manager.Allocate(16, 4, &allocation), StagingFlushAction::eNone);

    manager.Release(allocation, {{{1, 0, 1}}});

    rhi->submitted          = {3, 0, 3};

    rhi->failSubmissionWait = true;

    EXPECT_FALSE(device->ResolveStagingFlushAction(StagingFlushAction::eFlush, &manager));

    EXPECT_EQ(manager.Allocate(16, 4, &blocked), StagingFlushAction::eFlush);

    EXPECT_EQ(rhi->deviceIdleWaits, 0u);

    rhi->failSubmissionWait = false;

    ASSERT_TRUE(device->ResolveStagingFlushAction(StagingFlushAction::eFlush, &manager));

    EXPECT_EQ(manager.Allocate(16, 4, &blocked), StagingFlushAction::eNone);

    EXPECT_EQ(blocked.pBuffer, allocation.pBuffer);

    manager.Release(blocked, {});

    manager.Destroy();
}

TEST_F(RenderCoreTest, SharedQueueUploadPressureWaitsWithoutIdlingTheDevice)
{
    TearDown();

    InitializeDevice(nullptr, 2, RHIExecutionMode::eInline, AsyncComputeMode::eDisabled, {false, false, {0, 1, 0}});

    StagingBufferManager manager(*device, 16, 16);

    StagingUploadQueue queue(device, &manager);

    TestBuffer* buffer = Buffer();

    std::array<uint8_t, 40> bytes{};

    for (uint32_t i = 0; i < bytes.size(); ++i)
    {
        bytes[i] = uint8_t(i + 1);
    }

    queue.EnqueueBuffer(buffer, 0, bytes.size(), bytes.data());

    queue.Flush();

    EXPECT_FALSE(queue.HasPending());

    EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(), buffer->bytes.begin()));

    EXPECT_EQ(rhi->deviceIdleWaits, 0u);

    EXPECT_EQ(rhi->submitted[2], 3u);

    EXPECT_EQ(rhi->completed[2], 2u);

    ASSERT_EQ(rhi->submissionWaits.size(), 2u);

    EXPECT_EQ(rhi->submissionWaits[0].second, 1u);

    EXPECT_EQ(rhi->submissionWaits[1].second, 2u);

    queue.Destroy();

    manager.Destroy();

    device->DestroyBuffer(buffer);
}

TEST_F(RenderCoreTest, ImportedShaderWritesStayLiveAndResizeDropsTheFrameGraphsIdlePool)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* output            = Buffer();

    RenderGraph* graph            = device->GetCurrentFrameRDG();

    RDGResourceManager* resources = graph->GetResourceManager();

    ASSERT_TRUE(graph->Begin());

    const RDGTexture texture = resources->CreateTexture(LogicalTexture());

    graph->AddTransferPass("keep_texture").NeverCull().ClearTexture(texture, Color(0.f));

    RDGComputePassDesc write = IntentPass("observable_imported_write");

    write.allowCulling       = true;

    write.BindStorageBuffer("write_buffer", resources->ImportBuffer(output), RDGContentGuarantee::eFullWrite);

    bool executed = false;

    graph->AddComputePass(write).RecordPassCommands([&](RDGPassCmdEncoder&) { executed = true; });

    ASSERT_TRUE(graph->End());

    ASSERT_TRUE(device->ExecuteRenderGraph(*graph));

    EXPECT_TRUE(executed);

    EXPECT_EQ(graph->GetCompileStats().culledPassCount, 0u);

    const uint64_t id = DescribeResource(resources, texture).physicalStableId;

    EXPECT_EQ(resources->GetPoolStats().assignedCount, 1u);

    device->InvalidateRDGPassCompilerForResize();

    EXPECT_EQ(resources->GetPoolStats().assignedCount, 0u);

    EXPECT_EQ(resources->GetPoolStats().availableCount, 0u);

    EXPECT_TRUE(resources->GetPoolBuckets().empty());

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(id));

    device->DestroyBuffer(output);
}

TEST_F(RenderCoreTest, ReleaseFrameGraphPoolEvictsSteadyPoolAllocationsWithoutInvalidatingPipelines)
{
    CreateTestShaderProgram(device, "intent");

    TestBuffer* input             = Buffer();

    TestBuffer* output            = Buffer();

    RenderGraph* graph            = device->GetCurrentFrameRDG();

    RDGResourceManager* resources = graph->GetResourceManager();

    ASSERT_TRUE(graph->Begin());

    const RDGTexture texture = resources->CreateTexture(LogicalTexture());

    const RDGBuffer buffer   = resources->CreateBuffer(LogicalBuffer());

    const RDGBuffer source   = resources->ImportHostWrittenBuffer(input);

    graph->AddTransferPass("fill_transients")
        .NeverCull()
        .ClearTexture(texture, Color(0.f))
        .CopyBuffer(source, buffer, {0, 0, 64});

    RDGComputePassDesc write = IntentPass("steady_pool_compute");

    write.BindStorageBuffer("write_buffer", resources->ImportBuffer(output), RDGContentGuarantee::eFullWrite);

    graph->AddComputePass(write).RecordPassCommands([](RDGPassCmdEncoder&) {});

    ASSERT_TRUE(graph->End());

    ASSERT_TRUE(device->ExecuteRenderGraph(*graph));

    const uint64_t textureId = DescribeResource(resources, texture).physicalStableId;

    const uint64_t bufferId  = DescribeResource(resources, buffer).physicalStableId;

    rhi->completed           = rhi->submitted;

    // Regular reconfiguration drains and resets the graph but keeps steady-build pool entries warm.
    ASSERT_TRUE(device->PrepareForResourceReconfiguration());

    const RDGPoolStats beforeRelease = resources->GetPoolStats();

    EXPECT_EQ(beforeRelease.availableCount, 2u);

    EXPECT_GT(beforeRelease.availableBytes, 0u);

    EXPECT_FALSE(destroyed.contains(textureId));

    EXPECT_FALSE(destroyed.contains(bufferId));

    const uint64_t invalidationsBefore = device->GetPipelineCacheMetrics().invalidations;

    ASSERT_TRUE(device->ReleaseFrameGraphPool());

    const RDGPoolStats afterRelease = resources->GetPoolStats();

    EXPECT_EQ(afterRelease.assignedCount, 0u);

    EXPECT_EQ(afterRelease.availableCount, 0u);

    EXPECT_EQ(afterRelease.availableBytes, 0u);

    EXPECT_EQ(afterRelease.retiringBytes, 0u);

    EXPECT_EQ(afterRelease.cachedViewCount, 0u);

    EXPECT_TRUE(resources->GetPoolBuckets().empty());

    EXPECT_TRUE(destroyed.contains(textureId));

    EXPECT_TRUE(destroyed.contains(bufferId));

    EXPECT_EQ(device->GetPipelineCacheMetrics().invalidations, invalidationsBefore);

    // Subsequent builds continue allocating and executing cleanly after the pool is flushed.
    ASSERT_TRUE(graph->Begin());

    const RDGTexture nextTexture = resources->CreateTexture(LogicalTexture());

    graph->AddTransferPass("post_release_clear").NeverCull().ClearTexture(nextTexture, Color(0.f));

    ASSERT_TRUE(graph->End());

    ASSERT_TRUE(device->ExecuteRenderGraph(*graph));

    EXPECT_EQ(resources->GetPoolStats().assignedCount, 1u);

    rhi->completed = rhi->submitted;

    ASSERT_TRUE(device->ReleaseFrameGraphPool());

    device->DestroyBuffer(input);

    device->DestroyBuffer(output);
}
