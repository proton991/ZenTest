// Included by RenderCoreTests.cpp to use the same fake backend and resource fixtures.
namespace
{
class AsyncUploadTest : public RenderCoreTest, public testing::WithParamInterface<RHIExecutionMode>
{
protected:
    TestViewport viewport;

    void SetUp() override
    {
        InitializeDevice(nullptr, 3, GetParam(), AsyncComputeMode::eDisabled, {false, true, {0, 1, 2}});
        CreateTestShaderProgram(device, "intent");
    }

    void TearDown() override
    {
        viewport.ReleaseForTeardown();

        RenderCoreTest::TearDown();
    }

    bool ReadOnGraphics(TestBuffer* buffer)
    {
        RenderGraph graph(device->GetRDGContext(), "upload_consumer");
        graph.Begin();
        RDGComputePassDesc pass = IntentPass("read_upload");
        pass.BindStorageBuffer("read_buffer", graph.GetResourceManager()->ImportBuffer(buffer));
        graph.AddComputePass(pass);
        return graph.End() && device->ExecuteRenderGraph(graph);
    }
};

TEST_P(AsyncUploadTest, UploadStaysInFlightAndOnlyItsConsumerWaits)
{
    TestBuffer*                   uploaded  = Buffer();
    TestBuffer*                   unrelated = Buffer();
    StagingBufferManager          staging(*device, 64, 128);
    StagingUploadQueue            uploads(device, &staging);
    const std::array<uint8_t, 64> bytes{};
    uploads.EnqueueBuffer(uploaded, 0, bytes.size(), bytes.data());
    ASSERT_TRUE(uploads.Flush());
    device->FlushRHIThread();
    const uint64_t serial = RDGSubmissionTestAccess::Submission(*device, uploaded).serial;
    EXPECT_GT(serial, 0u);
    EXPECT_EQ(rhi->completed[2], 0u);
    EXPECT_TRUE(rhi->submissionWaits.empty());
    ASSERT_TRUE(ReadOnGraphics(unrelated));
    EXPECT_TRUE(rhi->gpuDependencies.empty());
    ASSERT_TRUE(ReadOnGraphics(uploaded));
    ASSERT_EQ(rhi->gpuDependencies.size(), 1u);
    EXPECT_EQ(rhi->gpuDependencies[0].consumer, RHICommandContextType::eGraphics);
    EXPECT_EQ(rhi->gpuDependencies[0].producer.queue, RHICommandContextType::eTransfer);
    EXPECT_EQ(rhi->gpuDependencies[0].producer.serial, serial);
    EXPECT_EQ(rhi->completed[2], 0u);
    EXPECT_TRUE(rhi->submissionWaits.empty());
    uploads.Destroy();
    staging.Destroy();
    device->DestroyBuffer(uploaded);
    device->DestroyBuffer(unrelated);
}

TEST_P(AsyncUploadTest, GraphicsCopyToTransferWaitsForPriorGraphicsUse)
{
    TestBuffer* input        = Buffer();
    TestBuffer* intermediate = Buffer();
    TestBuffer* output       = Buffer();
    ASSERT_TRUE(ReadOnGraphics(intermediate));
    RenderGraph graphics(device->GetRDGContext(), "graphics_copy");
    graphics.Begin();
    graphics.AddTransferPass("copy").CopyBuffer(input, intermediate, {0, 0, 64});
    ASSERT_TRUE(graphics.End());
    ASSERT_TRUE(device->ExecuteRenderGraph(graphics));
    const uint64_t graphicsSerial = rhi->submitted[0];
    EXPECT_EQ(rhi->submitted[2], 0u);

    RenderGraph transfer(device->GetRDGContext(), "transfer_after_graphics");
    transfer.Begin();
    transfer.AddTransferPass("copy").CopyBuffer(intermediate, output, {0, 0, 64});
    ASSERT_TRUE(transfer.End());
    ASSERT_TRUE(device->ExecuteRenderGraph(transfer));
    ASSERT_EQ(rhi->gpuDependencies.size(), 1u);
    EXPECT_EQ(rhi->gpuDependencies[0].consumer, RHICommandContextType::eTransfer);
    EXPECT_EQ(rhi->gpuDependencies[0].producer.queue, RHICommandContextType::eGraphics);
    EXPECT_EQ(rhi->gpuDependencies[0].producer.serial, graphicsSerial);
    EXPECT_TRUE(rhi->submissionWaits.empty());
    device->DestroyBuffer(input);
    device->DestroyBuffer(intermediate);
    device->DestroyBuffer(output);
}

TEST_P(AsyncUploadTest, RejectedConsumerPreservesUploadDependencyForRetry)
{
    TestBuffer*                   buffer = Buffer();
    const std::array<uint8_t, 64> bytes{};
    device->UpdateBuffer(buffer, bytes.size(), bytes.data());
    RenderGraph uploadFlush(device->GetRDGContext(), "flush_upload");
    uploadFlush.Begin();
    ASSERT_TRUE(uploadFlush.End());
    ASSERT_TRUE(device->ExecuteRenderGraph(uploadFlush));
    const uint64_t serial = RDGSubmissionTestAccess::Submission(*device, buffer).serial;
    rhi->failSubmissionAt = rhi->submissionAttempts + 1;
    EXPECT_FALSE(ReadOnGraphics(buffer));
    rhi->failSubmissionAt = 0;
    ASSERT_TRUE(ReadOnGraphics(buffer));
    ASSERT_EQ(rhi->gpuDependencies.size(), 2u);
    EXPECT_EQ(rhi->gpuDependencies[0].producer.serial, serial);
    EXPECT_EQ(rhi->gpuDependencies[1].producer.serial, serial);
    EXPECT_TRUE(rhi->submissionWaits.empty());
    device->DestroyBuffer(buffer);
}

TEST_P(AsyncUploadTest, StagingAllocationCannotBeReusedBeforeTransferCompletion)
{
    TestBuffer*                   buffer = Buffer();
    StagingBufferManager          staging(*device, 64, 64);
    StagingUploadQueue            uploads(device, &staging);
    const std::array<uint8_t, 64> bytes{};
    uploads.EnqueueBuffer(buffer, 0, bytes.size(), bytes.data());
    ASSERT_TRUE(uploads.Flush());
    device->FlushRHIThread();
    uploads.ReclaimResources();
    StagingAllocation allocation;
    EXPECT_NE(staging.Allocate(64, 4, &allocation), StagingFlushAction::eNone);
    ASSERT_TRUE(device->GetRHI().WaitForCompletion(RHICommandContextType::eTransfer, rhi->submitted[2]));
    uploads.ReclaimResources();
    ASSERT_EQ(staging.Allocate(64, 4, &allocation), StagingFlushAction::eNone);
    staging.Release(allocation, {});
    uploads.Destroy();
    staging.Destroy();
    device->DestroyBuffer(buffer);
}

TEST_P(AsyncUploadTest, MipmapUploadKeepsGraphicsFallbackWithoutCompletionWait)
{
    asset::TextureInfo input{};
    input.width = input.height = 2;
    input.data.resize(16, 81);
    textureFiles["async_mips.png"] = input;
    StagingBufferManager staging(*device, 1024, 4096);
    StagingUploadQueue   uploads(device, &staging);
    TextureManager       textures(device, &uploads);
    RHITexture*          texture = textures.LoadTexture2D("async_mips.png", true);
    ASSERT_NE(texture, nullptr);
    ASSERT_TRUE(uploads.Flush());
    device->FlushRHIThread();
    EXPECT_EQ(RDGSubmissionTestAccess::Submission(*device, texture).queue, RHICommandContextType::eGraphics);
    EXPECT_EQ(rhi->submitted[2], 0u);
    EXPECT_GT(rhi->submitted[0], 0u);
    EXPECT_EQ(rhi->completed[0], 0u);
    EXPECT_TRUE(rhi->submissionWaits.empty());
    textures.Destroy();
    uploads.Destroy();
    staging.Destroy();
}

TEST_P(AsyncUploadTest, RecordedDependenciesSurviveDetachAndRollback)
{
    RHICommandListPtr commands(RHICommandList::Create(device->GetRHI().GetCommandContext(RHICommandContextType::eGraphics)));
    commands->AddSubmissionDependency({RHICommandContextType::eTransfer, 2});
    const RHICommandList::CommandCheckpoint checkpoint = commands->GetCommandCheckpoint();
    commands->AddSubmissionDependency({RHICommandContextType::eTransfer, 5});
    commands->RollbackCommands(checkpoint);
    RHICommandListPtr detached = commands->DetachCommands();
    EXPECT_TRUE(commands->GetSubmissionDependencies().empty());
    ASSERT_EQ(detached->GetSubmissionDependencies().size(), 1u);
    EXPECT_EQ(detached->GetSubmissionDependencies()[0].serial, 2u);
    detached->Reset();
    EXPECT_TRUE(detached->GetSubmissionDependencies().empty());
}

TEST_P(AsyncUploadTest, RecordingGraphLeavesSubmissionDependenciesToRenderDevice)
{
    TestBuffer*                   uploaded = Buffer();
    StagingBufferManager          staging(*device, 64, 128);
    StagingUploadQueue            uploads(device, &staging);
    const std::array<uint8_t, 64> bytes{};
    uploads.EnqueueBuffer(uploaded, 0, bytes.size(), bytes.data());
    ASSERT_TRUE(uploads.Flush());
    device->FlushRHIThread();
    const RHISubmissionDependency producer = RDGSubmissionTestAccess::Submission(*device, uploaded);
    const uint32_t                attempts = rhi->submissionAttempts;

    RenderGraph graph(device->GetRDGContext(), "record_upload_consumer");
    ASSERT_TRUE(graph.Begin());
    RDGComputePassDesc pass = IntentPass("read_upload");
    pass.BindStorageBuffer("read_buffer", graph.GetResourceManager()->ImportBuffer(uploaded));
    graph.AddComputePass(pass);
    ASSERT_TRUE(graph.End());
    RDGExecutor recorder(&device->GetRDGContext());
    recorder.GetResourceStateTracker() = RDGSubmissionTestAccess::Tracker(*device);
    RHICommandListPtr commands(RHICommandList::Create(device->GetRHI().GetCommandContext(RHICommandContextType::eGraphics)));
    ASSERT_TRUE(recorder.Execute(&graph, commands.get()));
    EXPECT_TRUE(commands->GetSubmissionDependencies().empty());
    EXPECT_EQ(rhi->submissionAttempts, attempts);
    EXPECT_TRUE(rhi->gpuDependencies.empty());
    EXPECT_EQ(RDGSubmissionTestAccess::Submission(*device, uploaded).queue, producer.queue);
    EXPECT_EQ(RDGSubmissionTestAccess::Submission(*device, uploaded).serial, producer.serial);
    commands->Reset();

    ASSERT_TRUE(ReadOnGraphics(uploaded));
    ASSERT_EQ(rhi->gpuDependencies.size(), 1u);
    EXPECT_EQ(rhi->gpuDependencies[0].producer.serial, producer.serial);
    uploads.Destroy();
    staging.Destroy();
    device->DestroyBuffer(uploaded);
}

TEST_P(AsyncUploadTest, FrameSubmissionKeepsUploadWaitAndOrdersLaterTransfer)
{
    TestBuffer*                   source       = Buffer();
    TestBuffer*                   intermediate = Buffer();
    TestBuffer*                   output       = Buffer();
    const std::array<uint8_t, 64> bytes{};
    device->UpdateBuffer(source, bytes.size(), bytes.data());
    RenderGraph* frame = device->GetCurrentFrameRDG();
    ASSERT_TRUE(frame->Begin());
    frame->AddTransferPass("frame_copy").CopyBuffer(source, intermediate, {0, 0, 64});
    ASSERT_TRUE(frame->End());
    ASSERT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eSubmitted);
    device->FlushRHIThread();
    ASSERT_EQ(rhi->gpuDependencies.size(), 1u);
    EXPECT_EQ(rhi->gpuDependencies[0].consumer, RHICommandContextType::eGraphics);
    EXPECT_EQ(rhi->gpuDependencies[0].producer.queue, RHICommandContextType::eTransfer);
    const uint64_t graphicsSerial = rhi->submitted[0];

    RenderGraph transfer(device->GetRDGContext(), "read_frame_copy");
    ASSERT_TRUE(transfer.Begin());
    transfer.AddTransferPass("copy").CopyBuffer(intermediate, output, {0, 0, 64});
    ASSERT_TRUE(transfer.End());
    ASSERT_TRUE(device->ExecuteRenderGraph(transfer));
    ASSERT_EQ(rhi->gpuDependencies.size(), 2u);
    EXPECT_EQ(rhi->gpuDependencies[1].consumer, RHICommandContextType::eTransfer);
    EXPECT_EQ(rhi->gpuDependencies[1].producer.queue, RHICommandContextType::eGraphics);
    // Both modes reference the frame's producer group. The presentation copy shares its native
    // submission, which this backend counts as one serial; native tests cover the copy's own.
    const uint64_t expected = graphicsSerial;
    EXPECT_EQ(rhi->gpuDependencies[1].producer.serial, expected);
    EXPECT_TRUE(rhi->submissionWaits.empty());
    device->DestroyBuffer(source);
    device->DestroyBuffer(intermediate);
    device->DestroyBuffer(output);
}

TEST_P(AsyncUploadTest, PackedVertexRangesStayWholeAcrossStagingBlocks)
{
    // A block holds one GPU record and part of another. Start after the
    // first CPU vertex so source and destination offsets cannot coincide.
    StagingBufferManager manager(*device, 96, 192);
    StagingUploadQueue   queue(device, &manager, 16);
    constexpr uint32_t   stride = sizeof(SceneVertex);
    TestBuffer*          target = Buffer(2 * stride + 4);
    asset::Vertex        vertices[3]{};
    vertices[1].pos           = Vec4(1, 2, 3, 1);
    vertices[2].color         = Vec4(0.25f, 0.5f, 0.75f, 1);
    const BufferSource source = SceneVertexSource(vertices);
    EXPECT_FALSE(queue.EnqueueBuffer(target, 4, 2 * stride, source, false, 2 * stride));
    EXPECT_FALSE(queue.EnqueueBuffer(target, 4, stride - 4, source));
    EXPECT_FALSE(queue.HasPending());
    ASSERT_TRUE(queue.EnqueueBuffer(target, 4, 2 * stride, source, false, stride));
    vertices[1].pos = Vec4(0);
    ASSERT_TRUE(queue.Flush());
    device->FlushRHIThread();
    SceneVertex result[2];
    std::memcpy(result, target->bytes.data() + 4, sizeof(result));
    EXPECT_EQ(result[0].pos, Vec4(1, 2, 3, 1));
    EXPECT_EQ(result[1].color, vertices[2].color);
    queue.Destroy();
    manager.Destroy();
    device->DestroyBuffer(target);
}

TEST_P(AsyncUploadTest, StreamingBufferBatchIsAtomicAndRetiresTogether)
{
    StagingBufferManager            manager(*device, 64, 64);
    StagingUploadQueue              queue(device, &manager, 16);
    TestBuffer*                     first  = Buffer(16);
    TestBuffer*                     second = Buffer(16);
    std::array<uint8_t, 16>         payload{5, 1, 7, 4, 2, 8, 1, 6, 6, 5, 2, 8, 1, 4, 2, 3};
    StagingUploadQueue::BufferWrite batch[] = {{first, 4, 8, payload.data()}, {second, 12, 8, payload.data() + 8}};
    EXPECT_FALSE(queue.TryEnqueueStreamingBuffers(batch));
    EXPECT_FALSE(queue.HasPending());
    EXPECT_EQ(queue.GetStagedBytes(), 0u);
    batch[1].offset = 0;
    ASSERT_TRUE(queue.TryEnqueueStreamingBuffers(batch));
    EXPECT_EQ(queue.GetPendingBytes(), 16u);
    EXPECT_FALSE(queue.TryEnqueueStreamingBuffers(batch));
    EXPECT_EQ(queue.GetStagedBytes(), 16u);
    ASSERT_TRUE(queue.Flush());
    device->FlushRHIThread();
    EXPECT_TRUE(std::equal(payload.begin(), payload.begin() + 8, first->bytes.begin() + 4));
    EXPECT_TRUE(std::equal(payload.begin() + 8, payload.end(), second->bytes.begin()));
    EXPECT_FALSE(queue.TryEnqueueStreamingBuffers(batch));
    EXPECT_EQ(queue.GetStreamingStatistics().waitCalls, 0u);
    ASSERT_TRUE(device->GetRHI().WaitForCompletion(RHICommandContextType::eTransfer, rhi->submitted[2]));
    queue.ReclaimResources();
    EXPECT_TRUE(queue.TryEnqueueStreamingBuffers(batch));
    queue.Destroy();
    manager.Destroy();
    device->DestroyBuffer(first);
    device->DestroyBuffer(second);
}

TEST_P(AsyncUploadTest, StreamingTextureAdmissionIsNonblockingBoundedAndReclaimable)
{
    StagingBufferManager        manager(*device, 64, 64);
    StagingUploadQueue          queue(device, &manager, 16);
    const StagingPoolStatistics initialStreamStats = queue.GetStreamingStatistics();
    EXPECT_EQ(initialStreamStats.blockCount, 0u);
    EXPECT_EQ(initialStreamStats.capacityBytes, 0u);
    RHITexture*                texture = Texture();
    TestBuffer*                buffer  = Buffer(16);
    RHIBufferTextureCopyRegion twoByTwo{};
    twoByTwo.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);
    twoByTwo.textureSize = {2, 2, 1};
    RHIBufferTextureCopyRegion oneByOne{};
    oneByOne.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);
    oneByOne.textureSize = {1, 1, 1};
    RHIBufferTextureCopyRegion fourByFour{};
    fourByFour.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);
    fourByFour.textureSize = {4, 4, 1};
    std::array<uint8_t, 16> tilePixels{};
    tilePixels.fill(0x2A);
    std::array<uint8_t, 4>  singlePixel{1, 2, 3, 4};
    std::array<uint8_t, 64> oversizedPixels{};
    oversizedPixels.fill(0x7F);
    std::array<uint8_t, 16> bufferBytes{};
    bufferBytes.fill(0x55);
    ASSERT_TRUE(queue.TryEnqueueStreamingTexture(texture, MakeVecView(&twoByTwo, 1), tilePixels.size(), tilePixels.data()));
    EXPECT_EQ(queue.GetPendingBytes(), 16u);
    EXPECT_EQ(queue.GetStagedBytes(), 16u);
    const StagingPoolStatistics fullStreamStats = queue.GetStreamingStatistics();
    EXPECT_EQ(fullStreamStats.blockCount, 1u);
    EXPECT_EQ(fullStreamStats.capacityBytes, 16u);
    EXPECT_EQ(fullStreamStats.occupiedBytes, 16u);
    const uint32_t finalizedBeforeRefusal = rhi->finalizedLists;
    const uint32_t idleWaitsBeforeRefusal = rhi->deviceIdleWaits;

    // Pressure, oversized, and empty/null/zero requests are rejected without flushing or waiting.
    EXPECT_FALSE(queue.TryEnqueueStreamingTexture(texture, MakeVecView(&oneByOne, 1), singlePixel.size(), singlePixel.data()));
    EXPECT_FALSE(
        queue.TryEnqueueStreamingTexture(texture, MakeVecView(&fourByFour, 1), oversizedPixels.size(), oversizedPixels.data()));
    EXPECT_FALSE(queue.TryEnqueueStreamingTexture(texture, MakeVecView(&oneByOne, 1), 0, singlePixel.data()));
    EXPECT_FALSE(queue.TryEnqueueStreamingTexture(texture, MakeVecView(&oneByOne, 1), singlePixel.size(), nullptr));
    EXPECT_FALSE(queue.TryEnqueueStreamingTexture(texture, {}, singlePixel.size(), singlePixel.data()));
    EXPECT_EQ(rhi->finalizedLists, finalizedBeforeRefusal);
    EXPECT_EQ(rhi->deviceIdleWaits, idleWaitsBeforeRefusal);
    EXPECT_EQ(queue.GetStreamingStatistics().waitCalls, 0u);
    EXPECT_EQ(queue.GetPendingBytes(), 16u);
    EXPECT_EQ(queue.GetStagedBytes(), 16u);
    EXPECT_TRUE(queue.HasPending());

    // Regular staging remains available while the streaming pool is saturated.
    ASSERT_TRUE(queue.EnqueueBuffer(buffer, 0, bufferBytes.size(), bufferBytes.data()));
    EXPECT_EQ(queue.GetPendingBytes(), 32u);
    EXPECT_EQ(queue.GetStagedBytes(), 32u);
    ASSERT_TRUE(queue.Flush());
    device->FlushRHIThread();
    ASSERT_GT(rhi->submitted[2], rhi->completed[2]);
    EXPECT_TRUE(rhi->submissionWaits.empty());
    EXPECT_FALSE(queue.HasPending());
    EXPECT_EQ(queue.GetPendingBytes(), 0u);
    EXPECT_EQ(rhi->transfer.textureCopies.size(), 1u);
    EXPECT_TRUE(std::equal(bufferBytes.begin(), bufferBytes.end(), buffer->bytes.begin(), buffer->bytes.end()));

    // Hold back completion: reclaim cannot free the streaming block yet.
    queue.ReclaimResources();
    EXPECT_FALSE(queue.TryEnqueueStreamingTexture(texture, MakeVecView(&oneByOne, 1), singlePixel.size(), singlePixel.data()));

    // Advance the fake transfer via the executor so threaded observers see its published serial.
    EXPECT_TRUE(rhi->submissionWaits.empty());
    ASSERT_TRUE(device->GetRHI().WaitForCompletion(RHICommandContextType::eTransfer, rhi->submitted[2]));
    queue.ReclaimResources();
    EXPECT_EQ(queue.GetStreamingStatistics().occupiedBytes, 0u);
    ASSERT_TRUE(queue.TryEnqueueStreamingTexture(texture, MakeVecView(&twoByTwo, 1), tilePixels.size(), tilePixels.data()));
    bufferBytes.fill(0x99);
    ASSERT_TRUE(queue.EnqueueBuffer(buffer, 0, bufferBytes.size(), bufferBytes.data()));
    EXPECT_EQ(queue.GetPendingBytes(), 32u);

    // Shutdown flushes both pending uploads and destroys the streaming pool cleanly.
    queue.Destroy();
    device->FlushRHIThread();
    EXPECT_FALSE(queue.HasPending());
    EXPECT_EQ(queue.GetPendingBytes(), 0u);
    EXPECT_EQ(rhi->transfer.textureCopies.size(), 2u);
    EXPECT_TRUE(std::equal(bufferBytes.begin(), bufferBytes.end(), buffer->bytes.begin(), buffer->bytes.end()));
    const StagingPoolStatistics destroyedStreamStats = queue.GetStreamingStatistics();
    EXPECT_EQ(destroyedStreamStats.blockCount, 0u);
    EXPECT_EQ(destroyedStreamStats.capacityBytes, 0u);
    manager.Destroy();
    device->DestroyBuffer(buffer);
    device->DestroyTexture(texture);
}

INSTANTIATE_TEST_SUITE_P(ExecutionModes,
                         AsyncUploadTest,
                         testing::Values(RHIExecutionMode::eInline, RHIExecutionMode::eThreaded));
} // namespace
