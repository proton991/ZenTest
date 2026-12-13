#include "ZenRender/RDG/TestSupport/SubmissionHistory.h"

namespace
{
using namespace zen::test::rdg;

class RDGSubmissionHistoryTest : public RDGQueuePreferenceTest
{};

TEST_P(RDGSubmissionHistoryTest, UploadedResourceWaitIsAttachedOnlyToItsComputeConsumer)
{
    TestBuffer*                    uploaded  = Buffer();
    TestBuffer*                    unrelated = Buffer();
    const SmallVector<uint8_t, 64> bytes(64);
    device->UpdateBuffer(uploaded, uint32_t(bytes.size()), bytes.data());
    RenderGraph flush(device->GetRDGContext(), "flush_upload");
    ASSERT_TRUE(flush.Begin());
    ASSERT_TRUE(flush.End());
    ASSERT_TRUE(device->ExecuteRenderGraph(flush));
    const RHISubmissionDependency producer = RDGSubmissionTestAccess::Submission(*device, uploaded);
    ASSERT_GT(producer.serial, 0u);
    RenderGraph graph(device->GetRDGContext(), "group_upload_history");
    ASSERT_TRUE(graph.Begin());
    AddScheduledBufferPass(graph, "independent", RHICommandContextType::eGraphics,
                           graph.GetResourceManager()->ImportHostWrittenBuffer(unrelated));
    AddScheduledBufferPass(graph, "consumer", RHICommandContextType::eAsyncCompute,
                           graph.GetResourceManager()->ImportBuffer(uploaded));
    ASSERT_TRUE(graph.End());
    RDGExecutor executor(&device->GetRDGContext());
    executor.GetResourceStateTracker() = RDGSubmissionTestAccess::Tracker(*device);
    ConfigureGroupMetrics(executor);
    GroupAccess::Plan plan;
    ASSERT_TRUE(GroupAccess::Prepare(executor, graph, plan));
    RenderSubmissionUpdate update;
    const uint64_t         queries = rhi->progressQueries;
    ASSERT_TRUE(RDGSubmissionTestAccess::PrepareHistory(*device, graph, plan.schedule, update));
    EXPECT_EQ(rhi->progressQueries, queries);
    ASSERT_EQ(update.schedule.groups.size(), 2u);

    const uint32_t independentGroup = ScheduledGroup(update.schedule, 0);

    const uint32_t consumerGroup    = ScheduledGroup(update.schedule, 1);

    EXPECT_TRUE(update.schedule.groups[independentGroup].externalPredecessors.empty());

    ASSERT_EQ(update.schedule.groups[consumerGroup].externalPredecessors.size(), 1u);

    const uint32_t id = update.schedule.groups[consumerGroup].externalPredecessors[0];
    ExpectPoint(update.externalPoints[id], producer.queue, producer.serial);
    plan.schedule = update.schedule;
    RecordedGroupLists recorded(*device, plan.schedule);
    ASSERT_TRUE(GroupAccess::ExecuteGroups(executor, plan, recorded.lists, update.initialStates));
    EXPECT_TRUE(plan.schedule.groups[independentGroup].externalPredecessors.empty());
    ExpectValidGroupMetrics(executor);
    EXPECT_TRUE(rhi->submissionWaits.empty());
    device->DestroyBuffer(uploaded);
    device->DestroyBuffer(unrelated);
}

TEST_P(RDGSubmissionHistoryTest, GroupRecordingMergesAllLocalReadersAndForeignWaits)
{
    TestBuffer*  buffer = Buffer();
    HistoryInput input;
    input.Add(RHICommandContextType::eGraphics, buffer->GetStableId(), RHIAccessMode::eRead);
    input.Add(RHICommandContextType::eAsyncCompute, buffer->GetStableId(), RHIAccessMode::eRead);
    RenderSubmissionHistory& history = RDGSubmissionTestAccess::History(*device);
    RenderSubmissionUpdate   readers;
    ASSERT_TRUE(PrepareHistory(history, input, readers));
    const SmallVector<uint64_t, 2> serials{8, 12};
    AcceptHistory(history, readers, serials);
    RenderGraph graph(device->GetRDGContext(), "overwrite_parallel_readers");
    ASSERT_TRUE(graph.Begin());
    AddScheduledBufferPass(graph, "overwrite", RHICommandContextType::eAsyncCompute, {},
                           graph.GetResourceManager()->ImportBuffer(buffer));
    ASSERT_TRUE(graph.End());
    RDGExecutor executor(&device->GetRDGContext());
    ConfigureGroupMetrics(executor);
    GroupAccess::Plan plan;
    ASSERT_TRUE(GroupAccess::Prepare(executor, graph, plan));
    RenderSubmissionUpdate update;
    ASSERT_TRUE(RDGSubmissionTestAccess::PrepareHistory(*device, graph, plan.schedule, update));
    ASSERT_EQ(update.initialStates.size(), 2u);
    EXPECT_EQ(update.schedule.groups[0].externalPredecessors.size(), 2u);
    plan.schedule = update.schedule;
    RecordedGroupLists recorded(*device, plan.schedule);
    ASSERT_TRUE(GroupAccess::ExecuteGroups(executor, plan, recorded.lists, update.initialStates));
    ExpectValidGroupMetrics(executor);
    recorded.Replay();
    ASSERT_FALSE(rhi->compute.bufferTransitions.empty());
    EXPECT_EQ(rhi->compute.bufferTransitions[0].oldAccessMode, RHIAccessMode::eRead);
    for (const TestContext::BarrierBatch& batch : rhi->compute.barrierBatches)
    {
        EXPECT_TRUE(RHIQueueSupportsStages(rhi->computeCopy, batch.source));
    }
    device->InvalidateExternalBufferState(buffer);
    EXPECT_EQ(history.Find(buffer->GetStableId()), nullptr);
    EXPECT_FALSE(history.CanCommit(update));
    device->DestroyBuffer(buffer);
}

TEST_P(RDGSubmissionHistoryTest, TextureViewsSharePhysicalHistoryAndInvalidation)
{
    RHITexture*              texture = Texture();
    RHITextureViewCreateInfo info;
    info.format          = texture->GetFormat();
    info.type            = RHITextureType::e2D;
    RHITextureView* view = texture->CreateView(info);
    ASSERT_NE(view, nullptr);
    RenderGraph graph(device->GetRDGContext(), "texture_view_history");
    ASSERT_TRUE(graph.Begin());
    RDGComputePassDesc pass = IntentPass();
    pass.SetQueuePreference(RDGQueuePreference::ePreferAsyncCompute);
    pass.BindStorageImage("write_image", view);
    graph.AddComputePass(pass);
    ASSERT_TRUE(graph.End());
    RDGExecutor       executor(&device->GetRDGContext());
    GroupAccess::Plan plan;
    ASSERT_TRUE(GroupAccess::Prepare(executor, graph, plan));
    RenderSubmissionUpdate update;
    ASSERT_TRUE(RDGSubmissionTestAccess::PrepareHistory(*device, graph, plan.schedule, update));
    RenderSubmissionHistory& history = RDGSubmissionTestAccess::History(*device);
    ASSERT_TRUE(RHISubmissionStateTestAccess::Queue(*update.state));
    ASSERT_TRUE(history.Commit(update));
    EXPECT_NE(history.Find(texture->GetStableId()), nullptr);
    EXPECT_EQ(history.Find(view->GetStableId()), nullptr);
    device->InvalidateExternalTextureState(texture);
    EXPECT_EQ(history.Find(texture->GetStableId()), nullptr);
    device->DestroyTexture(texture);
}

TEST_P(RDGSubmissionHistoryTest, ParallelImageReadersRetainLayoutAndWaitBeforeTransition)
{
    RHITexture*              texture = Texture();
    RenderSubmissionHistory& history = RDGSubmissionTestAccess::History(*device);
    HistoryInput             input;
    input.Add(RHICommandContextType::eGraphics, texture->GetStableId(), RHIAccessMode::eRead, RHITextureUsage::eSampled);
    input.Add(RHICommandContextType::eAsyncCompute, texture->GetStableId(), RHIAccessMode::eRead, RHITextureUsage::eSampled);
    RenderSubmissionUpdate readers;
    ASSERT_TRUE(PrepareHistory(history, input, readers));
    const SmallVector<uint64_t, 2> serials{3, 5};
    AcceptHistory(history, readers, serials);

    for (bool transition : {false, true})
    {
        RenderGraph graph(device->GetRDGContext(), "prior_image_readers");
        ASSERT_TRUE(graph.Begin());
        const RDGTexture   logical = graph.GetResourceManager()->ImportTexture(texture, RDGImportContents::eDefined);
        RDGComputePassDesc pass    = IntentPass();
        pass.SetQueuePreference(RDGQueuePreference::ePreferAsyncCompute);
        if (transition)
        {
            pass.BindStorageImage("write_image", logical);
        }
        else
        {
            pass.BindSampledTexture("texture", nullptr, logical);
        }
        graph.AddComputePass(pass);
        ASSERT_TRUE(graph.End());
        RDGExecutor executor(&device->GetRDGContext());
        ConfigureGroupMetrics(executor);
        GroupAccess::Plan plan;
        ASSERT_TRUE(GroupAccess::Prepare(executor, graph, plan));
        RenderSubmissionUpdate update;
        ASSERT_TRUE(RDGSubmissionTestAccess::PrepareHistory(*device, graph, plan.schedule, update));
        EXPECT_EQ(update.schedule.groups[0].externalPredecessors.size(), transition ? 2u : 1u);
        plan.schedule = update.schedule;
        RecordedGroupLists recorded(*device, plan.schedule);
        ASSERT_TRUE(GroupAccess::ExecuteGroups(executor, plan, recorded.lists, update.initialStates));
        ExpectValidGroupMetrics(executor);
        recorded.Replay();
        if (transition)
        {
            ASSERT_EQ(rhi->compute.textureTransitions.size(), 1u);
            EXPECT_EQ(rhi->compute.textureTransitions[0].oldUsage, RHITextureUsage::eSampled);
            EXPECT_EQ(rhi->compute.textureTransitions[0].newUsage, RHITextureUsage::eStorage);
            EXPECT_TRUE(rhi->compute.textureTransitions[0].GetSourceAccess().HasFlag(RHIAccessFlagBits::eShaderRead));
        }
        else
        {
            EXPECT_TRUE(rhi->compute.textureTransitions.empty());
        }
    }
    device->DestroyTexture(texture);
}

TEST_P(RDGGroupQueueTest, ExactReaderTimelinesShareLocalBarrierOnlyWhenNativeQueuesAlias)
{
    const bool   alias  = std::get<1>(GetParam());
    TestBuffer*  buffer = Buffer();
    HistoryInput input;
    input.Add(RHICommandContextType::eAsyncCompute, buffer->GetStableId(), RHIAccessMode::eRead);
    input.Add(RHICommandContextType::eTransfer, buffer->GetStableId(), RHIAccessMode::eRead);
    RenderSubmissionHistory& history = RDGSubmissionTestAccess::History(*device);
    RenderSubmissionUpdate   readers;
    RHIQueueCapabilities     queues = DistinctComputeQueues();
    queues.queueIds[2]              = alias ? 1 : 2;
    ASSERT_TRUE(PrepareHistory(history, input, readers, queues));
    const SmallVector<uint64_t, 2> serials{19, 2};
    AcceptHistory(history, readers, serials);
    RenderGraph graph(device->GetRDGContext(), "overwrite_aliased_readers");
    ASSERT_TRUE(graph.Begin());
    AddScheduledBufferPass(graph, "overwrite", RHICommandContextType::eAsyncCompute, {},
                           graph.GetResourceManager()->ImportBuffer(buffer));
    ASSERT_TRUE(graph.End());
    RDGExecutor executor(&device->GetRDGContext());
    ConfigureGroupMetrics(executor);
    GroupAccess::Plan plan;
    ASSERT_TRUE(GroupAccess::Prepare(executor, graph, plan));
    RenderSubmissionUpdate update;
    ASSERT_TRUE(RDGSubmissionTestAccess::PrepareHistory(*device, graph, plan.schedule, update));
    EXPECT_EQ(update.schedule.groups[0].externalPredecessors.size(), 2u);
    plan.schedule = update.schedule;
    RecordedGroupLists recorded(*device, plan.schedule);
    ASSERT_TRUE(GroupAccess::ExecuteGroups(executor, plan, recorded.lists, update.initialStates));
    ExpectValidGroupMetrics(executor);
    recorded.Replay();
    ASSERT_FALSE(rhi->compute.bufferTransitions.empty());
    bool transferScope = false;
    for (const TestContext::BarrierBatch& batch : rhi->compute.barrierBatches)
    {
        transferScope |= batch.source.HasFlag(RHIPipelineStageFlagBits::eTransfer);
    }
    EXPECT_EQ(transferScope, alias);
    device->DestroyBuffer(buffer);
}

TEST_P(RDGSubmissionHistoryTest, LaterUploadWaitsForBothGraphicsAndComputeReaders)
{
    TestBuffer*  buffer = Buffer();
    HistoryInput input;
    input.Add(RHICommandContextType::eGraphics, buffer->GetStableId(), RHIAccessMode::eRead);
    input.Add(RHICommandContextType::eAsyncCompute, buffer->GetStableId(), RHIAccessMode::eRead);
    RenderSubmissionHistory& history = RDGSubmissionTestAccess::History(*device);
    RenderSubmissionUpdate   readers;
    ASSERT_TRUE(PrepareHistory(history, input, readers));
    const SmallVector<uint64_t, 2> serials{3, 7};
    AcceptHistory(history, readers, serials);
    device->GetRHI().GetRuntime().thread.Invoke([this] {
        rhi->submitted[0] = 3;
        rhi->submitted[1] = 7;
    });
    SmallVector<uint8_t, 64> bytes(64);
    std::fill(bytes.begin(), bytes.end(), uint8_t(0x6b));
    device->UpdateBuffer(buffer, uint32_t(bytes.size()), bytes.data());
    RenderGraph flush(device->GetRDGContext(), "overwrite_readers_upload");
    ASSERT_TRUE(flush.Begin());
    ASSERT_TRUE(flush.End());
    ASSERT_TRUE(device->ExecuteRenderGraph(flush));
    bool graphics = false;
    bool compute  = false;
    for (const TestRHI::SubmissionDependency& wait : rhi->gpuDependencies)
    {
        graphics |= wait.consumer == RHICommandContextType::eTransfer && wait.producer.queue == RHICommandContextType::eGraphics
                 && wait.producer.serial == 3;
        compute  |= wait.consumer == RHICommandContextType::eTransfer
                 && wait.producer.queue == RHICommandContextType::eAsyncCompute && wait.producer.serial == 7;
    }
    EXPECT_TRUE(graphics);
    EXPECT_TRUE(compute);
    EXPECT_TRUE(rhi->submissionWaits.empty());
    EXPECT_EQ(std::memcmp(buffer->bytes.data(), bytes.data(), bytes.size()), 0);
    device->DestroyBuffer(buffer);
}

INSTANTIATE_TEST_SUITE_P(InlineAndThreaded,
                         RDGSubmissionHistoryTest,
                         testing::Values(RHIExecutionMode::eInline, RHIExecutionMode::eThreaded));



TEST_F(ThreadedRenderCoreTest, ExternalInvalidationSurvivesPendingFrameConfirmation)
{
    CreateTestShaderProgram(device, "intent");
    TestBuffer*  buffer = Buffer();
    RenderGraph* graph  = device->GetCurrentFrameRDG();
    ASSERT_TRUE(graph->Begin());
    RDGComputePassDesc pass = IntentPass();
    pass.BindStorageBuffer("write_buffer", buffer, RDGContentGuarantee::eFullWrite);
    graph->AddComputePass(pass).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });
    ASSERT_TRUE(graph->End());
    ArmGate();
    ASSERT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eSubmitted);
    ASSERT_EQ(gate.entered.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    ASSERT_EQ(RDGSubmissionTestAccess::PendingFrameCount(*device), 1u);
    EXPECT_NE(RDGSubmissionTestAccess::History(*device).Find(buffer->GetStableId()), nullptr);
    device->InvalidateExternalBufferState(buffer);
    EXPECT_FALSE(RDGSubmissionTestAccess::HasHistory(*device, buffer->GetStableId()));
    gate.Open();
    device->FlushRHIThread();
    EXPECT_FALSE(RDGSubmissionTestAccess::HasHistory(*device, buffer->GetStableId()));
    device->DestroyBuffer(buffer);
}
} // namespace
