namespace
{
TEST_P(RDGScheduledSubmissionTest, CapturesAcceptedComputeAndExactCrossFrameDependencies)
{
    TestBuffer*        buffer = Buffer();
    RenderGraph&       graph  = *device->GetCurrentFrameRDG();
    RDGExtractedBuffer first  = BuildFailureGraph(graph, buffer);
    EXPECT_FALSE(RDGSubmissionTestAccess::LoggedAsyncCompute(*device));
    ASSERT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eSubmitted);
    device->FlushRHIThread();
    ASSERT_TRUE(first);
    EXPECT_TRUE(RDGSubmissionTestAccess::LoggedAsyncCompute(*device));
    const RDGMetricsSnapshot initial = device->GetRDGMetrics().GetLastSnapshot();
    ASSERT_EQ(initial.submissions.size(), 2u);
    EXPECT_EQ(initial.submissions[0].queue, RHICommandContextType::eAsyncCompute);
    EXPECT_EQ(initial.submissions[0].queueEquivalenceId, 1u);
    ASSERT_EQ(initial.submissions[1].dependencies.size(), 1u);
    EXPECT_EQ(initial.submissions[1].dependencies[0].producer, 0u);
    EXPECT_TRUE(initial.submissions[1].dependencies[0].semaphore);
    EXPECT_EQ(initial.submissions[1].dependencies[0].producerQueue, RHICommandContextType::eAsyncCompute);
    EXPECT_FALSE(initial.submissions[1].dependencies[0].external);
    EXPECT_EQ(initial.submissions[1].waitStages, int64_t(RHIPipelineStageFlagBits::eAllCommands));
    device->NextFrame();
    RDGExtractedBuffer second = BuildFailureGraph(graph, buffer);
    ASSERT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eSubmitted);
    device->FlushRHIThread();
    ASSERT_TRUE(second);
    const RDGMetricsSnapshot& repeated               = device->GetRDGMetrics().GetLastSnapshot();
    bool                      foundExternalSemaphore = false;
    for (const RDGSubmissionDependencyMetrics& dependency : repeated.submissions[0].dependencies)
    {
        foundExternalSemaphore |=
            dependency.external && dependency.semaphore && dependency.producerQueue == RHICommandContextType::eGraphics;
    }
    EXPECT_TRUE(foundExternalSemaphore);
    EXPECT_GE(repeated.submissionCPUUs, 0.0);
    const std::string formatted = RDGMetrics::Format(repeated);
    EXPECT_NE(formatted.find("native_queue_id=1"), std::string::npos);
    EXPECT_NE(formatted.find("producer_external="), std::string::npos);
    EXPECT_NE(formatted.find("synchronization=semaphore_boundary"), std::string::npos);
    first.Reset();
    second.Reset();
    device->DestroyBuffer(buffer);
}

TEST_P(RDGScheduledSubmissionTest, CaptureLimitsDoNotChangeSubmissionDependencies)
{
    RDGMetricsOptions options    = device->GetRDGMetrics().GetOptions();
    options.maxSubmissionDetails = 1;
    options.maxDependencyDetails = 0;
    device->GetRDGMetrics().Configure(options);
    TestBuffer*        buffer = Buffer();
    RenderGraph&       graph  = *device->GetCurrentFrameRDG();
    RDGExtractedBuffer output = BuildFailureGraph(graph, buffer);
    ASSERT_EQ(device->ExecuteRenderGraph(&viewport), RenderFrameResult::eSubmitted);
    device->FlushRHIThread();
    ASSERT_TRUE(output);
    const RDGMetricsSnapshot& capture = device->GetRDGMetrics().GetLastSnapshot();
    EXPECT_EQ(capture.submissions.size(), 1u);
    EXPECT_EQ(capture.omittedSubmissionDetails, 1u);
    EXPECT_EQ(capture.omittedDependencyDetails, 1u);
    EXPECT_TRUE(capture.submissions[0].dependencies.empty());
    ASSERT_EQ(rhi->gpuDependencies.size(), 1u);
    EXPECT_EQ(rhi->gpuDependencies[0].producer.queue, RHICommandContextType::eAsyncCompute);
    output.Reset();
    device->DestroyBuffer(buffer);
}

TEST_P(RDGScheduledSubmissionTest, FailedComputeFrameDoesNotReportFirstUse)
{
    TestBuffer*        buffer = Buffer();
    RDGExtractedBuffer output = BuildFailureGraph(*device->GetCurrentFrameRDG(), buffer);
    rhi->failSubmissionAt     = 2;
    device->ExecuteRenderGraph(&viewport);
    device->FlushRHIThread();
    EXPECT_TRUE(device->AreSubmissionsBlocked());
    EXPECT_FALSE(output);
    EXPECT_FALSE(RDGSubmissionTestAccess::LoggedAsyncCompute(*device));
    device->DestroyBuffer(buffer);
}
} // namespace
