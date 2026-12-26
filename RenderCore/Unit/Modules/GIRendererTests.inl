TEST_F(RenderCoreTest, SceneDrawRecordsIncludeBlendAndTransmissionWithoutChangingReceiverCoverage)
{
    sg::Scene                           source;
    HeapVector<UniquePtr<sg::Material>> materials;
    HeapVector<UniquePtr<sg::SubMesh>>  primitives;
    sg::Mesh                            mesh("occluders");
    for (uint32_t i = 0; i < 4; ++i)
    {
        UniquePtr<sg::Material> material        = MakeUnique<sg::Material>("surface");
        material->index                         = i;
        material->data.surfaceProperties.y      = i == 0 ? static_cast<float>(sg::AlphaMode::Blend)
                                                : i == 2 ? static_cast<float>(sg::AlphaMode::Mask)
                                                         : static_cast<float>(sg::AlphaMode::Opaque);
        material->data.sheenColorTransmission.w = i == 1 ? 1.0f : 0.0f;
        UniquePtr<sg::SubMesh> primitive        = MakeUnique<sg::SubMesh>("triangle", i * 3, 3, 3);
        primitive->SetMaterial(i, material.Get());
        mesh.AddSubMesh(primitive.Get());
        primitives.push_back(std::move(primitive));
        materials.push_back(std::move(material));
    }
    sg::Node node(0, "occluders");
    node.AddComponent(&mesh);
    source.AddRenderableNode(&node);
    SceneData data{};
    data.pScene = &source;
    RenderScene                     scene(device, data);
    const HeapVector<SceneMeshDraw> occluders = SnapshotSceneDraws(scene, GI_ALL, true, false);
    ASSERT_EQ(occluders.size(), 4u);
    for (uint32_t i = 0; i < occluders.size(); ++i)
    {
        EXPECT_EQ(occluders[i].firstTriangle, i);
        EXPECT_EQ(occluders[i].materialIndex, i);
    }
    const HeapVector<SceneMeshDraw> receivers = SnapshotSceneDraws(scene);
    ASSERT_EQ(receivers.size(), 2u);
    EXPECT_EQ(receivers[0].firstTriangle, 2u);
    EXPECT_EQ(receivers[1].firstTriangle, 3u);
}

// Field construction programs on this fake device, which reports desktop compute limits. The scene
// needs whole vertex records and node, material and UV buffers to snapshot. Scenes here have
// no triangles, so their field publishes once its clearing submission retires.
void EnableDistanceFieldTestDevice(TestRHI* rhi, RenderDevice* device)
{
    const char* const programs[][2] = {{"DistanceFieldSnapshotSP", "distance_field_snapshot"},
                                       {"DistanceFieldSnapshotVerticesSP", "distance_field_snapshot_vertices"},
                                       {"DistanceFieldClearSP", "distance_field_clear"},
                                       {"DistanceFieldPrepareSP", "distance_field_prepare"},
                                       {"DistanceFieldAdvanceSP", "distance_field_advance"},
                                       {"DistanceFieldBatchClearSP", "distance_field_batch_clear"},
                                       {"DistanceFieldJobsSP", "distance_field_jobs"},
                                       {"DistanceFieldCoverageSP", "distance_field_coverage"},
                                       {"DistanceFieldCountSP", "distance_field_count"},
                                       {"DistanceFieldScanSP", "distance_field_scan"},
                                       {"DistanceFieldScanSumsSP", "distance_field_scan_sums"},
                                       {"DistanceFieldAllocateSP", "distance_field_allocate"},
                                       {"DistanceFieldCompactSP", "distance_field_compact"},
                                       {"DistanceFieldEmitSP", "distance_field_emit"},
                                       {"DistanceFieldHierarchySP", "distance_field_hierarchy"}};
    for (const char* const(&program)[2] : programs)
    {
        if (device->GetShaderProgramManager().RequestShaderProgram(program[0]) == nullptr)
        {
            RHIShaderCreateInfo shader;
            shader.stageFlags.SetFlag(RHIShaderStageFlagBits::eCompute);
            shader.spirvFileName[ToUnderlying(RHIShaderStage::eCompute)] =
                std::string("DistanceField/") + program[1] + ".comp.spv";
            RegisterReflectedShader(*rhi, program[0], shader);
            CreateTestShaderProgram(device, program[0]);
        }
    }
    if (device->GetShaderProgramManager().RequestShaderProgram("intent") == nullptr)
    {
        CreateTestShaderProgram(device, "intent");
    }
}

TEST_F(RenderCoreTest, DenseLocalFieldRespectsPoolPackingAndRefreshBudget)
{
    DistanceFieldSceneSettings settings;
    settings.deriveCapacities      = true;
    settings.persistentBudgetBytes = 512ull << 20;
    const uint64_t published       = 131ull << 20;
    // 8,597 occupied cells overflowed the 8,000 bricks of the original local
    // atlas. A small pool can afford all 32 cubed, including its temporary build.
    EXPECT_EQ(settings.ResolveLocalAtlasSide(2, published, 2048), 256u);
    // Nine slots include the unused columns in the second row. Two scene
    // fields must continue to fit during a refresh.
    EXPECT_EQ(settings.ResolveLocalAtlasSide(9, published, 2048), 160u);
    EXPECT_EQ(settings.ResolveLocalAtlasSide(2, published, 400), 160u);
    EXPECT_EQ(settings.ResolveLocalAtlasSide(2, published, 256), 0u);
    EXPECT_EQ(settings.ResolveLocalAtlasSide(2, settings.persistentBudgetBytes, 2048), 0u);
}

TEST_F(RenderCoreTest, DistanceFieldDerivedCapacitiesFitNativeAllocationBudget)
{
    sceneInputs.vertices  = Buffer(sizeof(asset::Vertex));
    sceneInputs.indices   = Buffer();
    sceneInputs.nodes     = Buffer();
    sceneInputs.materials = Buffer();
    sceneInputs.uv        = Buffer();
    // The generation's separately allocated range table must be charged alongside shared scratch.
    // Its 4,352-byte native allocation exceeds any incidental slack between capacity steps.
    for (uint32_t instance = 0; instance < 257; ++instance)
    {
        sceneInputs.shadowCasters.push_back({sg::AABB(Vec3(-1), Vec3(1)), 1});
        sceneInputs.triangleRanges.push_back({instance * 100, 100, GI_STATIC, Vec4(0)});
    }
    EnableDistanceFieldTestDevice(rhi, device);
    sg::Scene source;
    source.GetAABB() = sg::AABB(Vec3(-1), Vec3(1));
    SceneData data{};
    data.pScene = &source;
    struct StreamedScene : RenderScene
    {
        using RenderScene::RenderScene;
        bool RecyclesIndexRanges() const override
        {
            return true;
        }
    };
    StreamedScene scene(device, data);
    // This fixture injects GPU records without scene nodes; retain its authored synthetic bounds.
    source.GetAABB() = sg::AABB(Vec3(-1), Vec3(1));
    ASSERT_EQ(scene.GetTriangleRecordCount(), 25700u);
    DistanceFieldSceneSettings settings;
    settings.cellsPerAxis       = 4;
    settings.atlasTexelsPerAxis = 8;
    settings.jobCapacity        = 1;
    settings.referenceCapacity  = 1;
    settings.deriveCapacities   = true;
    // Device headroom must not replace the explicit scratch limit.
    rhi->info.deviceLocalMemoryBytes = 8ull * 1024 * 1024 * 1024;
    rhi->bufferAllocationAlignment   = 256;
    rhi->bufferAllocationPadding     = 0;
    for (uint32_t scenario = 0; scenario < 3; ++scenario)
    {
        SCOPED_TRACE(scenario);
        // The proportional payload estimate fills this budget, but every native buffer rounds up.
        // Also verify that an unaffordable floor and a failed requirements query allocate nothing.
        settings.scratchBudgetBytes    = scenario == 1 ? 1 : 65539;
        rhi->failBufferAllocationQuery = scenario == 2;
        DistanceFieldScene field(device, settings);
        const uint32_t     creations = rhi->bufferCreations;
        RenderGraph&       graph     = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        const DistanceFieldScene::State state = field.BuildRenderGraph(graph, scene);
        if (scenario == 0)
        {
            ASSERT_NE(state, DistanceFieldScene::State::Failed) << field.GetFailureReason();
            const uint64_t snapshot = sizeof(Vec4) + sceneInputs.nodes->GetRequiredSize()
                                    + sceneInputs.materials->GetRequiredSize() + sceneInputs.uv->GetRequiredSize()
                                    + sceneInputs.indices->GetRequiredSize();
            EXPECT_EQ(field.GetSnapshotBytes(), snapshot);
            EXPECT_LE(field.GetScratchBytes(), settings.scratchBudgetBytes);
            EXPECT_GT(field.GetScratchBytes(), settings.scratchBudgetBytes - 4096);
            uint32_t rangeBuffers = 0;
            for (const RHIBufferCreateInfo& info : rhi->createdBufferInfos)
            {
                if (info.tag == "field_instance_ranges")
                {
                    EXPECT_EQ(info.size, 257 * sizeof(glm::uvec4));
                    ++rangeBuffers;
                }
            }
            EXPECT_EQ(rangeBuffers, 1u);
        }
        else
        {
            EXPECT_EQ(state, DistanceFieldScene::State::Failed);
            EXPECT_EQ(rhi->bufferCreations, creations);
        }
        graph.AddComputePass(IntentPass("keepalive"));
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;
        field.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
        field.Destroy();
        device->NextFrame();
    }
    rhi->failBufferAllocationQuery = false;
    for (RHIBuffer* buffer :
         {sceneInputs.vertices, sceneInputs.indices, sceneInputs.nodes, sceneInputs.materials, sceneInputs.uv})
    {
        device->DestroyBuffer(buffer);
    }
    sceneInputs = {};
}

TEST_F(RenderCoreTest, DistanceFieldSuspendDropsAnUnfinishedBuildAndFreesItsScratch)
{
    sceneInputs.vertices  = Buffer(sizeof(asset::Vertex));
    sceneInputs.indices   = Buffer();
    sceneInputs.nodes     = Buffer();
    sceneInputs.materials = Buffer();
    sceneInputs.uv        = Buffer();
    sceneInputs.shadowCasters.push_back({sg::AABB(Vec3(-1), Vec3(1)), 1});
    sceneInputs.triangleRanges.push_back({0, 100, GI_STATIC, Vec4(0)});
    EnableDistanceFieldTestDevice(rhi, device);
    sg::Scene source;
    source.GetAABB() = sg::AABB(Vec3(-1), Vec3(1));
    SceneData data{};
    data.pScene = &source;
    RenderScene scene(device, data);
    source.GetAABB() = sg::AABB(Vec3(-1), Vec3(1));
    DistanceFieldSceneSettings settings;
    settings.cellsPerAxis            = 4;
    settings.atlasTexelsPerAxis      = 8;
    settings.jobCapacity             = 1;
    settings.referenceCapacity       = 1;
    settings.deriveCapacities        = true;
    settings.scratchBudgetBytes      = 65539;
    rhi->info.deviceLocalMemoryBytes = 8ull * 1024 * 1024 * 1024;
    rhi->bufferAllocationAlignment   = 256;
    rhi->bufferAllocationPadding     = 0;
    DistanceFieldScene field(device, settings);
    {
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        ASSERT_EQ(field.BuildRenderGraph(graph, scene), DistanceFieldScene::State::Pending) << field.GetFailureReason();
        graph.AddComputePass(IntentPass("keepalive"));
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;
        field.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
        device->NextFrame();
    }
    ASSERT_GT(field.GetScratchBytes(), 0u);
    // HW-only frames record no field work; the dropped build's scratch retires with its GPU work.
    for (uint32_t frame = 0; frame < 8 && field.GetScratchBytes() != 0; ++frame)
    {
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        field.Suspend();
        graph.AddComputePass(IntentPass("keepalive"));
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;
        device->NextFrame();
    }
    EXPECT_EQ(field.GetScratchBytes(), 0u);
    EXPECT_EQ(field.GetState(), DistanceFieldScene::State::Pending);
    {
        // Selecting Compute again restarts the dropped build.
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        EXPECT_EQ(field.BuildRenderGraph(graph, scene), DistanceFieldScene::State::Pending) << field.GetFailureReason();
        EXPECT_GT(field.GetScratchBytes(), 0u);
        graph.AddComputePass(IntentPass("keepalive"));
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;
        field.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
        device->NextFrame();
    }
    field.Destroy();
    for (RHIBuffer* buffer :
         {sceneInputs.vertices, sceneInputs.indices, sceneInputs.nodes, sceneInputs.materials, sceneInputs.uv})
    {
        device->DestroyBuffer(buffer);
    }
    sceneInputs = {};
}
