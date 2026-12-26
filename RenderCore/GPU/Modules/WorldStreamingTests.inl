static SceneData WorldTestData(asset::LoadedScene& world, sg::Camera& camera)
{
    SceneData data{};
    data.pScene      = world.scene.Get();
    data.pCamera     = &camera;
    data.pVertices   = world.vertices.data();
    data.numVertices = static_cast<uint32_t>(world.vertices.size());
    data.pIndices    = world.indices.data();
    data.numIndices  = static_cast<uint32_t>(world.indices.size());
    data.worldSource = &world;
    return data;
}

struct AdjacentCellWorld
{
    zen::test::AssemblyFiles files;
    asset::SceneLoadResult   loaded;
    const Vec3               eye{-58, .5f, 3};

    void Load(bool cold)
    {
        ASSERT_NO_FATAL_FAILURE(files.Open());
        ASSERT_NO_FATAL_FAILURE(files.WriteAdjacentCells(false, cold));
        asset::SceneImportRequest request{files.path.string()};
        request.retainCanonicalAsset = false;
        request.world.eye            = eye;
        request.world.radiusMeters   = 8;
        request.world.modelPoolBytes = 1u << 20;
        loaded                       = asset::LoadScene(request);
        ASSERT_TRUE(loaded.scene) << loaded.error;
        asset::LoadedScene& world = *loaded.scene;
        sys::SceneEditor::ApplySceneFrame(world.scene.Get(), world.normalizationCenter, world.normalizationScale);
    }
};

TEST_P(RayQueryIntegrationTest, StreamedCellRebuildsRayMembershipWhenColdModelArrivesAndLeaves)
{
    if (!device->GetGPUInfo().rayTracing.IsUsable() || !device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Hardware ray tracing unavailable";
    }
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    AdjacentCellWorld cells;
    ASSERT_NO_FATAL_FAILURE(cells.Load(true));
    asset::LoadedScene& world = *cells.loaded.scene;
    sg::Camera          camera(cells.eye, Vec3(-58, .5f, 0), 1);
    SceneData   data = WorldTestData(world, camera);
    RenderScene scene(device, data);
    scene.LoadSceneMaterials();
    scene.LoadSceneTextures();
    scene.PrepareBuffers();
    ASSERT_TRUE(scene.StartTextureStreaming());
    SceneRayQuery queries(device);
    for (uint32_t step = 0; step < 3; ++step)
    {
        SCOPED_TRACE(step);
        const bool  east = step == 1;
        const float x    = east ? 62.0f : -58.0f;
        camera.SetPose(Vec3(x, .5f, 3), Vec3(x, .5f, 0));
        const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        do
        {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            device->NextFrame();
            ASSERT_TRUE(scene.Update());
            ASSERT_TRUE(scene.PrepareViewResources(512, 512));
            scene.OnViewDispatched(true, {});
            // Returning west can briefly keep both cells live. Wait for actual eviction.
        } while (east ? (scene.GetInstanceCount() < 3 || !scene.GetInstanceMask(2) || scene.GetInstanceMask(0))
                      : (!scene.GetInstanceMask(0) || scene.GetWorldStreamingStats()->modelUsedBytes != 0));
        if (step == 2)
        {
            ASSERT_EQ(scene.GetPrimitiveCount(2), 0u);
        }
        ASSERT_TRUE(scene.Update());
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
        EXPECT_EQ(queries.GetBuildStatistics().updated, 0u);
        RDGComputePassDesc bindings;
        queries.BindInputs(bindings, scene);
        ASSERT_EQ(bindings.accelerationStructureBindings.size(), 1u);
        EXPECT_EQ(bindings.accelerationStructureBindings[0].pStructure->GetReferencedStructures().size(), east ? 2u : 1u);
        // Ray zero crosses the cold model only. Keep the ray fixed across both cell transitions.
        RHIBuffer* readback = RecordScenePipelineCheck(graph, scene, queries, Vec4(61.25f, .25f, 0, 0), false, false);
        ASSERT_NE(readback, nullptr);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        const bool submitted = device->ExecuteRenderGraph(graph);
        queries.OnRenderGraphExecuted(submitted ? RenderFrameResult::eSubmitted : RenderFrameResult::eFailed);
        ASSERT_TRUE(submitted);
        device->WaitForIdle();
        const Vec4* result = reinterpret_cast<const Vec4*>(readback->Map());
        ASSERT_NE(result, nullptr);
        EXPECT_NEAR(result[0].x, east ? 1.f : -1.f, 1e-5f);
        if (east)
        {
            EXPECT_EQ(result[0].y, float(scene.GetPrimitive(2, 0).material));
        }
        readback->Unmap();
    }
    queries.Destroy();
    scene.Destroy();
}

TEST_P(RasterComputeGPUTest, RejectedCellCannotRemainVisibleThroughFrustumProtection)
{
    for (bool cold : {false, true})
    {
        SCOPED_TRACE(cold);
        ASSERT_TRUE(device->PrepareForSceneReplacement());
        AdjacentCellWorld cells;
        ASSERT_NO_FATAL_FAILURE(cells.Load(cold));
        asset::LoadedScene& world = *cells.loaded.scene;
        const uint32_t west = cold ? 1u : 2u;
        ASSERT_EQ(world.scene->GetRenderableCount(), west);

        sg::Camera camera(Vec3(62, .5f, 3), Vec3(62, .5f, 0), 1);
        SceneData   data = WorldTestData(world, camera);
        RenderScene scene(device, data);
        scene.LoadSceneMaterials();
        scene.LoadSceneTextures();
        scene.PrepareBuffers();
        ASSERT_TRUE(scene.StartTextureStreaming());
        const size_t      startupViews     = scene.GetSceneTextureViews().size();
        const size_t      startupMaterials = scene.GetMaterialsData().size();
        SceneTextureSlots retained;
        uint64_t          oldImage = 0;
        for (bool accept : {false, true})
        {
            const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (scene.GetInstanceCount() < west + 2 || scene.GetInstanceMask(west) == 0)
            {
                ASSERT_LT(std::chrono::steady_clock::now(), deadline);
                device->NextFrame();
                ASSERT_TRUE(scene.Update());
                ASSERT_TRUE(scene.PrepareViewResources(512, 512));
                std::this_thread::yield();
            }
            ASSERT_EQ(scene.GetInstanceCount(), west + 2);
            EXPECT_FLOAT_EQ(scene.GetInstanceTransform(west)[3].x, 62);
            EXPECT_FLOAT_EQ(scene.GetInstanceTransform(west + 1)[3].x, 61);
            ASSERT_EQ(scene.GetSceneTextureViews().size(), startupViews + (cold ? 2 : 0));
            if (cold)
            {
                const ScenePrimitive tree = scene.GetPrimitive(west + 1, 0);
                EXPECT_EQ(tree.indexCount, 3u);
                ASSERT_LT(west + 1, scene.GetInstanceTriangleRanges().size());
                const SceneResources::InstanceTriangleRange& range = scene.GetInstanceTriangleRanges()[west + 1];
                EXPECT_EQ(range.triangleCount, 1u);
                EXPECT_GT(range.triangleSums.w, 0.f);
                ASSERT_LT(tree.material, scene.GetMaterialsData().size());
                EXPECT_EQ(scene.GetMaterialsData()[tree.material].bcTexIndex, startupViews);
                EXPECT_EQ(scene.GetMaterialsData()[tree.material].emissiveTexIndex, 0);
                const uint64_t image = scene.GetSceneTextureViews()[startupViews]->GetTexture()->GetStableId();
                if (!accept)
                {
                    retained = scene.GetSceneTextureSlots();
                    oldImage = image;
                }
                else
                {
                    EXPECT_NE(image, oldImage);
                    EXPECT_TRUE(scene.IsTextureVersionRetained(oldImage));
                    retained.Reset();
                    scene.CollectTextureVersions();
                    EXPECT_FALSE(scene.IsTextureVersionRetained(oldImage));
                }
            }
            scene.OnViewDispatched(accept, {});
            for (uint32_t i = 0; i < west + 2; ++i)
            {
                EXPECT_EQ(scene.GetInstanceMask(i) != 0, accept == (i >= west));
            }
            if (!accept)
            {
                EXPECT_EQ(scene.GetSceneTextureViews().size(), startupViews);
                EXPECT_EQ(scene.GetMaterialsData().size(), startupMaterials);
                EXPECT_EQ(scene.GetWorldStreamingStats()->modelUsedBytes, 0u);
                // Only a cold model actually detaches its mesh. A startup
                // alias stays bound so a later cut can reuse the prototype.
                if (cold)
                {
                    ASSERT_TRUE(scene.Update());
                    ASSERT_LT(west + 1, scene.GetInstanceTriangleRanges().size());
                    EXPECT_EQ(scene.GetInstanceTriangleRanges()[west + 1].triangleSums, Vec4(0));
                }
            }
        }
        if (cold)
        {
            EXPECT_GT(scene.GetWorldStreamingStats()->modelUsedBytes, 0u);
            camera.SetPose(cells.eye, Vec3(-58, .5f, 0));
            const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (scene.GetWorldStreamingStats()->modelUsedBytes)
            {
                ASSERT_LT(std::chrono::steady_clock::now(), deadline);
                device->NextFrame();
                ASSERT_TRUE(scene.Update());
                ASSERT_TRUE(scene.PrepareViewResources(512, 512));
                scene.OnViewDispatched(true, {});
            }
            EXPECT_EQ(scene.GetSceneTextureViews().size(), startupViews);
            EXPECT_EQ(scene.GetMaterialsData().size(), startupMaterials);
            EXPECT_EQ(scene.GetPrimitiveCount(west + 1), 0u);
        }
        EXPECT_EQ(scene.GetWorldStreamingStats()->reusedSlots, 2u);
        scene.Destroy();
        EXPECT_EQ(world.scene->GetRenderableCount(), west);
    }
}

TEST_P(RasterComputeGPUTest, WorldRebaseKeepsCameraLightsAndGeometryInOneFrame)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    zen::test::AssemblyFiles files;
    ASSERT_NO_FATAL_FAILURE(files.Open());
    ASSERT_NO_FATAL_FAILURE(files.WriteAdjacentCells());
    asset::SceneImportRequest request{files.path.string()};
    request.world.radiusMeters    = 150;
    request.world.rebaseMeters    = 60;
    asset::SceneLoadResult loaded = asset::LoadScene(request);
    ASSERT_TRUE(loaded.scene) << loaded.error;
    asset::LoadedScene& world = *loaded.scene;
    sys::SceneEditor::ApplySceneFrame(world.scene.Get(), world.normalizationCenter, world.normalizationScale);
    ASSERT_EQ(world.scene->GetRenderableCount(), 4u);

    sg::Camera  camera(Vec3(0, .5f, 3), Vec3(0, .5f, 0), 1);
    SceneData   data = WorldTestData(world, camera);
    RenderScene scene(device, data);
    scene.LoadSceneMaterials();
    scene.LoadSceneTextures();
    scene.PrepareBuffers();
    const SceneResources& view = scene;
    SceneLight            light;
    light.position   = Vec3(65, 2, 1);
    const LightId id = scene.GetLights().Add(light);
    ASSERT_NE(id, 0u);
    CameraLightSettings fixed;
    fixed.enabled      = true;
    fixed.followCamera = false;
    fixed.position     = Vec3(64, 1, 0);
    ASSERT_TRUE(scene.SetCameraLight(fixed));
    const glm::dvec3 reference(1000000.015625, 0, -1000000.015625);
    const Vec3       initialMin = scene.GetSceneBounds().GetMin();
    uint64_t         revision   = 0;
    float            editedX    = 62;
    for (float shift : {60.f, -60.f, 0.f})
    {
        SCOPED_TRACE(shift);
        device->NextFrame();
        ASSERT_TRUE(scene.SetWorldEye(reference + glm::dvec3(shift + 2.00390625, .5, 3)));
        ASSERT_TRUE(scene.Update());
        EXPECT_EQ(view.GetOriginRevision(), ++revision);
        const sg::CameraUniformData& lens     = *reinterpret_cast<const sg::CameraUniformData*>(view.GetCameraUniformData());
        const SceneUniformData&      uniforms = *reinterpret_cast<const SceneUniformData*>(view.GetSceneUniformData());
        EXPECT_FLOAT_EQ(uniforms.viewPos.x, 2.00390625f);
        EXPECT_NEAR(glm::length(Vec3(lens.view * uniforms.viewPos)), 0.f, 1e-5f);
        EXPECT_FLOAT_EQ(scene.GetInstanceTransform(2)[3].x, editedX - shift);
        EXPECT_FLOAT_EQ(scene.GetInstanceTransform(0)[3].x, -58 - shift);
        EXPECT_FLOAT_EQ(scene.GetSceneBounds().GetMin().x, initialMin.x - shift);
        ASSERT_NE(view.GetLights().Find(id), nullptr);
        EXPECT_FLOAT_EQ(view.GetLights().Find(id)->position.x, light.position.x - shift);
        EXPECT_FLOAT_EQ(uniforms.cameraLight.positionRange.x, fixed.position.x - shift);
        EXPECT_FLOAT_EQ(scene.GetLights().Find(id)->position.x, light.position.x);
        EXPECT_FLOAT_EQ(camera.GetPos().x, 0.f);
        if (shift == 60)
        {
            Mat4 moved  = scene.GetInstanceTransform(2);
            moved[3].x += .125f;
            editedX    += .125f;
            ASSERT_TRUE(scene.SetInstanceTransform(2, moved));
            light.position.x += 4;
            ASSERT_TRUE(scene.GetLights().Update(id, light));
        }
    }
    scene.Destroy();
}
