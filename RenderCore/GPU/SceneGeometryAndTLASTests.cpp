#include "RenderCoreGPUFixture.h"
#include "Graphics/RenderCore/RenderingSettings.h"
#include "Graphics/RenderCore/ResidencyBudget.h"

namespace
{
TEST_P(RayQueryIntegrationTest, SceneSnapshotsTrackOpacityDeformationMotionAndRemovalOutsideSceneBounds)
{
    if (device->GetGPUInfo().rayQuery.IsUsable())
    {
        sg::Scene source;
        source.GetAABB()         = sg::AABB(Vec3(-0.5f), Vec3(0.5f));
        UniquePtr<sg::Mesh> mesh = MakeUnique<sg::Mesh>("shared triangles");
        mesh->SetAABB(Vec3(-0.5f, -0.5f, 0), Vec3(0.5f));
        for (uint32_t i = 0; i < 2; ++i)
        {
            UniquePtr<sg::Material> material    = MakeUnique<sg::Material>("query material");
            material->index                     = i;
            material->data.materialProperties.z = 1.0f;
            material->data.surfaceProperties.y  = i == 0 ? 1.0f : 0.0f;
            material->data.baseColorFactor.a    = float(i);
            // Repeated leaf-card coverage also exercises the production micromap
            // bake/cache path on supporting devices, through edits and retirement.
            UniquePtr<sg::SubMesh> primitive = MakeUnique<sg::SubMesh>("triangle", i * 384, 384, 3);
            primitive->SetMaterial(i, material.Get());
            mesh->AddSubMesh(primitive.Get());
            source.AddComponent(std::move(primitive));
            source.AddComponent(std::move(material));
        }
        HeapVector<UniquePtr<sg::Node>> nodes;
        for (uint32_t i = 0; i < 2; ++i)
        {
            UniquePtr<sg::Node> node = MakeUnique<sg::Node>(i, "instance");
            node->SetData(i, glm::translate(Mat4(1), Vec3(float(i) * 2.0f, 0, 0)));
            node->AddComponent(mesh.Get());
            source.AddRenderableNode(node.Get());
            nodes.push_back(std::move(node));
        }
        source.SetNodes(std::move(nodes));
        source.AddComponent(std::move(mesh));
        for (uint32_t instance = 0; instance < 2; ++instance)
        {
            UniquePtr<sg::Light> lamp = sg::Light::CreatePointLight("test lamp", {});
            lamp->enclosure           = {instance, 0};
            source.AddComponent(std::move(lamp));
        }
        asset::Vertex vertices[6]{};
        uint32_t      indices[768];
        for (uint32_t i = 0; i < 768; ++i)
        {
            indices[i] = (i / 384) * 3 + i % 3;
        }
        for (uint32_t i = 0; i < 6; ++i)
        {
            vertices[i].pos    = Vec4(i % 3 == 0   ? -0.5f
                                      : i % 3 == 1 ? 0.5f
                                                   : 0.0f,
                                      i % 3 == 2 ? 0.5f : -0.5f, i < 3 ? 0.0f : 0.5f, 1);
            vertices[i].normal = Vec4(0, 0, 1, 0);
            vertices[i].color  = Vec4(1);
        }
        sg::Camera camera(Vec3(0, 0, -1), Vec3(0), 1);
        SceneData  data{};
        data.pScene      = &source;
        data.pVertices   = vertices;
        data.numVertices = 6;
        data.pIndices    = indices;
        data.numIndices  = 768;
        data.pCamera     = &camera;
        asset::PrepareScenePlacement(*data.pScene, asset::ScenePlacement::CenterAndNormalize);
        RenderScene scene(device, data);
        scene.LoadSceneMaterials();
        scene.PrepareBuffers();
        ASSERT_TRUE(scene.SetSceneBounds(sg::AABB(Vec3(-0.1f), Vec3(0.1f))));
        SceneRayQuery queries(device);
        // At alpha zero the masked primitive can never occlude and stays out of the BLAS; frame 1
        // raises its alpha past the cutoff, which adds it and rebuilds. Frame 2 makes the masked
        // material single-sided; its back face still blocks, and the BLAS is reused.
        const float      expected[] = {1.5f, 1.0f, 1.0f, 1.25f, -1.0f, -1.0f, 1.25f, 1.25f, 1.25f, 1.25f, 1.75f, 1.25f};
        const uint32_t   built[]    = {1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1};
        const uint32_t   updated[]  = {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t   reused[]   = {0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0};
        sg::MaterialData material   = source.GetComponents<sg::Material>()[0]->data;
        for (uint32_t frame = 0; frame < 12; ++frame)
        {
            SCOPED_TRACE(frame);
            Vec4 queryOffset(0);
            if (frame == 1)
            {
                material.baseColorFactor.a = 1;
                ASSERT_TRUE(scene.UpdateMaterial(0, material));
            }
            if (frame == 2)
            {
                // A lobe edit must change the hit program even when the BLAS is reused.
                material.clearcoatSheenSpecular.x = 0.5f;
                material.materialProperties.z = 0;
                ASSERT_TRUE(scene.UpdateMaterial(0, material));
            }
            if (frame == 3)
            {
                material.clearcoatSheenSpecular.x = 0.0f;
                material.materialProperties.z = 1;
                ASSERT_TRUE(scene.UpdateMaterial(0, material));
                for (asset::Vertex& vertex : vertices)
                {
                    vertex.pos.z += 0.25f;
                }
                ASSERT_TRUE(scene.UpdateVertices(0, MakeVecView(vertices, 6)));
            }
            if (frame == 4)
            {
                ASSERT_TRUE(scene.SetInstanceTransform(0, glm::translate(Mat4(1), Vec3(5, 0, 0))));
            }
            if (frame == 5)
            {
                ASSERT_TRUE(scene.SetInstanceEnabled(0, false));
                ASSERT_TRUE(scene.SetInstanceEnabled(1, false));
            }
            if (frame == 6)
            {
                ASSERT_TRUE(scene.SetInstanceEnabled(0, true));
                ASSERT_TRUE(scene.SetInstanceTransform(0, Mat4(1)));
            }
            if (frame >= 7)
            {
                // Move geometry and rays together. Keep the small scene bounds at the
                // origin, exercising both distant AS coordinates and out-of-volume hits.
                const float distance = frame == 7 ? 100.0f : frame == 8 ? 10000.0f : 0.0f;
                queryOffset          = Vec4(Vec3(distance), 0);
                ASSERT_TRUE(scene.SetInstanceTransform(0, glm::translate(Mat4(1), Vec3(queryOffset))));
                ASSERT_TRUE(scene.SetInstanceTransform(1, glm::translate(Mat4(1), Vec3(queryOffset) + Vec3(2, 0, 0))));
            }
            if (frame >= 10)
            {
                // Keep the primitive eligible (maximum alpha .75), but open the
                // center of its coverage. Restoring alpha can reuse the disk bake.
                for (uint32_t corner = 0; corner < 3; ++corner)
                {
                    vertices[corner].color.a = frame == 11 ? 1.0f : corner == 2 ? .75f : 0.0f;
                }
                ASSERT_TRUE(scene.UpdateVertices(0, MakeVecView(vertices, 3)));
            }
            ASSERT_TRUE(scene.Update());
            if (frame == 6)
            {
                // Rebinding the same scene address must discard the prior snapshot.
                queries.Destroy();
            }
            RenderGraph& graph = *device->GetCurrentFrameRDG();
            ASSERT_TRUE(graph.Begin());
            ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
            if (frame == 2 || frame == 10)
            {
                EXPECT_EQ(queries.HasOnlyStandardHitMaterials(), frame != 2);
                ASSERT_TRUE(graph.End()) << graph.GetResult().message;
                queries.OnRenderGraphExecuted(RenderFrameResult::eDeclined);
                EXPECT_TRUE(queries.HasOnlyStandardHitMaterials());
                ASSERT_TRUE(graph.Begin());
                ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
            }
            if (frame >= 1 && frame <= 3)
            {
                EXPECT_EQ(queries.HasOnlyStandardHitMaterials(), frame != 2);
            }
            const bool ordinaryAlphaEdit = frame >= 10 && !device->GetGPUInfo().rayQuery.opacityMicromap;
            EXPECT_EQ(queries.GetBuildStatistics().built, ordinaryAlphaEdit ? 0u : built[frame]);
            EXPECT_EQ(queries.GetBuildStatistics().updated, updated[frame]);
            EXPECT_EQ(queries.GetBuildStatistics().reused, ordinaryAlphaEdit ? 1u : reused[frame]);
            RHIFlags<RHIBufferUsageFlagBits> usage;
            usage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
            RHIBuffer* output = Buffer(4 * sizeof(Vec4), usage, nullptr, RHIBufferAllocateType::eGPU);
            RHIBuffer* readback =
                Buffer(4 * sizeof(Vec4), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer), nullptr,
                       RHIBufferAllocateType::eCPURead);
            RDGComputePassDesc pass;
            pass.SetShaderProgramName("SceneRayQueryCheckSP");
            pass.BindStorageBuffer("Results", output, RDGContentGuarantee::eFullWrite);
            const GIUniformData gi{0.0f, 0.0f, 0.0f};
            pass.BindValue("uGISettings", gi);
            pass.BindValue("uSceneData", scene.GetSceneUniformData(), sizeof(SceneUniformData));
            queries.BindInputs(pass, scene);
            if (frame == 1 && device->GetGPUInfo().rayQuery.opacityMicromap)
            {
                const RHIAccelerationStructure* tlas = pass.accelerationStructureBindings[0].pStructure;
                ASSERT_EQ(tlas->GetReferencedStructures().size(), 1u);
                const RHIAccelerationStructure* blas = tlas->GetReferencedStructures()[0];
                ASSERT_EQ(blas->GetReferencedStructures().size(), 1u);
                EXPECT_EQ(blas->GetReferencedStructures()[0]->GetType(), RHIAccelerationStructureType::eOpacityMicromap);
            }
            graph.AddComputePass(std::move(pass)).RecordPassCommands([queryOffset](RDGPassCmdEncoder& encoder) {
                encoder.SetPushConstants(queryOffset);
                encoder.Dispatch(4, 1, 1);
            });
            graph.AddTransferPass("ReadSceneQueries").CopyBuffer(output, readback, {0, 0, 4 * sizeof(Vec4)});
            RHIBuffer* pipelineReadback =
                RecordScenePipelineCheck(graph, scene, queries, queryOffset, (frame & 1u) != 0, (frame & 2u) != 0);
            ASSERT_TRUE(graph.End()) << graph.GetResult().message;
            const bool succeeded = device->ExecuteRenderGraph(graph);
            queries.OnRenderGraphExecuted(succeeded ? RenderFrameResult::eSubmitted : RenderFrameResult::eFailed);
            ASSERT_TRUE(succeeded);
            device->WaitForIdle();
            const Vec4* result = reinterpret_cast<const Vec4*>(readback->Map());
            EXPECT_NEAR(result[0].x, expected[frame], 1e-5f);
            if (frame < 5)
            {
                EXPECT_GT(result[1].x, 0.0f);
            }
            if (frame == 5)
            {
                EXPECT_EQ(result[1].x, -1.0f);
            }
            if (frame < 4)
            {
                EXPECT_EQ(result[0].y, frame == 0 ? 1.0f : 0.0f);
            }
            EXPECT_EQ(result[0].w, float(queries.GetGeneration()));
            EXPECT_EQ(queries.GetGeneration(), frame >= 6 ? frame - 5u : frame + 1u);
            if (device->GetGPUInfo().rayTracing.IsUsable())
            {
                ASSERT_NE(pipelineReadback, nullptr);
                const Vec4* pipelineResult = reinterpret_cast<const Vec4*>(pipelineReadback->Map());
                ASSERT_NE(pipelineResult, nullptr);
                for (uint32_t ray = 0; ray < 4; ++ray)
                {
                    SCOPED_TRACE(ray);
                    for (uint32_t channel = 0; channel < 4; ++channel)
                    {
                        EXPECT_NEAR(pipelineResult[ray][channel], result[ray][channel], 1e-5f);
                    }
                }
                pipelineReadback->Unmap();
            }
            readback->Unmap();
        }
        // The master switch must restore a mixed per-lamp selection on both the
        // software triangle and hardware ray paths, even for instanced geometry.
        ASSERT_TRUE(scene.SetInstanceEnabled(1, true));
        HeapVector<RenderingLight> lamps;
        lamps.push_back({1, LightOrigin::eImported, {}});
        lamps.push_back({2, LightOrigin::eImported, {}});
        struct ShadeSettings
        {
            bool master;
            bool firstLamp;
        };
        const ShadeSettings edits[] = {{true, false}, {false, false}, {true, false}, {true, true}};
        for (const ShadeSettings& edit : edits)
        {
            lamps[0].light.includeEnclosureInGI = edit.firstLamp;
            scene.SetGIEnclosures(lamps, edit.master);
            ASSERT_TRUE(scene.Update());
            const HeapVector<glm::uvec4> records = scene.BuildTriangleRecords();
            ASSERT_EQ(records.size(), 512u);
            const bool firstIncluded = edit.master && edit.firstLamp;
            EXPECT_EQ(records[0].w != 0u, firstIncluded);
            EXPECT_NE(records[128].w, 0u);
            EXPECT_EQ(records[256].w != 0u, edit.master);
            EXPECT_NE(records[384].w, 0u);
            RenderGraph& graph = *device->GetCurrentFrameRDG();
            ASSERT_TRUE(graph.Begin());
            ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
            CheckSceneHits(scene, queries, firstIncluded ? 1.25f : 1.75f, false, edit.master ? 1.25f : 1.75f);
        }
        EXPECT_FALSE(queries.BuildRenderGraph(*device->GetCurrentFrameRDG(), scene, 1));
        EXPECT_STREQ(queries.GetReason(), "acceleration_structure_budget");
        queries.Destroy();
        scene.Destroy();
    }
    else
    {
        GTEST_SKIP() << "Ray queries unavailable on this device";
    }
}

struct TrianglePairScene
{
    sg::Scene      source;
    asset::Vertex  vertices[6]{};
    const uint32_t indices[6] = {0, 1, 2, 3, 4, 5};
    sg::Camera     camera{Vec3(0, 0, -1), Vec3(0), 1};
    SceneData      data{};
    explicit TrianglePairScene(bool sharedTransform)
    {
        // The unit source box keeps the renderer's scene normalization at identity.
        source.GetAABB() = sg::AABB(Vec3(-0.5f), Vec3(0.5f));
        HeapVector<UniquePtr<sg::Node>> nodes;
        for (uint32_t i = 0; i < 2; ++i)
        {
            UniquePtr<sg::Material> material    = MakeUnique<sg::Material>("single-sided opaque");
            material->index                     = i;
            material->data.materialProperties.z = 0.0f;
            material->data.baseColorFactor.a    = 1.0f;
            const float         offset          = sharedTransform ? float(i) * 2.0f : 0.0f;
            UniquePtr<sg::Mesh> mesh            = MakeUnique<sg::Mesh>(i == 0 ? "deforming" : "static");
            mesh->SetAABB(Vec3(offset - 0.5f, -0.5f, 0), Vec3(offset + 0.5f, 0.5f, 1.0f));
            UniquePtr<sg::SubMesh> primitive = MakeUnique<sg::SubMesh>("triangle", i * 3, 3, 3);
            primitive->SetMaterial(i, material.Get());
            mesh->AddSubMesh(primitive.Get());
            UniquePtr<sg::Node> node = MakeUnique<sg::Node>(i, "instance");
            node->SetData(i, glm::translate(Mat4(1), Vec3(float(i) * 2.0f - offset, 0, 0)));
            node->AddComponent(mesh.Get());
            source.AddRenderableNode(node.Get());
            nodes.push_back(std::move(node));
            source.AddComponent(std::move(material));
            source.AddComponent(std::move(primitive));
            source.AddComponent(std::move(mesh));
        }
        source.SetNodes(std::move(nodes));
        // Both triangles face +Z, so the rays below meet their back faces.
        for (uint32_t i = 0; i < 6; ++i)
        {
            vertices[i].pos = Vec4(i % 3 == 0   ? -0.5f
                                   : i % 3 == 1 ? 0.5f
                                                : 0.0f,
                                   i % 3 == 2 ? 0.5f : -0.5f, i < 3 ? 0.0f : 0.5f, 1);
            if (sharedTransform && i >= 3)
            {
                vertices[i].pos.x += 2.0f;
            }
            vertices[i].normal = Vec4(0, 0, 1, 0);
            vertices[i].color  = Vec4(1);
        }
        data.pScene      = &source;
        data.pVertices   = vertices;
        data.numVertices = 6;
        data.pIndices    = indices;
        data.numIndices  = 6;
        data.pCamera     = &camera;
        asset::PrepareScenePlacement(*data.pScene, asset::ScenePlacement::CenterAndNormalize);
    }
};

TEST_P(RayQueryIntegrationTest, StaticGroupPreservesHitIdentityAndSplitsOnTransformEdit)
{
    if (!device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Ray queries unavailable on this device";
    }
    TrianglePairScene pair(true);
    // Keep the first triangle in the BLAS but open a hole at the sampled center.
    // A wrong material, index range or opacity mapping would turn this miss into a hit.
    sg::MaterialData& cutout   = pair.source.GetComponents<sg::Material>()[0]->data;
    cutout.surfaceProperties.x = 0.5f;
    cutout.surfaceProperties.y = static_cast<float>(sg::AlphaMode::Mask);
    pair.vertices[0].color.a   = 0.0f;
    pair.vertices[1].color.a   = 0.0f;
    pair.vertices[2].color.a   = 0.75f;
    RenderScene       scene(device, pair.data);
    scene.LoadSceneMaterials();
    scene.PrepareBuffers();
    SceneRayQuery queries(device);
    for (uint32_t frame = 0; frame < 3; ++frame)
    {
        SCOPED_TRACE(frame);
        if (frame == 1)
        {
            ASSERT_TRUE(scene.SetInstanceTransform(1, glm::translate(Mat4(1), Vec3(0, 0, 0.25f))));
        }
        if (frame == 2)
        {
            for (uint32_t i = 3; i < 6; ++i)
            {
                pair.vertices[i].pos.z += 0.125f;
            }
            ASSERT_TRUE(scene.UpdateVertices(3, MakeVecView(pair.vertices + 3, 3)));
        }
        ASSERT_TRUE(scene.Update());
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
        const SceneRayQuery::BuildStatistics& stats = queries.GetBuildStatistics();
        EXPECT_EQ(stats.built, frame == 0 ? 1u : frame == 1 ? 2u : 0u);
        if (frame == 2)
        {
            EXPECT_EQ(stats.updated, 1u);
            EXPECT_EQ(stats.reused, 1u);
        }
        // A grouped hit must report the logical instance, not the shared TLAS index.
        RHIBuffer*  readback       = RecordScenePipelineCheck(graph, scene, queries, Vec4(0), false, false);
        const float secondDistance = frame == 0 ? 1.5f : frame == 1 ? 1.75f : 1.875f;
        CheckSceneHits(scene, queries, -1.0f, false, secondDistance, readback != nullptr ? 2u : 1u);
        if (device->GetGPUInfo().rayTracing.IsUsable())
        {
            ASSERT_NE(readback, nullptr);
            const Vec4* hits = reinterpret_cast<const Vec4*>(readback->Map());
            ASSERT_NE(hits, nullptr);
            EXPECT_EQ(hits[0].x, -1.0f);
            EXPECT_NEAR(hits[1].x, secondDistance, 1e-5f);
            EXPECT_EQ(hits[1].y, 1.0f);
            EXPECT_EQ(hits[1].z, 1.0f);
            readback->Unmap();
        }
        if (frame == 0)
        {
            // Dropping a member cannot refit an immutable group. Reject the new TLAS
            // and check that the submitted group is still used on the retry.
            ASSERT_TRUE(scene.SetInstanceEnabled(1, false));
            ASSERT_TRUE(scene.Update());
            ASSERT_TRUE(graph.Begin());
            ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
            EXPECT_EQ(queries.GetBuildStatistics().built, 1u);
            EXPECT_EQ(queries.GetBuildStatistics().updated, 0u);
            ASSERT_TRUE(graph.End());
            queries.OnRenderGraphExecuted(RenderFrameResult::eDeclined);
            ASSERT_TRUE(graph.Begin());
            CheckSceneHits(scene, queries, -1.f);
            ASSERT_TRUE(scene.SetInstanceEnabled(1, true));
        }
    }
    queries.Destroy();
    scene.Destroy();
}

TEST_P(RayQueryIntegrationTest, DeformingOneMeshRefitsOnlyItInPlaceAndRebuildsAfterBoundedRefits)
{
    if (!device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Ray queries unavailable on this device";
    }
    TrianglePairScene pair(false);
    class RecycledScene final : public RenderScene
    {
    public:
        using RenderScene::RenderScene;
        HeapVector<uint32_t> recycled;
        uint64_t             GetMeshRevision(uint32_t slot) const override
        {
            return slot == 0 && !recycled.empty() ? 1 : 0;
        }
        uint64_t GetGeometryRevision(uint32_t mask) const override
        {
            return RenderScene::GetGeometryRevision(mask) + GetMeshRevision(0);
        }
        const HeapVector<uint32_t>& GetIndices() const override
        {
            return recycled.empty() ? RenderScene::GetIndices() : recycled;
        }
    };
    RecycledScene scene(device, pair.data);
    scene.LoadSceneMaterials();
    scene.PrepareBuffers();
    SceneRayQuery queries(device);
    constexpr RHIGPUMemoryCategory         acceleration     = RHIGPUMemoryCategory::eAccelerationStructure;
    const RHIGPUMemoryStats::CategoryStats baseline         = device->GetGPUMemoryStats().GetCategory(acceleration);
    const uint64_t                         otherActiveBytes = baseline.GetAllocationBytes() - baseline.GetRetiringBytes();
    for (uint32_t frame = 0; frame <= SceneRayQuery::kMaxRefits + 2; ++frame)
    {
        SCOPED_TRACE(frame);
        const float offset = 0.01f * float(frame);
        if (frame != 0)
        {
            // Only the first mesh deforms. Repeated commits in this frame reuse
            // the same buffer, so BLAS reuse must compare its content generation.
            for (uint32_t i = 0; i < 3; ++i)
            {
                pair.vertices[i].pos.z = offset;
            }
            ASSERT_TRUE(scene.UpdateVertices(0, MakeVecView(pair.vertices, 3)));
        }
        if (frame == 1)
        {
            ASSERT_TRUE(scene.SetInstanceTransform(0, glm::translate(Mat4(1), Vec3(0, 0, 3))));
        }
        ASSERT_TRUE(scene.Update());
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        const RHIExecutionCounters beforeBuild = device->GetRHIThreadMetrics().native;

        ASSERT_GT(beforeBuild.buffersCreated, 0u);

        const uint64_t beforeUploads = device->GetStagedUploadBytes();
        const uint64_t beforeMemory  = queries.GetMemoryBytes();
        ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
        if (frame >= 2)
        {
            // Two inactive/active snapshots suffice even when every edit uses
            // the same frame slot. Deformation leaves instance metadata unchanged.
            EXPECT_EQ(device->GetRHIThreadMetrics().native.buffersCreated, beforeBuild.buffersCreated);
            EXPECT_EQ(device->GetStagedUploadBytes(), beforeUploads);
            EXPECT_EQ(queries.GetMemoryBytes(), beforeMemory);
            // Rotating the cached generation only releases references. Its BLASes
            // are still reachable from the active and pending top-level structures.
            const RHIGPUMemoryStats::CategoryStats live = device->GetGPUMemoryStats().GetCategory(acceleration);
            EXPECT_GT(live.GetAllocationBytes() - live.GetRetiringBytes(), otherActiveBytes);
            EXPECT_LE(live.retiringCount, baseline.retiringCount);
        }
        if (frame == 1)
        {
            const uint64_t recordedGeneration = queries.GetGeneration();

            ASSERT_TRUE(graph.End());

            queries.OnRenderGraphExecuted(RenderFrameResult::eDeclined);

            EXPECT_TRUE(queries.IsReady());

            EXPECT_EQ(queries.GetGeneration(), recordedGeneration - 1);

            ASSERT_TRUE(graph.Begin());

            // Upload the declined candidate's changed instances, then query the
            // committed TLAS. Its contents must still describe the previous frame.
            CheckSceneHits(scene, queries, 1.0f, true);

            ASSERT_TRUE(scene.SetInstanceTransform(0, Mat4(1)));
            ASSERT_TRUE(scene.Update());
            ASSERT_TRUE(graph.Begin());

            ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));

            EXPECT_EQ(queries.GetGeneration(), recordedGeneration);
        }

        const SceneRayQuery::BuildStatistics statistics = queries.GetBuildStatistics();
        // Refits 1..kMaxRefits run in place; the next deformation rebuilds the same BLAS.
        const bool rebuild = frame == SceneRayQuery::kMaxRefits + 1;
        EXPECT_EQ(statistics.built, frame == 0 ? 2u : rebuild ? 1u : 0u);
        EXPECT_EQ(statistics.updated, frame == 0 || rebuild ? 0u : 1u);
        EXPECT_EQ(statistics.reused, frame == 0 ? 0u : 1u);
        CheckSceneHits(scene, queries, 1.0f + offset);
        if (frame >= 3)
        {
            device->NextFrame();
        }
    }
    // Reuse exactly the same index range with a different triangle, without
    // changing vertex positions. A stale BLAS would still hit the nearer face.
    scene.recycled        = {3, 4, 5, 3, 4, 5};
    RenderGraph& recycled = *device->GetCurrentFrameRDG();
    ASSERT_TRUE(recycled.Begin());
    ASSERT_TRUE(device->UpdateBuffer(scene.GetIndexBuffer(), 3 * sizeof(uint32_t),
                                     reinterpret_cast<const uint8_t*>(scene.recycled.data())));
    ASSERT_TRUE(queries.BuildRenderGraph(recycled, scene));
    EXPECT_EQ(queries.GetBuildStatistics().built, 1u);
    EXPECT_EQ(queries.GetBuildStatistics().reused, 1u);
    CheckSceneHits(scene, queries, 1.5f);
    queries.Destroy();
    const RHIGPUMemoryStats::CategoryStats released = device->GetGPUMemoryStats().GetCategory(acceleration);
    EXPECT_EQ(released.GetAllocationBytes() - released.GetRetiringBytes(), otherActiveBytes);
    scene.Destroy();
}

// A node authored with zero scale covers no area, and Vulkan requires invertible instance
// transforms. It stays out of the TLAS without costing the frame or the visible instances.
TEST_P(RayQueryIntegrationTest, SingularAuthoredInstanceStaysOutOfTheSceneTLAS)
{
    if (device->GetGPUInfo().rayQuery.IsUsable())
    {
        sg::Scene source;
        source.GetAABB()                    = sg::AABB(Vec3(-0.5f), Vec3(0.5f));
        UniquePtr<sg::Material> material    = MakeUnique<sg::Material>("opaque");
        material->index                     = 0;
        material->data.materialProperties.z = 1.0f;
        material->data.baseColorFactor.a    = 1.0f;
        UniquePtr<sg::Mesh> mesh            = MakeUnique<sg::Mesh>("shared triangle");
        mesh->SetAABB(Vec3(-0.5f, -0.5f, 0), Vec3(0.5f));
        UniquePtr<sg::SubMesh> primitive = MakeUnique<sg::SubMesh>("triangle", 0, 3, 3);
        primitive->SetMaterial(0, material.Get());
        mesh->AddSubMesh(primitive.Get());
        const Mat4                      transforms[] = {Mat4(1), glm::scale(glm::translate(Mat4(1), Vec3(2, 0, 0)), Vec3(0))};
        HeapVector<UniquePtr<sg::Node>> nodes;
        for (uint32_t i = 0; i < 2; ++i)
        {
            UniquePtr<sg::Node> node = MakeUnique<sg::Node>(i, "instance");
            node->SetData(i, transforms[i]);
            node->AddComponent(mesh.Get());
            source.AddRenderableNode(node.Get());
            nodes.push_back(std::move(node));
        }
        source.SetNodes(std::move(nodes));
        source.AddComponent(std::move(primitive));
        source.AddComponent(std::move(mesh));
        source.AddComponent(std::move(material));
        asset::Vertex  vertices[3]{};
        const uint32_t indices[] = {0, 1, 2};
        for (uint32_t i = 0; i < 3; ++i)
        {
            vertices[i].pos    = Vec4(i == 0 ? -0.5f : i == 1 ? 0.5f : 0.0f, i == 2 ? 0.5f : -0.5f, 0, 1);
            vertices[i].normal = Vec4(0, 0, 1, 0);
            vertices[i].color  = Vec4(1);
        }
        sg::Camera camera(Vec3(0, 0, -1), Vec3(0), 1);
        SceneData  data{};
        data.pScene      = &source;
        data.pVertices   = vertices;
        data.numVertices = 3;
        data.pIndices    = indices;
        data.numIndices  = 3;
        data.pCamera     = &camera;
        asset::PrepareScenePlacement(*data.pScene, asset::ScenePlacement::CenterAndNormalize);
        RenderScene scene(device, data);
        scene.LoadSceneMaterials();
        scene.PrepareBuffers();
        ASSERT_TRUE(scene.Update());
        SceneRayQuery queries(device);
        RenderGraph&  graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
        CheckSceneHits(scene, queries, 1.0f, false, -1.0f);
        EXPECT_TRUE(queries.IsReady());
        queries.Destroy();
        scene.Destroy();
    }
    else
    {
        GTEST_SKIP() << "Ray queries unavailable on this device";
    }
}

} // namespace

struct zen::test::rc_gpu::RayQueryIntegrationTest::TriangleBuild
{
    RHIAccelerationStructureGeometry   geometry{};
    RHIAccelerationStructureInstance   instances[2]{};
    RHIAccelerationStructureBuildInfo  blas{};
    RHIAccelerationStructureBuildInfo  tlas{};
    RHIFlags<RHIBufferUsageFlagBits>   inputUsage;
    static constexpr float             positions[] = {-0.5f, -0.5f, 0,    0.5f, -0.5f, 0,    0, 0.5f, 0,
                                                      -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, 0, 0.5f, 0.5f};
    RHIAccelerationStructureBuildSizes blasSizes{};
    RHIAccelerationStructureBuildSizes tlasSizes{};
    RHIBuffer*                         output{nullptr};
};

void zen::test::rc_gpu::RayQueryIntegrationTest::CreateTriangleBuild(TriangleBuild& rig)
{
    const uint32_t indices[] = {0, 1, 2, 3, 4, 5};
    rig.inputUsage.SetFlags(RHIBufferUsageFlagBits::eDeviceAddress, RHIBufferUsageFlagBits::eAccelerationStructureInput);
    rig.geometry.pVertexBuffer = Buffer(sizeof(rig.positions), rig.inputUsage, rig.positions);
    rig.geometry.pIndexBuffer  = Buffer(sizeof(indices), rig.inputUsage, indices);
    ASSERT_NE(rig.geometry.pVertexBuffer, nullptr);
    ASSERT_NE(rig.geometry.pIndexBuffer, nullptr);
    rig.geometry.vertexCount         = 6;
    rig.geometry.vertexStride        = 12;
    rig.geometry.indexCount          = 6;
    rig.geometry.opaque              = false;
    rig.blas.description.geometries  = MakeVecView(&rig.geometry, 1);
    rig.blas.description.allowUpdate = true;
    for (uint32_t i = 0; i < 2; ++i)
    {
        for (uint32_t axis = 0; axis < 3; ++axis)
        {
            rig.instances[i].transform[axis][axis] = 1.0f;
        }
        rig.instances[i].transform[0][3] = float(i) * 2.0f;
        rig.instances[i].customIndex     = i == 0 ? 7u : 11u;
    }
    rig.tlas.description.type        = RHIAccelerationStructureType::eTopLevel;
    rig.tlas.description.instances   = MakeVecView(rig.instances, 2);
    rig.tlas.description.allowUpdate = true;
    rig.blasSizes                    = device->GetRHI().GetAccelerationStructureBuildSizes(rig.blas.description);
    rig.tlasSizes                    = device->GetRHI().GetAccelerationStructureBuildSizes(rig.tlas.description);
    ASSERT_GT(rig.blasSizes.storageSize, 0u);
    ASSERT_GT(rig.tlasSizes.storageSize, 0u);
}

void zen::test::rc_gpu::RayQueryIntegrationTest::AllocateTriangleBuild(TriangleBuild& rig)
{
    rig.blas.pDestination = Structure(rig.blas.description);
    ASSERT_NE(rig.blas.pDestination, nullptr);
    rig.instances[0].pStructure = rig.blas.pDestination;
    rig.instances[1].pStructure = rig.blas.pDestination;
    rig.tlas.pDestination       = Structure(rig.tlas.description, MakeVecView(&rig.blas.pDestination, 1));
    ASSERT_NE(rig.tlas.pDestination, nullptr);
    const uint64_t                   alignment = device->GetGPUInfo().rayQuery.scratchAlignment;
    RHIFlags<RHIBufferUsageFlagBits> scratchUsage;
    scratchUsage.SetFlags(RHIBufferUsageFlagBits::eDeviceAddress, RHIBufferUsageFlagBits::eStorageBuffer);
    rig.blas.pScratchBuffer =
        Buffer(static_cast<uint32_t>(std::max({rig.blasSizes.buildScratchSize, rig.blasSizes.updateScratchSize,
                                               rig.tlasSizes.buildScratchSize, rig.tlasSizes.updateScratchSize})
                                     + alignment),
               scratchUsage);
    ASSERT_NE(rig.blas.pScratchBuffer, nullptr);
    rig.blas.scratchOffset  = (alignment - rig.blas.pScratchBuffer->GetDeviceAddress() % alignment) % alignment;
    rig.tlas.pScratchBuffer = rig.blas.pScratchBuffer;
    rig.tlas.scratchOffset  = rig.blas.scratchOffset;
    rig.output = Buffer(sizeof(Vec4) * 4, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer), nullptr,
                        RHIBufferAllocateType::eCPURead);
    ASSERT_NE(rig.output, nullptr);
}

namespace
{
void CheckTriangleHits(RHIBuffer* output, Vec4 (&result)[4])
{

    const void* mapped = output->Map();
    ASSERT_NE(mapped, nullptr);
    std::memcpy(result, mapped, sizeof(result));
    output->Unmap();
    EXPECT_NEAR(result[0].x, 1.0f, 1e-5f);
    EXPECT_NEAR(result[0].y, 0.25f, 1e-5f);
    EXPECT_NEAR(result[0].z, 0.5f, 1e-5f);
    EXPECT_EQ(result[0].w, 7.0f);
    EXPECT_NEAR(result[1].x, 1.5f, 1e-5f);
    EXPECT_EQ(result[2].w, 11.0f);
    EXPECT_EQ(result[3].x, -1.0f);
}

TEST_P(RayQueryIntegrationTest, GraphBuildQueryUpdateAndEmptyScene)
{
    if (device->GetGPUInfo().rayQuery.IsUsable())
    {
        TriangleBuild rig{};
        ASSERT_NO_FATAL_FAILURE(CreateTriangleBuild(rig));
        ASSERT_NO_FATAL_FAILURE(AllocateTriangleBuild(rig));
        RHIAccelerationStructureGeometry&  geometry  = rig.geometry;
        RHIAccelerationStructureBuildInfo& blas      = rig.blas;
        RHIAccelerationStructureBuildInfo& tlas      = rig.tlas;
        RHIAccelerationStructureInstance*  instances = rig.instances;
        RHIBuffer*                         output    = rig.output;
        RenderGraph& graph = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        graph.GetResourceManager()->ImportBuffer(geometry.pVertexBuffer, RDGImportContents::eDefined);
        graph.GetResourceManager()->ImportBuffer(geometry.pIndexBuffer, RDGImportContents::eDefined);
        graph.AddTransferPass("BLAS").BuildAccelerationStructure(blas);
        graph.AddTransferPass("TLAS").BuildAccelerationStructure(tlas);
        const RHIAccelerationStructureInstance original = instances[0];
        instances[0].customIndex                        = 1234;
        instances[0].transform[0][3]                    = 100;
        Query(graph, tlas.pDestination, output);
        // Prove the graph owns the geometry array, including threaded translation.
        geometry.indexCount = 0;
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        CheckQueryQueue(graph);
        device->WaitForIdle();
        Vec4 result[4];
        ASSERT_NO_FATAL_FAILURE(CheckTriangleHits(output, result));
        instances[0] = original;

        // Out-of-place update shares BLASes, with old-query -> update dependencies.
        tlas.pSource      = tlas.pDestination;
        tlas.pDestination = Structure(tlas.description, MakeVecView(&blas.pDestination, 1));
        ASSERT_TRUE(graph.Begin());
        graph.AddTransferPass("UpdateTLAS").BuildAccelerationStructure(tlas);
        Query(graph, tlas.pDestination, output);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        CheckQueryQueue(graph);
        device->WaitForIdle();
        std::memcpy(result, output->Map(), sizeof(result));
        output->Unmap();
        EXPECT_EQ(result[0].w, 7.0f);

        // A deformed raster buffer produces a new BLAS; its replacement TLAS
        // retains the new dependency while the old generations remain alive.
        float deformed[18];
        std::memcpy(deformed, rig.positions, sizeof(deformed));
        for (uint32_t vertex = 0; vertex < 6; ++vertex)
        {
            deformed[vertex * 3 + 2] += 0.25f;
        }
        geometry.indexCount     = 6;
        geometry.pVertexBuffer  = Buffer(sizeof(deformed), rig.inputUsage, deformed);
        blas.pSource            = blas.pDestination;
        blas.pDestination       = Structure(blas.description);
        instances[0].pStructure = instances[1].pStructure = blas.pDestination;
        instances[1].transform[0][3]                      = 3.0f;
        tlas.pSource                                      = tlas.pDestination;
        tlas.pDestination                                 = Structure(tlas.description, MakeVecView(&blas.pDestination, 1));
        ASSERT_TRUE(graph.Begin());
        graph.GetResourceManager()->ImportHostWrittenBuffer(geometry.pVertexBuffer);
        graph.AddTransferPass("DeformBLAS").BuildAccelerationStructure(blas);
        graph.AddTransferPass("MoveTLAS").BuildAccelerationStructure(tlas);
        Query(graph, tlas.pDestination, output);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        CheckQueryQueue(graph);
        device->WaitForIdle();
        std::memcpy(result, output->Map(), sizeof(result));
        output->Unmap();
        EXPECT_NEAR(result[0].x, 1.25f, 1e-5f);
        EXPECT_NEAR(result[1].x, 1.75f, 1e-5f);
        EXPECT_EQ(result[2].x, -1.0f);

        // Empty TLAS is valid and misses every ray; never bind an unbuilt/null AS.
        tlas.description.instances = {};
        tlas.pSource               = nullptr;
        tlas.pDestination          = Structure(tlas.description);
        ASSERT_TRUE(graph.Begin());
        graph.AddTransferPass("EmptyTLAS").BuildAccelerationStructure(tlas);
        Query(graph, tlas.pDestination, output);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph));
        CheckQueryQueue(graph);
        device->WaitForIdle();
        std::memcpy(result, output->Map(), sizeof(result));
        output->Unmap();
        for (const Vec4& value : result)
        {
            EXPECT_EQ(value.x, -1.0f);
        }
    }
    else
    {
        GTEST_SKIP() << "Ray queries unavailable on this device";
    }
}


TEST_P(RayQueryIntegrationTest, ResidencyBudgetCoordinatesConcurrentTextureUploadAndAccelerationBuild)
{
    if (!device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Ray queries unavailable on this device";
    }
    const RHIGPUMemoryStats baselineStats = device->GetGPUMemoryStats();
    ASSERT_TRUE(baselineStats.available);

    const RHIGPUMemoryStats::CategoryStats baselineTex = baselineStats.GetCategory(RHIGPUMemoryCategory::eMaterialTexture);
    const RHIGPUMemoryStats::CategoryStats baselineAccel =
        baselineStats.GetCategory(RHIGPUMemoryCategory::eAccelerationStructure);
    TriangleBuild rig{};
    ASSERT_NO_FATAL_FAILURE(CreateTriangleBuild(rig));
    const uint64_t accelReserveBytes            = rig.blasSizes.storageSize + rig.tlasSizes.storageSize + (4ull << 20);

    constexpr uint32_t kTexExtent               = 256u;
    constexpr uint32_t kTexPayloadBytes         = kTexExtent * kTexExtent * 4u;
    constexpr uint64_t kTexReserveUpperBound    = 4ull << 20;
    constexpr uint64_t kSpeculativeReserveBytes = 1ull << 20;
    constexpr uint64_t kPoolHeadroomBytes       = 256ull << 10;
    constexpr uint64_t kTextureOwnerKey         = 10u;
    constexpr uint64_t kAccelOwnerKey           = 20u;
    constexpr uint64_t kSpeculativeOwnerKey     = 30u;

    ResidencyBudgetConfig config{};
    config.SetPoolLimit(ResidencyPool::eTexture, baselineTex.deviceLocalAllocationBytes + kTexReserveUpperBound
                                                     + kSpeculativeReserveBytes + kPoolHeadroomBytes);
    config.SetPoolLimit(ResidencyPool::eAcceleration, baselineAccel.deviceLocalAllocationBytes + accelReserveBytes);
    // Leave room for fresh allocator blocks and the upload arena. Only the texture pool is under test.
    config.totalCeilingBytes        = baselineStats.deviceLocalBytes + (1ull << 30);
    config.speculativeCooldownTicks = 2u;

    ResidencyBudget budget(config);
    budget.BeginTick(1u, baselineStats);

    // Reserve material texture budget before allocating and staging its upload.
    const ResidencyReserveResult texReserve = budget.TryReserve(ResidencyPool::eTexture, kTexReserveUpperBound,
                                                                ResidencyPriority::eSpeculative, kTextureOwnerKey, 50.0f);
    ASSERT_TRUE(texReserve.Succeeded());

    RHITextureCreateInfo texInfo{};
    texInfo.type        = RHITextureType::e2D;
    texInfo.format      = DataFormat::eR8G8B8A8UNORM;
    texInfo.width       = kTexExtent;
    texInfo.height      = kTexExtent;
    texInfo.arrayLayers = 1u;
    texInfo.mipmaps     = 1u;
    texInfo.usageFlags.SetFlags(RHITextureUsageFlagBits::eSampled, RHITextureUsageFlagBits::eTransferDst);
    texInfo.memoryCategory      = RHIGPUMemoryCategory::eMaterialTexture;
    RHITexture* materialTexture = device->CreateTexture(texInfo);
    ASSERT_NE(materialTexture, nullptr);
    textures.push_back(materialTexture);

    const uint64_t texAllocBytes = materialTexture->GetAllocationSize();
    ASSERT_GT(texAllocBytes, 0u);
    ASSERT_LE(texAllocBytes, kTexReserveUpperBound);
    ASSERT_TRUE(budget.CommitAllocation(texReserve.id, texAllocBytes));

    HeapVector<uint8_t>        texPixels(kTexPayloadBytes, 0xA5u);
    RHIBufferTextureCopyRegion copyRegion{};
    copyRegion.textureSubresources.aspect     = materialTexture->GetSubResourceRange().aspect;
    copyRegion.textureSubresources.layerCount = materialTexture->GetArrayLayers();
    copyRegion.textureSize          = {materialTexture->GetWidth(), materialTexture->GetHeight(), materialTexture->GetDepth()};
    StagingUploadQueue* uploadQueue = device->GetUploadQueue();
    ASSERT_NE(uploadQueue, nullptr);
    ASSERT_TRUE(
        uploadQueue->EnqueueTexture(materialTexture, MakeVecView(&copyRegion, 1), kTexPayloadBytes, texPixels.data(), false));
    ASSERT_GE(uploadQueue->GetPendingBytes(), kTexPayloadBytes);

    // Reserve visible acceleration budget before allocating and recording BLAS/TLAS work.
    budget.UpdateMemoryStats(device->GetGPUMemoryStats());
    const ResidencyReserveResult accelReserve =
        budget.TryReserve(ResidencyPool::eAcceleration, accelReserveBytes, ResidencyPriority::eVisible, kAccelOwnerKey, 1.0f);
    ASSERT_TRUE(accelReserve.Succeeded()) << static_cast<unsigned>(accelReserve.rejectReason) << " total bytes "
                                          << budget.GetStats().globalOccupiedBytes << " baseline "
                                          << baselineStats.deviceLocalBytes;

    ASSERT_NO_FATAL_FAILURE(AllocateTriangleBuild(rig));
    const uint64_t accelBytes = rig.blas.pDestination->GetAllocationSize() + rig.tlas.pDestination->GetAllocationSize();
    ASSERT_GT(accelBytes, 0u);
    ASSERT_TRUE(budget.CommitAllocation(accelReserve.id, accelBytes));
    const RHIGPUMemoryStats recorded = device->GetGPUMemoryStats();
    EXPECT_EQ(recorded.GetCategory(RHIGPUMemoryCategory::eAccelerationStructure).deviceLocalAllocationBytes,
              baselineAccel.deviceLocalAllocationBytes + accelBytes);
    EXPECT_EQ(recorded.GetCategory(RHIGPUMemoryCategory::eMaterialTexture).deviceLocalAllocationBytes,
              baselineTex.deviceLocalAllocationBytes + texAllocBytes);
    budget.UpdateMemoryStats(recorded);

    // Record BLAS/TLAS build and ray query, but do not submit yet.
    RenderGraph& graph = *device->GetCurrentFrameRDG();
    ASSERT_TRUE(graph.Begin());
    graph.GetResourceManager()->ImportBuffer(rig.geometry.pVertexBuffer, RDGImportContents::eDefined);
    graph.GetResourceManager()->ImportBuffer(rig.geometry.pIndexBuffer, RDGImportContents::eDefined);
    graph.AddTransferPass("BLAS").BuildAccelerationStructure(rig.blas);
    graph.AddTransferPass("TLAS").BuildAccelerationStructure(rig.tlas);
    Query(graph, rig.tlas.pDestination, rig.output);
    ASSERT_TRUE(graph.End()) << graph.GetResult().message;

    ASSERT_GE(uploadQueue->GetPendingBytes(), kTexPayloadBytes);
    const ResidencyReserveResult specReserve = budget.TryReserve(ResidencyPool::eTexture, kSpeculativeReserveBytes,
                                                                 ResidencyPriority::eSpeculative, kSpeculativeOwnerKey, 80.0f);
    ASSERT_TRUE(specReserve.Succeeded());

    budget.UpdateMemoryStats(device->GetGPUMemoryStats());

    // Force a pool limit reduction below current texture occupancy to trigger priority cancellation then eviction.
    ResidencyBudgetConfig reducedConfig = config;
    reducedConfig.SetPoolLimit(ResidencyPool::eTexture, baselineTex.deviceLocalAllocationBytes);
    budget.SetConfig(reducedConfig);

    HeapVector<ResidencyCandidate> candidates;
    budget.SelectCandidates(ResidencyPool::eTexture, 0u, candidates);
    ASSERT_EQ(candidates.size(), 2u);
    EXPECT_EQ(candidates[0].id, specReserve.id);
    EXPECT_EQ(candidates[0].action, ResidencyCandidateAction::eCancelPending);
    EXPECT_EQ(candidates[1].id, texReserve.id);
    EXPECT_EQ(candidates[1].action, ResidencyCandidateAction::eEvictResident);

    // Begin cancelling the pending speculative request; stale completion must fail and no duplicate victim is chosen.
    ASSERT_TRUE(budget.BeginCancel(specReserve.id));
    EXPECT_FALSE(budget.CommitAllocation(specReserve.id, kSpeculativeReserveBytes));

    candidates.clear();
    budget.SelectCandidates(ResidencyPool::eTexture, 0u, candidates);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0].id, texReserve.id);
    EXPECT_EQ(candidates[0].action, ResidencyCandidateAction::eEvictResident);

    ASSERT_TRUE(budget.CompleteCancel(specReserve.id));
    EXPECT_FALSE(budget.CommitAllocation(specReserve.id, kSpeculativeReserveBytes));

    // Submit the pending upload and recorded BLAS/TLAS graph before freeing the upload target texture.
    ASSERT_TRUE(device->ExecuteRenderGraph(graph));
    ASSERT_FALSE(uploadQueue->HasPending());
    CheckQueryQueue(graph);
    // Retire the evicted texture; in-flight retirement stays charged and prevents extra victims or premature admission.
    ASSERT_TRUE(budget.Retire(texReserve.id));
    EXPECT_EQ(budget.GetOwnerRetiringCount(kTextureOwnerKey), 1u);

    ResidencyBudgetConfig postEvictConfig = reducedConfig;
    postEvictConfig.SetPoolLimit(ResidencyPool::eTexture, baselineTex.deviceLocalAllocationBytes + texAllocBytes);
    budget.SetConfig(postEvictConfig);

    const ResidencyBudgetStats retiringStats = budget.GetStats();
    const uint32_t             texPoolIndex  = static_cast<uint32_t>(ResidencyPool::eTexture);
    EXPECT_EQ(retiringStats.pools[texPoolIndex].retiringBytes, texAllocBytes);
    EXPECT_EQ(retiringStats.pools[texPoolIndex].retiringCount, 1u);

    candidates.clear();
    budget.SelectCandidates(ResidencyPool::eTexture, 0u, candidates);
    EXPECT_TRUE(candidates.empty());

    const ResidencyReserveResult blockedVisible =
        budget.TryReserve(ResidencyPool::eTexture, texAllocBytes, ResidencyPriority::eVisible, kTextureOwnerKey + 1u, 1.0f);
    EXPECT_FALSE(blockedVisible.Succeeded());
    EXPECT_EQ(blockedVisible.rejectReason, ResidencyRejectReason::ePoolLimit);

    ASSERT_EQ(textures.back(), materialTexture);
    textures.pop_back();
    device->DestroyTexture(materialTexture);
    const RHIGPUMemoryStats pending = device->GetGPUMemoryStats();
    EXPECT_EQ(pending.GetCategory(RHIGPUMemoryCategory::eMaterialTexture).retiringDeviceLocalBytes,
              baselineTex.retiringDeviceLocalBytes + texAllocBytes);
    budget.UpdateMemoryStats(pending);
    budget.SelectCandidates(ResidencyPool::eTexture, texAllocBytes, candidates);
    EXPECT_TRUE(candidates.empty());
    EXPECT_FALSE(budget.TryReserve(ResidencyPool::eTexture, texAllocBytes, ResidencyPriority::eVisible).Succeeded());

    // Normal query readback drains the submitted work. Confirm release before crediting the pool.
    device->WaitForIdle();
    Vec4 result[4]{};
    ASSERT_NO_FATAL_FAILURE(CheckTriangleHits(rig.output, result));
    // The worker may still own a recording or a queued destruction after GPU completion.
    RHIGPUMemoryStats postFreeStats{};
    for (uint32_t frame = 0; frame < 12; ++frame)
    {
        device->NextFrame();
        device->CollectCompletedResources();
        postFreeStats = device->GetGPUMemoryStats();
        if (postFreeStats.GetCategory(RHIGPUMemoryCategory::eMaterialTexture).deviceLocalAllocationBytes
            == baselineTex.deviceLocalAllocationBytes)
        {
            break;
        }
        budget.BeginTick(2u + frame, postFreeStats);
        budget.SelectCandidates(ResidencyPool::eTexture, texAllocBytes, candidates);
        EXPECT_TRUE(candidates.empty());
        EXPECT_FALSE(budget.TryReserve(ResidencyPool::eTexture, texAllocBytes, ResidencyPriority::eVisible).Succeeded());
    }
    const RHIGPUMemoryStats::CategoryStats& freed = postFreeStats.GetCategory(RHIGPUMemoryCategory::eMaterialTexture);
    ASSERT_EQ(freed.deviceLocalAllocationBytes, baselineTex.deviceLocalAllocationBytes);
    ASSERT_EQ(freed.retiringCount, baselineTex.retiringCount);

    ASSERT_TRUE(budget.Reclaim(texReserve.id));
    budget.BeginTick(14u, postFreeStats);
    EXPECT_EQ(budget.GetOwnerRetiringCount(kTextureOwnerKey), 0u);

    // A visible request now fits cleanly after safe native retirement and Reclaim.
    const ResidencyReserveResult visibleAfterReclaim =
        budget.TryReserve(ResidencyPool::eTexture, texAllocBytes, ResidencyPriority::eVisible, kTextureOwnerKey + 1u, 1.0f);
    ASSERT_TRUE(visibleAfterReclaim.Succeeded());
    ASSERT_TRUE(budget.CancelReservation(visibleAfterReclaim.id));
}

INSTANTIATE_TEST_SUITE_P(ExecutionModes, RayQueryIntegrationTest, testing::ValuesIn(GetGPUExecutionModes()));
} // namespace
