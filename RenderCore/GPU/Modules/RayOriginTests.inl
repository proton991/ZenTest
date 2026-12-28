void CheckReconnectedPatchPairs(const Vec4* pairs)
{
    constexpr uint32_t history[] = {1u, 4u, 120u, 127u};
    constexpr uint32_t trials    = 16u * 256u;
    for (uint32_t m : history)
    {
        SCOPED_TRACE(m);
        glm::dvec3 mean(0.0);
        for (uint32_t trial = 0u; trial < trials; ++trial)
        {
            ASSERT_EQ(pairs[trial].w, float(std::min(m + 1u, 127u)))
                << "Invalid receiver address, blocked winner or lost trial at draw " << trial;
            mean += glm::dvec3(pairs[trial]);
        }
        mean  /= double(trials);
        pairs += trials;
        // In area measure the off-axis contribution falls by cos^4(theta).
        // Compare radiance R=1 on the left with R=4 on the right. The
        // right patch wins five draw pairs outright (R/R and R/zero in
        // either order), plus two mixed pairs by normalized balance mass.
        constexpr double falloff     = .8 * .8 * .8 * .8;
        const double     left        = 1.0 / (1.0 + m * falloff);
        const double     right       = 4.0 * falloff * falloff / (falloff + m);
        const double     sourceLeft  = 1.0 - left;
        const double     sourceRight = 4.0 * falloff - right;
        const double     frequency   = (5.0 + right / (right + sourceLeft) + sourceRight / (left + sourceRight)) / 16.0;
        EXPECT_NEAR(mean.x, 1.0 + 4.0 * falloff, 1e-5);
        // Two mixed pairs each round to the nearest of 256 strata.
        EXPECT_NEAR(mean.y, frequency, .00025);
        EXPECT_NEAR(mean.z, 1.0, .002);
    }
}

TEST_P(RayQueryIntegrationTest, NearOriginSurfaceOffsetsRejectSelfHits)
{
    if (device->GetGPUInfo().rayQuery.IsUsable())
    {
        device->GetShaderProgramManager().StoreProgram(
            ZEN_NEW() ComputeFileSP(device, "RayOriginCheckSP", "GI/Calibration/ray_origin_check.comp.spv"));
        sg::Scene source;
        source.GetAABB()         = sg::AABB(Vec3(-1), Vec3(16, 1, 1));
        UniquePtr<sg::Mesh> mesh = MakeUnique<sg::Mesh>("origin mesh");
        mesh->SetAABB(Vec3(-1, -1, -0.1f), Vec3(16, 1, 0.1f));
        // The origin plane also serves as the opaque control for the ReSTIR
        // segments. Each adjacent plane changes one visibility rule, and
        // volumeSlab verifies closed-volume Beer-Lambert + Fresnel transmittance.
        enum Plane : uint32_t
        {
            opaque,
            fixture,
            blend,
            glass,
            cutout,
            volumeSlab,
            planes
        };
        constexpr uint32_t totalVertices = 3 * 5 + 6;
        asset::Vertex      vertices[totalVertices]{};
        uint32_t           indices[totalVertices]{};
        for (uint32_t i = 0; i < planes; ++i)
        {
            UniquePtr<sg::Material> material    = MakeUnique<sg::Material>("origin material");
            material->index                     = i;
            material->data.materialProperties.z = 1.0f;
            material->data.baseColorFactor      = Vec4(1);
            if (i == blend)
            {
                material->data.surfaceProperties.y = static_cast<float>(sg::AlphaMode::Blend);
                material->data.baseColorFactor.a   = .5f;
            }
            else if (i == glass)
            {
                material->data.sheenColorTransmission.w = .5f;
                material->data.metallicFactor           = 0.0f;
            }
            else if (i == cutout)
            {
                material->data.surfaceProperties = Vec4(.5f, static_cast<float>(sg::AlphaMode::Mask), 1, 0);
                material->data.baseColorFactor.a = .25f;
            }
            else if (i == volumeSlab)
            {
                material->data.sheenColorTransmission.w   = 1.0f;
                material->data.metallicFactor             = 0.0f;
                material->data.specularColorIor           = Vec4(1.0f, 1.0f, 1.0f, 1.5f);
                material->data.clearcoatSheenSpecular     = Vec4(0.0f, 0.0f, 0.0f, 1.0f);
                material->data.volumeIridescence          = Vec4(0.2f, 0.2f, 0.0f, 1.3f);
                material->data.attenuationColorDispersion = Vec4(0.25f, 0.5f, 1.0f, 0.0f);
            }
            const uint32_t         first     = 3 * i;
            const uint32_t         vertCount = i == volumeSlab ? 6u : 3u;
            UniquePtr<sg::SubMesh> primitive = MakeUnique<sg::SubMesh>("origin plane", first, vertCount, vertCount);
            primitive->castsShadows          = i != fixture;
            primitive->SetMaterial(i, material.Get());
            const float x = 3.0f * static_cast<float>(i);
            if (i == volumeSlab)
            {
                // Front face at z = -0.1 (outward normal -Z), back face at z = +0.1 (outward normal +Z).
                vertices[first].pos     = Vec4(x - 1, -1, -0.1f, 1);
                vertices[first + 1].pos = Vec4(x, 1, -0.1f, 1);
                vertices[first + 2].pos = Vec4(x + 1, -1, -0.1f, 1);
                vertices[first + 3].pos = Vec4(x - 1, -1, 0.1f, 1);
                vertices[first + 4].pos = Vec4(x + 1, -1, 0.1f, 1);
                vertices[first + 5].pos = Vec4(x, 1, 0.1f, 1);
                for (uint32_t j = first; j < first + vertCount; ++j)
                {
                    vertices[j].normal = Vec4(0, 0, j < first + 3 ? -1.0f : 1.0f, 0);
                    vertices[j].color  = Vec4(1);
                    indices[j]         = j;
                }
            }
            else
            {
                vertices[first].pos     = Vec4(x - 1, -1, 0, 1);
                vertices[first + 1].pos = Vec4(x + 1, -1, 0, 1);
                vertices[first + 2].pos = Vec4(x, 1, 0, 1);
                for (uint32_t j = first; j < first + 3; ++j)
                {
                    vertices[j].normal = Vec4(0, 0, 1, 0);
                    vertices[j].color  = Vec4(1);
                    indices[j]         = j;
                }
            }
            mesh->AddSubMesh(primitive.Get());
            source.AddComponent(std::move(primitive));
            source.AddComponent(std::move(material));
        }
        HeapVector<UniquePtr<sg::Node>> nodes;
        UniquePtr<sg::Node>             node = MakeUnique<sg::Node>(0, "origin plane");
        node->SetData(0, Mat4(1));
        node->AddComponent(mesh.Get());
        source.AddRenderableNode(node.Get());
        nodes.push_back(std::move(node));
        source.SetNodes(std::move(nodes));
        source.AddComponent(std::move(mesh));
        sg::Camera camera(Vec3(0, 0, -1), Vec3(0), 1);
        SceneData  data{};
        data.pScene      = &source;
        data.pVertices   = vertices;
        data.numVertices = totalVertices;
        data.pIndices    = indices;
        data.numIndices  = totalVertices;
        data.pCamera     = &camera;
        RenderScene scene(device, data);
        scene.LoadSceneMaterials();
        scene.PrepareBuffers();
        SceneRayQuery queries(device);
        for (float coordinate : {0.0f, 1e-8f, -1e-8f, 1e-4f, -1e-4f, 0.03f, -0.03f})
        {
            SCOPED_TRACE(coordinate);
            const Vec4 offset(0, 0, coordinate, 0);
            ASSERT_TRUE(scene.SetInstanceTransform(0, glm::translate(Mat4(1), Vec3(offset))));
            ASSERT_TRUE(scene.Update());
            RenderGraph& graph = *device->GetCurrentFrameRDG();
            ASSERT_TRUE(graph.Begin());
            ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
            RHIFlags<RHIBufferUsageFlagBits> usage;
            usage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
            constexpr uint32_t samples = 4u * 16u * 256u;
            constexpr uint32_t bytes   = (32u + 2u * samples) * sizeof(Vec4);
            RHIBuffer*         output  = Buffer(bytes, usage, nullptr, RHIBufferAllocateType::eGPU);
            RHIBuffer* readback = Buffer(bytes, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
                                         nullptr, RHIBufferAllocateType::eCPURead);
            RDGComputePassDesc pass;
            pass.SetShaderProgramName("RayOriginCheckSP");
            pass.SetQueuePreference(RDGQueuePreference::ePreferAsyncCompute);
            pass.BindStorageBuffer("Results", output, RDGContentGuarantee::eFullWrite);
            const GIUniformData gi{0.0f, 0.0f, 0.0f};
            pass.BindValue("uGISettings", gi);
            pass.BindValue("uSceneData", scene.GetSceneUniformData(), sizeof(SceneUniformData));
            queries.BindInputs(pass, scene);
            graph.AddComputePass(std::move(pass)).RecordPassCommands([offset](RDGPassCmdEncoder& encoder) {
                encoder.SetPushConstants(offset);
                encoder.Dispatch(2u * samples / 16u, 1, 1);
            });
            graph.AddTransferPass("ReadOriginCheck").CopyBuffer(output, readback, {0, 0, bytes});
            ASSERT_TRUE(graph.End()) << graph.GetResult().message;
            const bool submitted = device->ExecuteRenderGraph(graph);
            queries.OnRenderGraphExecuted(submitted ? RenderFrameResult::eSubmitted : RenderFrameResult::eFailed);
            ASSERT_TRUE(submitted);
            device->WaitForIdle();
            const Vec4* results = reinterpret_cast<const Vec4*>(readback->Map());
            ASSERT_NE(results, nullptr);
            for (uint32_t index = 0; index < 16; ++index)
            {
                EXPECT_EQ(results[index].x, 0.0f);
                EXPECT_EQ(results[index].y, 0.0f);
                EXPECT_EQ(results[index].z, 1.0f);
                EXPECT_GT(results[index].w, 0.0f);
            }
            const Vec4* pairs = results + 16;
            for (Plane i : {opaque, fixture, blend, glass})
            {
                SCOPED_TRACE(i);
                EXPECT_EQ(pairs[i].x, 0.0f);
                EXPECT_EQ(pairs[i].y, 1.0f);
                EXPECT_EQ(pairs[i].w, 2.0f);
            }
            EXPECT_EQ(pairs[opaque].z, 0.0f);
            EXPECT_EQ(pairs[fixture].z, 1.0f);
            EXPECT_NEAR(pairs[blend].z, .5f, 1e-5f);
            EXPECT_GT(pairs[glass].z, 0.0f);
            EXPECT_LT(pairs[glass].z, 1.0f);
            // A cutout admits both GI connections and the shadow ray.
            EXPECT_GT(pairs[cutout].x, 0.0f);
            EXPECT_GT(pairs[cutout].y, 0.0f);
            EXPECT_LT(pairs[cutout].y, 1.0f);
            EXPECT_EQ(pairs[cutout].z, 1.0f);
            // Closed-volume glass: (1 - F0)^2 * attenuationColor at normal incidence (F0 = 0.04 -> 0.9216).
            const Vec3 expectedSlab(0.9216f * 0.25f, 0.9216f * 0.5f, 0.9216f * 1.0f);
            EXPECT_NEAR(results[21].x, expectedSlab.x, 1e-4f);
            EXPECT_NEAR(results[21].y, expectedSlab.y, 1e-4f);
            EXPECT_NEAR(results[21].z, expectedSlab.z, 1e-4f);
            EXPECT_NEAR(results[22].x, expectedSlab.x, 1e-4f);
            EXPECT_NEAR(results[22].y, expectedSlab.y, 1e-4f);
            EXPECT_NEAR(results[22].z, expectedSlab.z, 1e-4f);
            // Boundary-origin axis-aligned ray must pass HardwareRayInterval with end <= 0.5.
            EXPECT_EQ(results[21].w, 1.0f);
            EXPECT_LE(results[22].w, 0.5f);
            EXPECT_GT(results[22].w, 0.0f);
            const Vec3         fresh[]  = {{512, .5f, 0}, {131072, .25f, 65536}, {1.f / 1024.f, 0, 512}, {1, 1.125f, 1.25f}};
            constexpr uint32_t counts[] = {1, 4, 120, 127};
            for (uint32_t i = 0; i < 4; ++i)
            {
                SCOPED_TRACE(counts[i]);
                const Vec4& reused = results[23 + i];
                EXPECT_FLOAT_EQ(reused.x, fresh[i].x);
                EXPECT_FLOAT_EQ(reused.y, fresh[i].y);
                EXPECT_FLOAT_EQ(reused.z, fresh[i].z);
                EXPECT_NEAR(reused.w, 1.0 / (1.0 + counts[i] * .4096), 1e-5);
            }
            // Translated thin blocker from both sides. The first pair checks
            // local and directional rays. The second straddles a single edge.
            for (uint32_t i = 0; i < 4u; ++i)
            {
                SCOPED_TRACE(i);
                const Vec4& blocker = results[27u + i];
                EXPECT_EQ(blocker.x, 0.0f);
                EXPECT_EQ(blocker.y, 1.0f);
                EXPECT_EQ(blocker.z, 0.0f);
                EXPECT_EQ(blocker.w, 1.0f);
            }
            const Vec4& cell = results[31];
            EXPECT_EQ(cell.x, 1.0f); // Entirely behind an opaque blocker
            EXPECT_EQ(cell.y, 0.0f); // Visible at a corner
            EXPECT_EQ(cell.z, 0.0f); // Crosses the blocker plane
            EXPECT_EQ(cell.w, 0.0f); // Contains the light
            CheckReconnectedPatchPairs(results + 32);           // Spatial
            CheckReconnectedPatchPairs(results + 32 + samples); // Temporal
            readback->Unmap();
        }
        if (device->GetGPUInfo().rayTracing.IsUsable())
        {
            // Verify ray-pipeline and ray-query parity under non-uniform scale and negative (mirrored) transform.
            const Mat4                       nonUniform = glm::scale(Mat4(1.0f), Vec3(2.0f, 0.5f, 3.0f));
            const Mat4                       mirrored   = glm::scale(Mat4(1.0f), Vec3(-1.0f, 1.0f, 1.0f));
            RHIFlags<RHIBufferUsageFlagBits> parityUsage;
            parityUsage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
            for (const Mat4& transform : {nonUniform, mirrored})
            {
                ASSERT_TRUE(scene.SetInstanceTransform(0, transform));
                ASSERT_TRUE(scene.Update());
                RenderGraph& graph = *device->GetCurrentFrameRDG();
                ASSERT_TRUE(graph.Begin());
                ASSERT_TRUE(queries.BuildRenderGraph(graph, scene));
                RHIBuffer* queryOut = Buffer(4u * sizeof(Vec4), parityUsage, nullptr, RHIBufferAllocateType::eGPU);
                RHIBuffer* queryRead =
                    Buffer(4u * sizeof(Vec4), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
                           nullptr, RHIBufferAllocateType::eCPURead);
                ASSERT_NE(queryOut, nullptr);
                ASSERT_NE(queryRead, nullptr);
                RDGComputePassDesc queryPass;
                queryPass.SetShaderProgramName("SceneRayQueryCheckSP");
                queryPass.SetQueuePreference(RDGQueuePreference::ePreferAsyncCompute);
                queryPass.BindStorageBuffer("Results", queryOut, RDGContentGuarantee::eFullWrite);
                const GIUniformData gi{0.0f, 0.0f, 0.0f};
                queryPass.BindValue("uGISettings", gi);
                queryPass.BindValue("uSceneData", scene.GetSceneUniformData(), sizeof(SceneUniformData));
                queries.BindInputs(queryPass, scene);
                graph.AddComputePass(std::move(queryPass)).RecordPassCommands([](RDGPassCmdEncoder& encoder) {
                    encoder.SetPushConstants(Vec4(0.0f));
                    encoder.Dispatch(4, 1, 1);
                });
                graph.AddTransferPass("ReadParityQuery").CopyBuffer(queryOut, queryRead, {0, 0, 4u * sizeof(Vec4)});
                RHIBuffer* pipeRead = RecordScenePipelineCheck(graph, scene, queries, Vec4(0.0f), false, false);
                ASSERT_NE(pipeRead, nullptr);
                ASSERT_TRUE(graph.End()) << graph.GetResult().message;
                const bool built = device->ExecuteRenderGraph(graph);
                queries.OnRenderGraphExecuted(built ? RenderFrameResult::eSubmitted : RenderFrameResult::eFailed);
                ASSERT_TRUE(built);
                device->WaitForIdle();
                const HeapVector<Vec4> queryResults = ReadStaticBuffer<Vec4>(queryRead);
                const HeapVector<Vec4> pipeResults  = ReadStaticBuffer<Vec4>(pipeRead);
                ASSERT_EQ(queryResults.size(), 4u);
                ASSERT_EQ(pipeResults.size(), 4u);
                EXPECT_NEAR(queryResults[0].x, 1.0f, 1e-4f);
                for (uint32_t ray = 0; ray < 4u; ++ray)
                {
                    EXPECT_NEAR(pipeResults[ray].x, queryResults[ray].x, 1e-4f);
                    EXPECT_EQ(pipeResults[ray].y, queryResults[ray].y);
                    EXPECT_EQ(pipeResults[ray].z, queryResults[ray].z);
                    EXPECT_EQ(pipeResults[ray].w, queryResults[ray].w);
                }
            }
        }
        queries.Destroy();
    }
}
