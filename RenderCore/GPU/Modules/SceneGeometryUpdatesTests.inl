void CaptureSceneBuffer(RenderGraph& graph, RHIBuffer* input, RHIBuffer* output)
{
    RDGComputePassDesc pass;
    pass.SetShaderProgramName("CaptureBufferSP");
    pass.BindStorageBuffer("CaptureSource", input);
    pass.BindStorageBuffer("CaptureCopy", output, RDGContentGuarantee::eFullWrite);
    graph.AddComputePass(std::move(pass)).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });
}


bool MatchesSceneVertices(const HeapVector<uint8_t>& bytes, const HeapVector<asset::Vertex>& vertices)
{
    bool matches = vertices.size() <= bytes.size() / sizeof(SceneVertex);
    for (size_t i = 0; matches && i < vertices.size(); ++i)
    {
        const asset::Vertex& v = vertices[i];
        const SceneVertex    expected{v.pos, v.normal, v.tangent, v.color};
        matches = std::memcmp(bytes.data() + i * sizeof(SceneVertex), &expected, sizeof(SceneVertex)) == 0;
    }
    return matches;
}

void RegisterTriangleCheck(RenderDevice* device)
{
    device->GetShaderProgramManager().StoreProgram(
        ZEN_NEW() ComputeFileSP(device, "TriangleRecordCheckSP", "GI/Calibration/triangle_record_check.comp.spv"));
}

glm::uvec4 ReadSceneTriangleRecord(RenderDevice* device, RHIBuffer* triangles, RHIBuffer* readback)
{
    RenderGraph graph(device->GetRDGContext(), "ReadSceneTriangleRecord");
    bool        valid = graph.Begin();
    if (valid)
    {
        RDGComputePassDesc pass;
        pass.SetShaderProgramName("TriangleRecordCheckSP");
        pass.BindStorageBuffer("Triangles", triangles);
        pass.BindStorageBuffer("Result", readback, RDGContentGuarantee::eFullWrite);
        graph.AddComputePass(std::move(pass)).RecordPassCommands([](RDGPassCmdEncoder& encoder) { encoder.Dispatch(1, 1, 1); });
        valid = graph.End() && device->ExecuteRenderGraph(graph);
        device->FlushRHIThread();
        device->WaitForIdle();
    }
    EXPECT_TRUE(valid) << graph.GetResult().message;
    glm::uvec4 result(UINT32_MAX);
    if (valid)
    {
        result = ReadStaticBuffer<glm::uvec4>(readback)[0];
    }
    return result;
}

void ExpectSceneTriangleRange(const RenderScene& scene, uint32_t instance, uint32_t first, uint32_t count, uint32_t mask)
{
    ASSERT_LT(instance, scene.GetInstanceTriangleRanges().size());
    const RenderScene::InstanceTriangleRange& range = scene.GetInstanceTriangleRanges()[instance];
    EXPECT_EQ(range.firstTriangle, first);
    EXPECT_EQ(range.triangleCount, count);
    EXPECT_EQ(range.committedMask, mask);
}

void ReadSceneMaterials(RenderDevice*                device,
                        RHIBuffer*                   materialBuffer,
                        RHIBuffer*                   readback,
                        VectorView<sg::MaterialData> records)
{
    ASSERT_LE(records.size(), materialBuffer->GetRequiredSize() / sizeof(sg::MaterialData));
    ASSERT_GE(readback->GetRequiredSize(), materialBuffer->GetRequiredSize());
    RenderGraph capture(device->GetRDGContext(), "ReadMappedMaterials");
    ASSERT_TRUE(capture.Begin());
    CaptureSceneBuffer(capture, materialBuffer, readback);
    ASSERT_TRUE(capture.End()) << capture.GetResult().message;
    ASSERT_TRUE(device->ExecuteRenderGraph(capture)) << capture.GetResult().message;
    device->WaitForPreviousFrames();
    const HeapVector<uint8_t> bytes = ReadStaticBuffer<uint8_t>(readback);
    std::memcpy(records.data(), bytes.data(), records.size() * sizeof(sg::MaterialData));
}

TEST_P(RasterComputeGPUTest, MaterialUploadsFoldOnlyUniformMetallicRoughness)
{
    sg::Scene              source;
    UniquePtr<sg::Sampler> border = MakeUnique<sg::Sampler>("border");
    border->wrapT                 = asset::SamplerAddressMode::ClampToBorder;
    source.AddComponent(std::move(border));
    for (uint32_t i = 0; i < 3; ++i)
    {
        // Vary the unused red and alpha channels. In the other two views a
        // single change to either the last mip or the last texel prevents folding.
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("metallic roughness");
        texture->index                 = i;
        texture->width                 = 2;
        texture->height                = 1;
        texture->format                = asset::Format::R8G8B8A8_UNORM;
        const uint8_t base[]           = {0, 204, 85, 255, 37, 204, uint8_t(i == 2 ? 86 : 85), 7};
        const uint8_t mip[]            = {11, uint8_t(i == 1 ? 203 : 204), 85, 9};
        texture->bytesData.assign(std::begin(base), std::end(base));
        texture->mipBytes.emplace_back(base, std::size(base));
        texture->mipBytes.emplace_back(mip, std::size(mip));
        source.AddComponent(std::move(texture));
        UniquePtr<sg::Material> material = MakeUnique<sg::Material>("textured");
        material->index                  = i;
        material->data.mrTexIndex        = static_cast<int32_t>(i);
        material->data.metallicFactor    = 0.75f;
        material->data.roughnessFactor   = 0.5f;
        source.AddComponent(std::move(material));
    }
    SceneData data{};
    data.pScene = &source;
    RenderScene scene(device, data);
    scene.LoadSceneMaterials();
    scene.LoadSceneTextures();
    scene.PrepareBuffers();
    ASSERT_EQ(scene.GetMaterialsData().size(), 3u);
    ASSERT_NE(scene.GetMaterialsDataSSBO(), nullptr);
    RHIBuffer* readback =
        Buffer(static_cast<uint32_t>(scene.GetMaterialsDataSSBO()->GetRequiredSize()), RHIBufferAllocateType::eCPURead);
    ASSERT_NE(readback, nullptr);
    sg::MaterialData gpu[3];
    ASSERT_NO_FATAL_FAILURE(ReadSceneMaterials(device, scene.GetMaterialsDataSSBO(), readback, {gpu, std::size(gpu)}));
    EXPECT_EQ(gpu[0].mrTexIndex, ZEN_MATERIAL_CONSTANT_MR);
    EXPECT_FLOAT_EQ(gpu[0].metallicFactor, 0.25f);
    EXPECT_FLOAT_EQ(gpu[0].roughnessFactor, 0.4f);
    EXPECT_EQ(gpu[1].mrTexIndex, 1);
    EXPECT_EQ(gpu[2].mrTexIndex, 2);

    sg::MaterialData edited = scene.GetMaterialsData()[0];
    EXPECT_EQ(edited.mrTexIndex, 0);
    EXPECT_FLOAT_EQ(edited.metallicFactor, 0.75f);
    edited.roughnessFactor = 0.25f;
    ASSERT_TRUE(scene.UpdateMaterial(0, edited));
    ASSERT_TRUE(scene.CommitGeometryUpdates());
    ASSERT_NO_FATAL_FAILURE(ReadSceneMaterials(device, scene.GetMaterialsDataSSBO(), readback, {gpu, std::size(gpu)}));
    EXPECT_FLOAT_EQ(gpu[0].roughnessFactor, 0.2f);
    EXPECT_FLOAT_EQ(gpu[0].metallicFactor, 0.25f);

    edited.textureTransforms[1].row0.w = 1.0f;
    ASSERT_TRUE(scene.UpdateMaterial(0, edited));
    ASSERT_TRUE(scene.CommitGeometryUpdates());
    ASSERT_NO_FATAL_FAILURE(ReadSceneMaterials(device, scene.GetMaterialsDataSSBO(), readback, {gpu, std::size(gpu)}));
    EXPECT_EQ(gpu[0].mrTexIndex, 0);
    EXPECT_FLOAT_EQ(gpu[0].roughnessFactor, edited.roughnessFactor);
    scene.Destroy();
}

TEST_P(RasterComputeGPUTest, MaterialUploadsSkipOnlyMatchingDefaultMaps)
{
    sg::Scene source;
    source.LoadDefaultTextures(0);
    const sg::Scene::DefaultTextures defaults = source.GetDefaultTextures();
    for (sg::Texture* texture :
         {defaults.pBaseColor, defaults.pMetallicRoughness, defaults.pNormal, defaults.pEmissive, defaults.pOcclusion})
    {
        source.AddComponent(UniquePtr<sg::Texture>(texture));
    }

    UniquePtr<sg::Material> material = MakeUnique<sg::Material>("defaults");
    material->data.bcTexIndex        = static_cast<int>(defaults.pBaseColor->index);
    material->data.mrTexIndex        = static_cast<int>(defaults.pMetallicRoughness->index);
    material->data.emissiveTexIndex  = static_cast<int>(defaults.pEmissive->index);
    material->data.occlusionTexIndex = static_cast<int>(defaults.pOcclusion->index);
    const sg::MaterialData authored  = material->data;
    source.AddComponent(std::move(material));

    SceneData data{};
    data.pScene = &source;
    RenderScene scene(device, data);
    scene.LoadSceneMaterials();
    scene.LoadSceneTextures();
    ASSERT_EQ(scene.GetMaterialsData().size(), 1u);
    const sg::MaterialData& uploaded = scene.GetMaterialsData()[0];
    EXPECT_EQ(uploaded.bcTexIndex, -1);
    EXPECT_EQ(uploaded.mrTexIndex, -1);
    EXPECT_EQ(uploaded.emissiveTexIndex, -1);
    EXPECT_EQ(uploaded.occlusionTexIndex, -1);
    EXPECT_NE(static_cast<uint32_t>(uploaded.textureSampling.w) & ZEN_MATERIAL_STANDARD_HIT, 0u);

    // The occlusion default is red, so it is only neutral in its own slot.
    sg::MaterialData edited = authored;
    edited.bcTexIndex       = authored.occlusionTexIndex;
    EXPECT_TRUE(scene.UpdateMaterial(0, edited));
    EXPECT_EQ(uploaded.bcTexIndex, edited.bcTexIndex);
    EXPECT_NE(static_cast<uint32_t>(uploaded.textureSampling.w) & ZEN_MATERIAL_STANDARD_HIT, 0u);

    // Edits can change the BRDF without updating the authored feature flag.
    edited.specularColorIor.w = 1.33f;
    ASSERT_TRUE(scene.UpdateMaterial(0, edited));
    EXPECT_EQ(static_cast<uint32_t>(uploaded.textureSampling.w) & ZEN_MATERIAL_STANDARD_HIT, 0u);
    edited.specularColorIor        = authored.specularColorIor;
    edited.iridescenceAnisotropy.z = 0.5f;
    ASSERT_TRUE(scene.UpdateMaterial(0, edited));
    EXPECT_EQ(static_cast<uint32_t>(uploaded.textureSampling.w) & ZEN_MATERIAL_STANDARD_HIT, 0u);
    edited.iridescenceAnisotropy = authored.iridescenceAnisotropy;
    EXPECT_TRUE(scene.UpdateMaterial(0, authored));
    EXPECT_EQ(uploaded.bcTexIndex, -1);
    EXPECT_NE(static_cast<uint32_t>(uploaded.textureSampling.w) & ZEN_MATERIAL_STANDARD_HIT, 0u);

    // PublishTextureBindings validates explicit physical slot maps, stages a remapped
    // material buffer, and preserves logical indices and sentinels on the CPU.
    scene.PrepareBuffers();
    ASSERT_NE(scene.GetMaterialsDataSSBO(), nullptr);
    EXPECT_FALSE(static_cast<bool>(scene.GetSceneTextureSlots()));

    edited.surfaceProperties.y             = static_cast<float>(sg::AlphaMode::Mask);
    edited.bcTexIndex                      = authored.occlusionTexIndex;
    edited.normalTexIndex                  = static_cast<int>(defaults.pNormal->index);
    edited.featureTextures[0].properties.x = static_cast<float>(defaults.pEmissive->index);
    EXPECT_TRUE(scene.UpdateMaterial(0, edited));
    EXPECT_TRUE(scene.CommitGeometryUpdates());

    const HeapVector<RHITextureView*> originalViews = scene.GetSceneTextureViews();
    const size_t                      textureCount  = originalViews.size();
    const uint32_t textureCapacity = device->GetGPUInfo().bindlessHeapCapacities.Get(RHIBindlessHeapType::eTexture2D);
    ASSERT_GT(textureCount, 1u);
    ASSERT_GT(textureCapacity, textureCount);

    RHIBuffer* const previousBuffer = scene.GetMaterialsDataSSBO();

    // Null slot owner, mismatched counts, null views, duplicate slots, and out-of-range slots are rejected.
    EXPECT_FALSE(scene.PublishTextureBindings(originalViews, SceneTextureSlots{}));

    HeapVector<uint32_t> shortSlotValues(textureCount - 1u, 0u);
    EXPECT_FALSE(
        scene.PublishTextureBindings(originalViews, MakeShared<HeapVector<uint32_t>, MultiThreadCounter>(shortSlotValues)));

    HeapVector<RHITextureView*> nullViews = originalViews;
    nullViews[0]                          = nullptr;
    HeapVector<uint32_t> denseSlots(textureCount, 0u);
    for (uint32_t index = 0; index < textureCount; ++index)
    {
        denseSlots[index] = index;
    }
    EXPECT_FALSE(scene.PublishTextureBindings(nullViews, MakeShared<HeapVector<uint32_t>, MultiThreadCounter>(denseSlots)));

    HeapVector<uint32_t> duplicateSlots = denseSlots;
    duplicateSlots[1]                   = duplicateSlots[0];
    EXPECT_FALSE(
        scene.PublishTextureBindings(originalViews, MakeShared<HeapVector<uint32_t>, MultiThreadCounter>(duplicateSlots)));

    HeapVector<uint32_t> outOfRangeSlots = denseSlots;
    outOfRangeSlots[0]                   = textureCapacity;
    EXPECT_FALSE(
        scene.PublishTextureBindings(originalViews, MakeShared<HeapVector<uint32_t>, MultiThreadCounter>(outOfRangeSlots)));

    EXPECT_TRUE(std::equal(originalViews.begin(), originalViews.end(), scene.GetSceneTextureViews().begin(),
                           scene.GetSceneTextureViews().end()));
    EXPECT_FALSE(static_cast<bool>(scene.GetSceneTextureSlots()));
    EXPECT_EQ(scene.GetMaterialsDataSSBO(), previousBuffer);

    // Register real scene views at distinct permuted physical slots and publish them.
    const uint32_t                slotBase = textureCapacity > textureCount * 2u ? static_cast<uint32_t>(textureCount) : 0u;
    HeapVector<RHIBindlessHandle> registeredHandles;
    HeapVector<uint32_t>          permutedSlotValues(textureCount, 0u);
    for (size_t index = 0; index < textureCount; ++index)
    {
        const uint32_t          physicalSlot = slotBase + static_cast<uint32_t>(textureCount - 1u - index);
        const RHIBindlessHandle handle       = device->GetRHI().RegisterBindlessResource(originalViews[index], physicalSlot);
        ASSERT_TRUE(device->GetRHI().IsBindlessResourceRegistered(handle));
        registeredHandles.push_back(handle);
        permutedSlotValues[index] = physicalSlot;
    }

    const SceneTextureSlots publishedSlots = MakeShared<HeapVector<uint32_t>, MultiThreadCounter>(permutedSlotValues);
    ASSERT_TRUE(scene.PublishTextureBindings(scene.GetSceneTextureViews(), publishedSlots));
    ASSERT_TRUE(static_cast<bool>(scene.GetSceneTextureSlots()));
    EXPECT_EQ(scene.GetSceneTextureSlots().Get(), publishedSlots.Get());
    EXPECT_TRUE(
        std::equal(permutedSlotValues.begin(), permutedSlotValues.end(), publishedSlots->begin(), publishedSlots->end()));
    EXPECT_TRUE(std::equal(originalViews.begin(), originalViews.end(), scene.GetSceneTextureViews().begin(),
                           scene.GetSceneTextureViews().end()));

    // Logical indices and -1 sentinels in m_materialsData remain unchanged.
    EXPECT_EQ(uploaded.bcTexIndex, edited.bcTexIndex);
    EXPECT_EQ(uploaded.mrTexIndex, -1);
    EXPECT_EQ(uploaded.normalTexIndex, edited.normalTexIndex);
    EXPECT_EQ(uploaded.occlusionTexIndex, -1);
    EXPECT_EQ(uploaded.emissiveTexIndex, -1);
    EXPECT_EQ(uploaded.featureTextures[0].properties.x, edited.featureTextures[0].properties.x);
    EXPECT_EQ(uploaded.featureTextures[1].properties.x, -1.0f);

    RHISampler* sampler = device->CreateSampler(RHISamplerCreateInfo::CreateLinearRepeat());
    ASSERT_NE(sampler, nullptr);
    for (uint32_t step = 0; step < 2; ++step)
    {
        if (step > 0)
        {
            edited.surfaceProperties.w             = 1.0f;
            edited.featureTextures[2].properties.x = static_cast<float>(defaults.pEmissive->index);
            edited.baseColorFactor.r               = 0.5f;
            edited.featureTextures[0].properties.x = static_cast<float>(defaults.pMetallicRoughness->index);
            EXPECT_TRUE(scene.UpdateMaterial(0, edited));
            // A pending edit cannot narrow access based on the new material alone.
            RDGComputePassDesc pending;
            BindCoverageTextures(pending, sampler, scene);
            EXPECT_EQ(pending.textureViewStorage.size(), originalViews.size());
            EXPECT_TRUE(scene.CommitGeometryUpdates());
            EXPECT_EQ(scene.GetSceneTextureSlots().Get(), publishedSlots.Get());
            EXPECT_EQ(uploaded.bcTexIndex, edited.bcTexIndex);
            EXPECT_EQ(uploaded.featureTextures[0].properties.x, edited.featureTextures[0].properties.x);
        }
        RHIBuffer* materialBuffer = scene.GetMaterialsDataSSBO();
        ASSERT_NE(materialBuffer, nullptr);
        ASSERT_GE(materialBuffer->GetRequiredSize(), sizeof(sg::MaterialData));
        RHIBuffer* readback = Buffer(static_cast<uint32_t>(materialBuffer->GetRequiredSize()), RHIBufferAllocateType::eCPURead);
        ASSERT_NE(readback, nullptr);
        sg::MaterialData gpu;
        ASSERT_NO_FATAL_FAILURE(ReadSceneMaterials(device, materialBuffer, readback, {&gpu, 1}));

        // The only alpha dependency must name the slot read by the committed GPU material,
        // including when an edit changes the source from base color to specular-glossiness diffuse.
        RDGComputePassDesc coverage;
        BindCoverageTextures(coverage, sampler, scene);
        const uint32_t logical = step == 0 ? static_cast<uint32_t>(edited.bcTexIndex) : defaults.pEmissive->index;
        const uint32_t physical =
            step == 0 ? static_cast<uint32_t>(gpu.bcTexIndex) : static_cast<uint32_t>(gpu.featureTextures[2].properties.x);
        ASSERT_LT(logical, originalViews.size());
        ASSERT_EQ(coverage.textureViewStorage.size(), 1u);
        ASSERT_EQ(coverage.separateTexBindings.size(), 1u);
        ASSERT_EQ(coverage.separateTexBindings[0].arrayIndices.size(), 1u);
        EXPECT_EQ(coverage.textureViewStorage[0], originalViews[logical]);
        EXPECT_EQ(coverage.separateTexBindings[0].arrayIndices[0], physical);

        EXPECT_EQ(gpu.bcTexIndex, static_cast<int>(permutedSlotValues[edited.bcTexIndex]));
        EXPECT_EQ(gpu.normalTexIndex, static_cast<int>(permutedSlotValues[edited.normalTexIndex]));
        EXPECT_EQ(gpu.featureTextures[0].properties.x,
                  static_cast<float>(permutedSlotValues[static_cast<size_t>(edited.featureTextures[0].properties.x)]));
        EXPECT_EQ(gpu.featureTextures[1].properties.x, -1.0f);
        EXPECT_EQ(static_cast<uint32_t>(gpu.textureSampling.w) & ZEN_MATERIAL_STANDARD_HIT, 0u);
        EXPECT_EQ(gpu.mrTexIndex, -1);
        EXPECT_EQ(gpu.emissiveTexIndex, -1);
        EXPECT_EQ(gpu.occlusionTexIndex, -1);
        EXPECT_EQ(gpu.baseColorFactor.r, edited.baseColorFactor.r);
    }
    for (float invalid : {-2.0f, 0.1f, static_cast<float>(textureCount), std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()})
    {
        edited.featureTextures[0].properties.x = invalid;
        EXPECT_FALSE(scene.UpdateMaterial(0, edited));
        EXPECT_EQ(scene.GetSceneTextureSlots().Get(), publishedSlots.Get());
    }

    scene.Destroy();
    EXPECT_FALSE(static_cast<bool>(scene.GetSceneTextureSlots()));
    for (const RHIBindlessHandle& handle : registeredHandles)
    {
        EXPECT_TRUE(device->GetRHI().UnregisterBindlessResource(handle));
    }
}

TEST_P(RasterComputeGPUTest, SceneTriangleRecordsFollowMasksAndMaterialsAcrossPoseUpdates)
{
    RegisterTriangleCheck(device);
    sg::Scene              source;
    sg::Node               node(0, "triangle");
    sg::Node               sharedNode(1, "shared triangle");
    sg::Mesh               mesh("triangle");
    UniquePtr<sg::SubMesh> primitive = MakeUnique<sg::SubMesh>("triangle", 0, 6, 3);
    for (uint32_t index = 0; index < 2; ++index)
    {
        UniquePtr<sg::Material> material = MakeUnique<sg::Material>("variant");
        material->index                  = index;
        if (index == 0)
        {
            primitive->SetMaterial(index, material.Get());
        }
        source.AddComponent(std::move(material));
    }
    primitive->assetMesh = primitive->assetPrimitive = 0;
    mesh.AddSubMesh(primitive.Get());
    mesh.SetAABB(Vec3(-1), Vec3(1));
    source.AddComponent(std::move(primitive));
    node.AddComponent(&mesh);
    node.SetData(0, Mat4(1));
    source.AddRenderableNode(&node);
    sharedNode.AddComponent(&mesh);
    sharedNode.SetData(1, glm::translate(Mat4(1), Vec3(4, 0, 0)));
    source.AddRenderableNode(&sharedNode);
    source.GetAABB() = sg::AABB(Vec3(-1), Vec3(1));
    source.GetAssetData().materialVariants.push_back("alternate");
    source.GetAssetData().variantPrimitives.push_back({0, 0, {1}});
    asset::Vertex vertices[4]{};
    vertices[0].pos          = Vec4(-1, -1, 0, 1);
    vertices[1].pos          = Vec4(1, -1, 0, 1);
    vertices[2].pos          = Vec4(0, 1, 0, 1);
    vertices[3].pos          = Vec4(1000, 1000, 1000, 1); // Unreferenced vertices must not expand bounds.
    const uint32_t indices[] = {0, 1, 2, 2, 1, 0};
    SceneData      data{};
    data.pScene      = &source;
    data.pVertices   = vertices;
    data.pIndices    = indices;
    data.numVertices = 4;
    data.numIndices  = 6;
    asset::PrepareScenePlacement(*data.pScene, asset::ScenePlacement::CenterAndNormalize);
    ASSERT_TRUE(source.GetAssetData().vertexTexCoords.empty());
    RenderScene scene(device, data);
    // Static construction consumes vertex UVs directly without allocating a
    // second authored coordinate stream just to apply an empty deformation list.
    EXPECT_TRUE(source.GetAssetData().vertexTexCoords.empty());
    ASSERT_EQ(scene.GetVertices().size(), std::size(vertices));
    EXPECT_EQ(std::memcmp(scene.GetVertices().data(), vertices, sizeof(vertices)), 0);
    scene.LoadSceneMaterials();
    scene.PrepareBuffers();
    RHIBuffer* readback = Buffer(sizeof(glm::uvec4), RHIBufferAllocateType::eCPURead);
    RHIBuffer* original = scene.GetTriangleRecordBuffer();
    EXPECT_EQ(scene.GetTriangleRecordCount(), 4u);
    ASSERT_EQ(scene.GetInstanceTriangleRanges().size(), 2u);
    ExpectSceneTriangleRange(scene, 0, 0, 2, GI_STATIC);
    ExpectSceneTriangleRange(scene, 1, 2, 2, GI_STATIC);
    EXPECT_EQ(ReadSceneTriangleRecord(device, original, readback), glm::uvec4(0, 0, 0, GI_STATIC));

    HeapVector<RenderScene::ShadowCaster> casters = scene.GetShadowCasters();
    ASSERT_EQ(casters.size(), 2u);

    EXPECT_TRUE(scene.SetInstanceTransform(0, glm::translate(Mat4(1), Vec3(0.5f, 0, 0))));
    EXPECT_EQ(scene.GetShadowCasters()[0].revision, casters[0].revision);
    EXPECT_EQ(scene.GetShadowCasters()[0].bounds, casters[0].bounds);
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    EXPECT_GT(scene.GetShadowCasters()[0].revision, casters[0].revision);
    EXPECT_NE(scene.GetShadowCasters()[0].bounds, casters[0].bounds);
    EXPECT_EQ(scene.GetShadowCasters()[1].revision, casters[1].revision);
    EXPECT_EQ(scene.GetShadowCasters()[1].bounds, casters[1].bounds);
    EXPECT_EQ(scene.GetTriangleRecordBuffer(), original);
    ExpectSceneTriangleRange(scene, 0, 0, 2, GI_STATIC);
    ExpectSceneTriangleRange(scene, 1, 2, 2, GI_STATIC);
    EXPECT_EQ(scene.GetAABB(), sg::AABB(Vec3(-0.5f, -1, -0.5f), Vec3(2.5f, 1, 0.5f)));
    casters           = scene.GetShadowCasters();
    vertices[2].pos.y = 0.75f;
    EXPECT_TRUE(scene.UpdateVertices(0, VectorView<const asset::Vertex>(vertices, 3)));
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    EXPECT_EQ(scene.GetTriangleRecordBuffer(), original);
    EXPECT_EQ(scene.GetAABB(), sg::AABB(Vec3(-0.5f, -1, -0.5f), Vec3(2.5f, 0.75f, 0.5f)));
    EXPECT_EQ(ReadSceneTriangleRecord(device, scene.GetTriangleRecordBuffer(), readback), glm::uvec4(0, 0, 0, GI_STATIC));
    EXPECT_GT(scene.GetShadowCasters()[0].revision, casters[0].revision);
    EXPECT_GT(scene.GetShadowCasters()[1].revision, casters[1].revision);

    // Shared UV edits change coverage without changing either world-space bound.
    casters         = scene.GetShadowCasters();
    vertices[0].uv0 = Vec2(0.2f, 0.4f);
    EXPECT_TRUE(scene.UpdateVertices(0, MakeVecView(vertices, 1)));
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    for (uint32_t instance = 0; instance < 2; ++instance)
    {
        EXPECT_GT(scene.GetShadowCasters()[instance].revision, casters[instance].revision);
        EXPECT_EQ(scene.GetShadowCasters()[instance].bounds, casters[instance].bounds);
    }

    casters = scene.GetShadowCasters();
    EXPECT_TRUE(scene.SetInstanceTransform(0, scene.GetInstanceTransform(0)));
    EXPECT_TRUE(scene.UpdateVertices(0, MakeVecView(vertices, 1)));
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    EXPECT_EQ(scene.GetShadowCasters()[0].revision, casters[0].revision);
    EXPECT_EQ(scene.GetShadowCasters()[1].revision, casters[1].revision);

    // An emission edit reaches GI through its material stamp. Paths passing through the
    // mesh bounds keep their history until geometry or alpha coverage actually changes.
    sg::MaterialData material  = scene.GetMaterialsData()[0];
    material.emissiveFactor.r += .125f;
    EXPECT_TRUE(scene.UpdateMaterial(0, material));
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    EXPECT_EQ(scene.GetShadowCasters()[0].rayVisibilityRevision, casters[0].rayVisibilityRevision);
    EXPECT_EQ(scene.GetMaterialRevisions()[0], scene.GetSurfaceRevision());

    // A coverage change updates triangle records but keeps the same material assignment.
    material.baseColorFactor.a = 0.5f;
    EXPECT_TRUE(scene.UpdateMaterial(0, material));
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    EXPECT_EQ(scene.GetTriangleRecordBuffer(), original);
    EXPECT_GT(scene.GetShadowCasters()[0].revision, casters[0].revision);
    EXPECT_GT(scene.GetShadowCasters()[1].revision, casters[1].revision);
    EXPECT_GT(scene.GetShadowCasters()[0].rayVisibilityRevision, casters[0].rayVisibilityRevision);

    casters = scene.GetShadowCasters();
    EXPECT_TRUE(scene.SetInstanceClass(0, GI_DYNAMIC));
    ExpectSceneTriangleRange(scene, 0, 0, 2, GI_STATIC);
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    ExpectSceneTriangleRange(scene, 0, 0, 2, GI_DYNAMIC);
    ExpectSceneTriangleRange(scene, 1, 2, 2, GI_STATIC);
    EXPECT_GT(scene.GetShadowCasters()[0].revision, casters[0].revision);
    EXPECT_EQ(scene.GetShadowCasters()[1].revision, casters[1].revision);
    EXPECT_EQ(ReadSceneTriangleRecord(device, scene.GetTriangleRecordBuffer(), readback), glm::uvec4(0, 0, 0, GI_DYNAMIC));
    casters = scene.GetShadowCasters();
    EXPECT_TRUE(scene.SetInstanceEnabled(0, false));
    ExpectSceneTriangleRange(scene, 0, 0, 2, GI_DYNAMIC);
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    ExpectSceneTriangleRange(scene, 0, 0, 2, 0);
    EXPECT_GT(scene.GetShadowCasters()[0].revision, casters[0].revision);
    EXPECT_EQ(scene.GetShadowCasters()[0].bounds, sg::AABB());
    EXPECT_EQ(scene.GetShadowCasters()[1].revision, casters[1].revision);
    EXPECT_EQ(ReadSceneTriangleRecord(device, scene.GetTriangleRecordBuffer(), readback), glm::uvec4(0, 0, 0, 0));
    EXPECT_EQ(scene.GetAABB(), sg::AABB(Vec3(-0.5f), Vec3(2.5f, 0.5f, 0.5f)));
    EXPECT_TRUE(scene.SetMaterialVariant(0));
    EXPECT_TRUE(scene.SetInstanceEnabled(0, true));
    ExpectSceneTriangleRange(scene, 0, 0, 2, 0);
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    ExpectSceneTriangleRange(scene, 0, 0, 2, GI_DYNAMIC);
    EXPECT_NE(scene.GetShadowCasters()[0].bounds, sg::AABB());
    EXPECT_EQ(ReadSceneTriangleRecord(device, scene.GetTriangleRecordBuffer(), readback), glm::uvec4(0, 0, 1, GI_DYNAMIC));
    EXPECT_TRUE(scene.SetMaterialVariant(-1));
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    EXPECT_EQ(ReadSceneTriangleRecord(device, scene.GetTriangleRecordBuffer(), readback), glm::uvec4(0, 0, 0, GI_DYNAMIC));

    // Authored visibility is observed by the animation path, independently of the explicit mask.
    source.GetAssetData().animations.emplace_back();
    EXPECT_TRUE(scene.SetAnimation(0));
    for (bool visible : {false, true})
    {
        casters      = scene.GetShadowCasters();
        node.visible = visible;
        EXPECT_TRUE(scene.AdvanceAnimation(1.0f / 60.0f));
        EXPECT_TRUE(scene.CommitGeometryUpdates());
        EXPECT_EQ(ReadSceneTriangleRecord(device, scene.GetTriangleRecordBuffer(), readback),
                  glm::uvec4(0, 0, 0, visible ? GI_DYNAMIC : 0));
        ExpectSceneTriangleRange(scene, 0, 0, 2, visible ? GI_DYNAMIC : 0);
        EXPECT_GT(scene.GetShadowCasters()[0].revision, casters[0].revision);
        EXPECT_EQ(scene.GetShadowCasters()[0].bounds == sg::AABB(), !visible);
    }

    // Exercise the real scene update path across ring wrap, including a sparse
    // UV/material edit that must reach each slot when that slot is next used.
    RHIBuffer* snapshots[5]{};
    RHIBuffer* sceneBuffers[] = {scene.GetVertexBuffer(), scene.GetNodesDataSSBO(), scene.GetUVBuffer(),
                                 scene.GetMaterialsDataSSBO(), scene.GetVertexBuffer()};
    for (uint32_t i = 0; i < 5; ++i)
    {
        snapshots[i] = Buffer(static_cast<uint32_t>(sceneBuffers[i]->GetRequiredSize()), RHIBufferAllocateType::eCPURead);
    }
    RHIBuffer*     vertexSlots[RenderFrameState::kMaxFramesInFlight]{};
    uint64_t       vertexGenerations[RenderFrameState::kMaxFramesInFlight]{};
    const uint32_t slots = device->GetFrameState().GetNumFramesInFlight();
    for (uint32_t frame = 0; frame < 4 * slots; ++frame)
    {
        RHIResourcePtr<RHIBuffer>       previous(scene.GetVertexBuffer());
        const uint64_t                  previousGeneration = scene.GetVertexGeneration();
        const HeapVector<asset::Vertex> previousVertices   = scene.GetVertices();
        device->NextFrame();
        const uint32_t slot = ToIndex(device->GetFrameState().GetFrameSlot());
        vertices[0].pos.x   = -0.9f + 0.01f * frame;
        if (frame == 1)
        {
            vertices[0].uv0 = Vec2(0.25f, 0.75f);
        }
        ASSERT_TRUE(scene.UpdateVertices(0, MakeVecView(vertices, 1)));
        ASSERT_TRUE(scene.SetInstanceTransform(0, glm::translate(Mat4(1), Vec3(0.02f * frame, 0, 0))));
        if (frame == 2)
        {
            material.baseColorFactor.r = 0.7f;
            ASSERT_TRUE(scene.UpdateMaterial(0, material));
        }
        ASSERT_TRUE(scene.CommitGeometryUpdates());
        EXPECT_TRUE(scene.HasVertexGeneration(previous.Get(), previousGeneration));
        if (frame >= slots)
        {
            EXPECT_EQ(scene.GetVertexBuffer(), vertexSlots[slot]);
            EXPECT_FALSE(scene.HasVertexGeneration(vertexSlots[slot], vertexGenerations[slot]));
        }
        vertexSlots[slot]       = scene.GetVertexBuffer();
        vertexGenerations[slot] = scene.GetVertexGeneration();
        RHIBuffer*  inputs[]    = {scene.GetVertexBuffer(), scene.GetNodesDataSSBO(), scene.GetUVBuffer(),
                                   scene.GetMaterialsDataSSBO(), previous.Get()};
        RenderGraph graph(device->GetRDGContext(), "ReadPersistentSceneBuffers");
        ASSERT_TRUE(graph.Begin());
        for (uint32_t i = 0; i < 5; ++i)
        {
            CaptureSceneBuffer(graph, inputs[i], snapshots[i]);
        }
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;
        device->WaitForPreviousFrames();
        const HeapVector<uint8_t> gpuVertices  = ReadStaticBuffer<uint8_t>(snapshots[0]);
        const HeapVector<uint8_t> gpuNodes     = ReadStaticBuffer<uint8_t>(snapshots[1]);
        const HeapVector<Vec2>    gpuUV        = ReadStaticBuffer<Vec2>(snapshots[2]);
        const HeapVector<uint8_t> gpuMaterials = ReadStaticBuffer<uint8_t>(snapshots[3]);
        const HeapVector<uint8_t> gpuPrevious  = ReadStaticBuffer<uint8_t>(snapshots[4]);
        EXPECT_TRUE(MatchesSceneVertices(gpuVertices, scene.GetVertices()));
        EXPECT_TRUE(MatchesSceneVertices(gpuPrevious, previousVertices));
        EXPECT_EQ(std::memcmp(gpuNodes.data(), &node.GetData(), sizeof(sg::NodeData)), 0);
        EXPECT_EQ(std::memcmp(gpuNodes.data() + sizeof(sg::NodeData), &sharedNode.GetData(), sizeof(sg::NodeData)), 0);
        EXPECT_EQ(Vec2(gpuUV[1]), vertices[0].uv0);
        EXPECT_EQ(std::memcmp(gpuMaterials.data(), scene.GetMaterialsData().data(),
                              scene.GetMaterialsData().size() * sizeof(sg::MaterialData)),
                  0);
    }

    // A rejected generation cannot publish staged masks/ranges or replace committed bounds.
    casters                                                                = scene.GetShadowCasters();
    const HeapVector<RenderScene::InstanceTriangleRange> ranges            = scene.GetInstanceTriangleRanges();
    RHIBuffer*                                           committedRecords  = scene.GetTriangleRecordBuffer();
    const uint64_t                                       committedRevision = scene.GetGeometryRevision();
    EXPECT_TRUE(scene.SetInstanceClass(0, GI_STATIC));
    EXPECT_TRUE(scene.SetInstanceEnabled(1, false));
    asset::Vertex overflow = scene.GetVertices()[0];
    overflow.pos.x         = std::numeric_limits<float>::max();
    EXPECT_TRUE(scene.UpdateVertices(0, MakeVecView(&overflow, 1)));
    EXPECT_FALSE(scene.CommitGeometryUpdates());
    EXPECT_EQ(scene.GetTriangleRecordBuffer(), committedRecords);
    EXPECT_EQ(scene.GetTriangleRecordCount(), 4u);
    EXPECT_EQ(scene.GetGeometryRevision(), committedRevision);
    for (uint32_t instance = 0; instance < 2; ++instance)
    {
        ExpectSceneTriangleRange(scene, instance, ranges[instance].firstTriangle, ranges[instance].triangleCount,
                                 ranges[instance].committedMask);
        EXPECT_EQ(scene.GetShadowCasters()[instance].revision, casters[instance].revision);
        EXPECT_EQ(scene.GetShadowCasters()[instance].bounds, casters[instance].bounds);
    }
    scene.Destroy();
    EXPECT_TRUE(scene.GetInstanceTriangleRanges().empty());
}

TEST_P(RasterComputeGPUTest, SceneTriangleRangesPreserveSubmeshOrderAndEmptyInstances)
{
    RegisterTriangleCheck(device);
    sg::Scene               source;
    sg::Node                triangleNode(0, "triangle primitives"), pointNode(1, "point"), emptyNode(2, "empty");
    sg::Mesh                triangleMesh("triangle primitives"), pointMesh("point"), emptyMesh("empty");
    UniquePtr<sg::Material> material    = MakeUnique<sg::Material>("transparent coverage");
    material->index                     = 0;
    material->data.surfaceProperties.y  = static_cast<float>(sg::AlphaMode::Blend);
    material->data.baseColorFactor.a    = 0.0f;
    const uint32_t         starts[]     = {0, 3, 5, 8};
    const uint32_t         counts[]     = {3, 2, 3, 1};
    const sg::MeshTopology topologies[] = {sg::MeshTopology::Triangles, sg::MeshTopology::Lines, sg::MeshTopology::Triangles,
                                           sg::MeshTopology::Points};
    for (uint32_t index = 0; index < 4; ++index)
    {
        UniquePtr<sg::SubMesh> primitive = MakeUnique<sg::SubMesh>("primitive", starts[index], counts[index], 3);
        primitive->topology              = topologies[index];
        primitive->SetMaterial(0, material.Get());
        (index < 3 ? triangleMesh : pointMesh).AddSubMesh(primitive.Get());
        source.AddComponent(std::move(primitive));
    }
    source.AddComponent(std::move(material));
    sg::Node* nodes[]  = {&triangleNode, &pointNode, &emptyNode};
    sg::Mesh* meshes[] = {&triangleMesh, &pointMesh, &emptyMesh};
    for (uint32_t instance = 0; instance < 3; ++instance)
    {
        meshes[instance]->SetAABB(Vec3(-1), Vec3(1));
        nodes[instance]->AddComponent(meshes[instance]);
        nodes[instance]->SetData(instance, Mat4(1));
        source.AddRenderableNode(nodes[instance]);
    }
    source.GetAABB() = sg::AABB(Vec3(-1), Vec3(1));
    asset::Vertex vertices[3]{};
    vertices[0].pos          = Vec4(-1, -1, 0, 1);
    vertices[1].pos          = Vec4(1, -1, 0, 1);
    vertices[2].pos          = Vec4(0, 1, 0, 1);
    const uint32_t indices[] = {0, 1, 2, 0, 1, 2, 1, 0, 2};
    SceneData      data{};
    data.pScene      = &source;
    data.pVertices   = vertices;
    data.pIndices    = indices;
    data.numVertices = 3;
    data.numIndices          = 9;
    data.deferTriangleRecords = true;
    RenderScene scene(device, data);
    EXPECT_TRUE(scene.GetInstanceTriangleRanges().empty());
    scene.LoadSceneMaterials();
    scene.PrepareBuffers();
    ASSERT_EQ(scene.GetInstanceTriangleRanges().size(), 3u);
    EXPECT_EQ(scene.GetTriangleRecordCount(), 2u);
    ExpectSceneTriangleRange(scene, 0, 0, 2, GI_STATIC);
    ExpectSceneTriangleRange(scene, 1, 2, 0, GI_STATIC);
    ExpectSceneTriangleRange(scene, 2, 2, 0, GI_STATIC);
    const HeapVector<glm::uvec4> records = scene.BuildTriangleRecords();
    ASSERT_EQ(records.size(), 2u);
    EXPECT_EQ(records[0], glm::uvec4(0, 0, 0, GI_STATIC));
    EXPECT_EQ(records[1], glm::uvec4(5, 0, 0, GI_STATIC));
    EXPECT_EQ(scene.GetTriangleRecordBuffer(), nullptr);
    ASSERT_TRUE(scene.PrepareTriangleRecords());
    RHIBuffer* readback = Buffer(sizeof(glm::uvec4), RHIBufferAllocateType::eCPURead);
    EXPECT_EQ(ReadSceneTriangleRecord(device, scene.GetTriangleRecordBuffer(), readback), records[0]);
    EXPECT_TRUE(scene.SetInstanceEnabled(1, false));
    ExpectSceneTriangleRange(scene, 1, 2, 0, GI_STATIC);
    EXPECT_TRUE(scene.CommitGeometryUpdates());
    ExpectSceneTriangleRange(scene, 1, 2, 0, 0);
    EXPECT_EQ(scene.GetTriangleRecordBuffer(), nullptr);
    ASSERT_TRUE(scene.SetInstanceEnabled(0, false));
    ASSERT_TRUE(scene.CommitGeometryUpdates());
    ASSERT_TRUE(scene.PrepareTriangleRecords());
    EXPECT_EQ(ReadSceneTriangleRecord(device, scene.GetTriangleRecordBuffer(), readback), glm::uvec4(0, 0, 0, 0));
    scene.Destroy();

    sg::Scene emptySource;
    sg::Node  onlyEmptyNode(0, "empty scene geometry");
    sg::Mesh  onlyEmptyMesh("empty scene geometry");
    onlyEmptyMesh.SetAABB(Vec3(-1), Vec3(1));
    onlyEmptyNode.AddComponent(&onlyEmptyMesh);
    onlyEmptyNode.SetData(0, Mat4(1));
    emptySource.AddRenderableNode(&onlyEmptyNode);
    SceneData emptyData{};
    emptyData.pScene = &emptySource;
    RenderScene emptyScene(device, emptyData);
    emptyScene.LoadSceneMaterials();
    emptyScene.PrepareBuffers();
    ASSERT_EQ(emptyScene.GetInstanceTriangleRanges().size(), 1u);
    ExpectSceneTriangleRange(emptyScene, 0, 0, 0, GI_STATIC);
    EXPECT_EQ(emptyScene.GetTriangleRecordCount(), 0u);
    EXPECT_EQ(emptyScene.GetTriangleRecordBuffer(), nullptr);
    EXPECT_TRUE(emptyScene.SetInstanceEnabled(0, false));
    EXPECT_TRUE(emptyScene.CommitGeometryUpdates());
    ExpectSceneTriangleRange(emptyScene, 0, 0, 0, 0);
    emptyScene.Destroy();
}

TEST_P(RasterComputeGPUTest, BakedFbxMorphAndSkinPosesReachGpuGeometry)
{
    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    const std::string path =
        (std::filesystem::path(__FILE__).parent_path() / "Assets/FBX/combined_morph_skin.zenasset").string();
    asset::SceneLoadResult loaded = asset::LoadScene(path);
    ASSERT_TRUE(loaded.scene) << loaded.error;
    SceneData data{};
    data.pScene      = loaded.scene->scene.Get();
    data.pVertices   = loaded.scene->vertices.data();
    data.pIndices    = loaded.scene->indices.data();
    data.numVertices = static_cast<uint32_t>(loaded.scene->vertices.size());
    data.numIndices  = static_cast<uint32_t>(loaded.scene->indices.size());
    RenderScene scene(device, data);
    ASSERT_TRUE(scene.Init());
    ASSERT_TRUE(scene.SetAnimation(0, false));
    RHIBuffer* readback =
        Buffer(static_cast<uint32_t>(scene.GetVertexBuffer()->GetRequiredSize()), RHIBufferAllocateType::eCPURead);
    const HeapVector<asset::Vertex> initial = scene.GetVertices();
    for (float step : {0.0f, 0.23f, 0.27f})
    {
        const HeapVector<RenderScene::ShadowCaster> casters = scene.GetShadowCasters();
        ASSERT_TRUE(scene.AdvanceAnimation(step));
        ASSERT_TRUE(scene.CommitGeometryUpdates());
        RenderGraph graph(device->GetRDGContext(), "ReadBakedFbxPose");
        ASSERT_TRUE(graph.Begin());
        CaptureSceneBuffer(graph, scene.GetVertexBuffer(), readback);
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;
        device->FlushRHIThread();
        device->WaitForIdle();
        const HeapVector<uint8_t> gpu = ReadStaticBuffer<uint8_t>(readback);
        EXPECT_TRUE(MatchesSceneVertices(gpu, scene.GetVertices()));
        if (step > 0)
        {
            EXPECT_FALSE(MatchesSceneVertices(gpu, initial));
            bool casterChanged = false;
            for (size_t instance = 0; instance < casters.size(); ++instance)
            {
                const RenderScene::ShadowCaster& updated  = scene.GetShadowCasters()[instance];
                casterChanged                            |= updated.revision != casters[instance].revision
                                                         && updated.rayVisibilityRevision != casters[instance].rayVisibilityRevision;
            }
            EXPECT_TRUE(casterChanged);
        }
        EXPECT_GT(scene.GetTriangleRecordCount(), 0u);
        device->NextFrame();
    }
    scene.Destroy();
}

class SyntheticIndexedMipSource final : public asset::ImagePayloadSource
{
public:
    std::atomic<bool> rejectReads{false};
    SyntheticIndexedMipSource(uint32_t width, uint32_t height, uint32_t levels) : m_width(width), m_height(height)
    {
        m_mips.resize(levels);
        for (uint32_t level = 0; level < levels; ++level)
        {
            const uint32_t mipWidth  = std::max(1u, width >> level);
            const uint32_t mipHeight = std::max(1u, height >> level);
            m_mips[level] =
                HeapVector<uint8_t>(static_cast<size_t>(mipWidth) * mipHeight * 4u, static_cast<uint8_t>(32u + level * 32u));
            m_totalBytes += m_mips[level].size();
        }
    }

    bool Read(SharedPtr<const asset::ImagePixels, MultiThreadCounter>& pixels, std::string& error) const override
    {
        const asset::ImageReadResult result = ReadLevels({0u, static_cast<uint32_t>(m_mips.size()), UINT64_MAX});
        pixels                              = result.pixels;
        error                               = result.error;
        return static_cast<bool>(pixels);
    }

    bool GetCost(asset::ImagePayloadCost& cost) const override
    {
        cost.storedBytes    = m_totalBytes;
        cost.canonicalBytes = m_totalBytes;
        cost.indexed        = true;
        return true;
    }

    asset::ImageReadResult ReadLevels(const asset::ImageReadRequest& request) const override
    {
        asset::ImageReadResult result{};
        const uint32_t         count = request.levelCount == 0u ? static_cast<uint32_t>(m_mips.size()) : request.levelCount;
        if (rejectReads.load())
        {
            result.error = "Injected range read failure";
        }
        else if (request.firstLevel < m_mips.size() && count > 0u && count <= m_mips.size() - request.firstLevel)
        {
            SharedPtr<asset::ImagePixels, MultiThreadCounter> out = MakeShared<asset::ImagePixels, MultiThreadCounter>();
            out->width                                            = std::max(1u, m_width >> request.firstLevel);
            out->height                                           = std::max(1u, m_height >> request.firstLevel);
            out->format                                           = asset::Format::R8G8B8A8_UNORM;
            out->arrayLayers                                      = 1u;
            out->mips.reserve(count);
            for (uint32_t index = 0; index < count; ++index)
            {
                const HeapVector<uint8_t>& levelBytes = m_mips[request.firstLevel + index];
                out->mips.push_back(levelBytes);
                result.storedBytesRead += levelBytes.size();
                result.decodedBytes    += levelBytes.size();
            }
            result.pixels = std::move(out);
        }
        else
        {
            result.error = "Invalid requested mip range";
        }
        return result;
    }

private:
    uint32_t                        m_width{0};
    uint32_t                        m_height{0};
    uint64_t                        m_totalBytes{0};
    HeapVector<HeapVector<uint8_t>> m_mips;
};

struct IndexedTextureFixture
{
    static constexpr uint32_t                                totalLevels = 5u;
    sg::Scene                                                source;
    SharedPtr<SyntheticIndexedMipSource, MultiThreadCounter> payloadSource =
        MakeShared<SyntheticIndexedMipSource, MultiThreadCounter>(16u, 16u, totalLevels);
    uint32_t aliasA{0};
    uint32_t aliasB{0};

    explicit IndexedTextureFixture(bool independent = false)
    {
        source.LoadDefaultTextures(0);
        const sg::Scene::DefaultTextures defaults = source.GetDefaultTextures();
        for (sg::Texture* texture :
             {defaults.pBaseColor, defaults.pMetallicRoughness, defaults.pNormal, defaults.pEmissive, defaults.pOcclusion})
        {
            source.AddComponent(UniquePtr<sg::Texture>(texture));
        }
        aliasA = static_cast<uint32_t>(source.GetComponents<sg::Texture>().size());
        aliasB = aliasA + 1u;
        SharedPtr<asset::ImagePixels, MultiThreadCounter> descriptor = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        descriptor->width                                            = 16u;
        descriptor->height                                           = 16u;
        descriptor->format                                           = asset::Format::R8G8B8A8_UNORM;
        descriptor->arrayLayers                                      = 1u;
        descriptor->mips.resize(totalLevels);
        descriptor->payloadSource = payloadSource;

        for (uint32_t index : {aliasA, aliasB})
        {
            UniquePtr<sg::Texture> tex = MakeUnique<sg::Texture>(index == aliasA ? "indexed_alias_a" : "indexed_alias_b");
            tex->index                 = index;
            tex->width                 = 16u;
            tex->height                = 16u;
            // The city stores linear RGBA bytes with a single sRGB sampling interpretation.
            tex->format = asset::Format::R8G8B8A8_SRGB;
            if (independent && index == aliasB)
            {
                descriptor                = MakeShared<asset::ImagePixels, MultiThreadCounter>(*descriptor);
                descriptor->payloadSource = MakeShared<SyntheticIndexedMipSource, MultiThreadCounter>(16u, 16u, totalLevels);
            }
            tex->pixels = descriptor;
            source.AddComponent(std::move(tex));
        }

        UniquePtr<sg::Material> material = MakeUnique<sg::Material>("versioned_material");
        material->data.bcTexIndex        = static_cast<int32_t>(aliasA);
        material->data.emissiveTexIndex  = static_cast<int32_t>(aliasB);
        source.AddComponent(std::move(material));
    }
};

TEST_P(RasterComputeGPUTest, RenderSceneTextureVersionsTransitionAliasesAndRetireAfterSnapshotRelease)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());

    IndexedTextureFixture                                           input;
    const uint32_t                                                  aliasA        = input.aliasA;
    const uint32_t                                                  aliasB        = input.aliasB;
    const uint32_t                                                  totalLevels   = IndexedTextureFixture::totalLevels;
    const SharedPtr<SyntheticIndexedMipSource, MultiThreadCounter>& payloadSource = input.payloadSource;
    SceneData                                                       data{};
    data.pScene = &input.source;
    RenderScene scene(device, data);
    scene.LoadSceneMaterials();
    scene.LoadSceneTextures({}, 2u);
    scene.PrepareBuffers();

    ASSERT_EQ(scene.GetSceneTextureViews().size(), static_cast<size_t>(aliasA + 2u));
    RHITextureView* const initialView = scene.GetSceneTextureViews()[aliasA];
    ASSERT_NE(initialView, nullptr);
    ASSERT_EQ(scene.GetSceneTextureViews()[aliasB], initialView);
    EXPECT_EQ(initialView->GetSubResourceRange().levelCount, totalLevels - 2u);

    ASSERT_TRUE(scene.ActivateTextureVersions());
    EXPECT_FALSE(scene.ActivateTextureVersions());

    SceneTextureSlots initialSlots = scene.GetSceneTextureSlots();
    ASSERT_TRUE(static_cast<bool>(initialSlots));
    ASSERT_EQ(initialSlots->size(), scene.GetSceneTextureViews().size());
    for (uint32_t index = 0; index < initialSlots->size(); ++index)
    {
        EXPECT_EQ((*initialSlots)[index], index);
    }

    // Manual PublishTextureBindings is rejected once texture version ownership is active.
    EXPECT_FALSE(scene.PublishTextureBindings(scene.GetSceneTextureViews(), initialSlots));

    const RHIBindlessHandle oldHandleA = device->GetRHI().RegisterBindlessResource(initialView, (*initialSlots)[aliasA]);
    const RHIBindlessHandle oldHandleB = device->GetRHI().RegisterBindlessResource(initialView, (*initialSlots)[aliasB]);
    ASSERT_TRUE(device->GetRHI().IsBindlessResourceRegistered(oldHandleA));
    ASSERT_TRUE(device->GetRHI().IsBindlessResourceRegistered(oldHandleB));

    // Rejected requests preserve the original slot table and views.
    const MaterialMipTransitionResult rejectedMissing = scene.TransitionTextureMips(aliasA, 0u);
    EXPECT_NE(rejectedMissing.status, MaterialMipTransitionStatus::eSucceeded);
    EXPECT_EQ(rejectedMissing.view, nullptr);
    EXPECT_EQ(scene.GetSceneTextureSlots().Get(), initialSlots.Get());
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasA], initialView);
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasB], initialView);

    const MaterialMipTransitionResult rejectedDefault = scene.TransitionTextureMips(0u, 0u);
    EXPECT_NE(rejectedDefault.status, MaterialMipTransitionStatus::eSucceeded);
    EXPECT_EQ(scene.GetSceneTextureSlots().Get(), initialSlots.Get());

    // Promote from firstLevel=2 to firstLevel=0 supplying only the two missing top levels.
    const asset::ImageReadResult missingLevels = payloadSource->ReadLevels({0u, 2u, UINT64_MAX});
    ASSERT_TRUE(static_cast<bool>(missingLevels.pixels)) << missingLevels.error;

    const MaterialMipTransitionResult promoted = scene.TransitionTextureMips(aliasA, 0u, missingLevels.pixels);
    ASSERT_EQ(promoted.status, MaterialMipTransitionStatus::eSucceeded) << promoted.reason;
    ASSERT_NE(promoted.view, nullptr);
    EXPECT_NE(promoted.view, initialView);
    EXPECT_EQ(promoted.copiedLevelCount, 3u);
    EXPECT_GT(promoted.uploadedBytes, 0u);
    EXPECT_EQ(promoted.view->GetSubResourceRange().levelCount, totalLevels);

    // Both aliases switch together to the new view with fresh distinct physical slots; defaults stay unchanged.
    SceneTextureSlots promotedSlots = scene.GetSceneTextureSlots();
    ASSERT_TRUE(static_cast<bool>(promotedSlots));
    EXPECT_NE(promotedSlots.Get(), initialSlots.Get());
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasA], promoted.view);
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasB], promoted.view);
    for (uint32_t index = 0; index < aliasA; ++index)
    {
        EXPECT_EQ((*promotedSlots)[index], index);
    }
    EXPECT_NE((*promotedSlots)[aliasA], (*initialSlots)[aliasA]);
    EXPECT_NE((*promotedSlots)[aliasB], (*initialSlots)[aliasB]);
    EXPECT_NE((*promotedSlots)[aliasA], (*promotedSlots)[aliasB]);

    // At most one successful publication per device frame.
    const MaterialMipTransitionResult sameFrame = scene.TransitionTextureMips(aliasB, 3u);
    EXPECT_EQ(sameFrame.status, MaterialMipTransitionStatus::eInvalidRequest);
    EXPECT_EQ(scene.GetSceneTextureSlots().Get(), promotedSlots.Get());

    // Old handles stay registered while the old snapshot is pinned, then retire once released and collected.
    scene.CollectTextureVersions();
    EXPECT_TRUE(device->GetRHI().IsBindlessResourceRegistered(oldHandleA));
    EXPECT_TRUE(device->GetRHI().IsBindlessResourceRegistered(oldHandleB));

    initialSlots.Reset();
    scene.CollectTextureVersions();
    EXPECT_FALSE(device->GetRHI().IsBindlessResourceRegistered(oldHandleA));
    EXPECT_FALSE(device->GetRHI().IsBindlessResourceRegistered(oldHandleB));

    const RHIBindlessHandle promotedHandleA =
        device->GetRHI().RegisterBindlessResource(promoted.view, (*promotedSlots)[aliasA]);
    const RHIBindlessHandle promotedHandleB =
        device->GetRHI().RegisterBindlessResource(promoted.view, (*promotedSlots)[aliasB]);
    ASSERT_TRUE(device->GetRHI().IsBindlessResourceRegistered(promotedHandleA));
    ASSERT_TRUE(device->GetRHI().IsBindlessResourceRegistered(promotedHandleB));

    // Advance frame and demote to firstLevel=3 via the second alias.
    device->NextFrame();
    const MaterialMipTransitionResult demoted = scene.TransitionTextureMips(aliasB, 3u);
    ASSERT_EQ(demoted.status, MaterialMipTransitionStatus::eSucceeded) << demoted.reason;
    ASSERT_NE(demoted.view, nullptr);
    EXPECT_NE(demoted.view, promoted.view);
    EXPECT_EQ(demoted.copiedLevelCount, 2u);
    EXPECT_EQ(demoted.uploadedBytes, 0u);
    EXPECT_EQ(demoted.view->GetSubResourceRange().levelCount, totalLevels - 3u);

    const SceneTextureSlots demotedSlots = scene.GetSceneTextureSlots();
    ASSERT_TRUE(static_cast<bool>(demotedSlots));
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasA], demoted.view);
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasB], demoted.view);
    for (uint32_t index = 0; index < aliasA; ++index)
    {
        EXPECT_EQ((*demotedSlots)[index], index);
    }
    EXPECT_NE((*demotedSlots)[aliasA], (*promotedSlots)[aliasA]);
    EXPECT_NE((*demotedSlots)[aliasB], (*promotedSlots)[aliasB]);
    EXPECT_NE((*demotedSlots)[aliasA], (*demotedSlots)[aliasB]);

    scene.CollectTextureVersions();
    EXPECT_TRUE(device->GetRHI().IsBindlessResourceRegistered(promotedHandleA));
    EXPECT_TRUE(device->GetRHI().IsBindlessResourceRegistered(promotedHandleB));

    promotedSlots.Reset();
    scene.CollectTextureVersions();
    EXPECT_FALSE(device->GetRHI().IsBindlessResourceRegistered(promotedHandleA));
    EXPECT_FALSE(device->GetRHI().IsBindlessResourceRegistered(promotedHandleB));

    // Leave one free slot for two aliases. A partial registration must roll back
    // without changing the live material SSBO or leaking the first fresh slot.
    device->NextFrame();
    device->WaitForPreviousFrames();
    const uint32_t capacity = device->GetGPUInfo().bindlessHeapCapacities.Get(RHIBindlessHeapType::eTexture2D);
    ASSERT_GT(capacity, demotedSlots->size() + 1);
    for (size_t used = demotedSlots->size(); used + 1 < capacity; ++used)
    {
        ASSERT_TRUE(device->GetRHI().RegisterBindlessResource(demoted.view, kInvalidBindlessSlotIndex).IsValid());
    }
    const asset::ImageReadResult finer = payloadSource->ReadLevels({0u, 3u, UINT64_MAX});
    ASSERT_TRUE(finer.pixels);
    RHIBuffer*                        materialBuffer = scene.GetMaterialsDataSSBO();
    const MaterialMipTransitionResult refused        = scene.TransitionTextureMips(aliasA, 0u, finer.pixels);
    EXPECT_EQ(refused.status, MaterialMipTransitionStatus::eAllocationFailed) << refused.reason;
    EXPECT_EQ(refused.view, nullptr);
    EXPECT_EQ(scene.GetSceneTextureSlots().Get(), demotedSlots.Get());
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasA], demoted.view);
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasB], demoted.view);
    EXPECT_EQ(scene.GetMaterialsDataSSBO(), materialBuffer);
    device->WaitForPreviousFrames();
    EXPECT_TRUE(device->GetRHI().RegisterBindlessResource(demoted.view, kInvalidBindlessSlotIndex).IsValid());

    // A scene switch can reset the heap before the old owner tears down.
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    const RHIBindlessHandle rebound = device->GetRHI().RegisterBindlessResource(demoted.view, (*demotedSlots)[aliasA]);
    ASSERT_TRUE(rebound.IsValid());
    scene.Destroy();
    EXPECT_TRUE(device->GetRHI().IsBindlessResourceRegistered(rebound));
    EXPECT_TRUE(device->GetRHI().UnregisterBindlessResource(rebound));
    EXPECT_FALSE(static_cast<bool>(scene.GetSceneTextureSlots()));
}

TEST_P(RasterComputeGPUTest, RenderSceneTextureVersionsStreamingFallbackReusesPinnedCoarseImage)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());

    IndexedTextureFixture                                           input;
    const uint32_t                                                  aliasA        = input.aliasA;
    const uint32_t                                                  aliasB        = input.aliasB;
    const uint32_t                                                  totalLevels   = IndexedTextureFixture::totalLevels;
    const SharedPtr<SyntheticIndexedMipSource, MultiThreadCounter>& payloadSource = input.payloadSource;
    SceneData                                                       data{};
    data.pScene = &input.source;
    RenderScene scene(device, data);
    scene.LoadSceneMaterials();
    scene.LoadSceneTextures({}, 2u, true);
    scene.PrepareBuffers();

    // One representative logical index is exposed for both aliases of the shared streamed image.
    ASSERT_EQ(scene.GetStreamableTextureIndices().size(), 1u);
    EXPECT_EQ(scene.GetStreamableTextureIndices()[0], aliasA);

    RHITextureView* const initialView = scene.GetSceneTextureViews()[aliasA];
    ASSERT_NE(initialView, nullptr);
    ASSERT_EQ(scene.GetSceneTextureViews()[aliasB], initialView);
    EXPECT_EQ(initialView->GetSubResourceRange().levelCount, totalLevels - 2u);
    const uint64_t fallbackStableId = initialView->GetTexture()->GetStableId();

    ASSERT_TRUE(scene.ActivateTextureVersions());
    SceneTextureSlots initialSlots = scene.GetSceneTextureSlots();
    ASSERT_TRUE(static_cast<bool>(initialSlots));

    const RHIBindlessHandle oldHandleA = device->GetRHI().RegisterBindlessResource(initialView, (*initialSlots)[aliasA]);
    const RHIBindlessHandle oldHandleB = device->GetRHI().RegisterBindlessResource(initialView, (*initialSlots)[aliasB]);
    ASSERT_TRUE(device->GetRHI().IsBindlessResourceRegistered(oldHandleA));
    ASSERT_TRUE(device->GetRHI().IsBindlessResourceRegistered(oldHandleB));

    // Reject non-streamable defaults, underflow (coarser than fallback), and malformed fallback target.
    EXPECT_EQ(scene.TransitionTextureMips(0u, 0u).status, MaterialMipTransitionStatus::eInvalidRequest);
    EXPECT_EQ(scene.TransitionTextureMips(aliasA, 3u).status, MaterialMipTransitionStatus::eInvalidRequest);
    EXPECT_EQ(scene.TransitionTextureMips(aliasA, 2u).status, MaterialMipTransitionStatus::eInvalidRequest);

    // Promote from firstLevel=2 to firstLevel=0, then reject repeated publication in the same frame.
    const asset::ImageReadResult missingLevels = payloadSource->ReadLevels({0u, 2u, UINT64_MAX});
    ASSERT_TRUE(static_cast<bool>(missingLevels.pixels)) << missingLevels.error;

    const MaterialMipTransitionResult oversize = scene.TransitionTextureMips(aliasA, 0u, missingLevels.pixels, 1u);
    EXPECT_EQ(oversize.status, MaterialMipTransitionStatus::eAllocationFailed);
    EXPECT_EQ(scene.GetSceneTextureSlots().Get(), initialSlots.Get());
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasA], initialView);
    const MaterialMipTransitionResult promoted = scene.TransitionTextureMips(aliasA, 0u, missingLevels.pixels);
    ASSERT_EQ(promoted.status, MaterialMipTransitionStatus::eSucceeded) << promoted.reason;
    ASSERT_NE(promoted.view, nullptr);
    EXPECT_FALSE(promoted.reusedFallback);
    EXPECT_NE(promoted.view, initialView);
    EXPECT_NE(promoted.view->GetTexture()->GetStableId(), fallbackStableId);
    EXPECT_EQ(promoted.copiedLevelCount, 3u);
    EXPECT_GT(promoted.uploadedBytes, 0u);
    EXPECT_EQ(promoted.view->GetSubResourceRange().levelCount, totalLevels);

    SceneTextureSlots promotedSlots = scene.GetSceneTextureSlots();
    ASSERT_TRUE(static_cast<bool>(promotedSlots));
    EXPECT_EQ(scene.TransitionTextureMips(aliasB, 2u).status, MaterialMipTransitionStatus::eInvalidRequest);

    // Retire the initial coarse handles while the pinned fallback image stays owned by TextureManager.
    initialSlots.Reset();
    scene.CollectTextureVersions();
    EXPECT_FALSE(device->GetRHI().IsBindlessResourceRegistered(oldHandleA));
    EXPECT_FALSE(device->GetRHI().IsBindlessResourceRegistered(oldHandleB));

    // Advance frame; reject underflow and fallback with missing levels, then restore the pinned fallback.
    device->NextFrame();
    EXPECT_EQ(scene.TransitionTextureMips(aliasB, 3u).status, MaterialMipTransitionStatus::eInvalidRequest);
    EXPECT_EQ(scene.TransitionTextureMips(aliasB, 2u, missingLevels.pixels).status,
              MaterialMipTransitionStatus::eInvalidRequest);

    const MaterialMipTransitionResult fallback = scene.TransitionTextureMips(aliasB, 2u);
    ASSERT_EQ(fallback.status, MaterialMipTransitionStatus::eSucceeded) << fallback.reason;
    EXPECT_TRUE(fallback.reusedFallback);
    EXPECT_EQ(fallback.view, initialView);
    EXPECT_EQ(fallback.view->GetTexture()->GetStableId(), fallbackStableId);
    EXPECT_EQ(fallback.copiedLevelCount, 0u);
    EXPECT_EQ(fallback.uploadedBytes, 0u);
    EXPECT_EQ(fallback.allocationBytes, 0u);

    SceneTextureSlots fallbackSlots = scene.GetSceneTextureSlots();
    ASSERT_TRUE(static_cast<bool>(fallbackSlots));
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasA], initialView);
    EXPECT_EQ(scene.GetSceneTextureViews()[aliasB], initialView);
    EXPECT_NE((*fallbackSlots)[aliasA], (*promotedSlots)[aliasA]);
    EXPECT_NE((*fallbackSlots)[aliasB], (*promotedSlots)[aliasB]);
    EXPECT_NE((*fallbackSlots)[aliasA], (*fallbackSlots)[aliasB]);

    const RHIBindlessHandle fallbackHandleA = device->GetRHI().RegisterBindlessResource(initialView, (*fallbackSlots)[aliasA]);
    const RHIBindlessHandle fallbackHandleB = device->GetRHI().RegisterBindlessResource(initialView, (*fallbackSlots)[aliasB]);
    EXPECT_TRUE(device->GetRHI().IsBindlessResourceRegistered(fallbackHandleA));
    EXPECT_TRUE(device->GetRHI().IsBindlessResourceRegistered(fallbackHandleB));

    promotedSlots.Reset();
    scene.CollectTextureVersions();

    // Re-promote from the restored fallback image on the next frame.
    device->NextFrame();
    const MaterialMipTransitionResult repromoted = scene.TransitionTextureMips(aliasA, 0u, missingLevels.pixels);
    ASSERT_EQ(repromoted.status, MaterialMipTransitionStatus::eSucceeded) << repromoted.reason;
    ASSERT_NE(repromoted.view, nullptr);
    EXPECT_FALSE(repromoted.reusedFallback);
    EXPECT_NE(repromoted.view, initialView);
    EXPECT_EQ(repromoted.copiedLevelCount, 3u);
    EXPECT_GT(repromoted.uploadedBytes, 0u);
    EXPECT_EQ(repromoted.view->GetSubResourceRange().levelCount, totalLevels);

    fallbackSlots.Reset();
    scene.Destroy();
    EXPECT_TRUE(scene.GetStreamableTextureIndices().empty());
    EXPECT_FALSE(static_cast<bool>(scene.GetSceneTextureSlots()));
}

TEST_P(RasterComputeGPUTest, TextureStreamingBatchesIndependentImagesWithinUploadLimit)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    IndexedTextureFixture input(true);
    SceneData             data{};
    data.pScene = &input.source;
    RenderScene scene(device, data);
    scene.LoadSceneMaterials();
    scene.LoadSceneTextures({}, 2u, true);
    scene.PrepareBuffers();
    ASSERT_TRUE(scene.ActivateTextureVersions());
    ASSERT_EQ(scene.GetStreamableTextureIndices().size(), 2u);
    RHITextureView* const first  = scene.GetSceneTextureViews()[input.aliasA];
    RHITextureView* const second = scene.GetSceneTextureViews()[input.aliasB];
    ASSERT_NE(first, second);
    const asset::ImageReadResult levels = input.payloadSource->ReadLevels({0u, 2u, UINT64_MAX});
    ASSERT_TRUE(levels.pixels);
    {
        const SceneTextureSlots       original = scene.GetSceneTextureSlots();
        std::array<SceneMipChange, 4> changes{};
        changes[0] = {input.aliasA, 0u, levels.pixels, 1u, {}};
        changes[1] = {input.aliasB, 0u, levels.pixels};
        changes[2] = {input.aliasB, 0u, levels.pixels};
        changes[3] = {input.aliasA, 0u, levels.pixels};
        scene.TransitionTextureMips(changes);
        EXPECT_EQ(changes[0].result.status, MaterialMipTransitionStatus::eAllocationFailed);
        EXPECT_EQ(changes[2].result.status, MaterialMipTransitionStatus::eInvalidRequest);
        ASSERT_EQ(changes[1].result.status, MaterialMipTransitionStatus::eSucceeded) << changes[1].result.reason;
        ASSERT_EQ(changes[3].result.status, MaterialMipTransitionStatus::eSucceeded) << changes[3].result.reason;
        EXPECT_EQ(scene.GetSceneTextureViews()[input.aliasA], changes[3].result.view);
        EXPECT_EQ(scene.GetSceneTextureViews()[input.aliasB], changes[1].result.view);
        const SceneTextureSlots updated = scene.GetSceneTextureSlots();
        for (uint32_t index : {input.aliasA, input.aliasB})
        {
            EXPECT_NE((*updated)[index], (*original)[index]);
        }
        device->NextFrame();
        std::array<SceneMipChange, 2> restore{};
        restore[0] = {input.aliasA, 2u};
        restore[1] = {input.aliasB, 2u};
        scene.TransitionTextureMips(restore);
        EXPECT_EQ(scene.GetSceneTextureViews()[input.aliasA], first);
        EXPECT_EQ(scene.GetSceneTextureViews()[input.aliasB], second);
    }
    device->NextFrame();
    scene.CollectTextureVersions();
    {
        TextureStreaming                   streaming(*device, scene, input.source, 1280u);
        const TextureStreamingStats&       stats = streaming.GetStats();
        const HeapVector<TextureMipDemand> demand(2, TextureMipDemand{0, true, 1.0f});
        streaming.Tick(demand);
        ASSERT_EQ(stats.pendingReadJobs, 2u);
        for (uint32_t attempt = 0; attempt < 64 && stats.missingVisibleImages; ++attempt)
        {
            const uint64_t uploaded = stats.cumulativeUploadedBytes;
            device->NextFrame();
            streaming.Tick(demand);
            EXPECT_LE(stats.cumulativeUploadedBytes - uploaded, 1280u);
        }
        EXPECT_EQ(stats.promotions, 2u);
        EXPECT_EQ(stats.cumulativeUploadedBytes, 2560u);
        EXPECT_EQ(stats.failures, 0u);
    }
    scene.Destroy();
}

TEST_P(RasterComputeGPUTest, TextureStreamingSplitsReadsCancelsStaleWorkAndEvictsUnderPressure)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    IndexedTextureFixture input;
    SceneData             data{};
    data.pScene = &input.source;
    RenderScene scene(device, data);
    scene.LoadSceneMaterials();
    scene.LoadSceneTextures({}, 2u, true);
    scene.PrepareBuffers();
    ASSERT_TRUE(scene.ActivateTextureVersions());
    RHITextureView* const initial = scene.GetSceneTextureViews()[input.aliasA];
    {
        // Exactly one top level fits. The intermediate promotion remains useful
        // while the camera continues to ask for the finest level.
        TextureStreaming                               streaming(*device, scene, input.source, 1024);
        const TextureStreamingStats&                   stats  = streaming.GetStats();
        const HeapVector<TextureStreamingImageStatus>& states = streaming.GetImageStatuses();
        ASSERT_EQ(states.size(), 1u);
        HeapVector<TextureMipDemand> demand(1);
        demand[0] = {0, true, 0.5f};
        streaming.Tick(demand);
        streaming.Tick(demand);
        ASSERT_EQ(stats.pendingReadJobs, 1u);
        EXPECT_GT(stats.reservedBytes, 0u);
        demand[0] = {};
        for (uint32_t attempt = 0; attempt < 64 && stats.pendingReadJobs; ++attempt)
        {
            device->NextFrame();
            streaming.Tick(demand);
        }
        ASSERT_EQ(stats.cancellations, 1u);
        EXPECT_EQ(stats.staleCompletions, 1u);
        EXPECT_EQ(stats.reservedBytes, 0u);
        EXPECT_EQ(stats.promotions, 0u);
        EXPECT_EQ(scene.GetSceneTextureViews()[input.aliasA], initial);
        const uint64_t start = stats.cumulativeDecodedBytes;
        demand[0]            = {0, true, 0.5f};
        for (uint32_t cycle = 0; cycle < 2; ++cycle)
        {
            streaming.SetPoolBytes(4ull << 30);
            for (uint32_t attempt = 0; attempt < 64 && states[0].residentFirstLevel; ++attempt)
            {
                device->NextFrame();
                streaming.Tick(demand);
                ASSERT_LE(stats.pendingReadJobs, 1u);
                ASSERT_EQ(stats.failures, 0u);
            }
            ASSERT_EQ(states[0].residentFirstLevel, 0u);
            EXPECT_EQ(stats.promotions, 2 * (cycle + 1));
            EXPECT_EQ(stats.cumulativeUploadedBytes, 1280u * (cycle + 1));
            EXPECT_EQ(stats.cumulativeDecodedBytes - start, stats.cumulativeUploadedBytes);
            EXPECT_EQ(stats.missingVisibleImages, 0u);
            EXPECT_EQ(scene.GetSceneTextureViews()[input.aliasB], scene.GetSceneTextureViews()[input.aliasA]);
            EXPECT_NE(scene.GetSceneTextureViews()[input.aliasA], initial);
            if (cycle == 0)
            {
                const SceneTextureSlots pin = scene.GetSceneTextureSlots();
                streaming.SetPoolBytes(0);
                for (uint32_t attempt = 0; attempt < 32 && !stats.pressureEvictions; ++attempt)
                {
                    device->NextFrame();
                    streaming.Tick(demand);
                }
                ASSERT_EQ(stats.pressureEvictions, 1u);
                EXPECT_EQ(stats.missingVisibleImages, 1u);
                EXPECT_EQ(scene.GetSceneTextureViews()[input.aliasA], initial);
                EXPECT_GT(stats.retiringBytes, 0u);
                EXPECT_EQ(stats.pendingReadJobs, 0u);
            }
        }
        demand[0] = {};
        for (uint32_t frame = 0; frame < TextureStreaming::kDemotionHysteresisTicks; ++frame)
        {
            EXPECT_EQ(states[0].residentFirstLevel, 0u);
            device->NextFrame();
            streaming.Tick(demand);
        }
        EXPECT_EQ(scene.GetSceneTextureViews()[input.aliasB], initial);
        EXPECT_EQ(stats.demotions, 2u);
        input.payloadSource->rejectReads.store(true);
        demand[0] = {0, true, 1.0f};
        for (uint32_t attempt = 0; attempt < 64 && !stats.failures; ++attempt)
        {
            device->NextFrame();
            streaming.Tick(demand);
        }
        device->NextFrame();
        streaming.Tick(demand);
        EXPECT_EQ(stats.failures, 1u);
        EXPECT_EQ(stats.reservedBytes, 0u);
        EXPECT_EQ(stats.pendingReadJobs, 0u);
        EXPECT_EQ(scene.GetSceneTextureViews()[input.aliasA], initial);
    }
    scene.Destroy();
}

TEST_P(RasterComputeGPUTest, TextureDemandUsesProjectionUVsAndClosestVisibleAlias)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    IndexedTextureFixture  input;
    sg::Node               node(0, "panel");
    sg::Node               nearby(1, "copy");
    sg::Mesh               mesh("panel");
    UniquePtr<sg::SubMesh> sub      = MakeUnique<sg::SubMesh>("surface", 0, 3, 3);
    sg::Material*          material = input.source.GetComponents<sg::Material>()[0];
    material->index                 = 0;
    material->data.bcTexSet         = 0;
    material->data.emissiveTexSet   = 0;
    sub->SetMaterial(0, material);
    mesh.AddSubMesh(sub.Get());
    mesh.SetAABB(Vec3(-0.5f), Vec3(0.5f));
    input.source.AddComponent(std::move(sub));
    node.AddComponent(&mesh);
    node.SetData(0, Mat4(1));
    nearby.AddComponent(&mesh);
    nearby.SetData(1, glm::translate(Mat4(1), Vec3(0, 0, 31)));
    input.source.AddRenderableNode(&node);
    input.source.AddRenderableNode(&nearby);
    input.source.GetAABB() = sg::AABB(Vec3(-1), Vec3(1, 1, 32));
    asset::Vertex vertices[3]{};
    vertices[0].pos          = Vec4(-0.5f, -0.5f, 0, 1);
    vertices[1].pos          = Vec4(0.5f, -0.5f, 0, 1);
    vertices[2].pos          = Vec4(0, 0.5f, 0, 1);
    vertices[1].uv0          = Vec2(1, 0);
    vertices[2].uv0          = Vec2(0.5f, 1);
    const uint32_t indices[] = {0, 1, 2};
    SceneData      data{};
    data.pScene      = &input.source;
    data.pVertices   = vertices;
    data.pIndices    = indices;
    data.numVertices = 3;
    data.numIndices  = 3;
    RenderScene scene(device, data);
    scene.LoadSceneMaterials();
    scene.LoadSceneTextures({}, 2u, true);
    scene.PrepareBuffers();
    ASSERT_TRUE(scene.ActivateTextureVersions());
    TextureDemand                       estimator(scene, input.source);
    const Mat4                          projection = glm::perspective(glm::radians(90.0f), 1.0f, 0.01f, 100.0f);
    const Vec3                          farEye(0, 0, 32);
    const Mat4                          farView = glm::lookAt(farEye, Vec3(0), Vec3(0, 1, 0));
    const HeapVector<TextureMipDemand>& demand  = estimator.Evaluate(farView, projection, farEye, 64, 64);
    ASSERT_EQ(demand.size(), 1u);
    EXPECT_TRUE(demand[0].visible);
    EXPECT_EQ(demand[0].firstLevel, 0u);
    ASSERT_TRUE(scene.SetInstanceEnabled(1, false));
    ASSERT_TRUE(scene.CommitGeometryUpdates());
    estimator.Evaluate(farView, projection, farEye, 64, 64);
    const uint32_t distant = demand[0].firstLevel;
    EXPECT_GE(distant, 3u);
    estimator.Evaluate(farView, projection, farEye, 512, 512);
    EXPECT_LT(demand[0].firstLevel, distant);
    const Mat4 zoom = glm::perspective(glm::radians(12.0f), 1.0f, 0.01f, 100.0f);
    estimator.Evaluate(farView, zoom, farEye, 64, 64);
    EXPECT_LT(demand[0].firstLevel, distant);
    const Mat4 ortho = glm::ortho(-1.f, 1.f, -1.f, 1.f, 0.01f, 100.0f);
    estimator.Evaluate(farView, ortho, farEye, 64, 64);
    estimator.Evaluate(farView, ortho, farEye, 64, 64);
    EXPECT_EQ(demand[0].firstLevel, 0u);
    const Mat4 away = glm::lookAt(farEye, farEye + Vec3(0, 0, 1), Vec3(0, 1, 0));
    estimator.Evaluate(away, projection, farEye, 64, 64);
    EXPECT_FALSE(demand[0].visible);
    EXPECT_GT(demand[0].firstLevel, distant);
    // A rotation in place brings the panel towards the frustum. Prefetch
    // its detail while preserving lower scheduling priority until visible.
    const Mat4 side    = glm::rotate(Mat4(1), glm::radians(60.0f), Vec3(0, 1, 0)) * farView;
    const Mat4 turning = glm::rotate(Mat4(1), glm::radians(57.0f), Vec3(0, 1, 0)) * farView;
    estimator.Evaluate(side, projection, farEye, 64, 64);
    const uint32_t offscreen = demand[0].firstLevel;
    EXPECT_FALSE(demand[0].visible);
    estimator.Evaluate(turning, projection, farEye, 64, 64);
    EXPECT_FALSE(demand[0].visible);
    EXPECT_LT(demand[0].firstLevel, offscreen);
    sg::MaterialData edited            = material->data;
    edited.textureTransforms[4].row0.x = 0.125f;
    edited.textureTransforms[4].row1.y = 0.125f;
    ASSERT_TRUE(scene.UpdateMaterial(0, edited));
    ASSERT_TRUE(scene.CommitGeometryUpdates());
    estimator.Evaluate(farView, projection, farEye, 64, 64);
    EXPECT_LT(demand[0].firstLevel, distant);
    ASSERT_TRUE(scene.SetInstanceEnabled(0, false));
    ASSERT_TRUE(scene.CommitGeometryUpdates());
    estimator.Evaluate(farView, projection, farEye, 64, 64);
    EXPECT_FALSE(demand[0].visible);
    EXPECT_EQ(demand[0].firstLevel, UINT32_MAX);
    scene.Destroy();
}
