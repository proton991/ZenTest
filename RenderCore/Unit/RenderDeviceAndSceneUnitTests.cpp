#include "RenderCoreUnitFixture.h"
#include "ZenRender/Features/ShadowFeature.h"
#include "ZenRHI/TestSupport/RHIMessageWindow.h"
#include "AssetLib/SurfaceGeometry.h"

TEST_F(RenderCoreTest, ShaderReplacementInvalidatesRecordedAndCompiledGraphs)
{
    for (bool reinitialize : {false, true})
    {
        for (bool compiled : {false, true})
        {
            SCOPED_TRACE(compiled);

            SCOPED_TRACE(reinitialize);

            ShaderProgram* program = CreateTestShaderProgram(device, "reload");

            const uint64_t oldId   = program->GetShader()->GetStableId();

            RenderGraph graph(device->GetRDGContext(), "reload");

            graph.Begin();

            RDGComputePassDesc desc;

            desc.SetShaderProgramName("reload");

            graph.AddComputePass(desc);

            ASSERT_TRUE(graph.End());

            if (compiled)
            {
                ASSERT_TRUE(device->ExecuteRenderGraph(graph));
            }

            const uint32_t finalized   = rhi->finalizedLists;

            ShaderProgram* replacement = program;

            if (reinitialize)
            {
                ASSERT_TRUE(program->Init());
            }
            else
            {
                replacement = CreateTestShaderProgram(device, "reload");
            }

            EXPECT_NE(replacement->GetShader()->GetStableId(), oldId);

            EXPECT_FALSE(device->ExecuteRenderGraph(graph));

            EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eShader);

            EXPECT_EQ(rhi->finalizedLists, finalized);

            ASSERT_TRUE(graph.Begin());

            graph.AddComputePass(desc);

            ASSERT_TRUE(graph.End());

            EXPECT_TRUE(device->ExecuteRenderGraph(graph));

            EXPECT_EQ(rhi->createdPipelines.back()->GetShader(), replacement->GetShader());
        }
    }
}

TEST_F(RenderCoreTest, ProductionShaderReinitializationAndDestructionAreIdempotent)
{
    ShaderProgram* program = CreateTestShaderProgram(device, "reinit");

    HeapVector<uint64_t> ids;

    for (uint32_t i = 0; i < 3; ++i)
    {
        ids.push_back(program->GetShader()->GetStableId());

        ASSERT_TRUE(program->Init());

        const RHIShader* shader = program->GetShader();
        ASSERT_NE(shader, nullptr);
        const RHIShaderResourceDescriptorTable& sets = *shader->GetSRDTable();
        ASSERT_EQ(sets.size(), 1u);
        uint32_t buffers = 0;
        uint32_t sampled = 0;
        uint32_t images  = 0;
        for (const RHIShaderResourceDescriptor& resource : sets.front())
        {
            EXPECT_EQ(shader->GetSRDByName(resource.name), &resource);
            buffers += resource.type == RHIShaderResourceType::eStorageBuffer;
            sampled +=
                resource.type == RHIShaderResourceType::eSamplerWithTexture || resource.type == RHIShaderResourceType::eTexture;
            images += resource.type == RHIShaderResourceType::eImage;
        }
        EXPECT_EQ(buffers, 3u);
        EXPECT_EQ(sampled, 3u);
        EXPECT_EQ(images, 2u);
    }

    ids.push_back(program->GetShader()->GetStableId());

    rhi->failShaderCreation = true;

    EXPECT_FALSE(program->Init());

    EXPECT_EQ(program->GetShader()->GetStableId(), ids.back());

    rhi->failShaderCreation = false;

    device->GetShaderProgramManager().Destroy();

    device->GetShaderProgramManager().Destroy();

    EXPECT_EQ(device->GetShaderProgramManager().RequestShaderProgram("reinit"), nullptr);

    device->CollectCompletedResources();

    for (uint64_t id : ids)
    {
        EXPECT_TRUE(destroyed.contains(id));
    }

    EXPECT_NE(CreateTestShaderProgram(device, "reinit"), nullptr);
}

TEST_F(RenderCoreTest, ProductionTextureCacheSeparatesMipPolicyAndRetiresEveryInstance)
{
    asset::TextureInfo input{};

    input.width = input.height = 2;

    input.data.resize(16, 81);

    textureFiles["test_texture.png"] = input;

    StagingBufferManager staging(*device, 1024, 4096);

    StagingUploadQueue uploads(device, &staging);

    TextureManager textures(device, &uploads);

    RHITexture* plain  = textures.LoadTexture2D("./test_texture.png", false);

    RHITexture* mipped = textures.LoadTexture2D("test_texture.png", true);

    ASSERT_NE(plain, nullptr);

    ASSERT_NE(mipped, nullptr);

    EXPECT_EQ(textures.LoadTexture2D("test_texture.png", false), plain);

    EXPECT_EQ(textures.LoadTexture2D("./test_texture.png", true), mipped);

    EXPECT_NE(plain, mipped);

    EXPECT_EQ(plain->GetNumMipmaps(), 1u);

    EXPECT_EQ(mipped->GetNumMipmaps(), 2u);

    const uint64_t plainId = plain->GetStableId(), mippedId = mipped->GetStableId();

    EXPECT_EQ(textures.LoadTexture2D("missing.png"), nullptr);

    textures.Destroy();

    textures.Destroy();

    uploads.Destroy();

    staging.Destroy();

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    EXPECT_TRUE(destroyed.contains(plainId));

    EXPECT_TRUE(destroyed.contains(mippedId));
}

TEST_F(RenderCoreTest, ProductionSceneTexturesPreserveFormatsMipsAndDistinctOwners)
{
    sg::Scene scene;

    for (uint32_t i = 0; i < 2; ++i)
    {
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("duplicate");

        texture->width = texture->height = 2;

        texture->format                  = i == 0 ? asset::Format::R8G8B8A8_SRGB : asset::Format::R8G8B8A8_UNORM;

        texture->bytesData.resize(16, uint8_t(i + 1));

        scene.AddComponent(std::move(texture));
    }

    StagingBufferManager staging(*device, 1024, 4096);

    StagingUploadQueue uploads(device, &staging);

    TextureManager textures(device, &uploads);

    HeapVector<RHITextureView*> first, second;

    textures.LoadSceneTextures(&scene, first);

    textures.LoadSceneTextures(&scene, second);

    ASSERT_EQ(first.size(), 2u);

    ASSERT_EQ(second.size(), 2u);

    for (const HeapVector<RHITextureView*>* batch : {&first, &second})
    {
        ASSERT_NE((*batch)[0], nullptr);

        ASSERT_NE((*batch)[1], nullptr);

        EXPECT_EQ((*batch)[0]->GetFormat(), DataFormat::eR8G8B8A8SRGB);

        EXPECT_EQ((*batch)[1]->GetFormat(), DataFormat::eR8G8B8A8UNORM);

        EXPECT_EQ((*batch)[0]->GetTexture()->GetNumMipmaps(), 2u);

        EXPECT_EQ((*batch)[1]->GetTexture()->GetNumMipmaps(), 2u);
    }

    std::unordered_set<uint64_t> ids;

    for (RHITextureView* texture : {first[0], first[1], second[0], second[1]})
    {
        ASSERT_NE(texture, nullptr);

        ids.insert(texture->GetTexture()->GetStableId());
    }

    EXPECT_EQ(ids.size(), 4u);

    textures.Destroy();

    uploads.Destroy();

    staging.Destroy();

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    for (uint64_t id : ids)
    {
        EXPECT_TRUE(destroyed.contains(id));
    }
}

TEST_F(RenderCoreTest, SharedOrdinaryImagesReuseStorageWithoutSharingColorDependentGeneratedMips)
{
    sg::Scene                                         scene;
    SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels = MakeShared<asset::ImagePixels, MultiThreadCounter>();
    pixels->width = pixels->height = 2;
    pixels->bytes.resize(16);
    for (uint32_t index = 0; index < 3; ++index)
    {
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("shared");
        texture->width = texture->height = 2;
        texture->format                  = index == 2 ? asset::Format::R8G8B8A8_SRGB : asset::Format::R8G8B8A8_UNORM;
        texture->pixels                  = pixels;
        scene.AddComponent(std::move(texture));
    }
    StagingBufferManager        staging(*device, 1024, 4096);
    StagingUploadQueue          uploads(device, &staging);
    TextureManager              textures(device, &uploads);
    HeapVector<RHITextureView*> views;
    textures.LoadSceneTextures(&scene, views);
    ASSERT_EQ(views.size(), 3u);
    ASSERT_NE(views[0], nullptr);
    ASSERT_NE(views[2], nullptr);
    EXPECT_EQ(views[0], views[1]);
    EXPECT_NE(views[0]->GetTexture(), views[2]->GetTexture());
    pixels->mips.push_back(pixels->bytes);
    pixels->mips.push_back(HeapVector<uint8_t>(4));
    pixels->bytes.clear();
    views.clear();
    textures.LoadSceneTextures(&scene, views);
    ASSERT_EQ(views.size(), 3u);
    ASSERT_NE(views[0], nullptr);
    ASSERT_NE(views[2], nullptr);
    EXPECT_EQ(views[0], views[1]);
    EXPECT_EQ(views[0]->GetTexture(), views[2]->GetTexture());
    EXPECT_NE(views[0]->GetFormat(), views[2]->GetFormat());
    EXPECT_TRUE(views[0]->GetTexture()->GetBaseInfo().mutableFormat);
    textures.Destroy();
    uploads.Destroy();
    staging.Destroy();
}

namespace
{
class CountingImageSource final : public asset::ImagePayloadSource
{
public:
    explicit CountingImageSource(SharedPtr<const asset::ImagePixels, MultiThreadCounter> resident) :
        m_resident(std::move(resident))
    {}

    bool Read(SharedPtr<const asset::ImagePixels, MultiThreadCounter>& pixels, std::string& error) const override
    {
        ++reads;
        pixels = m_resident;
        error.clear();
        return true;
    }

    mutable uint32_t reads{0};

private:
    SharedPtr<const asset::ImagePixels, MultiThreadCounter> m_resident;
};
} // namespace

TEST_F(RenderCoreTest, DeferredImagesResolveOncePerImageAndBecomeMutableOnlyForMixedViews)
{
    SharedPtr<asset::ImagePixels, MultiThreadCounter> resident = MakeShared<asset::ImagePixels, MultiThreadCounter>();
    resident->width = resident->height = 2;
    resident->mips.push_back(HeapVector<uint8_t>(16));
    resident->mips.push_back(HeapVector<uint8_t>(4));
    SharedPtr<CountingImageSource, MultiThreadCounter> source = MakeShared<CountingImageSource, MultiThreadCounter>(resident);
    SharedPtr<asset::ImagePixels, MultiThreadCounter>  descriptor = MakeShared<asset::ImagePixels, MultiThreadCounter>();
    descriptor->width = descriptor->height = 2;
    descriptor->mips.resize(2);
    descriptor->payloadSource                               = source;
    SharedPtr<asset::ImagePixels, MultiThreadCounter> other = MakeShared<asset::ImagePixels, MultiThreadCounter>(*resident);
    sg::Scene                                         scene;
    // Another image sits between views of the deferred one; grouping must still read it once.
    for (uint32_t index = 0; index < 4; ++index)
    {
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("view");
        texture->width = texture->height = 2;
        texture->format                  = asset::Format::R8G8B8A8_UNORM;
        texture->pixels                  = index == 1 ? other : descriptor;
        scene.AddComponent(std::move(texture));
    }
    StagingBufferManager        staging(*device, 1024, 4096);
    StagingUploadQueue          uploads(device, &staging);
    TextureManager              textures(device, &uploads);
    HeapVector<RHITextureView*> views;
    textures.LoadSceneTextures(&scene, views);
    ASSERT_EQ(views.size(), 4u);
    for (RHITextureView* view : views)
    {
        ASSERT_NE(view, nullptr);
    }
    EXPECT_EQ(source->reads, 1u);
    EXPECT_EQ(views[0], views[2]);
    EXPECT_EQ(views[0], views[3]);
    EXPECT_NE(views[0]->GetTexture(), views[1]->GetTexture());
    // One view format needs no mutable storage.
    EXPECT_FALSE(views[0]->GetTexture()->GetBaseInfo().mutableFormat);
    scene.GetComponents<sg::Texture>()[3]->format = asset::Format::R8G8B8A8_SRGB;
    views.clear();
    textures.LoadSceneTextures(&scene, views);
    ASSERT_EQ(views.size(), 4u);
    ASSERT_NE(views[0], nullptr);
    ASSERT_NE(views[3], nullptr);
    EXPECT_EQ(source->reads, 2u);
    EXPECT_EQ(views[0]->GetTexture(), views[3]->GetTexture());
    EXPECT_TRUE(views[0]->GetTexture()->GetBaseInfo().mutableFormat);
    textures.Destroy();
    uploads.Destroy();
    staging.Destroy();
}

TEST_F(RenderCoreEnvironmentTest, EnvironmentReplacementRetainsAndRetiresAllOutputs)
{
    const std::filesystem::path file = std::filesystem::temp_directory_path() / "zen_phase1c_environment.dds";

    gli::texture_cube cube(gli::FORMAT_RGBA16_SFLOAT_PACK16, {2, 2}, 1);

    std::memset(cube.data(), 0, cube.size());

    ASSERT_TRUE(gli::save(cube, file.string()));

    StagingBufferManager staging(*device, 1024, 4096);

    StagingUploadQueue uploads(device, &staging);

    TextureManager textures(device, &uploads);

    EnvTexture environment{};

    std::unordered_set<uint64_t> ids;

    for (uint32_t i = 0; i < 2; ++i)
    {
        textures.LoadTextureEnv(file.string(), &environment);

        for (RHITexture* texture :
             {environment.pSkybox, environment.pIrradiance, environment.pPrefiltered, environment.pLutBRDF})
        {
            ASSERT_NE(texture, nullptr);

            ids.insert(texture->GetStableId());
        }
    }

    EXPECT_EQ(ids.size(), 8u);

    for (uint64_t id : ids)
    {
        EXPECT_FALSE(destroyed.contains(id));
    }

    textures.Destroy();

    textures.Destroy();

    uploads.Destroy();

    staging.Destroy();

    rhi->completed = rhi->submitted;

    device->CollectCompletedResources();

    for (uint64_t id : ids)
    {
        EXPECT_TRUE(destroyed.contains(id));
    }

    std::filesystem::remove(file);
}

TEST_F(RenderCoreEnvironmentTest, SingleMipEnvironmentBuildsFullSkyboxMipChain)
{
    const std::filesystem::path file = std::filesystem::temp_directory_path() / "zen_env_mipchain.dds";
    gli::texture_cube           cube(gli::FORMAT_RGBA16_SFLOAT_PACK16, {5, 5}, 1);
    std::memset(cube.data(), 0, cube.size());
    // The corner belongs to one footprint. The center texel overlaps all four equally at mip 1.
    uint16_t* face0   = static_cast<uint16_t*>(cube.data(0, 0, 0));
    face0[4 * 24]     = 0x4e40u; // 25 in FP16
    face0[4 * 12 + 1] = 0x4e40u;
    ASSERT_TRUE(gli::save(cube, file.string()));

    StagingBufferManager staging(*device, 2048, 4096);
    StagingUploadQueue   uploads(device, &staging);
    StagingAllocation    probe;
    ASSERT_EQ(staging.Allocate(16, 16, &probe), StagingFlushAction::eNone);
    const TestBuffer* payload = static_cast<TestBuffer*>(probe.pBuffer);
    TextureManager    textures(device, &uploads);
    EnvTexture        environment{};
    textures.LoadTextureEnv(file.string(), &environment);

    ASSERT_NE(environment.pSkybox, nullptr);
    EXPECT_EQ(environment.pSkybox->GetNumMipmaps(), 3u);
    ASSERT_TRUE(uploads.Flush());
    uint32_t checked = 0;
    for (const TestContext* context : {&rhi->graphics, &rhi->transfer})
    {
        for (const RHIBufferTextureCopyRegion& region : context->textureCopies)
        {
            const uint32_t mip = region.textureSubresources.mipmap;
            if (region.textureSubresources.baseArrayLayer == 0 && (mip == 1 || mip == 2))
            {
                const uint32_t count = mip == 1 ? 4u : 1u;
                ASSERT_LE(region.bufferOffset + count * 8, payload->bytes.size());
                for (uint32_t i = 0; i < count; ++i)
                {
                    uint32_t rg;
                    std::memcpy(&rg, payload->bytes.data() + region.bufferOffset + i * 8, sizeof(rg));
                    const Vec2 value = glm::unpackHalf2x16(rg);
                    EXPECT_FLOAT_EQ(value.x, mip == 2 ? 1.0f : (i == 3 ? 4.0f : 0.0f));
                    EXPECT_FLOAT_EQ(value.y, 1.0f);
                }
                ++checked;
            }
        }
    }
    EXPECT_EQ(checked, 2u);

    const uint64_t skyboxId = environment.pSkybox->GetStableId();
    staging.Release(probe, {});
    textures.Destroy();
    uploads.Destroy();
    staging.Destroy();
    rhi->completed = rhi->submitted;
    device->CollectCompletedResources();
    EXPECT_TRUE(destroyed.contains(skyboxId));
    std::filesystem::remove(file);
}


TEST_F(RenderCoreTest, FirstBufferWritesSkipEmptyBarriersButKeepLaterDependencies)
{
    RDGMetrics& metrics = device->GetRDGMetrics();

    metrics.SetSink({});

    CreateTestShaderProgram(device, "first_buffer_write");

    std::array<RHIBuffer*, 3> buffers{};

    for (size_t i = 0; i < buffers.size(); ++i)
    {
        RHIBufferCreateInfo info{};

        info.size = 64;

        info.tag  = "output_" + std::to_string(i);

        info.usageFlags.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eVertexBuffer);

        buffers[i] = rhi->CreateBuffer(info);
    }

    RenderGraph graph(device->GetRDGContext(), "new_buffers");

    graph.Begin();

    for (RHIBuffer* buffer : buffers)
    {
        RDGComputePassDesc writer{};

        writer.SetShaderProgramName("first_buffer_write");

        writer.BindStorageBuffer("buffer", buffer);

        graph.AddComputePass(writer);
    }

    graph.End();

    device->ExecuteRenderGraph(graph);

    EXPECT_TRUE(rhi->graphics.bufferTransitions.empty());

    EXPECT_EQ(metrics.GetLastSnapshot().issues[size_t(RDGMetricIssue::eRedundantBarrier)], 0u);

    EXPECT_EQ(metrics.GetLastSnapshot().issues[size_t(RDGMetricIssue::eUnknownImportState)], 0u);

    graph.Begin();

    RDGGraphicsPassDesc reader{};

    reader.SetShaderProgramName("first_buffer_write");

    reader.BindVertexBuffer(buffers[0]);

    graph.AddGraphicsPass(reader);

    graph.End();

    device->ExecuteRenderGraph(graph);

    ASSERT_EQ(rhi->graphics.barrierBatches.size(), 1u);

    const TestContext::BarrierBatch& batch = rhi->graphics.barrierBatches.front();

    EXPECT_TRUE(batch.source.HasFlag(RHIPipelineStageFlagBits::eComputeShader));

    EXPECT_TRUE(batch.destination.HasFlag(RHIPipelineStageFlagBits::eVertexInput));

    ASSERT_EQ(batch.buffers.size(), 1u);

    EXPECT_EQ(batch.buffers.front().oldUsage, RHIBufferUsage::eStorageBuffer);

    EXPECT_EQ(batch.buffers.front().oldAccessMode, RHIAccessMode::eReadWrite);

    EXPECT_EQ(batch.buffers.front().newUsage, RHIBufferUsage::eVertexBuffer);

    for (RHIBuffer* buffer : buffers)
    {
        device->DestroyBuffer(buffer);
    }
}

TEST_F(RenderCoreTest, TextureClearsRequireGraphicsCapability)
{
    RHITexture* texture = Texture();

    RenderGraph graph(device->GetRDGContext(), "clear_only");

    graph.Begin();

    graph.AddTransferPass("clear").ClearTexture(texture, Color(0.0f));

    graph.End();

    const uint64_t transferSerial = rhi->submitted[2];

    device->ExecuteRenderGraph(graph);

    EXPECT_EQ(rhi->submitted[2], transferSerial);

    EXPECT_TRUE(rhi->transfer.textureClears.empty());

    ASSERT_EQ(rhi->graphics.textureClears.size(), 1u);

    EXPECT_EQ(rhi->graphics.textureClears.front().texture, texture);

    device->DestroyTexture(texture);
}

TEST_F(RenderCoreTest, VoxelOwnersResetBeforeFirstAndRequestedVoxelizations)
{
    TestVoxelVolumes volumes(*rhi, device, DataFormat::eR8G8B8A8UNORM, true);

    volumes.Init();

    EXPECT_TRUE(volumes.ProducesRadianceInputs());

    EXPECT_EQ(volumes.GetVoxelTextures().pEmissive->GetFormat(), DataFormat::eR16G16B16A16SFloat);

    CreateTestShaderProgram(device, "owner_writer");

    RenderGraph graph(device->GetRDGContext(), "voxel_volume_lifecycle");

    for (int frame = 0; frame < 3; ++frame)
    {
        if (frame == 2)
        {
            volumes.RequestVoxelization();
        }

        ASSERT_TRUE(graph.Begin());

        EXPECT_EQ(volumes.BeginVolumeUpdate(graph), frame != 1);

        EXPECT_FALSE(volumes.BeginVolumeUpdate(graph));

        RDGComputePassDesc writer;

        writer.SetShaderProgramName("owner_writer");

        writer.BindStorageImage("image", volumes.GetVoxelTextures().pOwner->GetDefaultView());

        graph.AddComputePass(std::move(writer)).RecordPassCommands([](RDGPassCmdEncoder& encoder) {
            encoder.Dispatch(2, 1, 1);
        });

        ASSERT_TRUE(graph.End());

        ASSERT_TRUE(device->ExecuteRenderGraph(graph));

        volumes.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);

        EXPECT_EQ(volumes.GetGeometryRevision(), frame == 2 ? 2u : 1u);
    }

    EXPECT_TRUE(rhi->graphics.textureClears.empty());

    volumes.Destroy();
}

TEST_F(RenderCoreTest, LightingCaptureRejectsInvalidTargetsAndRetriesWithoutCopyingStaleData)
{
    for (const std::array<const char*, 3>& files :
         {std::array<const char*, 3>{"GBufferSP", "SceneRenderer/offscreen.vert.spv", "SceneRenderer/offscreen.frag.spv"},
          {"DeferredLightingCaptureSP", "SceneRenderer/deferred.vert.spv", "SceneRenderer/deferred_capture.frag.spv"}})
    {
        RHIShaderCreateInfo shader;

        shader.stageFlags.SetFlags(RHIShaderStageFlagBits::eVertex, RHIShaderStageFlagBits::eFragment);

        shader.spirvFileName[ToUnderlying(RHIShaderStage::eVertex)]   = files[1];

        shader.spirvFileName[ToUnderlying(RHIShaderStage::eFragment)] = files[2];

        RegisterReflectedShader(*rhi, files[0], shader);

        CreateTestShaderProgram(device, files[0]);
    }

    RHIShaderCreateInfo clear;

    clear.stageFlags.SetFlag(RHIShaderStageFlagBits::eCompute);

    clear.spirvFileName[ToUnderlying(RHIShaderStage::eCompute)] = "SceneRenderer/clear_lighting_capture.comp.spv";

    RegisterReflectedShader(*rhi, "ClearLightingCaptureSP", clear);

    CreateTestShaderProgram(device, "ClearLightingCaptureSP");

    TestViewport viewport;

    HeapVector<RHIBuffer*> buffers;

    HeapVector<RHITexture*> textures;

    AllocateRendererInputs(0, viewport, buffers, textures);

    sg::Scene source;

    SceneData data{};

    data.pScene = &source;

    RenderScene scene(device, data);

    DeferredLightingRenderer lighting(device);

    lighting.Init();

    constexpr uint32_t bytes  = 8 * 8 * ZEN_LIGHTING_CAPTURE_BYTES_PER_PIXEL;

    TestBuffer* output        = Buffer(bytes);

    TestBuffer* readback      = Buffer(bytes);

    TestBuffer* smallReadback = Buffer(bytes - 1);

    buffers.push_back(output);

    buffers.push_back(readback);

    buffers.push_back(smallReadback);

    RenderGraph& graph = *device->GetCurrentFrameRDG();

    // Successful capture, three rejected requests, then a fresh successful retry.
    for (uint32_t scenario = 0; scenario < 5; ++scenario)
    {
        SCOPED_TRACE(scenario);

        rhi->info.supportFragmentStoresAndAtomics = scenario != 1;

        rhi->info.maxStorageBufferRange           = scenario == 2 ? bytes - 1 : bytes;

        lighting.SetLightingCapture(output, scenario == 3 ? smallReadback : readback);

        EXPECT_FALSE(lighting.WasLightingCaptureRecorded());

        EXPECT_TRUE(graph.Begin());

        for (RHIBuffer* buffer : {sceneInputs.vertices, sceneInputs.indices, sceneInputs.nodes, sceneInputs.materials})
        {
            graph.GetResourceManager()->ImportHostWrittenBuffer(buffer);
        }

        for (RHITexture* texture : textures)
        {
            if (texture != viewport.depth)
            {
                graph.AddTransferPass("InitializeCaptureInputs").ClearTexture(texture, Color(0));
            }
        }

        RecordPBR(graph, lighting, scene, RenderView::FromViewport(viewport));

        const bool valid = scenario == 0 || scenario == 4;

        EXPECT_EQ(lighting.WasLightingCaptureRecorded(), valid);

        const uint32_t submissions = rhi->finalizedLists;

        rhi->graphics.bufferCopies.clear();

        EXPECT_TRUE(graph.End());

        EXPECT_EQ(device->ExecuteRenderGraph(graph), valid) << graph.GetResult().message;

        device->FlushRHIThread();

        if (valid)
        {
            EXPECT_EQ(rhi->graphics.bufferCopies.size(), 1u);
        }
        else
        {
            EXPECT_EQ(rhi->finalizedLists, submissions);

            EXPECT_TRUE(rhi->graphics.bufferCopies.empty());
        }
    }

    lighting.SetLightingCapture(nullptr, nullptr);

    EXPECT_FALSE(lighting.WasLightingCaptureRecorded());

    for (RHIBuffer* buffer : buffers)
    {
        device->DestroyBuffer(buffer);
    }

    for (RHITexture* texture : textures)
    {
        device->DestroyTexture(texture);
    }

    sceneInputs = {};
}

TEST_F(RenderCoreTest, RenderersRebuildCurrentBindingsTargetsAndSnapshotDrawData)
{
    CreateTestShaderProgram(device, "intent");

    for (const std::array<const char*, 3>& shaderFiles :
         {std::array<const char*, 3>{"GBufferSP", "SceneRenderer/offscreen.vert.spv", "SceneRenderer/offscreen.frag.spv"},
          {"DeferredLightingSP", "SceneRenderer/deferred.vert.spv", "SceneRenderer/deferred.frag.spv"},
          {"SkyboxRenderSP", "SceneRenderer/deferred.vert.spv", "Environment/skybox.frag.spv"},
          {"EnvMapIrradianceSP", "Environment/filtercube.vert.spv", "Environment/irradiancecube.frag.spv"},
          {"EnvMapPrefilteredSP", "Environment/filtercube.vert.spv", "Environment/prefilterenvmap.frag.spv"},
          {"EnvMapBRDFLutGenSP", "Environment/genbrdflut.vert.spv", "Environment/genbrdflut.frag.spv"}})
    {
        RHIShaderCreateInfo info{};

        info.stageFlags.SetFlags(RHIShaderStageFlagBits::eVertex, RHIShaderStageFlagBits::eFragment);

        info.spirvFileName[ToUnderlying(RHIShaderStage::eVertex)]   = shaderFiles[1];

        info.spirvFileName[ToUnderlying(RHIShaderStage::eFragment)] = shaderFiles[2];

        RegisterReflectedShader(*rhi, shaderFiles[0], info);

        CreateTestShaderProgram(device, shaderFiles[0]);
    }

    RDGMetrics& metrics         = device->GetRDGMetrics();

    RDGMetricsOptions options   = metrics.GetOptions();

    options.logging.sampleEvery = 1;

    options.logging.minInterval = std::chrono::milliseconds(0);

    metrics.Configure(options);

    metrics.SetSink({});

    TestViewport viewport;

    HeapVector<RHIBuffer*> ownedBuffers;

    HeapVector<RHITexture*> ownedTextures;

    AllocateRendererInputs(0, viewport, ownedBuffers, ownedTextures);

    sg::Scene source;

    sg::Material material("material");

    sg::SubMesh mesh("mesh", 0, 3, 3);

    mesh.SetMaterial(0, &material);

    sg::Mesh meshes("meshes");

    meshes.AddSubMesh(&mesh);

    sg::Node node(0, "node");

    node.AddComponent(&meshes);

    source.AddRenderableNode(&node);

    SceneData data{};

    data.pScene = &source;

    RenderScene scene(device, data);

    DeferredLightingRenderer lighting(device);

    SkyboxRenderer skybox(device);

    lighting.Init();

    skybox.Init();

    HeapVector<RHIResource*> priorBindings;

    uint32_t pipelinesAfterResize = 0;

    for (int frame = 0; frame < 3; ++frame)
    {
        if (frame == 1)
        {
            AllocateRendererInputs(1, viewport, ownedBuffers, ownedTextures);

            scene.PrepareBuffers();

            scene.LoadSceneTextures();
            // No SetRenderScene or renderer resize/update callback: same scene, new handles.
        }

        material.index = 10 + frame;

        node.SetData(20 + frame, Mat4(1.0f));

        mesh.SetFirstIndex(frame * 3);

        sceneInputs.camera.projViewMatrix[0][0] = 30.f + frame;

        sceneInputs.uniforms.viewPos.x          = 40.f + frame;

        const sg::CameraUniformData camera      = sceneInputs.camera;

        const SceneUniformData uniforms         = sceneInputs.uniforms;

        RenderGraph* graph                      = device->GetCurrentFrameRDG();

        if (frame < 2)
        {
            skybox.PreprocessEnvTexture(&sceneInputs.environment);

            for (RHITexture* texture :
                 {sceneInputs.environment.pIrradiance, sceneInputs.environment.pPrefiltered, sceneInputs.environment.pLutBRDF})
            {
                ownedTextures.push_back(texture);
            }

            scene.LoadSceneTextures();
        }

        graph->Begin();

        ASSERT_TRUE(RecordSkybox(*graph, skybox, scene, RenderView::FromViewport(viewport)));

        RecordPBR(*graph, lighting, scene, RenderView::FromViewport(viewport));

        if (frame == 0)
        {
            graph->AddComputePass(IntentPass("reject_initial_frame")).RecordPassCommands([](RDGPassCmdEncoder& encoder) {
                encoder.Fail(RDGErrorCode::eCallback, "simulated frame failure");
            });

            ASSERT_TRUE(graph->End());

            EXPECT_FALSE(device->ExecuteRenderGraph(*graph));

            skybox.OnRenderGraphExecuted(RenderFrameResult::eFailed);

            // Rebuild without loading/preprocessing the environment again.
            ASSERT_TRUE(graph->Begin());

            ASSERT_TRUE(RecordSkybox(*graph, skybox, scene, RenderView::FromViewport(viewport)));

            RecordPBR(*graph, lighting, scene, RenderView::FromViewport(viewport));
        }

        ASSERT_TRUE(graph->End());

        // A completed graph must retain its own values and draw ranges through execution.
        material.index = 999;

        node.SetData(999, Mat4(1.0f));

        mesh.SetFirstIndex(999);

        sceneInputs.camera.projViewMatrix[0][0] = 999;

        sceneInputs.uniforms.viewPos.x          = 999;

        rhi->graphics.boundResources.clear();

        rhi->graphics.vertexBuffers.clear();

        rhi->graphics.renderingLayouts.clear();

        rhi->graphics.renderingCommandOffsets.clear();

        rhi->graphics.values.clear();

        rhi->graphics.pushConstants.clear();

        rhi->graphics.indexedDraws.clear();

        rhi->graphics.drawCount = 0;

        ASSERT_TRUE(device->ExecuteRenderGraph(*graph)) << graph->GetResult().message;

        skybox.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);

        for (RDGResult const& warning : graph->GetWarnings())
        {
            EXPECT_EQ(warning.message.find("env_"), std::string::npos) << warning.message;
        }

        const TestContext& context        = rhi->graphics;

        const uint32_t preprocessingDraws = frame < 2 ? 6 * (7 + 10) + 1 : 0;

        EXPECT_EQ(metrics.GetLastSnapshot().nodeCount, 3u + (frame < 2 ? 2 * 6 * (7 + 10) + 1 : 0));

        ASSERT_EQ(context.renderingLayouts.size(), 3u + preprocessingDraws);

        uint32_t viewportPasses = 0;

        size_t offscreenIndex   = context.renderingLayouts.size();

        for (size_t index = 0; index < context.renderingLayouts.size(); ++index)
        {
            const RHIRenderingLayout& layout = context.renderingLayouts[index];

            if (layout.numColorRenderTargets == 4)
            {
                offscreenIndex = index;
            }

            if (layout.colorRenderTargets[0].pTexture != viewport.color)
            {
                continue;
            }

            ++viewportPasses;

            EXPECT_EQ(layout.depthStencilRenderTarget.pTexture, viewport.depth);

            EXPECT_EQ(layout.renderArea.maxX, viewport.GetWidth());

            EXPECT_EQ(layout.renderArea.maxY, viewport.GetHeight());
        }

        EXPECT_EQ(viewportPasses, 2u);

        ASSERT_LT(offscreenIndex, context.renderingLayouts.size());

        const RHIRenderingLayout& offscreen = context.renderingLayouts[offscreenIndex];

        EXPECT_EQ(offscreen.numColorRenderTargets, 4u);

        EXPECT_EQ(offscreen.colorRenderTargets[0].pTexture->GetFormat(), DataFormat::eR16G16UNORM);

        // The G-buffer follows the viewport, including after the frame-1 resize.
        EXPECT_EQ(lighting.GetGBufferExtent(), glm::uvec2(viewport.GetWidth(), viewport.GetHeight()));

        EXPECT_EQ(offscreen.renderArea.maxX, viewport.GetWidth());

        EXPECT_EQ(offscreen.renderArea.maxY, viewport.GetHeight());

        for (uint32_t target = 0; target < offscreen.numColorRenderTargets; ++target)
        {
            EXPECT_EQ(offscreen.colorRenderTargets[target].pTexture->GetWidth(), viewport.GetWidth());

            EXPECT_EQ(offscreen.colorRenderTargets[target].pTexture->GetHeight(), viewport.GetHeight());
        }

        EXPECT_EQ(offscreen.depthStencilRenderTarget.pTexture->GetWidth(), viewport.GetWidth());

        EXPECT_EQ(offscreen.depthStencilRenderTarget.pTexture->GetHeight(), viewport.GetHeight());

        EXPECT_NE(std::find(context.vertexBuffers.begin(), context.vertexBuffers.end(), sceneInputs.vertices),
                  context.vertexBuffers.end());

        EXPECT_TRUE(IsResourceBound(context, sceneInputs.nodes));

        EXPECT_TRUE(IsResourceBound(context, sceneInputs.materials));

        for (RHITextureView* view : sceneInputs.textures)
        {
            EXPECT_TRUE(IsResourceBound(context, view));
        }

        for (RHITexture* texture : {sceneInputs.environment.pSkybox, sceneInputs.environment.pIrradiance,
                                    sceneInputs.environment.pPrefiltered, sceneInputs.environment.pLutBRDF})
        {
            EXPECT_TRUE(IsResourceBound(context, texture->GetDefaultView()));
        }

        if (frame == 1)
        {
            for (RHIResource* previous : priorBindings)
            {
                EXPECT_FALSE(IsResourceBound(context, previous));
            }

            pipelinesAfterResize = rhi->pipelineCount;
        }
        else if (frame == 2)
        {
            EXPECT_EQ(rhi->pipelineCount, pipelinesAfterResize);
        }

        priorBindings = {sceneInputs.nodes, sceneInputs.materials};

        for (RHITextureView* view : sceneInputs.textures)
        {
            priorBindings.push_back(view);
        }

        for (RHITexture* texture : {sceneInputs.environment.pSkybox, sceneInputs.environment.pIrradiance,
                                    sceneInputs.environment.pPrefiltered, sceneInputs.environment.pLutBRDF})
        {
            priorBindings.push_back(texture->GetDefaultView());
        }

        EXPECT_TRUE(HasShaderValue(context, camera));

        EXPECT_TRUE(HasShaderValue(context, BuildGBufferUniformData(camera.projViewMatrix)));

        EXPECT_TRUE(HasShaderValue(context, uniforms));

        ASSERT_EQ(context.pushConstants.size(), 1u + (frame < 2 ? 6 * (7 + 10) : 0));

        GBufferDrawConstants constants{};

        const std::pair<size_t, size_t> pushIndexResult = context.renderingCommandOffsets[offscreenIndex];

        size_t pushIndex                                = pushIndexResult.first;

        size_t drawIndex                                = pushIndexResult.second;

        ASSERT_LT(pushIndex, context.pushConstants.size());

        ASSERT_EQ(context.pushConstants[pushIndex].size(), sizeof(constants));

        std::memcpy(&constants, context.pushConstants[pushIndex].data(), sizeof(constants));

        EXPECT_EQ(constants.nodeIndex, 20 + frame);

        EXPECT_EQ(constants.materialIndex, 10 + frame);

        EXPECT_EQ(context.drawCount, 2u + (frame < 2 ? 1u : 0u));

        ASSERT_EQ(context.indexedDraws.size(), 1u + (frame < 2 ? 6 * (7 + 10) : 0));

        ASSERT_LT(drawIndex, context.indexedDraws.size());

        EXPECT_EQ(context.indexedDraws[drawIndex][0], frame * 3);
    }

    skybox.Destroy();

    lighting.Destroy();

    for (RHITexture* texture : ownedTextures)
    {
        device->DestroyTexture(texture);
    }

    for (RHIBuffer* buffer : ownedBuffers)
    {
        device->DestroyBuffer(buffer);
    }
}

TEST_F(RenderCoreTest, GBufferFollowsTheSuppliedViewAndIsNotDeclaredWhileSuspended)
{
    RHIShaderCreateInfo shader;

    shader.stageFlags.SetFlags(RHIShaderStageFlagBits::eVertex, RHIShaderStageFlagBits::eFragment);

    shader.spirvFileName[ToUnderlying(RHIShaderStage::eVertex)]   = "SceneRenderer/offscreen.vert.spv";

    shader.spirvFileName[ToUnderlying(RHIShaderStage::eFragment)] = "SceneRenderer/offscreen.frag.spv";

    RegisterReflectedShader(*rhi, "GBufferSP", shader);

    CreateTestShaderProgram(device, "GBufferSP");

    TestViewport viewport;

    HeapVector<RHIBuffer*> buffers;

    HeapVector<RHITexture*> textures;

    AllocateRendererInputs(0, viewport, buffers, textures);

    sg::Scene source;

    SceneData data{};

    data.pScene = &source;

    RenderScene scene(device, data);

    DeferredLightingRenderer lighting(device);

    lighting.Init();

    RenderGraph& graph = *device->GetCurrentFrameRDG();

    // Odd and non-square extents, then minimized, then restored.
    const glm::uvec2 extents[] = {{8, 8}, {13, 7}, {0, 0}, {13, 7}};

    for (const glm::uvec2& extent : extents)
    {
        SCOPED_TRACE(testing::Message() << extent.x << "x" << extent.y);

        viewport.Resize(extent.x, extent.y);

        ASSERT_TRUE(graph.Begin());

        RecordGBuffer(graph, lighting, scene, RenderView::FromViewport(viewport));

        EXPECT_EQ(lighting.GetGBufferExtent(), extent);

        ASSERT_TRUE(graph.End());

        rhi->graphics.renderingLayouts.clear();

        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;

        const bool suspended = extent.x == 0;

        ASSERT_EQ(rhi->graphics.renderingLayouts.size(), suspended ? 0u : 1u);

        if (!suspended)
        {
            const RHIRenderingLayout& layout = rhi->graphics.renderingLayouts[0];

            ASSERT_EQ(layout.numColorRenderTargets, 4u);

            uint32_t bytesPerPixel = GetTextureFormatPixelSize(layout.depthStencilRenderTarget.pTexture->GetFormat());

            for (uint32_t target = 0; target < layout.numColorRenderTargets; ++target)
            {
                bytesPerPixel += GetTextureFormatPixelSize(layout.colorRenderTargets[target].pTexture->GetFormat());
            }

            EXPECT_EQ(bytesPerPixel, 24u);

            EXPECT_EQ(layout.colorRenderTargets[0].pTexture->GetFormat(), DataFormat::eR16G16UNORM);

            EXPECT_EQ(layout.renderArea.maxX, extent.x);

            EXPECT_EQ(layout.renderArea.maxY, extent.y);

            EXPECT_EQ(layout.depthStencilRenderTarget.pTexture->GetWidth(), extent.x);

            EXPECT_EQ(layout.depthStencilRenderTarget.pTexture->GetHeight(), extent.y);
        }

        rhi->completed = rhi->submitted;

        device->CollectCompletedResources();
    }

    lighting.Destroy();

    for (RHIBuffer* buffer : buffers)
    {
        device->DestroyBuffer(buffer);
    }

    for (RHITexture* texture : textures)
    {
        device->DestroyTexture(texture);
    }

    sceneInputs = {};
}


TEST_F(RenderCoreTest, VoxelRadianceResourcesAreAllocatedOnlyOnDemand)
{
    const uint32_t before = rhi->textureCreations;

    TestVoxelVolumes volumes(*rhi, device, DataFormat::eR8G8B8A8UNORM);

    volumes.Init();

    EXPECT_FALSE(volumes.ProducesRadianceInputs());

    // Owner, albedo and the class-owner placeholder.
    EXPECT_EQ(rhi->textureCreations, before + 3);

    EXPECT_NE(volumes.GetVoxelTextures().pOwner, nullptr);

    EXPECT_EQ(volumes.GetVoxelTextures().pNormal, nullptr);

    EXPECT_EQ(volumes.GetVoxelTextures().pEmissive, nullptr);

    VoxelGIRenderer gi(device, &volumes);

    EXPECT_EQ(rhi->textureCreations, before + 3);

    ASSERT_TRUE(gi.Init());

    EXPECT_TRUE(volumes.ProducesRadianceInputs());

    // Radiance, sky irradiance, normal, emission, class owners, unshadowed map and unused-lighting placeholders.
    EXPECT_EQ(rhi->textureCreations, before + 10);

    EXPECT_TRUE(gi.Init());

    EXPECT_EQ(rhi->textureCreations, before + 10);

    VoxelGISettings invalid = gi.GetSettings();

    invalid.historyFrames   = 0;

    EXPECT_FALSE(gi.SetSettings(invalid));

    EXPECT_NE(gi.GetSettings().historyFrames, 0u);

    gi.Destroy();

    volumes.Destroy();
}

TEST(SurfaceGeometryTest, GenerateSmoothTangentsAveragesSharedCornersAndPreservesAuthored)
{
    HeapVector<asset::Vertex> vertices(4u);
    // Two angled triangles sharing edge (0, 2) with smooth averaged normals along the crease.
    vertices[0].pos     = Vec4(0.0f, 0.0f, 0.0f, 1.0f);
    vertices[0].normal  = Vec4(glm::normalize(Vec3(0.0f, 0.0f, 1.0f)), 0.0f);
    vertices[0].uv0     = Vec2(0.5f, 0.0f);

    vertices[1].pos     = Vec4(-1.0f, 0.0f, -0.5f, 1.0f);
    vertices[1].normal  = Vec4(glm::normalize(Vec3(-0.5f, 0.0f, 1.0f)), 0.0f);
    vertices[1].uv0     = Vec2(0.0f, 0.0f);

    vertices[2].pos     = Vec4(0.0f, 1.0f, 0.0f, 1.0f);
    vertices[2].normal  = Vec4(glm::normalize(Vec3(0.0f, 0.0f, 1.0f)), 0.0f);
    vertices[2].uv0     = Vec2(0.5f, 1.0f);

    vertices[3].pos     = Vec4(1.0f, 0.0f, -0.5f, 1.0f);
    vertices[3].normal  = Vec4(glm::normalize(Vec3(0.5f, 0.0f, 1.0f)), 0.0f);
    vertices[3].uv0     = Vec2(1.0f, 0.0f);
    vertices[3].tangent = Vec4(0.0f, 1.0f, 0.0f, -1.0f); // Authored tangent must stay untouched.

    const HeapVector<uint32_t> indices{1u, 0u, 2u, 0u, 3u, 2u};
    asset::GenerateSmoothTangents(vertices, indices, 0u, static_cast<uint32_t>(indices.size()), {});

    // Shared crease vertices average the left (+X/+Z) and right (+X/-Z) faces into smooth +X tangents.
    for (uint32_t idx : {0u, 2u})
    {
        const Vec3 t(vertices[idx].tangent);
        EXPECT_NEAR(glm::length(t), 1.0f, 1e-4f);
        EXPECT_NEAR(glm::dot(t, Vec3(vertices[idx].normal)), 0.0f, 1e-4f);
        EXPECT_NEAR(t.x, 1.0f, 1e-4f);
        EXPECT_NEAR(t.y, 0.0f, 1e-4f);
        EXPECT_NEAR(t.z, 0.0f, 1e-4f);
        EXPECT_FLOAT_EQ(vertices[idx].tangent.w, 1.0f);
    }
    EXPECT_EQ(vertices[3].tangent, Vec4(0.0f, 1.0f, 0.0f, -1.0f));

    // Rotating the UV transform by 90 degrees rotates the generated tangent from +X to -Y.
    vertices[0].tangent = Vec4(0.0f);
    vertices[1].tangent = Vec4(0.0f);
    vertices[2].tangent = Vec4(0.0f);
    asset::TangentUVTransform rotatedUV;
    rotatedUV.row0 = Vec4(0.0f, -1.0f, 0.0f, 0.0f);
    rotatedUV.row1 = Vec4(1.0f, 0.0f, 0.0f, 0.0f);
    asset::GenerateSmoothTangents(vertices, indices, 0u, static_cast<uint32_t>(indices.size()), {}, rotatedUV);
    EXPECT_NEAR(vertices[0].tangent.x, 0.0f, 1e-4f);
    EXPECT_NEAR(vertices[0].tangent.y, -1.0f, 1e-4f);
    EXPECT_FLOAT_EQ(vertices[0].tangent.w, 1.0f);
}

#include "Modules/SceneCullingGraphTests.inl"
#include "Modules/SceneShadowRendererTests.inl"
#include "Modules/SceneTextureImportTests.inl"
#include "Modules/SpatialTextureSamplingTests.inl"
#include "Modules/SceneResourceLifetimeTests.inl"
#include "Modules/SceneRayQueryTests.inl"
#include "Modules/BuiltinCubeTests.inl"
#include "Modules/RHIThreadingTests.inl"
#include "Modules/RHIProductionTests.inl"
