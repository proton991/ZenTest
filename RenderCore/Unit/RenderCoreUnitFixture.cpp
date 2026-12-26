#include "RenderCoreUnitFixture.h"
#include "Graphics/RenderCore/GeometryStreaming.h"
#include "Graphics/RenderCore/WorldStreaming.h"
#include "ZenRender/Features/WorkspaceFeature.h"
#include "ZenRender/Features/SkyboxFeature.h"
#include "ZenRender/Features/SceneCullingFeature.h"
#include "ZenRender/Features/GBufferFeature.h"
#include "ZenRender/Features/LightingFeature.h"
#include "ZenRender/Features/ForwardFeature.h"
#include "ZenRender/Features/ToneMappingFeature.h"

namespace zen::test::rc_unit
{
std::unordered_map<std::string, asset::TextureInfo> textureFiles;
SceneInputs                                         sceneInputs;

testing::AssertionResult RenderCoreTest::RecordSkybox(RenderGraph&      graph,
                                                      SkyboxRenderer&   skybox,
                                                      RenderScene&      scene,
                                                      const RenderView& view)
{
    RenderFeatureRegistry registry;
    Renderer              renderer(device->GetRDGContext());
    RenderPipeline        pipeline;
    pipeline.inputs = {RenderPort::Host<SceneSelection>("selection"), RenderPort::Host<RenderView>("view"),
                       RenderPort::Host<ScenePresentation>("presentation"), RenderPort::Host<SkyboxRenderer*>("skybox")};
    const RenderConnection selection{"selection", {{}, "selection"}};
    const RenderConnection viewPort{"view", {{}, "view"}};
    pipeline.steps = {
        {"Workspace", "Workspace", {selection, viewPort, {"presentation", {{}, "presentation"}}}},
        {"Skybox", "Skybox", {selection, viewPort, {"skybox", {{}, "skybox"}}, {"color", {"Workspace", "color"}}}}};
    pipeline.results = {{"Skybox", "color"}};
    const DebugSelection    debug{};
    const SceneSelection    selected{&scene, debug};
    const ScenePresentation presentation{};
    SkyboxRenderer*         environment = &skybox;
    const RenderInput       inputs[]{RenderInput::Bind("selection", selected), RenderInput::Bind("view", view),
                                     RenderInput::Bind("presentation", presentation), RenderInput::Bind("skybox", environment)};
    const bool              recorded = registry.Register(WorkspaceFeature::Type()) && registry.Register(SkyboxFeature::Type())
                                    && renderer.Configure(pipeline, registry) && renderer.AddView(view.historyId)
                                    && renderer.Build(graph, view.historyId, inputs);
    return recorded ? testing::AssertionSuccess() : testing::AssertionFailure() << renderer.GetError();
}

GBufferTextures RenderCoreTest::RecordGBuffer(RenderGraph&              graph,
                                              DeferredLightingRenderer& renderer,
                                              RenderScene&              scene,
                                              const RenderView&         view,
                                              bool                      hybrid)
{
    const GBufferDraws draws = SceneCullingFeature::Cull(graph, renderer, scene, view, hybrid);
    return GBufferFeature::Draw(graph, renderer, scene, view, draws);
}

void RenderCoreTest::RecordPBR(RenderGraph&              graph,
                               DeferredLightingRenderer& renderer,
                               RenderScene&              scene,
                               const RenderView&         view)
{
    const GBufferTextures surfaces = RecordGBuffer(graph, renderer, scene, view);
    const RDGTexture      color    = graph.GetResourceManager()->ImportTexture(view.color);
    const LightingSources sources{};
    const LightingPath    path = LightingFeature::Shade(graph, renderer, scene, view, surfaces, sources, color);
    const ForwardColor    forward =
        path.forward ? ForwardFeature::Draw(graph, renderer, scene, view, surfaces, path) : ForwardColor{};
    ToneMappingFeature::Resolve(graph, renderer, scene, view, sources, forward, color);
}

void RegisterReflectedShader(TestRHI& rhi, NameID name, RHIShaderCreateInfo info)
{
    if (!info.spirv && !info.stageFlags.IsEmpty())
    {
        info.spirv = MakeRefCountPtr<RHIShaderGroupSPIRV>();
        for (uint32_t i = 0; i < ToUnderlying(RHIShaderStage::eMax); ++i)
        {
            const RHIShaderStage stage = static_cast<RHIShaderStage>(i);
            if (info.stageFlags.HasFlag(RHIShaderStageToFlagBits(stage)))
            {
                info.spirv->SetStageSPIRV(stage, platform::FileSystem::LoadSpvFile(info.spirvFileName[i]));
            }
        }
    }
    rhi.reflectedShaderInfos[name] = std::move(info);
}

ShaderProgram* CreateTestShaderProgram(RenderDevice* device, NameID name)
{
    ShaderProgram* program = device->GetShaderProgramManager().CreateShaderProgram(name);

    EXPECT_TRUE(program->Init());

    return program;
}

void RenderCoreTest::SetUp()
{
    InitializeDevice(nullptr);
}

void RenderCoreTest::InitializeDevice(RHIViewport*              viewport,
                                      uint32_t                  frameCount,
                                      RHIExecutionMode          mode,
                                      AsyncComputeMode          asyncMode,
                                      RHIQueueCapabilities      queues,
                                      RHIQueueCopyCapabilities  computeCopy,
                                      RHIRayQueryCapabilities   rayQuery,
                                      RHIRayTracingCapabilities rayTracing)
{
    textureFiles.clear();

    sceneInputs                      = {};

    rhi                              = ZEN_NEW() TestRHI(destroyed);

    rhi->submissionQueueCapabilities = queues;

    rhi->computeCopy                 = computeCopy;

    rhi->info.rayQuery               = rayQuery;

    rhi->info.rayTracing             = rayTracing;

    // Desktop compute limits, which distance-field construction requires.
    rhi->info.maxComputeWorkGroupInvocations = 1024;

    rhi->info.maxComputeWorkGroupSize        = {1024, 1024, 64};

    device                                   = ZEN_NEW() RenderDevice(MakeUnique<RHICommandListExecutor>(rhi, mode, frameCount),
                                                                      asyncMode == AsyncComputeMode::eAuto, SPV_SHADER_PATH);
    ConfigureShaderVariants(*device, RenderConfig::GetInstance().hybridHitStream);
    device->Init(viewport);
}

void RenderCoreTest::TearDown()
{
    device->Destroy();

    ZEN_DELETE(device);
}

TestBuffer* RenderCoreTest::Buffer(uint32_t size)
{
    RHIBufferCreateInfo info{};

    info.size       = size;

    info.usageFlags = 0x1ff; // This fixture serves all buffer roles; restricted-usage tests create their own.

    return static_cast<TestBuffer*>(rhi->CreateBuffer(info));
}

RHITexture* RenderCoreTest::Texture(uint32_t mipmaps)
{
    RHITextureCreateInfo info{};

    info.format = DataFormat::eR8G8B8A8UNORM;

    info.type   = RHITextureType::e2D;

    info.width = info.height = 8;

    info.mipmaps             = mipmaps;

    info.usageFlags.SetFlags(RHITextureUsageFlagBits::eTransferDst, RHITextureUsageFlagBits::eTransferSrc,
                             RHITextureUsageFlagBits::eSampled, RHITextureUsageFlagBits::eStorage,
                             RHITextureUsageFlagBits::eColorAttachment);

    return rhi->CreateTexture(info);
}

void RenderCoreTest::AllocateRendererInputs(int                      epoch,
                                            TestViewport&            viewport,
                                            HeapVector<RHIBuffer*>&  ownedBuffers,
                                            HeapVector<RHITexture*>& ownedTextures)
{
    sceneInputs.vertices  = Buffer();

    sceneInputs.indices   = Buffer();

    sceneInputs.nodes     = Buffer();

    sceneInputs.materials = Buffer();

    sceneInputs.uv        = Buffer();

    for (RHIBuffer* buffer :
         {sceneInputs.vertices, sceneInputs.indices, sceneInputs.nodes, sceneInputs.materials, sceneInputs.uv})
    {
        ownedBuffers.push_back(buffer);
    }

    sceneInputs.textures.clear();

    for (int i = 0; i < 2 - epoch; ++i)
    {
        RHITexture* texture = Texture();

        ownedTextures.push_back(texture);

        sceneInputs.textures.push_back(texture->GetDefaultView());
    }

    for (RHITexture** texture : {&sceneInputs.environment.pSkybox, &sceneInputs.environment.pIrradiance,
                                 &sceneInputs.environment.pPrefiltered, &sceneInputs.environment.pLutBRDF})
    {
        *texture = Texture();

        ownedTextures.push_back(*texture);
    }

    RHITextureCreateInfo colorInfo{};

    colorInfo.format = DataFormat::eR8G8B8A8UNORM;

    colorInfo.type   = RHITextureType::e2D;

    colorInfo.width  = 8 + epoch * 8;

    colorInfo.height = 8 + epoch * 4;

    colorInfo.usageFlags.SetFlag(RHITextureUsageFlagBits::eColorAttachment);

    colorInfo.usageFlags.SetFlag(RHITextureUsageFlagBits::eTransferDst);

    viewport.color = rhi->CreateTexture(colorInfo);

    RHITextureCreateInfo depthInfo{};

    depthInfo.format = DataFormat::eD32SFloat;

    depthInfo.type   = RHITextureType::e2D;

    depthInfo.width  = colorInfo.width;

    depthInfo.height = colorInfo.height;

    depthInfo.usageFlags.SetFlag(RHITextureUsageFlagBits::eDepthStencilAttachment);

    viewport.depth = rhi->CreateTexture(depthInfo);

    ownedTextures.push_back(viewport.color);

    ownedTextures.push_back(viewport.depth);

    viewport.Resize(8 + epoch * 8, 8 + epoch * 4);
}

void RenderCoreEnvironmentTest::SetUp()
{
    InitializeDevice(&viewport);
    server = MakeUnique<RendererServer>(*device);
    // Submit renderer initialization separately so scene upload assertions see only scene copies.
    ASSERT_TRUE(device->GetUploadQueue()->Flush());
    rhi->graphics.textureCopies.clear();
    rhi->transfer.textureCopies.clear();
}

void RenderCoreEnvironmentTest::TearDown()
{
    viewport.ReleaseForTeardown();
    server.Reset();
    RenderCoreTest::TearDown();
}

} // namespace zen::test::rc_unit

namespace zen::asset
{
bool TextureLoader::LoadHDRCubemap(const std::string&, uint32_t&, HeapVector<Vec4>&, std::string&)
{
    return false;
}

void TextureLoader::LoadTexture2DFromFile(const std::string& file, TextureInfo* result)
{
    const std::string key = std::filesystem::path(file).lexically_normal().generic_string();

    *result               = textureFiles.contains(key) ? textureFiles.at(key) : TextureInfo{};
}
} // namespace zen::asset
namespace zen::rc
{
RenderScene::RenderScene(RenderDevice* device, const SceneData& data) :
    m_pRenderDevice(device),
    m_textures(sceneInputs.textureOwner ? std::move(*sceneInputs.textureOwner)
                                        : TextureManager(device, device->GetUploadQueue())),
    m_pScene(data.pScene),
    m_pCamera(data.pCamera)
{
    // Real scene indices exercise production ring ownership in the lifetime
    // tests. Other fixtures lend their own buffers and retain responsibility.
    if (data.pIndices && data.numIndices)
    {
        EXPECT_TRUE(
            m_indexBuffers.Update(*device, data.pIndices, data.numIndices * uint32_t(sizeof(uint32_t)), "fixture_indices"));
    }
    sceneInputs.textureOwner = nullptr;
    m_sceneBounds            = m_pScene->GetAABB();

    m_instanceTriangleRanges = sceneInputs.triangleRanges;
    m_nodesData.resize(m_instanceTriangleRanges.size());
    for (size_t index = 0; index < m_instanceTriangleRanges.size(); ++index)
    {
        m_triangleRecordCount          += m_instanceTriangleRanges[index].triangleCount;
        m_nodesData[index].modelMatrix  = Mat4(1);
    }
    m_pTriangleRecordBuffer = m_triangleRecordCount == 0 ? nullptr : sceneInputs.indices;

    if (!sceneInputs.materialsData.empty())
    {
        m_vertices          = sceneInputs.cpuVertices;
        m_indices           = sceneInputs.cpuIndices;
        m_materialsData     = sceneInputs.materialsData;
        m_materialRevisions = HeapVector<uint64_t>(m_materialsData.size(), m_surfaceRevision);
        m_nodesData.resize(m_pScene->GetRenderableCount());
        for (const sg::Node* node : m_pScene->GetRenderableNodes())
        {
            m_nodesData[node->GetRenderableIndex()] = node->GetData();
        }
    }

    PrepareBuffers();

    LoadSceneTextures();
}

void RenderScene::OnViewDispatched(bool, const RHISubmissionTicket&) {}

bool RenderScene::PrepareViewResources(uint32_t, uint32_t)
{
    return true;
}

bool RenderScene::Update()
{
    return true;
}

void RenderScene::PrepareBuffers() {}

bool RenderScene::PrepareTriangleRecords()
{
    return SceneResources::PrepareTriangleRecords();
}

RHIBuffer* RenderScene::GetIndexBuffer() const
{
    return m_indexBuffers.GetBuffer() ? m_indexBuffers.GetBuffer() : sceneInputs.indices;
}

// Ring-owned scene storage is replaced by fixture-owned buffers; the fixture releases them.
RHIBuffer* RenderScene::GetVertexBuffer() const
{
    return sceneInputs.vertices;
}

RHIBuffer* RenderScene::GetUVBuffer() const
{
    return sceneInputs.uv;
}

uint32_t RenderScene::GetUVSetCount() const
{
    return m_uvCoordinates.empty() ? 0u : static_cast<uint32_t>(m_uvCoordinates[0].x);
}

Vec2 RenderScene::GetVertexUV(uint32_t vertex, uint32_t set) const
{
    const uint32_t stride = GetUVSetCount();
    Vec2           uv(0);
    if (vertex < m_vertices.size() && set < stride)
    {
        uv = m_uvCoordinates[1 + size_t(vertex) * stride + set];
    }
    return uv;
}

RHIBuffer* RenderScene::GetNodesDataSSBO() const
{
    return sceneInputs.nodes;
}

RHIBuffer* RenderScene::GetMaterialsDataSSBO() const
{
    return sceneInputs.materials;
}

// The renderer facade above supplies synthetic node indices independently of assets.
uint64_t RenderScene::GetVertexGeneration() const
{
    return sceneInputs.vertexRing != nullptr ? sceneInputs.vertexRing->GetGeneration() : GetVertexBuffer()->GetStableId();
}

bool RenderScene::HasVertexGeneration(const RHIBuffer* buffer, uint64_t generation) const
{
    return sceneInputs.vertexRing != nullptr ? sceneInputs.vertexRing->ContainsGeneration(buffer, generation)
                                             : buffer != nullptr && buffer->GetStableId() == generation;
}

uint32_t RenderScene::GetInstanceMask(uint32_t) const
{
    return GI_STATIC;
}

bool RenderScene::IsGIEnclosureDisabled(uint32_t, uint32_t) const
{
    return false;
}

bool RenderScene::IsRestingDecal(uint32_t, uint32_t) const
{
    return false;
}

bool RenderScene::IsLightFixture(uint32_t, uint32_t) const
{
    return false;
}

bool RenderScene::SubMeshCastsShadows(uint32_t, uint32_t, const sg::SubMesh& subMesh) const
{
    return subMesh.castsShadows;
}

uint32_t RenderScene::GetRayMeshVariant(uint32_t) const
{
    return UINT32_MAX;
}

float RenderScene::GetInstanceOrientation(uint32_t instance) const
{
    float orientation = 1.0f;
    for (const sg::Node* node : m_pScene->GetRenderableNodes())
    {
        if (node->GetRenderableIndex() == instance)
        {
            orientation = node->GetData().surfaceScale.w;
        }
    }
    return orientation;
}

const HeapVector<RenderScene::ShadowCaster>& RenderScene::GetShadowCasters() const
{
    return sceneInputs.shadowCasters;
}

sg::AABB RenderScene::GetSubMeshWorldBounds(uint32_t instance, uint32_t) const
{
    return instance < sceneInputs.shadowCasters.size() ? sceneInputs.shadowCasters[instance].bounds : sg::AABB();
}

// This facade has no CPU geometry to commit; each commit stands for a changed frame.
bool RenderScene::CommitGeometryUpdates()
{
    ++m_geometryRevision;
    ++m_staticRevision;
    ++m_dynamicRevision;
    return true;
}

HeapVector<glm::uvec4> RenderScene::BuildTriangleRecords() const
{
    // This facade supplies GPU buffers, without CPU asset geometry.
    return {};
}

void RenderScene::LoadSceneTextures(const SceneTextureVisitor&, uint32_t, bool)
{
    m_sceneTextures = sceneInputs.textures;

    m_sceneSamplers = sceneInputs.samplers;

    *m_envTexture   = sceneInputs.environment;
}

const uint8_t* RenderScene::GetCameraUniformData() const
{
    return reinterpret_cast<const uint8_t*>(&sceneInputs.camera);
}

const uint8_t* RenderScene::GetSceneUniformData() const
{
    // Environment edits use the production setter; retain the injected camera/light data.
    sceneInputs.uniforms.environment = m_sceneUniformData.environment;

    return reinterpret_cast<const uint8_t*>(&sceneInputs.uniforms);
}

const uint8_t* RenderScene::GetIndirectSceneUniformData() const
{
    // Injected lights already carry the intensity GI should see.
    return GetSceneUniformData();
}
} // namespace zen::rc


static_assert(!std::is_convertible_v<RDGBuffer, RDGTexture>);
static_assert(!std::is_convertible_v<RDGTexture, RDGBuffer>);
static_assert(!std::is_constructible_v<RDGTexture, RDGResource>);
static_assert(!std::is_copy_constructible_v<RDGExtractedTexture>);
static_assert(!std::is_copy_constructible_v<RDGExtractedBuffer>);
static_assert(!std::is_constructible_v<RDGBuffer, RDGResource>);
static_assert(!std::is_assignable_v<RDGTexture&, RDGBuffer>);
static_assert(!std::is_assignable_v<RDGBuffer&, RDGTexture>);
static_assert(std::is_trivially_copyable_v<RDGResource>);
static_assert(std::is_trivially_copyable_v<RDGTexture>);
static_assert(std::is_trivially_copyable_v<RDGBuffer>);

int main(int argc, char** argv)
{
    zen::DefaultAllocator::EnableExitMemoryReport();
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
