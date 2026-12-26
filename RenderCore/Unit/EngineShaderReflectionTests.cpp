#include <spirv_reflect.h>
#include "ZenRHI/RHIShaderUtil.h"
#include <filesystem>
#include <limits>
#include "Platform/FileSystem.h"
#include <gtest/gtest.h>
#include "AssetLib/Types.h"
#include "ZenRender/Features/Shared/GI.h"
#include "ZenRender/Features/Shared/PerPixelGI.h"
#include "ZenRender/Features/Shared/RadianceCache.h"
#include "SceneGraph/Material.h"

using namespace zen;

namespace
{
// These tests exercise parsing and layout rules without a device, so no device set limit applies.
constexpr uint32_t kNoDeviceSetLimit = std::numeric_limits<uint32_t>::max();
} // namespace

TEST(ShaderReflectionTests, RasterAndGIKeepMaterialNormalEncodingLayout)
{
    for (const char* path : {"SceneRenderer/offscreen.frag.spv", "DistanceField/distance_field_coverage.comp.spv"})
    {
        SCOPED_TRACE(path);
        const HeapVector<uint8_t> code = platform::FileSystem::LoadSpvFile(path);
        ASSERT_FALSE(code.empty());
        SpvReflectShaderModule module{};
        ASSERT_EQ(spvReflectCreateShaderModule(code.size(), code.data(), &module), SPV_REFLECT_RESULT_SUCCESS);
        bool found = false;
        for (uint32_t index = 0; index < module.descriptor_binding_count; ++index)
        {
            const SpvReflectDescriptorBinding& binding = module.descriptor_bindings[index];
            if (binding.type_description != nullptr && binding.type_description->type_name != nullptr
                && std::strcmp(binding.type_description->type_name, "MaterialBuffer") == 0)
            {
                found = true;
                EXPECT_EQ(binding.block.member_count, 1u);
                if (binding.block.member_count == 1)
                {
                    const SpvReflectBlockVariable& material = binding.block.members[0];
                    EXPECT_NE(material.type_description, nullptr);
                    if (material.type_description != nullptr)
                    {
                        EXPECT_EQ(material.type_description->traits.array.stride, sizeof(sg::MaterialData));
                    }
                    bool foundFlags    = false;
                    bool foundFeatures = false;
                    bool foundSampling = false;
                    for (uint32_t member = 0; member < material.member_count; ++member)
                    {
                        const SpvReflectBlockVariable& field = material.members[member];
                        if (field.name != nullptr && std::strcmp(field.name, "normalEncoding") == 0)
                        {
                            foundFlags = true;
                            EXPECT_EQ(field.offset, offsetof(sg::MaterialData, normalEncoding));
                            EXPECT_EQ(field.size, 16u);
                        }
                        if (field.name != nullptr && std::strcmp(field.name, "featureTextures") == 0)
                        {
                            foundFeatures = true;
                            EXPECT_EQ(field.offset, offsetof(sg::MaterialData, featureTextures));
                        }
                    }
                    for (uint32_t member = 0; member < material.member_count; ++member)
                    {
                        const SpvReflectBlockVariable& field = material.members[member];
                        if (field.name != nullptr && std::strcmp(field.name, "textureSampling") == 0)
                        {
                            foundSampling = true;
                            EXPECT_EQ(field.offset, offsetof(sg::MaterialData, textureSampling));
                            EXPECT_EQ(field.size, 16u);
                        }
                        if (field.name != nullptr && std::strcmp(field.name, "textureTransforms") == 0)
                        {
                            EXPECT_EQ(field.type_description->traits.array.stride, sizeof(sg::TextureTransformData));
                            ASSERT_EQ(field.member_count, 3u);
                            EXPECT_EQ(field.members[2].offset, offsetof(sg::TextureTransformData, atlasRegion));
                        }
                    }
                    EXPECT_TRUE(foundSampling);
                    EXPECT_TRUE(foundFlags);
                    EXPECT_TRUE(foundFeatures);
                }
            }
        }
        EXPECT_TRUE(found);
        spvReflectDestroyShaderModule(&module);
    }
}

TEST(ShaderReflectionTests, SceneShadersKeepEveryBindingInItsDescriptorSet)
{
    RefCountPtr<zen::RHIShaderGroupSPIRV> spirv = MakeRefCountPtr<RHIShaderGroupSPIRV>();

    spirv->SetStageSPIRV(RHIShaderStage::eVertex, platform::FileSystem::LoadSpvFile("SceneRenderer/offscreen.vert.spv"));

    spirv->SetStageSPIRV(RHIShaderStage::eFragment, platform::FileSystem::LoadSpvFile("SceneRenderer/offscreen.frag.spv"));

    RHIShaderGroupInfo info{};

    EXPECT_TRUE(RHIShaderUtil::ReflectShaderGroupInfo(spirv, kNoDeviceSetLimit, info));

    ASSERT_EQ(info.SRDTable.size(), 2u);

    ASSERT_EQ(info.SRDTable[0].size(), 2u);

    ASSERT_EQ(info.SRDTable[1].size(), 5u);

    for (const RHIShaderResourceDescriptor& heap : info.SRDTable[0])
    {
        EXPECT_EQ(heap.set, kGlobalBindlessHeapIndex);

        EXPECT_TRUE(heap.bindless);

        EXPECT_TRUE(heap.stageFlags.HasFlag(RHIShaderStageFlagBits::eVertex));

        EXPECT_TRUE(heap.stageFlags.HasFlag(RHIShaderStageFlagBits::eFragment));

        if (heap.name == "uTexture2DHeap")
        {
            EXPECT_EQ(heap.binding, ZEN_BINDLESS_HEAP_BINDING_TEXTURE2D);

            EXPECT_EQ(heap.type, RHIShaderResourceType::eTexture);
        }
        else
        {
            EXPECT_EQ(heap.name, "uSamplerHeap");

            EXPECT_EQ(heap.binding, ZEN_BINDLESS_HEAP_BINDING_SAMPLER);

            EXPECT_EQ(heap.type, RHIShaderResourceType::eSampler);
        }
    }

    for (uint32_t binding = 0; binding < 4; ++binding)
    {
        EXPECT_EQ(info.SRDTable[1][binding].set, 1u);

        EXPECT_EQ(info.SRDTable[1][binding].binding, binding);
    }

    const RHIShaderResourceDescriptor& uv = info.SRDTable[1][3];

    EXPECT_EQ(uv.name, "UVBuffer");

    EXPECT_EQ(uv.type, RHIShaderResourceType::eStorageBuffer);

    EXPECT_FALSE(uv.writable);

    EXPECT_TRUE(uv.stageFlags.HasFlag(RHIShaderStageFlagBits::eVertex));

    EXPECT_FALSE(uv.stageFlags.HasFlag(RHIShaderStageFlagBits::eFragment));

    const RHIShaderResourceDescriptor& sampling = info.SRDTable[1][4];
    EXPECT_EQ(sampling.name, "uMaterialSampling");
    EXPECT_EQ(sampling.set, 1u);
    EXPECT_EQ(sampling.binding, 8u);
    EXPECT_EQ(sampling.type, RHIShaderResourceType::eUniformBuffer);
    EXPECT_TRUE(sampling.stageFlags.HasFlag(RHIShaderStageFlagBits::eFragment));
    EXPECT_FALSE(sampling.stageFlags.HasFlag(RHIShaderStageFlagBits::eVertex));
}

namespace
{
RHIShaderGroupInfo ReflectStage(RHIShaderStage stage, const char* path)
{
    RefCountPtr<zen::RHIShaderGroupSPIRV> spirv = MakeRefCountPtr<RHIShaderGroupSPIRV>();

    spirv->SetStageSPIRV(stage, platform::FileSystem::LoadSpvFile(path));

    RHIShaderGroupInfo info{};

    EXPECT_TRUE(RHIShaderUtil::ReflectShaderGroupInfo(spirv, kNoDeviceSetLimit, info));

    return info;
}

const RHIShaderResourceDescriptor* FindBinding(const RHIShaderGroupInfo& info, NameID name)
{
    const RHIShaderResourceDescriptor* pResult = nullptr;

    for (std::vector<zen::RHIShaderResourceDescriptor> const& set : info.SRDTable)
    {
        for (zen::RHIShaderResourceDescriptor const& binding : set)
        {
            if (binding.name == std::string_view(name))
            {
                pResult = &binding;

                break;
            }
        }

        if (pResult != nullptr)
        {
            break;
        }
    }

    return pResult;
}

void ExpectWritable(const RHIShaderGroupInfo& info, NameID name, bool writable)
{
    SCOPED_TRACE(name.CStr());

    const RHIShaderResourceDescriptor* binding = FindBinding(info, name);

    ASSERT_NE(binding, nullptr);

    EXPECT_EQ(binding->writable, writable);
}
} // namespace


TEST(ShaderReflectionTests, TemporalReSTIRReadsHistoryAndWritesAnIndependentReservoir)
{
    const RHIShaderGroupInfo temporal = ReflectStage(RHIShaderStage::eCompute, "GI/per_pixel_restir.comp.spv");
    ExpectWritable(temporal, "ReceiverReservoirs", false);
    ExpectWritable(temporal, "UpdatedReservoirs", true);
    const RHIShaderGroupInfo spatial = ReflectStage(RHIShaderStage::eCompute, "GI/per_pixel_restir_spatial.comp.spv");
    ExpectWritable(spatial, "ReceiverReservoirs", false);
    EXPECT_EQ(FindBinding(spatial, "UpdatedReservoirs"), nullptr);
    ExpectWritable(spatial, "diffuseBounce", true);
}

TEST(ShaderReflectionTests, GBufferKeepsTheFullSceneVertexStride)
{
    const RHIShaderGroupInfo gbuffer = ReflectStage(RHIShaderStage::eVertex, "SceneRenderer/offscreen.vert.spv");

    EXPECT_EQ(gbuffer.vertexBindingStride, sizeof(asset::Vertex));
}

TEST(ShaderReflectionTests, SceneShadowsKeepTheMeshVertexLayoutAndUniformContract)
{
    const RHIShaderGroupInfo shadow = ReflectStage(RHIShaderStage::eVertex, "ShadowMapping/scene_shadow.vert.spv");

    EXPECT_EQ(shadow.vertexBindingStride, sizeof(asset::Vertex));

    const size_t offsets[] = {offsetof(asset::Vertex, pos),     offsetof(asset::Vertex, normal),
                              offsetof(asset::Vertex, tangent), offsetof(asset::Vertex, uv0),
                              offsetof(asset::Vertex, uv1),     offsetof(asset::Vertex, joint0),
                              offsetof(asset::Vertex, weight0), offsetof(asset::Vertex, color)};

    ASSERT_EQ(shadow.vertexInputAttributes.size(), std::size(offsets));

    for (uint32_t index = 0; index < std::size(offsets); ++index)
    {
        EXPECT_EQ(shadow.vertexInputAttributes[index].location, index);

        EXPECT_EQ(shadow.vertexInputAttributes[index].offset, offsets[index]);
    }

    EXPECT_GE(shadow.pushConstants.size, 2u * sizeof(uint32_t));

    ASSERT_NE(FindBinding(shadow, "uShadowFace"), nullptr);

    EXPECT_EQ(FindBinding(shadow, "uShadowFace")->blockSize, 80u);
}

TEST(ShaderReflectionTests, HybridForwardLayersReadDeferredReceiverVisibility)
{
    for (const char* path :
         {"SceneRenderer/forward_material_shadows.frag.spv", "SceneRenderer/forward_material_shadows_capture.frag.spv",
          "SceneRenderer/forward_material_hybrid.frag.spv", "SceneRenderer/forward_material_hybrid_capture.frag.spv"})
    {
        SCOPED_TRACE(path);

        const RHIShaderGroupInfo info                 = ReflectStage(RHIShaderStage::eFragment, path);

        const RHIShaderResourceDescriptor* visibility = FindBinding(info, "receiverLightVisibility");

        ASSERT_NE(visibility, nullptr);

        EXPECT_EQ(visibility->type, RHIShaderResourceType::eSamplerWithTexture);

        EXPECT_EQ(visibility->set, 4u);

        EXPECT_EQ(visibility->binding, 4u);

        EXPECT_FALSE(visibility->writable);
    }

    // Hybrid layers reuse exact shadow-map visibility as well as hardware shadow rays.
    // Ordinary forward materials do not consume the deferred receiver's visibility.
    const RHIShaderGroupInfo info = ReflectStage(RHIShaderStage::eFragment, "SceneRenderer/forward_material.frag.spv");
    EXPECT_EQ(FindBinding(info, "receiverLightVisibility"), nullptr);
}

// Deferred lighting writes the receivers' shadow-ray results to color location 1 only in the
// visibility variants, which DeferredLightingRenderer selects when a decal will read them.
TEST(ShaderReflectionTests, OnlyVisibilityVariantsExportDeferredShadowRays)
{
    for (const char* name : {"hybrid_gi_shadows", "hybrid_gi_shadows_capture"})
    {
        for (bool visibility : {false, true})
        {
            const std::string path = std::string("SceneRenderer/") + name + (visibility ? "_visibility" : "") + ".frag.spv";

            SCOPED_TRACE(path);

            const HeapVector<uint8_t> code = platform::FileSystem::LoadSpvFile(path);

            SpvReflectShaderModule module{};

            ASSERT_EQ(spvReflectCreateShaderModule(code.size(), code.data(), &module), SPV_REFLECT_RESULT_SUCCESS);

            uint32_t count = 0;

            EXPECT_EQ(spvReflectEnumerateOutputVariables(&module, &count, nullptr), SPV_REFLECT_RESULT_SUCCESS);

            HeapVector<SpvReflectInterfaceVariable*> outputs(count, nullptr);

            EXPECT_EQ(spvReflectEnumerateOutputVariables(&module, &count, outputs.data()), SPV_REFLECT_RESULT_SUCCESS);

            bool color      = false;

            bool shadowRays = false;

            for (const SpvReflectInterfaceVariable* output : outputs)
            {
                color      = color || output->location == 0;

                shadowRays = shadowRays || output->location == 1;
            }

            EXPECT_TRUE(color);

            EXPECT_EQ(shadowRays, visibility);

            spvReflectDestroyShaderModule(&module);
        }
    }
}

namespace
{
RHIShaderStage ShippedShaderStage(const std::filesystem::path& source)
{
    const std::string extension = source.extension().string();
    RHIShaderStage    stage     = RHIShaderStage::eMax;
    if (extension == ".vert")
    {
        stage = RHIShaderStage::eVertex;
    }
    else if (extension == ".frag")
    {
        stage = RHIShaderStage::eFragment;
    }
    else if (extension == ".comp")
    {
        stage = RHIShaderStage::eCompute;
    }
    else if (extension == ".geom")
    {
        stage = RHIShaderStage::eGeometry;
    }
    else if (extension == ".rgen")
    {
        stage = RHIShaderStage::eRayGeneration;
    }
    else if (extension == ".rmiss")
    {
        stage = RHIShaderStage::eMiss;
    }
    else if (extension == ".rchit")
    {
        stage = RHIShaderStage::eClosestHit;
    }
    else if (extension == ".rahit")
    {
        stage = RHIShaderStage::eAnyHit;
    }
    else if (extension == ".rcall")
    {
        stage = RHIShaderStage::eCallable;
    }
    return stage;
}
// Walk the sources in each package so stale SPIR-V from deleted sources is ignored.
void CheckShippedShaders(const std::filesystem::path& sources)
{
    std::error_code                               error;
    std::filesystem::recursive_directory_iterator entry(sources, error);
    ASSERT_FALSE(error) << sources.string() << ": " << error.message();
    uint32_t checked = 0;
    for (; !error && entry != std::filesystem::recursive_directory_iterator(); entry.increment(error))
    {
        const RHIShaderStage stage = ShippedShaderStage(entry->path());
        if (stage != RHIShaderStage::eMax && entry->is_regular_file(error))
        {
            const std::string relative = std::filesystem::relative(entry->path(), sources, error).generic_string() + ".spv";
            SCOPED_TRACE(relative);
            ASSERT_FALSE(error) << error.message();
            platform::FileLoadError loadError = platform::FileLoadError::eNone;
            RHIShaderGroupSPIRVPtr  spirv     = MakeRefCountPtr<RHIShaderGroupSPIRV>();
            spirv->SetStageSPIRV(stage, platform::FileSystem::LoadSpvFile(relative, &loadError));
            ASSERT_EQ(loadError, platform::FileLoadError::eNone) << "compiled shader is missing";
            RHIShaderGroupInfo info{};
            ASSERT_TRUE(RHIShaderUtil::ReflectShaderGroupInfo(spirv, kNoDeviceSetLimit, info));
            info.name = NameID(relative);
            EXPECT_TRUE(RHIShaderUtil::ValidateShaderLayout(info, kNoDeviceSetLimit));
            ++checked;
        }
    }
    EXPECT_FALSE(error) << error.message();
    EXPECT_GT(checked, 0u);
}
} // namespace

// Per-stage rules over every compiled source. Cross-stage names are checked when the native
// suite creates every registered program (VulkanPresentationReviewTests.cpp).
TEST(ShaderReflectionTests, ShippedShaderLayoutsRespectGlobalHeapContract)
{
    CheckShippedShaders(ZEN_RENDER_SHADER_DIR);
    CheckShippedShaders(ZEN_APP_SHADER_DIR);
}

TEST(ShaderReflectionTests, RadianceCacheShaderABIAndVariantLayouts)
{
    // 1. Consumer shaders: readonly DiffuseCache @ set 1 binding 148, no DiffuseUpdates,
    // specialization constant ID 12 (kUseDiffuseCache), and uPerPixelData @ set 1 binding 80 (48 B).
    const char* consumers[] = {"GI/per_pixel_diffuse_shade.comp.spv", "GI/per_pixel_restir.comp.spv",
                               "GI/per_pixel_specular_shade.comp.spv", "GI/per_pixel_specular_shade.comp.queued.spv",
                               "GI/per_pixel_specular_last.comp.spv"};
    for (const char* path : consumers)
    {
        SCOPED_TRACE(path);
        const RHIShaderGroupInfo           info  = ReflectStage(RHIShaderStage::eCompute, path);
        const RHIShaderResourceDescriptor* cache = FindBinding(info, "DiffuseCache");
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->set, 1u);
        EXPECT_EQ(cache->binding, 148u);
        EXPECT_EQ(cache->type, RHIShaderResourceType::eStorageBuffer);
        EXPECT_FALSE(cache->writable);
        EXPECT_EQ(FindBinding(info, "DiffuseUpdates"), nullptr);

        const RHIShaderResourceDescriptor* pixelData = FindBinding(info, "uPerPixelData");
        ASSERT_NE(pixelData, nullptr);
        EXPECT_EQ(pixelData->set, 1u);
        EXPECT_EQ(pixelData->binding, 80u);
        EXPECT_EQ(pixelData->blockSize, 48u);

        bool hasCacheSpecId = false;
        for (const RHIShaderSpecializationConstant& constant : info.specializationConstants)
        {
            if (constant.constantId == 12u)
            {
                hasCacheSpecId = true;
                break;
            }
        }
        EXPECT_TRUE(hasCacheSpecId);

        // Verify exact std140 member offsets of uPerPixelData via SPIRV-Reflect.
        const HeapVector<uint8_t> code = platform::FileSystem::LoadSpvFile(path);
        ASSERT_FALSE(code.empty());
        SpvReflectShaderModule module{};
        ASSERT_EQ(spvReflectCreateShaderModule(code.size(), code.data(), &module), SPV_REFLECT_RESULT_SUCCESS);
        bool checkedPerPixelData = false;
        for (uint32_t i = 0u; i < module.descriptor_binding_count; ++i)
        {
            const SpvReflectDescriptorBinding& binding = module.descriptor_bindings[i];
            if (binding.set == 1u && binding.binding == 80u)
            {
                checkedPerPixelData = true;
                EXPECT_EQ(binding.block.size, 48u);
                ASSERT_EQ(binding.block.member_count, 6u);
                EXPECT_EQ(binding.block.members[0].offset, 0u);  // residualEnvironment
                EXPECT_EQ(binding.block.members[1].offset, 4u);  // gatherFlags
                EXPECT_EQ(binding.block.members[2].offset, 8u);  // cacheStride
                EXPECT_EQ(binding.block.members[3].offset, 12u); // unitsPerMeter
                EXPECT_EQ(binding.block.members[4].offset, 16u); // environment
                EXPECT_EQ(binding.block.members[5].offset, 32u); // orientation
            }
        }
        EXPECT_TRUE(checkedPerPixelData);
        spvReflectDestroyShaderModule(&module);
    }

    // Queued specular variants preserve neighboring set 1 bindings 151 and 152.
    for (const char* path : {"GI/per_pixel_specular_shade.comp.queued.spv", "GI/per_pixel_specular_last.comp.spv"})
    {
        SCOPED_TRACE(path);
        const RHIShaderGroupInfo           info     = ReflectStage(RHIShaderStage::eCompute, path);
        const RHIShaderResourceDescriptor* dispatch = FindBinding(info, "ReflectionDispatch");
        const RHIShaderResourceDescriptor* tasks    = FindBinding(info, "ReflectionTasks");
        ASSERT_NE(dispatch, nullptr);
        ASSERT_NE(tasks, nullptr);
        EXPECT_EQ(dispatch->set, 1u);
        EXPECT_EQ(dispatch->binding, 151u);
        EXPECT_EQ(tasks->set, 1u);
        EXPECT_EQ(tasks->binding, 152u);
    }

    // 2. HashGrid update (both CAS and native FP32 atomic variants, plus stream/omm):
    // readonly DiffuseCache @ 148, writable DiffuseUpdates @ 149, readonly specularHits @ 150, uPerPixelData @ 80.
    const char* updateVariants[] = {"GI/RadianceCache/HashGrid/hash_grid_update.comp.spv",
                                    "GI/RadianceCache/HashGrid/hash_grid_update.comp.omm.spv",
                                    "GI/RadianceCache/HashGrid/hash_grid_update.comp.stream.spv",
                                    "GI/RadianceCache/HashGrid/hash_grid_update.comp.stream.omm.spv",
                                    "GI/RadianceCache/HashGrid/hash_grid_update.comp.atomic.spv",
                                    "GI/RadianceCache/HashGrid/hash_grid_update.comp.atomic.omm.spv",
                                    "GI/RadianceCache/HashGrid/hash_grid_update.comp.atomic.stream.spv",
                                    "GI/RadianceCache/HashGrid/hash_grid_update.comp.atomic.stream.omm.spv"};
    for (const char* path : updateVariants)
    {
        SCOPED_TRACE(path);
        const RHIShaderGroupInfo           info         = ReflectStage(RHIShaderStage::eCompute, path);
        const RHIShaderResourceDescriptor* cache        = FindBinding(info, "DiffuseCache");
        const RHIShaderResourceDescriptor* updates      = FindBinding(info, "DiffuseUpdates");
        const RHIShaderResourceDescriptor* specularHits = FindBinding(info, "specularHits");
        const RHIShaderResourceDescriptor* pixelData    = FindBinding(info, "uPerPixelData");
        const RHIShaderResourceDescriptor* guides       = FindBinding(info, "uDirectionGuides");
        ASSERT_NE(cache, nullptr);
        ASSERT_NE(updates, nullptr);
        ASSERT_NE(specularHits, nullptr);
        ASSERT_NE(pixelData, nullptr);
        ASSERT_NE(guides, nullptr);
        EXPECT_EQ(cache->set, 1u);
        EXPECT_EQ(cache->binding, 148u);
        EXPECT_FALSE(cache->writable);
        EXPECT_EQ(updates->set, 1u);
        EXPECT_EQ(updates->binding, 149u);
        EXPECT_TRUE(updates->writable);
        EXPECT_EQ(specularHits->set, 1u);
        EXPECT_EQ(specularHits->binding, 150u);
        EXPECT_FALSE(specularHits->writable);
        EXPECT_EQ(pixelData->set, 1u);
        EXPECT_EQ(pixelData->binding, 80u);
        EXPECT_EQ(pixelData->blockSize, 48u);
        EXPECT_EQ(guides->blockSize, 20u * ZEN_GI_DIRECTION_GUIDES + 16u + 20u * ZEN_GI_LAMP_SLOTS
                                         + 32u * ZEN_GI_EMISSIVE_GUIDES + 16u + 64u * (ZEN_GI_VIRTUAL_GUIDES + 1u));
    }

    // 3. HashGrid resolve: writable DiffuseCache @ 148, writable DiffuseUpdates @ 149, 12-byte push constants.
    {
        const char*                        path    = "GI/RadianceCache/HashGrid/hash_grid_resolve.comp.spv";
        const RHIShaderGroupInfo           info    = ReflectStage(RHIShaderStage::eCompute, path);
        const RHIShaderResourceDescriptor* cache   = FindBinding(info, "DiffuseCache");
        const RHIShaderResourceDescriptor* updates = FindBinding(info, "DiffuseUpdates");
        ASSERT_NE(cache, nullptr);
        ASSERT_NE(updates, nullptr);
        EXPECT_EQ(cache->set, 1u);
        EXPECT_EQ(cache->binding, 148u);
        EXPECT_TRUE(cache->writable);
        EXPECT_EQ(updates->set, 1u);
        EXPECT_EQ(updates->binding, 149u);
        EXPECT_TRUE(updates->writable);
        EXPECT_EQ(info.pushConstants.size, 3u * sizeof(uint32_t));
    }
}
