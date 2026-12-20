#include <spirv_reflect.h>
#include "ZenRHI/RHIShaderUtil.h"
#include <filesystem>
#include <limits>
#include "Platform/FileSystem.h"
#include <gtest/gtest.h>
#include "AssetLib/Types.h"
#include "ZenRender/Features/Shared/VoxelGI.h"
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
    std::error_code             error;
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
