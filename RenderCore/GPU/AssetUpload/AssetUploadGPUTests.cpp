#include "ZenRender/Runtime/RenderDevice.h"
#include "ZenRender/Runtime/ShaderProgram.h"
#include "ZenRender/Features/RendererUtils.h"
#include "Graphics/RenderCore/RenderConfig.h"
#include "Graphics/RenderCore/TextureManager.h"
#include <volk.h>
#include "ZenRHI/Vulkan/VulkanInterop.h"
#include "SceneGraph/Scene.h"
#include "SceneGraph/Material.h"
#include "SpatialQualificationFailure.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <filesystem>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace
{
using namespace zen;
using namespace zen::rc;
using zen::test::SpatialQualificationPipelineFailure;

// Two layers and two view formats, followed by their standalone counterparts
// and a duplicate logical binding. No processor dependency enters this target.
void BuildArrayAndReferenceTextures(sg::Scene& scene, DataFormat format)
{
    const uint8_t red[]   = {0x40, 0x32, 0x99, 0x42, 0x51, 0x28, 0x80, 0x40, 0, 0, 0, 0, 0, 0, 0, 0};
    const uint8_t green[] = {0x40, 0x85, 0x42, 0xab, 0xf5, 0x78, 0x40, 0x20, 0, 0, 0, 0, 0, 0, 0, 0};
    SharedPtr<asset::ImagePixels, MultiThreadCounter> layers[2];
    for (uint32_t layer = 0; layer < 2; ++layer)
    {
        layers[layer]              = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        asset::ImagePixels& pixels = *layers[layer];
        pixels.width               = 5;
        pixels.height              = 7;
        pixels.format              = static_cast<asset::Format>(format);
        for (uint32_t level = 0; level < 3; ++level)
        {
            uint64_t bytes = 0;
            ASSERT_TRUE(GetTextureFormatLevelSize(format, std::max(1u, 5u >> level), std::max(1u, 7u >> level), 1, bytes));
            pixels.mips.emplace_back(static_cast<size_t>(bytes), 0);
            HeapVector<uint8_t>& mip    = pixels.mips.back();
            const uint32_t       stride = GetTextureFormatBlockInfo(format).bytes;
            for (size_t offset = 0; offset < mip.size(); offset += stride)
            {
                if (format == DataFormat::eBC7UNORMBlock)
                {
                    std::memcpy(mip.data() + offset, (layer + level) % 2 == 0 ? red : green, 16);
                }
                else if (format == DataFormat::eR8G8B8A8UNORM)
                {
                    mip[offset]          = uint8_t(40 + layer * 120 + level * 5);
                    mip[offset + 1]      = uint8_t(180 - layer * 120);
                    mip[offset + 2]      = uint8_t(20 + level * 30);
                    const uint32_t pixel = static_cast<uint32_t>(offset / stride);
                    const uint32_t width = std::max(1u, 5u >> level);
                    mip[offset + 3]      = (pixel % width + pixel / width + layer) % 2 == 0 ? 20 : 230;
                }
                else
                {
                    mip[offset] = mip[offset + 1] = uint8_t(80 + layer * 80 + level * 4);
                    if (format == DataFormat::eBC5UNORMBlock)
                    {
                        mip[offset + 8] = mip[offset + 9] = uint8_t(100 + layer * 40);
                    }
                }
            }
        }
        pixels.bytes = pixels.mips[0];
    }
    SharedPtr<asset::ImagePixels, MultiThreadCounter> page = MakeShared<asset::ImagePixels, MultiThreadCounter>();
    page->width                                            = 5;
    page->height                                           = 7;
    page->format                                           = static_cast<asset::Format>(format);
    page->arrayLayers                                      = 2;
    for (uint32_t level = 0; level < 3; ++level)
    {
        page->mips.push_back(layers[0]->mips[level]);
        page->mips.back().push_back(layers[1]->mips[level]);
    }
    page->bytes = page->mips[0];
    for (uint32_t index = 0; index < 9; ++index)
    {
        const uint32_t         logical = index % 4;
        const uint32_t         layer   = logical / 2;
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("array_native_sample");
        texture->width                 = 5;
        texture->height                = 7;
        texture->pixels                = index < 4 || index == 8 ? page : layers[layer];
        texture->arrayLayer            = index < 4 || index == 8 ? layer : 0;
        texture->format                = static_cast<asset::Format>(format);
        if (logical % 2 != 0 && (format == DataFormat::eR8G8B8A8UNORM || format == DataFormat::eBC7UNORMBlock))
        {
            texture->format =
                format == DataFormat::eR8G8B8A8UNORM ? asset::Format::R8G8B8A8_SRGB : asset::Format::BC7_SRGB_BLOCK;
        }
        texture->interpretation = format == DataFormat::eBC5UNORMBlock ? asset::TextureInterpretation::NormalXYPositiveZ
                                                                       : asset::TextureInterpretation::Default;
        scene.AddComponent(std::move(texture));
    }
}

void BuildSpatialAndReferenceTextures(sg::Scene& scene)
{
    UniquePtr<sg::Sampler> sampler = MakeUnique<sg::Sampler>("spatial_linear_clamp");
    sampler->minFilter = sampler->magFilter = sampler->mipFilter = asset::TextureFilter::Linear;
    sampler->wrapS = sampler->wrapT = asset::SamplerAddressMode::ClampToEdge;
    scene.AddComponent(std::move(sampler));
    SharedPtr<asset::ImagePixels, MultiThreadCounter> tiles[2];
    SharedPtr<asset::ImagePixels, MultiThreadCounter> page = MakeShared<asset::ImagePixels, MultiThreadCounter>();
    page->width                                            = 32;
    page->height                                           = 16;
    page->format                                           = asset::Format::R8G8B8A8_UNORM;
    page->bytes                                            = HeapVector<uint8_t>(32 * 16 * 4, 255);
    const asset::ImageRegion regions[]                     = {{4, 4, 8, 4}, {20, 4, 4, 8}};
    for (uint32_t tile = 0; tile < 2; ++tile)
    {
        tiles[tile]                      = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        asset::ImagePixels&       pixels = *tiles[tile];
        const asset::ImageRegion& region = regions[tile];
        pixels.width                     = region.width;
        pixels.height                    = region.height;
        pixels.format                    = page->format;
        pixels.bytes.resize(pixels.width * pixels.height * 4);
        for (uint32_t y = 0; y < pixels.height; ++y)
        {
            for (uint32_t x = 0; x < pixels.width; ++x)
            {
                const size_t offset      = (y * pixels.width + x) * 4;
                pixels.bytes[offset]     = uint8_t(x * 31 + y * 17 + tile * 33);
                pixels.bytes[offset + 1] = uint8_t(y * 53 + x * 7 + tile * 19);
                pixels.bytes[offset + 2] = uint8_t(x * 11 + y * 29 + tile * 71);
                pixels.bytes[offset + 3] = (x + y + tile) % 2 == 0 ? 0 : 255;
            }
        }
        pixels.mips.push_back(pixels.bytes);
        for (int32_t y = -4; y < static_cast<int32_t>(region.height) + 4; ++y)
        {
            for (int32_t x = -4; x < static_cast<int32_t>(region.width) + 4; ++x)
            {
                const uint32_t sx  = static_cast<uint32_t>(std::clamp(x, 0, static_cast<int32_t>(region.width) - 1));
                const uint32_t sy  = static_cast<uint32_t>(std::clamp(y, 0, static_cast<int32_t>(region.height) - 1));
                const size_t   dst = ((region.y + y) * page->width + region.x + x) * 4;
                std::memcpy(page->bytes.data() + dst, pixels.bytes.data() + (sy * region.width + sx) * 4, 4);
            }
        }
    }
    page->mips.push_back(page->bytes);
    for (uint32_t index = 0; index < 9; ++index)
    {
        const uint32_t         logical = index % 4;
        const uint32_t         tile    = logical / 2;
        const bool             packed  = index < 4 || index == 8;
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("spatial_native_sample");
        texture->pixels                = packed ? page : tiles[tile];
        texture->width                 = texture->pixels->width;
        texture->height                = texture->pixels->height;
        texture->format                = logical % 2 == 0 ? asset::Format::R8G8B8A8_UNORM : asset::Format::R8G8B8A8_SRGB;
        texture->atlasRegion           = packed ? regions[tile] : asset::ImageRegion{};
        texture->index                 = index;
        texture->samplerIndex          = 0;
        scene.AddComponent(std::move(texture));
    }
}

class ArraySceneTextureIntegrationTest : public testing::TestWithParam<RHIExecutionMode>
{
protected:
    static VKAPI_ATTR VkBool32 VKAPI_CALL Validation(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                     VkDebugUtilsMessageTypeFlagsEXT,
                                                     const VkDebugUtilsMessengerCallbackDataEXT* data,
                                                     void*)
    {
        ADD_FAILURE() << data->pMessage;
        return VK_FALSE;
    }

    void SetUp() override
    {
        zen::rc::RenderConfig::GetInstance().rhiDevice.SetRayTracingDisabled(true);
        device = CreateRenderDevice(2, GetParam(), AsyncComputeMode::eDisabled);
        device->Init();
        textures = MakeUnique<TextureManager>(device.Get(), device->GetUploadQueue());
        vkGetPhysicalDeviceProperties(GetVulkanDeviceHandles(device->GetRHI()).physicalDevice, &properties);
        VkDebugUtilsMessengerCreateInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        info.messageType     = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        info.pfnUserCallback = Validation;
        ASSERT_EQ(vkCreateDebugUtilsMessengerEXT(GetVulkanDeviceHandles(device->GetRHI()).instance, &info, nullptr, &messenger),
                  VK_SUCCESS);
        const std::string shader =
            std::filesystem::relative(std::filesystem::path(RDG_REFLECTION_TEST_PATH) / "scene_array_views.comp.spv",
                                      SPV_SHADER_PATH)
                .generic_string();
        ShaderProgram* program = ZEN_NEW() ComputeFileSP(device.Get(), "ArrayLayerSamplingSP", shader);
        device->GetShaderProgramManager().StoreProgram(program);
        ASSERT_NE(program->GetShader(), nullptr);
    }

    void TearDown() override
    {
        device->FlushRHIThread();
        device->WaitForIdle();
        for (RHITexture* image : images)
        {
            textures->ReleaseSceneTexture(image);
        }
        for (RHIBuffer* buffer : buffers)
        {
            device->DestroyBuffer(buffer);
        }
        textures->Destroy();
        textures.Reset();
        vkDestroyDebugUtilsMessengerEXT(GetVulkanDeviceHandles(device->GetRHI()).instance, messenger, nullptr);
        device.Reset();
        zen::rc::RenderConfig::GetInstance().rhiDevice.SetRayTracingDisabled(false);
    }

    RHIBuffer* Buffer(bool readback, uint32_t count = 162)
    {
        RHIBufferCreateInfo info;
        info.size         = count * sizeof(Vec4);
        info.allocateType = readback ? RHIBufferAllocateType::eCPURead : RHIBufferAllocateType::eGPU;
        if (readback)
        {
            info.usageFlags.SetFlag(RHIBufferUsageFlagBits::eTransferDstBuffer);
        }
        else
        {
            info.usageFlags.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
        }
        RHIBuffer* buffer = device->CreateBuffer(info);
        buffers.push_back(buffer);
        return buffer;
    }

    static void Dispatch(RDGPassCmdEncoder& encoder)
    {
        encoder.Dispatch(162, 1, 1);
    }

    void CheckPackedChannels(bool explicitMips);

    void TrackImages(const HeapVector<RHITextureView*>& views)
    {
        for (RHITextureView* view : views)
        {
            ASSERT_NE(view, nullptr);
            if (std::find(images.begin(), images.end(), view->GetTexture()) == images.end())
            {
                images.push_back(view->GetTexture());
            }
        }
    }

    void Compare(DataFormat format, bool anisotropic = false)
    {
        // Each case replaces the scene's fixed bindless slots through the same
        // completion/heap-reset boundary used by the editor.
        ASSERT_TRUE(device->PrepareForSceneReplacement());
        sg::Scene source;
        BuildArrayAndReferenceTextures(source, format);
        HeapVector<RHITextureView*> views;
        textures->LoadSceneTextures(&source, views);
        ASSERT_EQ(views.size(), 9u);
        ASSERT_NO_FATAL_FAILURE(TrackImages(views));
        EXPECT_EQ(views[0], views[8]);
        for (uint32_t binding = 0; binding < 4; ++binding)
        {
            EXPECT_EQ(views[binding]->GetTexture(), views[0]->GetTexture());
            EXPECT_EQ(views[binding]->GetSubResourceRange().baseArrayLayer, binding / 2);
            EXPECT_EQ(views[binding]->GetSubResourceRange().layerCount, 1u);
            EXPECT_NE(views[binding]->GetTexture(), views[binding + 4]->GetTexture());
        }
        Vec4 values[162];
        ASSERT_NO_FATAL_FAILURE(SampleViews(views, anisotropic, values));
        for (uint32_t sample = 0; sample < 72; ++sample)
        {
            for (uint32_t channel = 0; channel < 4; ++channel)
            {
                ASSERT_TRUE(std::isfinite(values[sample][channel]));
                EXPECT_EQ(values[sample][channel], values[sample + 72][channel]);
            }
        }
        EXPECT_NE(values[0].x, values[36].x); // Distinct layers must actually be sampled.
        for (uint32_t sample = 0; sample < 18; ++sample)
        {
            EXPECT_EQ(values[sample], values[144 + sample]);
        }
    }

    void SampleViews(const HeapVector<RHITextureView*>& views, bool anisotropic, Vec4 (&values)[162], bool reverseSlots = false)
    {
        RHIBuffer* output   = Buffer(false);
        RHIBuffer* readback = Buffer(true);
        ASSERT_NE(output, nullptr);
        ASSERT_NE(readback, nullptr);
        RHISamplerCreateInfo sampler = RHISamplerCreateInfo::CreateLinearRepeat();
        sampler.repeatU = sampler.repeatV = sampler.repeatW = RHISamplerRepeatMode::eClampToEdge;
        sampler.useAnisotropy                               = anisotropic;
        sampler.maxAnisotropy                               = anisotropic ? 16.0f : 1.0f;
        RenderGraph& graph                                  = *device->GetCurrentFrameRDG();
        ASSERT_TRUE(graph.Begin());
        RDGComputePassDesc pass;
        pass.SetShaderProgramName("ArrayLayerSamplingSP");
        pass.BindStorageBuffer("Results", output, RDGContentGuarantee::eFullWrite);
        RHISampler* sampling = device->CreateSampler(sampler);
        if (reverseSlots)
        {
            HeapVector<RHITextureView*> reversedViews;
            HeapVector<uint32_t>        slots;
            reversedViews.reserve(views.size());
            slots.reserve(views.size());
            for (size_t i = views.size(); i > 0; --i)
            {
                reversedViews.push_back(views[i - 1]);
                slots.push_back(static_cast<uint32_t>(i - 1));
            }
            BindSceneTextureArray(pass, sampling, reversedViews, {sampling}, slots);
            // Mutate caller storage after binding to verify RDG owns its slot mapping.
            for (uint32_t& slot : slots)
            {
                slot = kInvalidBindlessSlotIndex;
            }
            slots.clear();
        }
        else
        {
            BindSceneTextureArray(pass, sampling, views, {sampling});
        }
        graph.AddComputePass(std::move(pass)).RecordPassCommands(Dispatch);
        graph.AddTransferPass("array_samples_readback").CopyBuffer(output, readback, {0, 0, 162 * sizeof(Vec4)});
        ASSERT_TRUE(graph.End()) << graph.GetResult().message;
        ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;
        device->FlushRHIThread();
        device->WaitForIdle();
        const uint8_t* mapped = readback->Map();
        ASSERT_NE(mapped, nullptr);
        std::memcpy(values, mapped, sizeof(values));
        readback->Unmap();
        graph.Reset();
    }

    UniquePtr<RenderDevice>    device;
    UniquePtr<TextureManager>  textures;
    VkPhysicalDeviceProperties properties{};
    VkDebugUtilsMessengerEXT   messenger{VK_NULL_HANDLE};
    HeapVector<RHITexture*>    images;
    HeapVector<RHIBuffer*>     buffers;
};

void ArraySceneTextureIntegrationTest::CheckPackedChannels(bool explicitMips)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    sg::Scene source;
    // Two compactable maps and two maps with a single disqualifying texel.
    // The reference pair also has sRGB views, so its linear uploads stay RGBA.
    SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels[6];
    for (uint32_t index = 0; index < 6; ++index)
    {
        pixels[index]             = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        asset::ImagePixels& image = *pixels[index];
        image.width = image.height = 4;
        image.format               = asset::Format::R8G8B8A8_UNORM;
        const uint32_t levels      = explicitMips ? 3u : 1u;
        if (explicitMips)
        {
            image.mips.resize(levels);
        }
        for (uint32_t level = 0; level < levels; ++level)
        {
            HeapVector<uint8_t>& data  = explicitMips ? image.mips[level] : image.bytes;
            const uint32_t       count = 16u >> (level * 2);
            for (uint32_t texel = 0; texel < count; ++texel)
            {
                // For explicit mips only the last texel of the coarsest level disqualifies the map.
                const bool last = level + 1 == levels && texel + 1 == count;
                data.push_back(index == 2 && last ? 1 : 0);
                data.push_back(uint8_t(32 + 12 * texel + level));
                data.push_back(index % 2 == 0 ? 0 : uint8_t(192 - 8 * texel - level));
                data.push_back(index == 3 && last ? 254 : 255);
            }
        }
    }
    for (uint32_t binding = 0; binding < 9; ++binding)
    {
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("material_channels");
        texture->width = texture->height = 4;
        texture->pixels                  = pixels[binding < 6 ? binding : binding == 8 ? 0 : binding - 2];
        texture->format = binding == 6 || binding == 7 ? asset::Format::R8G8B8A8_SRGB : asset::Format::R8G8B8A8_UNORM;
        source.AddComponent(std::move(texture));
    }
    HeapVector<RHITextureView*> views;
    textures->LoadSceneTextures(&source, views);
    ASSERT_EQ(views.size(), 9u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(views));
    EXPECT_EQ(views[0]->GetFormat(), DataFormat::eR8UNORM);
    EXPECT_EQ(views[1]->GetFormat(), DataFormat::eR8G8UNORM);
    for (uint32_t index = 2; index < 6; ++index)
    {
        EXPECT_EQ(views[index]->GetFormat(), DataFormat::eR8G8B8A8UNORM);
    }
    ASSERT_EQ(views[8], views[0]);
    Vec4 values[162];
    ASSERT_NO_FATAL_FAILURE(SampleViews(views, false, values));
    EXPECT_GT(values[18].b, 0.0f);
    EXPECT_NE(values[0].g, values[6].g);
    for (uint32_t sample = 0; sample < 36; ++sample)
    {
        EXPECT_EQ(values[sample], values[sample + 72]) << sample;
    }
}

TEST_P(ArraySceneTextureIntegrationTest, PackedMaterialChannelsPreserveFilteredRGBAAndSharedBindings)
{
    CheckPackedChannels(false);
}

TEST_P(ArraySceneTextureIntegrationTest, PackedExplicitMipsMatchRGBAAtAllLevels)
{
    CheckPackedChannels(true);
}

TEST_P(ArraySceneTextureIntegrationTest, MaterialMipSkipAllocatesCoarserMipsAndPreservesExclusions)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    sg::Scene arrayScene;
    BuildArrayAndReferenceTextures(arrayScene, DataFormat::eBC7UNORMBlock);
    HeapVector<RHITextureView*> viewsSkip1;
    textures->LoadSceneTextures(&arrayScene, viewsSkip1, {}, 1u);
    ASSERT_EQ(viewsSkip1.size(), 9u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(viewsSkip1));
    EXPECT_EQ(viewsSkip1[0], viewsSkip1[8]);
    EXPECT_EQ(viewsSkip1[0]->GetTexture(), viewsSkip1[1]->GetTexture());
    EXPECT_EQ(viewsSkip1[0]->GetTexture()->GetWidth(), 2u);
    EXPECT_EQ(viewsSkip1[0]->GetTexture()->GetHeight(), 3u);
    EXPECT_EQ(viewsSkip1[0]->GetTexture()->GetNumMipmaps(), 2u);
    EXPECT_EQ(viewsSkip1[0]->GetTexture()->GetArrayLayers(), 2u);
    EXPECT_EQ(viewsSkip1[0]->GetSubResourceRange().levelCount, 2u);
    EXPECT_EQ(viewsSkip1[1]->GetSubResourceRange().levelCount, 2u);
    EXPECT_EQ(viewsSkip1[2]->GetSubResourceRange().baseArrayLayer, 1u);
    const MaterialMipSkipStats arrayStats = textures->GetLastMaterialMipSkipStats();
    EXPECT_EQ(arrayStats.requestedSkip, 1u);
    EXPECT_EQ(arrayStats.uniqueImages, 3u);
    EXPECT_EQ(arrayStats.reducedImages, 3u);
    EXPECT_EQ(arrayStats.reducedAuthoredImages, 3u);
    EXPECT_EQ(arrayStats.reducedGeneratedImages, 0u);
    EXPECT_LT(arrayStats.actualImageBytes, arrayStats.originalImageBytes);
    EXPECT_LT(arrayStats.actualUploadBytes, arrayStats.originalUploadBytes);
    // Source metadata must remain unmutated.
    EXPECT_EQ(arrayScene.GetComponents<sg::Texture>()[0]->width, 5u);
    EXPECT_EQ(arrayScene.GetComponents<sg::Texture>()[0]->height, 7u);
    EXPECT_EQ(arrayScene.GetComponents<sg::Texture>()[0]->GetMipBytes().size(), 3u);

    Vec4 firstTail[162];
    ASSERT_NO_FATAL_FAILURE(SampleViews(viewsSkip1, false, firstTail));
    EXPECT_NE(firstTail[0], firstTail[6]);
    EXPECT_NE(firstTail[0], firstTail[36]);
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    HeapVector<RHITextureView*> viewsSkip31;
    textures->LoadSceneTextures(&arrayScene, viewsSkip31, {}, 31u);
    ASSERT_EQ(viewsSkip31.size(), 9u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(viewsSkip31));
    EXPECT_EQ(viewsSkip31[0]->GetTexture()->GetWidth(), 1u);
    EXPECT_EQ(viewsSkip31[0]->GetTexture()->GetHeight(), 1u);
    EXPECT_EQ(viewsSkip31[0]->GetTexture()->GetNumMipmaps(), 1u);

    Vec4 lastTail[162];
    ASSERT_NO_FATAL_FAILURE(SampleViews(viewsSkip31, false, lastTail));
    // The final source mip becomes level zero on each view of the coarsest image.
    for (uint32_t binding = 0; binding < 9; ++binding)
    {
        EXPECT_EQ(firstTail[binding * 18 + 6], lastTail[binding * 18]);
    }

    ASSERT_TRUE(device->PrepareForSceneReplacement());
    UniquePtr<sg::Material> mask = sg::Material::CreateDefaultUnique();
    mask->alphaMode              = sg::AlphaMode::Mask;
    mask->m_pBaseColorTexture    = arrayScene.GetComponents<sg::Texture>()[2];
    arrayScene.AddComponent(std::move(mask));
    HeapVector<RHITextureView*> protectedViews;
    textures->LoadSceneTextures(&arrayScene, protectedViews, {}, 1u);
    ASSERT_EQ(protectedViews.size(), 9u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(protectedViews));
    EXPECT_EQ(protectedViews[0]->GetTexture(), protectedViews[2]->GetTexture());
    EXPECT_EQ(protectedViews[0]->GetTexture()->GetWidth(), 5u);
    EXPECT_EQ(protectedViews[2]->GetTexture()->GetNumMipmaps(), 3u);
    EXPECT_EQ(protectedViews[4]->GetTexture()->GetWidth(), 2u);
    EXPECT_EQ(textures->GetLastMaterialMipSkipStats().excludedOpacityImages, 1u);
}

TEST_P(ArraySceneTextureIntegrationTest, GeneratedMaterialMipSkipPreservesPackedChannelsAndExclusions)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    sg::Scene              mixedScene;
    UniquePtr<sg::Sampler> atlasSampler = MakeUnique<sg::Sampler>("mip_skip_spatial_sampler");
    atlasSampler->minFilter = atlasSampler->magFilter = atlasSampler->mipFilter = asset::TextureFilter::Linear;
    atlasSampler->wrapS = atlasSampler->wrapT = asset::SamplerAddressMode::ClampToEdge;
    mixedScene.AddComponent(std::move(atlasSampler));

    // 0: Base-only odd-extent RGBA8 UNORM (5x7 -> 2x3, 2 mips)
    // 1: Base-only odd-extent RGBA8 SRGB (5x7 -> 2x3, 2 mips)
    for (uint32_t kind = 0; kind < 2u; ++kind)
    {
        SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        pixels->width                                            = 5u;
        pixels->height                                           = 7u;
        pixels->format = kind == 0u ? asset::Format::R8G8B8A8_UNORM : asset::Format::R8G8B8A8_SRGB;
        pixels->bytes.resize(5u * 7u * 4u);
        for (uint32_t i = 0; i < 35u; ++i)
        {
            pixels->bytes[i * 4u]      = static_cast<uint8_t>((i * 7u) & 255u);
            pixels->bytes[i * 4u + 1u] = static_cast<uint8_t>((i * 11u + 30u) & 255u);
            pixels->bytes[i * 4u + 2u] = static_cast<uint8_t>((i * 13u + 60u) & 255u);
            pixels->bytes[i * 4u + 3u] = static_cast<uint8_t>(100u + (i % 100u));
        }
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("mip_skip_base_rgba");
        texture->width                 = 5u;
        texture->height                = 7u;
        texture->format                = pixels->format;
        texture->pixels                = pixels;
        mixedScene.AddComponent(std::move(texture));
    }

    // 2: Base-only packable 4x4 R8 map (R=0, B=0, A=255 -> packed eR8UNORM, reduced 2x2, 2 mips)
    {
        SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        pixels->width = pixels->height = 4u;
        pixels->format                 = asset::Format::R8G8B8A8_UNORM;
        pixels->bytes.resize(16u * 4u);
        for (uint32_t i = 0; i < 16u; ++i)
        {
            pixels->bytes[i * 4u]      = 0u;
            pixels->bytes[i * 4u + 1u] = static_cast<uint8_t>(40u + i * 10u);
            pixels->bytes[i * 4u + 2u] = 0u;
            pixels->bytes[i * 4u + 3u] = 255u;
        }
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("mip_skip_packed_r8");
        texture->width = texture->height = 4u;
        texture->format                  = asset::Format::R8G8B8A8_UNORM;
        texture->pixels                  = pixels;
        mixedScene.AddComponent(std::move(texture));
    }

    // 3: Single-level BC7 (must be excluded and unchanged: 8x8, 1 mip)
    {
        SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        pixels->width = pixels->height = 8u;
        pixels->format                 = asset::Format::BC7_UNORM_BLOCK;
        uint64_t bcBytes               = 0;
        ASSERT_TRUE(GetTextureFormatLevelSize(DataFormat::eBC7UNORMBlock, 8u, 8u, 1u, bcBytes));
        pixels->bytes.resize(static_cast<size_t>(bcBytes));
        std::fill(pixels->bytes.begin(), pixels->bytes.end(), 0x40u);
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("mip_skip_single_bc7");
        texture->width = texture->height = 8u;
        texture->format                  = asset::Format::BC7_UNORM_BLOCK;
        texture->pixels                  = pixels;
        mixedScene.AddComponent(std::move(texture));
    }

    // 4: 1x1 uncompressed RGBA8 (must be excluded, never drops last level)
    {
        SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        pixels->width = pixels->height = 1u;
        pixels->format                 = asset::Format::R8G8B8A8_UNORM;
        pixels->bytes                  = {128u, 64u, 32u, 255u};
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("mip_skip_1x1");
        texture->width = texture->height = 1u;
        texture->format                  = asset::Format::R8G8B8A8_UNORM;
        texture->pixels                  = pixels;
        mixedScene.AddComponent(std::move(texture));
    }

    // 5: Packed spatial atlas region (must be excluded and unchanged: 32x16, 1 mip)
    {
        SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        pixels->width                                            = 32u;
        pixels->height                                           = 16u;
        pixels->format                                           = asset::Format::R8G8B8A8_UNORM;
        pixels->bytes                                            = HeapVector<uint8_t>(32u * 16u * 4u, 200u);
        pixels->mips.push_back(pixels->bytes);
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("mip_skip_spatial_atlas");
        texture->width                 = 32u;
        texture->height                = 16u;
        texture->format                = asset::Format::R8G8B8A8_UNORM;
        texture->atlasRegion           = {4u, 4u, 8u, 4u};
        texture->samplerIndex          = 0;
        texture->pixels                = pixels;
        mixedScene.AddComponent(std::move(texture));
    }

    HeapVector<RHITextureView*> mixedViews;
    textures->LoadSceneTextures(&mixedScene, mixedViews, {}, 1u);
    ASSERT_EQ(mixedViews.size(), 6u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(mixedViews));
    EXPECT_EQ(mixedViews[0]->GetTexture()->GetWidth(), 2u);
    EXPECT_EQ(mixedViews[0]->GetTexture()->GetHeight(), 3u);
    EXPECT_EQ(mixedViews[0]->GetTexture()->GetNumMipmaps(), 2u);
    EXPECT_EQ(mixedViews[1]->GetTexture()->GetWidth(), 2u);
    EXPECT_EQ(mixedViews[1]->GetTexture()->GetHeight(), 3u);
    EXPECT_EQ(mixedViews[1]->GetTexture()->GetNumMipmaps(), 2u);
    EXPECT_EQ(mixedViews[2]->GetFormat(), DataFormat::eR8UNORM);
    EXPECT_EQ(mixedViews[2]->GetTexture()->GetWidth(), 2u);
    EXPECT_EQ(mixedViews[2]->GetTexture()->GetHeight(), 2u);
    EXPECT_EQ(mixedViews[2]->GetTexture()->GetNumMipmaps(), 2u);
    EXPECT_EQ(mixedViews[3]->GetTexture()->GetWidth(), 8u);
    EXPECT_EQ(mixedViews[3]->GetTexture()->GetHeight(), 8u);
    EXPECT_EQ(mixedViews[3]->GetTexture()->GetNumMipmaps(), 1u);
    EXPECT_EQ(mixedViews[4]->GetTexture()->GetWidth(), 1u);
    EXPECT_EQ(mixedViews[4]->GetTexture()->GetHeight(), 1u);
    EXPECT_EQ(mixedViews[4]->GetTexture()->GetNumMipmaps(), 1u);
    EXPECT_EQ(mixedViews[5]->GetTexture()->GetWidth(), 32u);
    EXPECT_EQ(mixedViews[5]->GetTexture()->GetHeight(), 16u);
    EXPECT_EQ(mixedViews[5]->GetTexture()->GetNumMipmaps(), 1u);

    const MaterialMipSkipStats mixedStats = textures->GetLastMaterialMipSkipStats();
    EXPECT_EQ(mixedStats.uniqueImages, 6u);
    EXPECT_EQ(mixedStats.reducedImages, 3u);
    EXPECT_EQ(mixedStats.reducedAuthoredImages, 0u);
    EXPECT_EQ(mixedStats.reducedGeneratedImages, 3u);
    EXPECT_EQ(mixedStats.excludedSpatialAtlasImages, 1u);
    EXPECT_EQ(mixedStats.excludedSingleLevelBCImages, 1u);
    EXPECT_EQ(mixedStats.excludedSingleLevelImages, 1u);
    EXPECT_EQ(mixedStats.excludedInvalidImages, 0u);
    // Fill all nine bindings sampled by the fixture. The first 2x2 footprint
    // of the packed map averages source green values 40, 50, 80 and 90.
    RHITextureView* const repeat = mixedViews.front();
    while (mixedViews.size() < 9)
    {
        mixedViews.push_back(repeat);
    }
    Vec4 values[162];
    ASSERT_NO_FATAL_FAILURE(SampleViews(mixedViews, false, values));
    EXPECT_EQ(values[36].r, 0.0f);
    EXPECT_NEAR(values[36].g, 65.0f / 255.0f, 1e-6f);
    EXPECT_EQ(values[36].b, 0.0f);
    EXPECT_EQ(values[36].a, 1.0f);
    EXPECT_LT(mixedStats.actualImageBytes, mixedStats.originalImageBytes);
    EXPECT_LT(mixedStats.actualUploadBytes, mixedStats.originalUploadBytes);
}

class SuffixOnlyImage final : public asset::ImagePayloadSource
{
public:
    bool Read(SharedPtr<const asset::ImagePixels, MultiThreadCounter>&, std::string& error) const override
    {
        error = "A full read would touch unavailable levels";
        return false;
    }
    bool GetCost(asset::ImagePayloadCost& cost) const override
    {
        cost = {696, 680, true};
        return true;
    }
    asset::ImageReadResult ReadLevels(const asset::ImageReadRequest& request) const override
    {
        ++calls;
        asset::ImageReadResult result;
        if (request.firstLevel == 2 && request.levelCount == 2 && request.maxBytes >= 40 && request.maxBytes != UINT64_MAX)
        {
            SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels = MakeShared<asset::ImagePixels, MultiThreadCounter>();
            pixels->width = pixels->height = pixels->arrayLayers = 2;
            pixels->mips.emplace_back(32, 112);
            pixels->mips.emplace_back(8, 152);
            result.pixels          = std::move(pixels);
            result.storedBytesRead = 56;
            result.decodedBytes    = 40;
        }
        else
        {
            result.error = "Expected a bounded suffix read";
        }
        return result;
    }
    mutable std::atomic<uint32_t> calls{0};
};

TEST_P(ArraySceneTextureIntegrationTest, IndexedDeferredMipSkipReadsExpectedSuffixOnceAcrossSharedViews)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    // Two RGBA8 layers. Only the 2x2 and 1x1 levels are available.
    constexpr uint64_t                                expectedFullBytes   = 8 * (64 + 16 + 4 + 1);
    constexpr uint64_t                                expectedSuffixBytes = 8 * (4 + 1);
    SharedPtr<SuffixOnlyImage, MultiThreadCounter>    mockSource          = MakeShared<SuffixOnlyImage, MultiThreadCounter>();
    SharedPtr<asset::ImagePixels, MultiThreadCounter> deferredImage = MakeShared<asset::ImagePixels, MultiThreadCounter>();
    deferredImage->width                                            = 8u;
    deferredImage->height                                           = 8u;
    deferredImage->arrayLayers                                      = 2u;
    deferredImage->format                                           = asset::Format::R8G8B8A8_UNORM;
    deferredImage->mips.resize(4u);
    deferredImage->payloadSource = mockSource;

    sg::Scene scene;
    for (uint32_t viewIndex = 0; viewIndex < 3u; ++viewIndex)
    {
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("indexed_deferred_view");
        texture->width                 = 8u;
        texture->height                = 8u;
        texture->pixels                = deferredImage;
        texture->arrayLayer            = viewIndex == 2u ? 1u : 0u;
        texture->format                = viewIndex == 1u ? asset::Format::R8G8B8A8_SRGB : asset::Format::R8G8B8A8_UNORM;
        scene.AddComponent(std::move(texture));
    }

    HeapVector<RHITextureView*> views;
    textures->LoadSceneTextures(&scene, views, {}, 2u);
    ASSERT_EQ(views.size(), 3u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(views));
    EXPECT_EQ(views[0]->GetTexture(), views[1]->GetTexture());
    EXPECT_EQ(views[0]->GetTexture(), views[2]->GetTexture());
    EXPECT_EQ(views[0]->GetTexture()->GetWidth(), 2u);
    EXPECT_EQ(views[0]->GetTexture()->GetHeight(), 2u);
    EXPECT_EQ(views[0]->GetSubResourceRange().levelCount, 2u);
    EXPECT_EQ(views[2]->GetSubResourceRange().baseArrayLayer, 1u);
    EXPECT_EQ(mockSource->calls.load(), 1u);

    const MaterialMipSkipStats& stats = textures->GetLastMaterialMipSkipStats();
    EXPECT_EQ(stats.uniqueImages, 1u);
    EXPECT_EQ(stats.reducedImages, 1u);
    EXPECT_EQ(stats.reducedAuthoredImages, 1u);
    EXPECT_EQ(stats.indexedReads, 1u);
    EXPECT_EQ(stats.indexedStoredBytes, expectedSuffixBytes + 16u);
    EXPECT_EQ(stats.indexedDecodedBytes, expectedSuffixBytes);
    EXPECT_EQ(stats.wholeReads, 0u);
    EXPECT_EQ(stats.wholeStoredBytes, 0u);
    EXPECT_EQ(stats.wholeDecodedBytes, 0u);
    EXPECT_GT(stats.maxReadBytes, 0u);
    EXPECT_EQ(stats.originalImageBytes, expectedFullBytes);
    EXPECT_EQ(stats.actualImageBytes, expectedSuffixBytes);
    EXPECT_EQ(stats.originalUploadBytes, expectedFullBytes);
    EXPECT_EQ(stats.actualUploadBytes, expectedSuffixBytes);
}

class IndexedSolidMipImage final : public asset::ImagePayloadSource
{
public:
    IndexedSolidMipImage(uint32_t width, uint32_t height, bool packedR8 = false) :
        m_width(width), m_height(height), m_packedR8(packedR8)
    {
        m_levels = RHITexture::CalculateTextureMipLevels(width, height);
    }

    static std::array<uint8_t, 4> LevelColor(uint32_t level, bool packedR8)
    {
        std::array<uint8_t, 4> color{};
        if (packedR8)
        {
            color = {0u, static_cast<uint8_t>(24u + level * 24u), 0u, 255u};
        }
        else
        {
            color = {static_cast<uint8_t>(20u + level * 25u), static_cast<uint8_t>(235u - level * 20u),
                     static_cast<uint8_t>(40u + ((level * 53u) & 191u)), 255u};
        }
        return color;
    }

    SharedPtr<asset::ImagePixels, MultiThreadCounter> BuildRange(uint32_t firstLevel,
                                                                 uint32_t levelCount,
                                                                 bool     breakPackedBlue = false) const
    {
        SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels = MakeShared<asset::ImagePixels, MultiThreadCounter>();
        pixels->width                                            = std::max(1u, m_width >> firstLevel);
        pixels->height                                           = std::max(1u, m_height >> firstLevel);
        pixels->arrayLayers                                      = 1u;
        pixels->format                                           = asset::Format::R8G8B8A8_UNORM;
        pixels->mips.reserve(levelCount);
        for (uint32_t index = 0; index < levelCount; ++index)
        {
            const uint32_t               level = firstLevel + index;
            const uint32_t               w     = std::max(1u, m_width >> level);
            const uint32_t               h     = std::max(1u, m_height >> level);
            const std::array<uint8_t, 4> color = LevelColor(level, m_packedR8);
            HeapVector<uint8_t>          mip(static_cast<size_t>(w) * h * 4u);
            for (size_t offset = 0; offset < mip.size(); offset += 4u)
            {
                mip[offset]      = color[0];
                mip[offset + 1u] = color[1];
                mip[offset + 2u] = breakPackedBlue ? 99u : color[2];
                mip[offset + 3u] = color[3];
            }
            pixels->mips.push_back(std::move(mip));
        }
        return pixels;
    }

    bool Read(SharedPtr<const asset::ImagePixels, MultiThreadCounter>& outPixels, std::string& error) const override
    {
        bool ok = true;
        if (!allowFullRead)
        {
            error = "Full read disabled for partial-chain test";
            ok    = false;
        }
        else
        {
            outPixels = BuildRange(0u, m_levels);
        }
        return ok;
    }

    bool GetCost(asset::ImagePayloadCost& cost) const override
    {
        uint64_t totalBytes = 0u;
        GetTextureLogicalByteSize(DataFormat::eR8G8B8A8UNORM, m_width, m_height, 1u, 1u, m_levels, SampleCount::e1, totalBytes);
        cost = {totalBytes, totalBytes, true};
        return true;
    }

    asset::ImageReadResult ReadLevels(const asset::ImageReadRequest& request) const override
    {
        asset::ImageReadResult result;
        const uint32_t         count =
            allowFullRead && request.firstLevel == 0 && request.levelCount == 0 ? m_levels : request.levelCount;
        if (request.firstLevel < m_levels && count > 0u && count <= m_levels - request.firstLevel)
        {
            SharedPtr<asset::ImagePixels, MultiThreadCounter> pixels = BuildRange(request.firstLevel, count);
            uint64_t                                          bytes  = 0u;
            for (const HeapVector<uint8_t>& mip : pixels->mips)
            {
                bytes += mip.size();
            }
            result.pixels          = std::move(pixels);
            result.storedBytesRead = bytes;
            result.decodedBytes    = bytes;
        }
        else
        {
            result.error = "Invalid indexed mip read request";
        }
        return result;
    }

    bool     allowFullRead{false};
    uint32_t m_width{0};
    uint32_t m_height{0};
    uint32_t m_levels{0};
    bool     m_packedR8{false};
};

TEST_P(ArraySceneTextureIntegrationTest, MaterialMipTransitionPromotesAndDemotesStandaloneIndexedTexture)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    constexpr uint32_t                                  width  = 256u;
    constexpr uint32_t                                  height = 256u;
    constexpr uint32_t                                  levels = 9u;
    SharedPtr<IndexedSolidMipImage, MultiThreadCounter> mockSource =
        MakeShared<IndexedSolidMipImage, MultiThreadCounter>(width, height, false);
    SharedPtr<asset::ImagePixels, MultiThreadCounter> deferredImage = MakeShared<asset::ImagePixels, MultiThreadCounter>();
    deferredImage->width                                            = width;
    deferredImage->height                                           = height;
    deferredImage->arrayLayers                                      = 1u;
    deferredImage->format                                           = asset::Format::R8G8B8A8_UNORM;
    deferredImage->mips.resize(levels);
    deferredImage->payloadSource = mockSource;

    sg::Scene              scene;
    UniquePtr<sg::Texture> sgTexture = MakeUnique<sg::Texture>("mip_transition_rgba");
    sgTexture->width                 = width;
    sgTexture->height                = height;
    sgTexture->format                = asset::Format::R8G8B8A8_UNORM;
    sgTexture->pixels                = deferredImage;
    const sg::Texture* sourceDesc    = sgTexture.Get();
    scene.AddComponent(std::move(sgTexture));

    // Initial partial load skipping 2 fine levels (64x64, 7 mips).
    HeapVector<RHITextureView*> skippedViews;
    textures->LoadSceneTextures(&scene, skippedViews, {}, 2u);
    ASSERT_EQ(skippedViews.size(), 1u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(skippedViews));
    RHITextureView* const initialView = skippedViews[0];
    ASSERT_EQ(initialView->GetTexture()->GetWidth(), 64u);
    ASSERT_EQ(initialView->GetTexture()->GetHeight(), 64u);
    ASSERT_EQ(initialView->GetTexture()->GetNumMipmaps(), 7u);

    // Full-control texture (256x256, 9 mips) for ground-truth per-level GPU sampling.
    mockSource->allowFullRead = true;
    HeapVector<RHITextureView*> controlViews;
    textures->LoadSceneTextures(&scene, controlViews, {}, 0u);
    ASSERT_EQ(controlViews.size(), 1u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(controlViews));
    RHITextureView* const controlView = controlViews[0];
    mockSource->allowFullRead         = false;

    // Promote from mip 2 to mip 0 supplying only missing levels [0, 2).
    SharedPtr<asset::ImagePixels, MultiThreadCounter> missingFine = mockSource->BuildRange(0u, 2u);
    MaterialMipTransitionRequest                      promoteReq{};
    promoteReq.source                          = sourceDesc;
    promoteReq.currentView                     = initialView;
    promoteReq.currentFirstLevel               = 2u;
    promoteReq.targetFirstLevel                = 0u;
    promoteReq.missingLevels                   = missingFine;
    const MaterialMipTransitionResult promoted = textures->TransitionMaterialTextureMips(promoteReq);
    ASSERT_EQ(promoted.status, MaterialMipTransitionStatus::eSucceeded) << promoted.reason;
    ASSERT_NE(promoted.view, nullptr);
    EXPECT_NE(promoted.view->GetTexture(), initialView->GetTexture());
    EXPECT_EQ(promoted.view->GetTexture()->GetWidth(), width);
    EXPECT_EQ(promoted.view->GetTexture()->GetHeight(), height);
    EXPECT_EQ(promoted.view->GetTexture()->GetNumMipmaps(), levels);
    EXPECT_EQ(promoted.copiedLevelCount, 7u);
    EXPECT_EQ(promoted.uploadedBytes, (256u * 256u + 128u * 128u) * 4u);
    EXPECT_EQ(promoted.allocationBytes, promoted.view->GetTexture()->GetAllocationSize());
    EXPECT_GT(promoted.allocationBytes, initialView->GetTexture()->GetAllocationSize());
    images.push_back(promoted.view->GetTexture());

    // Demote from mip 0 back to mip 2 with nullptr missingLevels.
    MaterialMipTransitionRequest demoteReq{};
    demoteReq.source                          = sourceDesc;
    demoteReq.currentView                     = promoted.view;
    demoteReq.currentFirstLevel               = 0u;
    demoteReq.targetFirstLevel                = 2u;
    const MaterialMipTransitionResult demoted = textures->TransitionMaterialTextureMips(demoteReq);
    ASSERT_EQ(demoted.status, MaterialMipTransitionStatus::eSucceeded) << demoted.reason;
    ASSERT_NE(demoted.view, nullptr);
    EXPECT_NE(demoted.view->GetTexture(), promoted.view->GetTexture());
    EXPECT_EQ(demoted.view->GetTexture()->GetWidth(), 64u);
    EXPECT_EQ(demoted.view->GetTexture()->GetHeight(), 64u);
    EXPECT_EQ(demoted.view->GetTexture()->GetNumMipmaps(), 7u);
    EXPECT_EQ(demoted.copiedLevelCount, 7u);
    EXPECT_EQ(demoted.uploadedBytes, 0u);
    EXPECT_EQ(demoted.allocationBytes, demoted.view->GetTexture()->GetAllocationSize());
    EXPECT_LT(demoted.allocationBytes, promoted.allocationBytes);
    images.push_back(demoted.view->GetTexture());

    // Compare explicit LOD, trilinear and derivative queries on equivalent chains.
    HeapVector<RHITextureView*> sampleViews = {controlView, initialView, promoted.view, demoted.view, controlView,
                                               controlView, controlView, controlView,   controlView};
    Vec4                        values[162];
    ASSERT_NO_FATAL_FAILURE(SampleViews(sampleViews, false, values));
    EXPECT_NE(values[2 * 18 + 0], values[2 * 18 + 6]);
    EXPECT_NE(values[2 * 18 + 6], values[2 * 18 + 12]);
    for (uint32_t sample = 0; sample < 18u; ++sample)
    {
        EXPECT_EQ(values[2 * 18 + sample], values[0 * 18 + sample]) << sample;
        EXPECT_EQ(values[3 * 18 + sample], values[1 * 18 + sample]) << sample;
    }
    // A single-level view also clamps every fractional LOD and gradient to that level.
    // Check every authored color, including levels never selected by the standard shader queries.
    for (RHITextureView* resident : {promoted.view, demoted.view})
    {
        ASSERT_TRUE(device->PrepareForSceneReplacement());
        const uint32_t count = resident->GetSubResourceRange().levelCount;
        for (uint32_t i = 0; i < levels; ++i)
        {
            TextureViewFormat view{};
            view.dimension    = TextureDimension::e2D;
            view.baseMipLevel = i % count;
            sampleViews[i]    = device->CreateTextureView(resident->GetTexture(), view, "SingleMaterialLevel");
            ASSERT_NE(sampleViews[i], nullptr);
        }
        ASSERT_NO_FATAL_FAILURE(SampleViews(sampleViews, false, values));
        for (uint32_t i = 0; i < levels; ++i)
        {
            const uint32_t               level    = levels - count + i % count;
            const std::array<uint8_t, 4> expected = IndexedSolidMipImage::LevelColor(level, false);
            for (uint32_t sample = 0; sample < 18; ++sample)
            {
                for (uint32_t channel = 0; channel < 4; ++channel)
                {
                    EXPECT_NEAR(values[i * 18 + sample][channel], expected[channel] / 255.0f, 1e-6f)
                        << "Mip " << level << " query " << sample;
                }
            }
        }
    }

    // Malformed requests must fail cleanly and leave current owner intact.
    MaterialMipTransitionRequest outOfBoundsReq      = promoteReq;
    outOfBoundsReq.targetFirstLevel                  = levels;
    const MaterialMipTransitionResult outOfBoundsRes = textures->TransitionMaterialTextureMips(outOfBoundsReq);
    EXPECT_EQ(outOfBoundsRes.status, MaterialMipTransitionStatus::eInvalidRequest);
    EXPECT_EQ(outOfBoundsRes.view, nullptr);

    MaterialMipTransitionRequest badDemoteReq      = demoteReq;
    badDemoteReq.missingLevels                     = missingFine;
    const MaterialMipTransitionResult badDemoteRes = textures->TransitionMaterialTextureMips(badDemoteReq);
    EXPECT_EQ(badDemoteRes.status, MaterialMipTransitionStatus::eInvalidRequest);
    EXPECT_EQ(badDemoteRes.view, nullptr);

    SharedPtr<asset::ImagePixels, MultiThreadCounter> wrongCountMissing = mockSource->BuildRange(0u, 1u);
    MaterialMipTransitionRequest                      wrongCountReq     = promoteReq;
    wrongCountReq.missingLevels                                         = wrongCountMissing;
    const MaterialMipTransitionResult wrongCountRes = textures->TransitionMaterialTextureMips(wrongCountReq);
    EXPECT_EQ(wrongCountRes.status, MaterialMipTransitionStatus::eInvalidRequest);
    EXPECT_EQ(wrongCountRes.view, nullptr);

    missingFine->mips.back().pop_back();
    EXPECT_EQ(textures->TransitionMaterialTextureMips(promoteReq).status, MaterialMipTransitionStatus::eInvalidRequest);
    EXPECT_EQ(initialView->GetTexture()->GetWidth(), 64u);

    // Packed R8 storage must reject fine levels that introduce non-zero blue without truncating.
    SharedPtr<IndexedSolidMipImage, MultiThreadCounter> packedSource =
        MakeShared<IndexedSolidMipImage, MultiThreadCounter>(8u, 8u, true);
    SharedPtr<asset::ImagePixels, MultiThreadCounter> packedDeferred = MakeShared<asset::ImagePixels, MultiThreadCounter>();
    packedDeferred->width                                            = 8u;
    packedDeferred->height                                           = 8u;
    packedDeferred->arrayLayers                                      = 1u;
    packedDeferred->format                                           = asset::Format::R8G8B8A8_UNORM;
    packedDeferred->mips.resize(4u);
    packedDeferred->payloadSource = packedSource;

    sg::Scene              packedScene;
    UniquePtr<sg::Texture> packedTex = MakeUnique<sg::Texture>("mip_transition_packed_r8");
    packedTex->width                 = 8u;
    packedTex->height                = 8u;
    packedTex->format                = asset::Format::R8G8B8A8_UNORM;
    packedTex->pixels                = packedDeferred;
    const sg::Texture* packedDesc    = packedTex.Get();
    packedScene.AddComponent(std::move(packedTex));

    HeapVector<RHITextureView*> packedViews;
    textures->LoadSceneTextures(&packedScene, packedViews, {}, 2u);
    ASSERT_EQ(packedViews.size(), 1u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(packedViews));
    ASSERT_EQ(packedViews[0]->GetFormat(), DataFormat::eR8UNORM);

    SharedPtr<asset::ImagePixels, MultiThreadCounter> incompatibleFine = packedSource->BuildRange(0u, 2u, true);
    MaterialMipTransitionRequest                      packedPromoteReq{};
    packedPromoteReq.source                          = packedDesc;
    packedPromoteReq.currentView                     = packedViews[0];
    packedPromoteReq.currentFirstLevel               = 2u;
    packedPromoteReq.targetFirstLevel                = 0u;
    packedPromoteReq.missingLevels                   = incompatibleFine;
    const MaterialMipTransitionResult packedRejected = textures->TransitionMaterialTextureMips(packedPromoteReq);
    EXPECT_EQ(packedRejected.status, MaterialMipTransitionStatus::eUnsupportedStorage);
    EXPECT_FALSE(packedRejected.reason.empty());
    EXPECT_EQ(packedRejected.view, nullptr);
}

TEST_P(ArraySceneTextureIntegrationTest, StreamingStartupCoarsensOnlyEligibleIndexedImagesAndPreservesPromotion)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    constexpr uint32_t width  = 8u;
    constexpr uint32_t height = 8u;
    constexpr uint32_t levels = 4u;

    sg::Scene scene;
    // Slots 0/1 share a streamable image, 2 is generated on load, 3 is masked
    // via a logical index, and 4/5 share storage with different view formats.
    SharedPtr<IndexedSolidMipImage, MultiThreadCounter> eligibleSource;
    SharedPtr<asset::ImagePixels, MultiThreadCounter>   current;
    for (uint32_t slot = 0; slot < 6; ++slot)
    {
        if (slot != 1 && slot != 5)
        {
            current         = MakeShared<asset::ImagePixels, MultiThreadCounter>();
            current->width  = width;
            current->height = height;
            current->format = asset::Format::R8G8B8A8_UNORM;
            if (slot == 2)
            {
                current->bytes = HeapVector<uint8_t>(width * height * 4u, 128u);
            }
            else
            {
                SharedPtr<IndexedSolidMipImage, MultiThreadCounter> payload =
                    MakeShared<IndexedSolidMipImage, MultiThreadCounter>(width, height, slot == 0);
                payload->allowFullRead = slot != 0;
                if (slot == 0)
                {
                    eligibleSource = payload;
                }
                current->mips.resize(levels);
                current->payloadSource = payload;
            }
        }
        UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("streaming_startup");
        texture->width                 = width;
        texture->height                = height;
        texture->format                = slot == 5 ? asset::Format::R8G8B8A8_SRGB : asset::Format::R8G8B8A8_UNORM;
        texture->pixels                = current;
        texture->index                 = 100 + slot;
        scene.AddComponent(std::move(texture));
    }

    UniquePtr<sg::Material> maskedMaterial   = sg::Material::CreateDefaultUnique();
    maskedMaterial->data.surfaceProperties.y = static_cast<float>(sg::AlphaMode::Mask);
    maskedMaterial->data.bcTexIndex          = 3;
    scene.AddComponent(std::move(maskedMaterial));

    const HeapVector<sg::Texture*>&                            sceneTextures = scene.GetComponents<sg::Texture>();
    HashMap<const sg::Texture*, std::pair<uint32_t, uint32_t>> visitedSizes;
    const SceneTextureVisitor visitor = [&visitedSizes](const sg::Texture& source, const sg::Texture& resident) {
        visitedSizes[&source] = {resident.width, resident.height};
    };

    HeapVector<RHITextureView*> views;
    HeapVector<uint32_t>        streamableImages = {99u};
    textures->LoadSceneTextures(&scene, views, visitor, 2u, &streamableImages);
    ASSERT_EQ(views.size(), 6u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(views));

    ASSERT_EQ(streamableImages.size(), 1u);
    EXPECT_EQ(streamableImages[0], 0u);

    // Eligible aliases share one coarsened RGBA8 texture (no compact R8 inference on partial chain).
    EXPECT_EQ(views[0], views[1]);
    EXPECT_EQ(views[0]->GetFormat(), DataFormat::eR8G8B8A8UNORM);
    EXPECT_EQ(views[0]->GetTexture()->GetFormat(), DataFormat::eR8G8B8A8UNORM);
    EXPECT_EQ(views[0]->GetTexture()->GetWidth(), 2u);
    EXPECT_EQ(views[0]->GetTexture()->GetHeight(), 2u);
    EXPECT_EQ(views[0]->GetTexture()->GetNumMipmaps(), 2u);

    // Unstreamable images remain full resolution.
    for (uint32_t index = 2u; index < 6u; ++index)
    {
        EXPECT_EQ(views[index]->GetTexture()->GetWidth(), width) << index;
        EXPECT_EQ(views[index]->GetTexture()->GetHeight(), height) << index;
        EXPECT_EQ(views[index]->GetTexture()->GetNumMipmaps(), levels) << index;
    }
    EXPECT_EQ(views[4]->GetTexture(), views[5]->GetTexture());
    EXPECT_EQ(views[4]->GetFormat(), DataFormat::eR8G8B8A8UNORM);
    EXPECT_EQ(views[5]->GetFormat(), DataFormat::eR8G8B8A8SRGB);

    // Visitor observes actual resident dimensions in streaming mode.
    ASSERT_EQ(visitedSizes.size(), 6u);
    EXPECT_EQ(visitedSizes[sceneTextures[0]], (std::pair<uint32_t, uint32_t>{2u, 2u}));
    EXPECT_EQ(visitedSizes[sceneTextures[1]], (std::pair<uint32_t, uint32_t>{2u, 2u}));
    for (uint32_t index = 2u; index < 6u; ++index)
    {
        EXPECT_EQ(visitedSizes[sceneTextures[index]], (std::pair<uint32_t, uint32_t>{width, height})) << index;
    }

    const MaterialMipSkipStats& stats = textures->GetLastMaterialMipSkipStats();
    EXPECT_EQ(stats.reducedImages, 1u);
    EXPECT_EQ(stats.reducedAuthoredImages, 1u);
    EXPECT_EQ(stats.reducedGeneratedImages, 0u);
    EXPECT_EQ(stats.indexedReads, 1u);
    EXPECT_EQ(stats.wholeReads, 2u);
    EXPECT_LT(stats.actualImageBytes, stats.originalImageBytes);
    EXPECT_LT(stats.actualUploadBytes, stats.originalUploadBytes);

    // Promoting with varied fine channels succeeds because partial storage stayed RGBA8.
    SharedPtr<asset::ImagePixels, MultiThreadCounter> variedFine = eligibleSource->BuildRange(0u, 2u, true);
    MaterialMipTransitionRequest                      promoteReq{};
    promoteReq.source                          = sceneTextures[0];
    promoteReq.currentView                     = views[0];
    promoteReq.currentFirstLevel               = 2u;
    promoteReq.targetFirstLevel                = 0u;
    promoteReq.missingLevels                   = variedFine;
    const MaterialMipTransitionResult promoted = textures->TransitionMaterialTextureMips(promoteReq);
    ASSERT_EQ(promoted.status, MaterialMipTransitionStatus::eSucceeded) << promoted.reason;
    ASSERT_NE(promoted.view, nullptr);
    EXPECT_EQ(promoted.view->GetFormat(), DataFormat::eR8G8B8A8UNORM);
    EXPECT_EQ(promoted.view->GetTexture()->GetWidth(), width);
    EXPECT_EQ(promoted.view->GetTexture()->GetHeight(), height);
    EXPECT_EQ(promoted.view->GetTexture()->GetNumMipmaps(), levels);
    EXPECT_EQ(promoted.uploadedBytes, (width * height + (width >> 1) * (height >> 1)) * 4u);
    images.push_back(promoted.view->GetTexture());
}

TEST_P(ArraySceneTextureIntegrationTest, PackedLayerViewsMatchStandaloneSamplingAcrossFormatsAndMips)
{
    for (DataFormat format :
         {DataFormat::eR8G8B8A8UNORM, DataFormat::eBC7UNORMBlock, DataFormat::eBC4UNORMBlock, DataFormat::eBC5UNORMBlock})
    {
        SCOPED_TRACE(static_cast<uint32_t>(format));
        Compare(format);
    }
}

TEST_P(ArraySceneTextureIntegrationTest, ExplicitBindlessTextureSlotsMatchDenseSamplingAndRejectInvalidMappings)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    sg::Scene source;
    BuildArrayAndReferenceTextures(source, DataFormat::eR8G8B8A8UNORM);
    HeapVector<RHITextureView*> views;
    textures->LoadSceneTextures(&source, views);
    ASSERT_EQ(views.size(), 9u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(views));

    Vec4 denseValues[162];
    Vec4 permutedValues[162];
    ASSERT_NO_FATAL_FAILURE(SampleViews(views, false, denseValues, false));
    ASSERT_NO_FATAL_FAILURE(SampleViews(views, false, permutedValues, true));

    EXPECT_NE(denseValues[0].x, denseValues[36].x);
    for (uint32_t sample = 0; sample < 162; ++sample)
    {
        EXPECT_EQ(denseValues[sample], permutedValues[sample]) << sample;
    }

    RHIBuffer* output = Buffer(false);
    ASSERT_NE(output, nullptr);
    RHISamplerCreateInfo samplerInfo = RHISamplerCreateInfo::CreateLinearRepeat();
    samplerInfo.repeatU = samplerInfo.repeatV = samplerInfo.repeatW = RHISamplerRepeatMode::eClampToEdge;
    RHISampler*  sampling                                           = device->CreateSampler(samplerInfo);
    RenderGraph& graph                                              = *device->GetCurrentFrameRDG();

    const uint32_t             capacity = device->GetGPUInfo().bindlessHeapCapacities.Get(RHIBindlessHeapType::eTexture2D);
    const HeapVector<uint32_t> invalidMappings[] = {{0, 1, 2, 3, 4, 5, 6, 7},
                                                    {0, 1, 2, 3, 4, 5, 6, 7, 7},
                                                    {kInvalidBindlessSlotIndex, 1, 2, 3, 4, 5, 6, 7, 8},
                                                    {0, 1, 2, 3, 4, 5, 6, 7, capacity}};
    for (const HeapVector<uint32_t>& indices : invalidMappings)
    {
        SCOPED_TRACE(indices.back());
        ASSERT_TRUE(graph.Begin());
        RDGComputePassDesc pass;
        pass.SetShaderProgramName("ArrayLayerSamplingSP");
        pass.BindStorageBuffer("Results", output, RDGContentGuarantee::eFullWrite);
        BindSceneTextureArray(pass, sampling, views, {sampling}, indices);
        graph.AddComputePass(std::move(pass)).RecordPassCommands(Dispatch);
        EXPECT_FALSE(graph.End());
        EXPECT_EQ(graph.GetResult().code, RDGErrorCode::eBinding);
        graph.Reset();
    }
}

TEST_P(ArraySceneTextureIntegrationTest, PackedLayerViewsMatchStandaloneAnisotropicGradients)
{
    if (!device->GetGPUInfo().supportSamplerAnisotropy)
    {
        GTEST_SKIP() << "Sampler anisotropy is unsupported on this device";
    }
    const float limit = properties.limits.maxSamplerAnisotropy;
    RecordProperty("effective_anisotropy", std::to_string(std::min(16.0f, limit)));
    for (DataFormat format :
         {DataFormat::eR8G8B8A8UNORM, DataFormat::eBC7UNORMBlock, DataFormat::eBC4UNORMBlock, DataFormat::eBC5UNORMBlock})
    {
        SCOPED_TRACE(static_cast<uint32_t>(format));
        Compare(format, true);
    }
}

TEST_P(ArraySceneTextureIntegrationTest, SpatialMaterialBindingsMatchStandaloneAndRayAlphaSampling)
{
    ASSERT_EQ(device->GetGPUInfo().subTexelPrecisionBits, properties.limits.subTexelPrecisionBits);
    RecordProperty("subtexel_precision_bits", device->GetGPUInfo().subTexelPrecisionBits);
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    const std::chrono::steady_clock::time_point qualificationBegin = std::chrono::steady_clock::now();
    ASSERT_TRUE(textures->QualifySpatialTextureSampling());
    const double qualificationMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - qualificationBegin).count();
    RecordProperty("qualification_ms", std::to_string(qualificationMs));
    RecordProperty("device_name", device->GetGPUInfo().deviceName.data());
    RecordProperty("rounding_rule", static_cast<int>(textures->GetTextureSamplingParameters().y));
    const RHICompletionSet qualifiedSerials = device->GetSubmittedSerials();
    const Vec4             qualified        = textures->GetTextureSamplingParameters();
    ASSERT_TRUE(textures->QualifySpatialTextureSampling());
    EXPECT_EQ(textures->GetTextureSamplingParameters(), qualified);
    EXPECT_EQ(device->GetSubmittedSerials().Get(RHICommandContextType::eGraphics),
              qualifiedSerials.Get(RHICommandContextType::eGraphics));
    EXPECT_EQ(device->GetSubmittedSerials().Get(RHICommandContextType::eTransfer),
              qualifiedSerials.Get(RHICommandContextType::eTransfer));
    sg::Scene source;
    BuildSpatialAndReferenceTextures(source);
    HeapVector<RHITextureView*> views;
    textures->LoadSceneTextures(&source, views);
    ASSERT_EQ(views.size(), 9u);
    ASSERT_NO_FATAL_FAILURE(TrackImages(views));
    EXPECT_EQ(views[0], views[2]);
    EXPECT_EQ(views[0], views[8]);
    EXPECT_EQ(views[1], views[3]);
    EXPECT_EQ(views[0]->GetTexture(), views[1]->GetTexture());
    HeapVector<sg::MaterialData> materialData;
    for (sg::Texture* texture : source.GetComponents<sg::Texture>())
    {
        sg::Material material("spatial_sample");
        material.m_pBaseColorTexture                       = texture;
        material.m_pMetallicRoughnessTexture               = texture;
        material.m_pNormalTexture                          = texture;
        material.m_pOcclusionTexture                       = texture;
        material.m_pEmissiveTexture                        = texture;
        material.texCoordSets.baseColor                    = 0;
        material.textureTransforms[0].row0                 = Vec4(0.75f, 0.125f, 0.0625f, 1);
        material.textureTransforms[0].row1                 = Vec4(-0.125f, 0.75f, 0.1875f, 0);
        material.features.clearcoatNormalTexture.texture   = texture;
        material.features.clearcoatNormalTexture.texCoord  = 1;
        material.features.clearcoatNormalTexture.transform = material.textureTransforms[0];
        material.SetData();
        material.data.textureSampling = textures->GetTextureSamplingParameters();
        materialData.push_back(material.data);
    }
    const std::string shader =
        std::filesystem::relative(std::filesystem::path(RDG_REFLECTION_TEST_PATH) / "scene_spatial_views.comp.spv",
                                  SPV_SHADER_PATH)
            .generic_string();
    ShaderProgram* program = ZEN_NEW() ComputeFileSP(device.Get(), "SpatialMaterialSamplingSP", shader);
    device->GetShaderProgramManager().StoreProgram(program);
    ASSERT_NE(program->GetShader(), nullptr);
    constexpr uint32_t perBinding = 129 * 129 * 3;
    constexpr uint32_t total      = perBinding * 9;
    RHIBuffer*         materials =
        device->CreateStorageBuffer(static_cast<uint32_t>(materialData.size() * sizeof(sg::MaterialData)),
                                    reinterpret_cast<const uint8_t*>(materialData.data()), "spatial_materials");
    buffers.push_back(materials);
    ASSERT_NE(materials, nullptr);
    RHIBufferCreateInfo info;
    info.size         = total * sizeof(Vec4);
    info.allocateType = RHIBufferAllocateType::eGPU;
    info.usageFlags.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
    RHIBuffer* output = device->CreateBuffer(info);
    buffers.push_back(output);
    info.allocateType = RHIBufferAllocateType::eCPURead;
    info.usageFlags.Clear();
    info.usageFlags.SetFlag(RHIBufferUsageFlagBits::eTransferDstBuffer);
    RHIBuffer* readback = device->CreateBuffer(info);
    buffers.push_back(readback);
    ASSERT_NE(output, nullptr);
    ASSERT_NE(readback, nullptr);
    RHISamplerCreateInfo sampler = RHISamplerCreateInfo::CreateLinearRepeat();
    sampler.repeatU = sampler.repeatV = sampler.repeatW = RHISamplerRepeatMode::eClampToEdge;
    RHISampler*  sampling                               = device->CreateSampler(sampler);
    RenderGraph& graph                                  = *device->GetCurrentFrameRDG();
    ASSERT_TRUE(graph.Begin());
    RDGComputePassDesc pass;
    pass.SetShaderProgramName("SpatialMaterialSamplingSP");
    pass.BindStorageBuffer("Results", output, RDGContentGuarantee::eFullWrite);
    pass.BindStorageBuffer("MaterialBuffer", materials);
    BindSceneTextureArray(pass, sampling, views, {sampling});
    graph.AddComputePass(std::move(pass)).RecordPassCommands([](RDGPassCmdEncoder& encoder) {
        encoder.Dispatch((total + 63) / 64, 1, 1);
    });
    graph.AddTransferPass("spatial_readback").CopyBuffer(output, readback, {0, 0, total * sizeof(Vec4)});
    ASSERT_TRUE(graph.End()) << graph.GetResult().message;
    ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;
    device->FlushRHIThread();
    device->WaitForIdle();
    const uint8_t* mapped = readback->Map();
    ASSERT_NE(mapped, nullptr);
    HeapVector<Vec4> values(total);
    std::memcpy(values.data(), mapped, total * sizeof(Vec4));
    readback->Unmap();
    uint32_t differences      = 0;
    uint32_t alphaDifferences = 0;
    float    maxDifference    = 0;
    for (uint32_t sample = 0; sample < perBinding * 4; ++sample)
    {
        const Vec4 a = values[sample];
        const Vec4 b = values[sample + perBinding * 4];
        for (uint32_t channel = 0; channel < 4; ++channel)
        {
            ASSERT_TRUE(std::isfinite(a[channel]) && std::isfinite(b[channel]));
            differences   += a[channel] != b[channel] ? 1u : 0u;
            maxDifference  = std::max(maxDifference, std::abs(a[channel] - b[channel]));
        }
        alphaDifferences += (a.a >= 0.5f) != (b.a >= 0.5f) ? 1u : 0u;
    }
    RecordProperty("float_channel_differences", differences);
    RecordProperty("alpha_decision_differences", alphaDifferences);
    RecordProperty("max_float_difference", std::to_string(maxDifference));
    EXPECT_EQ(differences, 0u);
    EXPECT_EQ(alphaDifferences, 0u);
    EXPECT_NE(values[0], values[perBinding * 2]);
    EXPECT_EQ(std::memcmp(values.data(), values.data() + perBinding * 8, perBinding * sizeof(Vec4)), 0);
    graph.Reset();
}

TEST_P(ArraySceneTextureIntegrationTest, SpatialQualificationFailureAllowsNativeRetry)
{
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    SpatialQualificationPipelineFailure::calls = 0;
    {
        test::ScopedVulkanCall<PFN_vkCreateComputePipelines> failure(vkCreateComputePipelines,
                                                                     SpatialQualificationPipelineFailure::Create);
        EXPECT_FALSE(textures->QualifySpatialTextureSampling());
        EXPECT_EQ(textures->GetTextureSamplingParameters().y, 0);
        EXPECT_EQ(SpatialQualificationPipelineFailure::calls, 1u);
    }
    EXPECT_FALSE(device->AreSubmissionsBlocked());
    ASSERT_TRUE(textures->QualifySpatialTextureSampling());
    EXPECT_NE(textures->GetTextureSamplingParameters().y, 0);
    RecordProperty("rounding_rule", static_cast<int>(textures->GetTextureSamplingParameters().y));
    RecordProperty("device_name", device->GetGPUInfo().deviceName.data());
}

#include "NormalSceneTextureIntegrationTests.inl"

std::vector<RHIExecutionMode> AssetUploadModes()
{
    std::vector<RHIExecutionMode> modes;
    const char*                   env = std::getenv("ZENTEST_GPU_FULL_MATRIX");
    if (env != nullptr && std::string_view(env) == "1")
    {
        modes = {RHIExecutionMode::eInline, RHIExecutionMode::eThreaded};
    }
    else
    {
        modes = {RHIExecutionMode::eThreaded};
    }
    return modes;
}

INSTANTIATE_TEST_SUITE_P(Execution, ArraySceneTextureIntegrationTest, testing::ValuesIn(AssetUploadModes()));
} // namespace
