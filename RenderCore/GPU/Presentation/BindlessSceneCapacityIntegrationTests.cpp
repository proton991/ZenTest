#include "ZenRender/Scene/Math.h"
#include "ZenRender/Runtime/RenderDevice.h"
#include "Graphics/RenderCore/RenderScene.h"
#include "ZenRender/Renderer/ShaderPrograms.h"
#include "ZenRender/Features/RendererUtils.h"
#include "Graphics/RenderCore/RenderConfig.h"
#include "SceneGraph/Scene.h"
#include "SceneGraph/Texture.h"
#include <gtest/gtest.h>
#include <cstring>
#include <string>

namespace
{
using namespace zen;
using namespace zen::rc;

// A scene of single-texel textures. Scene textures occupy the 2D heap from slot zero.
struct TexelScene
{
    explicit TexelScene(uint32_t textureCount)
    {
        scene.GetAABB() = sg::AABB(Vec3(-1), Vec3(1));

        for (uint32_t texel = 0; texel < textureCount; ++texel)
        {
            UniquePtr<sg::Texture> texture = MakeUnique<sg::Texture>("capacity_texel");

            texture->width                 = 1;

            texture->height                = 1;

            texture->format                = asset::Format::R8G8B8A8_UNORM;

            texture->bytesData             = {255, 0, 0, 255};
            if (texel + 1 == textureCount)
            {
                texture->bytesData = {0, 255, 0, 255};
            }

            scene.AddComponent(std::move(texture));
        }

        data.pScene      = &scene;

        data.pVertices   = &vertex;

        data.pIndices    = &index;

        data.numVertices = 1;

        data.numIndices  = 1;
    }

    sg::Scene     scene;
    asset::Vertex vertex{};
    uint32_t      index{0};
    SceneData     data{};
};

// One texture more than the default 2D heap holds.
uint32_t GetOversizedTextureCount()
{
    return RHIBindlessHeapCapacities{}.Get(RHIBindlessHeapType::eTexture2D) + 1;
}

// Each device reads the heap request when its backend initializes.
class BindlessSceneCapacityIntegrationTest : public testing::Test
{
protected:
    void SetUp() override
    {
        m_previous = zen::rc::RenderConfig::GetInstance().rhiDevice.BindlessHeapCapacities();

        zen::rc::RenderConfig::GetInstance().rhiDevice.SetRayTracingDisabled(true);
    }

    void TearDown() override
    {
        DestroyDevice();

        zen::rc::RenderConfig::GetInstance().rhiDevice.SetBindlessHeapCapacities(m_previous);

        zen::rc::RenderConfig::GetInstance().rhiDevice.SetRayTracingDisabled(false);
    }

    void CreateDevice(const RHIBindlessHeapCapacities& capacities)
    {
        ASSERT_TRUE(zen::rc::RenderConfig::GetInstance().rhiDevice.SetBindlessHeapCapacities(capacities));

        m_device = CreateRenderDevice(2, RHIExecutionMode::eThreaded, AsyncComputeMode::eDisabled);

        m_device->Init(nullptr);

        ASSERT_TRUE(BuildShaderPrograms(*m_device, RenderConfig::GetInstance().hybridHitStream));
    }

    void DestroyDevice()
    {
        if (m_device)
        {
            m_device->FlushRHIThread();

            m_device->WaitForIdle();

            m_device.Reset();
        }
    }

    // Only the slot beyond the default heap capacity contains a green texel.
    bool ExecuteSceneBinding(const RenderScene& scene)
    {
        ShaderProgram* program =
            ZEN_NEW() ComputeFileSP(m_device.Get(), "BindlessCapacitySP", "Tests/scene_bindless_capacity.comp.spv");
        m_device->GetShaderProgramManager().StoreProgram(program);
        RHIBufferCreateInfo info{};
        info.size         = sizeof(Vec4);
        info.allocateType = RHIBufferAllocateType::eCPURead;
        info.usageFlags.SetFlag(RHIBufferUsageFlagBits::eStorageBuffer);
        RHIBuffer*   readback = m_device->CreateBuffer(info);
        RenderGraph& graph    = *m_device->GetCurrentFrameRDG();
        bool         executed = program->GetShader() && readback && graph.Begin();
        if (executed)
        {
            RDGComputePassDesc pass;
            pass.SetShaderProgramName("BindlessCapacitySP");
            pass.BindValue("uSlots", glm::uvec4(GetOversizedTextureCount() - 1, 0, 0, 0));
            pass.BindStorageBuffer("Results", readback, RDGContentGuarantee::eFullWrite);
            BindSceneTextureArray(pass, m_device->CreateSampler({}), scene);
            graph.AddComputePass(std::move(pass)).RecordPassCommands(DispatchOnce);
            executed = graph.End() && m_device->ExecuteRenderGraph(graph);
            EXPECT_TRUE(executed) << graph.GetResult().message;
            m_device->FlushRHIThread();
            m_device->WaitForIdle();
        }
        bool matched = false;
        if (executed && !m_device->AreSubmissionsBlocked())
        {
            const uint8_t* data = readback->Map();
            if (data)
            {
                Vec4 color;
                std::memcpy(&color, data, sizeof(color));
                matched = color == Vec4(0, 1, 0, 1);
                readback->Unmap();
            }
        }
        m_device->DestroyBuffer(readback);
        return matched;
    }

    static void DispatchOnce(RDGPassCmdEncoder& encoder)
    {
        encoder.Dispatch(1, 1, 1);
    }

    UniquePtr<RenderDevice>   m_device;
    RHIBindlessHeapCapacities m_previous;
};

using BindlessSceneCapacityDeathTest = BindlessSceneCapacityIntegrationTest;

TEST_F(BindlessSceneCapacityDeathTest, SceneLoadAbortsWhenTexturesExceedTheHeap)
{
    const uint32_t textureCount = GetOversizedTextureCount();

    const std::string message =
        std::to_string(textureCount) + " textures, but the bindless texture heap holds " + std::to_string(textureCount - 1);

    // Only the death-test child creates a device; it stops before changing the scene or allocating.
    EXPECT_DEATH(
        {
            TexelScene source(textureCount);

            CreateDevice(RHIBindlessHeapCapacities{});

            RenderScene rejected(m_device.Get(), source.data);
        },
        message);
}

TEST_F(BindlessSceneCapacityIntegrationTest, ConfiguredHeapLoadsAndBindsTexturesBeyondTheDefault)
{
    const uint32_t textureCount = GetOversizedTextureCount();

    TexelScene source(textureCount);

    RHIBindlessHeapCapacities configured;

    configured.Set(RHIBindlessHeapType::eTexture2D, textureCount);

    ASSERT_NO_FATAL_FAILURE(CreateDevice(configured));

    ASSERT_EQ(m_device->GetGPUInfo().bindlessHeapCapacities.Get(RHIBindlessHeapType::eTexture2D), textureCount);

    RenderScene loaded(m_device.Get(), source.data);

    loaded.Init();

    EXPECT_EQ(loaded.GetSceneTextureViews().size(), textureCount);

    EXPECT_TRUE(ExecuteSceneBinding(loaded));

    loaded.Destroy();
}
} // namespace
