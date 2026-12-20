#include "ImGui/LightingBackendControls.h"
#include "imgui.h"
#include "imgui_internal.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <string>

namespace zen::ui
{
namespace
{
using Provider = rc::VoxelGISettings::RayProvider;

} // namespace

TEST(GITracingTest, EveryChoiceHasALabel)
{
    for (uint32_t index = 0; index < static_cast<uint32_t>(rc::GIMethod::Count); ++index)
    {
        EXPECT_GT(std::string(GetGIMethodLabel(static_cast<rc::GIMethod>(index))).size(), 0u);
    }
    EXPECT_STREQ(GetGITracingLabel(rc::GITracing::RayTracingPipeline), "Hardware RT pipeline");
    EXPECT_STREQ(GetGIDenoiserLabel(rc::GIDenoiser::Reblur), "NRD REBLUR");
    EXPECT_STREQ(GetGIShadowsLabel(rc::GIShadows::RayTracedReuse), "Ray traced with reuse");
}

// The GI settings panel shown by the editor and the runtime UI. Drawn headlessly; ImGui logs the drawn text.
class LightingBackendControlsTest : public testing::Test
{
protected:
    void SetUp() override
    {
        context               = ImGui::CreateContext();
        ImGuiIO& io           = ImGui::GetIO();
        io.IniFilename        = nullptr;
        io.DisplaySize        = ImVec2(900, 1400);
        io.DeltaTime          = 1.0f / 60.0f;
        unsigned char* pixels = nullptr;
        int            width = 0, height = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    }

    void TearDown() override
    {
        ImGui::DestroyContext(context);
    }

    std::string Draw(rc::VoxelGIRuntimeSettings&       settings,
                     bool                              hardwareReady,
                     const char*                       reason     = "ray queries unsupported",
                     const rc::VoxelGIRuntimeSettings* effective  = nullptr,
                     bool                              temporalAA = false,
                     const char*                       activate   = nullptr)
    {
        GIControlsContext controls;
        controls.temporalAA         = temporalAA;
        controls.effective          = effective;
        controls.hardwareReady      = hardwareReady;
        controls.reason             = reason;
        controls.rayQueries         = true;
        controls.rayTracingPipeline = true;
        if (activate)
        {
            ImGui::ActivateItemByID(ImGui::FindWindowByName("GI tracing test")->GetID(activate));
        }
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(900, 1400));
        ImGui::Begin("GI tracing test");
        ImGui::LogToBuffer();
        EXPECT_EQ(DrawGIControls(settings, controls), activate != nullptr);
        const std::string text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::End();
        ImGui::Render();

        return text;
    }

    std::string Draw(rc::VoxelGISettings& cone, bool hardwareReady, const char* reason = "ray queries unsupported")
    {
        rc::VoxelGIRuntimeSettings settings;
        settings.cone          = cone;
        const std::string text = Draw(settings, hardwareReady, reason);
        cone                   = settings.cone;
        return text;
    }

    ImGuiContext* context{nullptr};
};

TEST_F(LightingBackendControlsTest, SceneStatusReportsReadiness)
{
    EXPECT_EQ(GetGILightingStatus(GILightingState::Inactive), nullptr);
    EXPECT_STREQ(GetGILightingStatus(GILightingState::Ready), "GI ready");
    EXPECT_STREQ(GetGILightingStatus(GILightingState::Unavailable), "GI unavailable. Check Rendering for details.");
}


TEST_F(LightingBackendControlsTest, PerPixelOnlyOffersNRDAndKeepsReuseSeparate)
{
    rc::VoxelGISettings settings;
    settings.restirGI      = true;
    settings.restirHistory = true;
    const std::string text = Draw(settings, true);
    EXPECT_NE(text.find("ReSTIR GI"), std::string::npos);
    EXPECT_NE(text.find("Temporal reuse"), std::string::npos);
    EXPECT_NE(text.find("NRD REBLUR"), std::string::npos);
    EXPECT_EQ(text.find("Temporal only"), std::string::npos);
    EXPECT_EQ(text.find("Spatial only"), std::string::npos);
    EXPECT_EQ(text.find("History frames"), std::string::npos);
    EXPECT_NE(text.find("Specular GI"), std::string::npos);
    EXPECT_NE(text.find("Shadow method"), std::string::npos);
}
} // namespace zen::ui
