#include "Graphics/RenderCore/VoxelGISettings.h"
#include "Platform/ConfigLoader.h"
#include <gtest/gtest.h>
#include <limits>
#include <sstream>
#include <span>
#include <string>
#include <tuple>

namespace
{
using namespace zen;

using namespace zen::rc;

TEST(VoxelGIRuntimeSettings, ReloadRejectsInvalidValuesWithoutPartiallyApplying)
{
    const char* rejected[] = {"async_compute=invalid",
                              "voxel_gi_per_pixel_samples=0",
                              "voxel_gi_per_pixel_samples=0.75",
                              "voxel_gi_per_pixel_samples=2",
                              "voxel_gi_diffuse_cache=invalid",
                              "voxel_gi_reblur_history_frames=0",
                              "voxel_gi_reblur_stabilization_frames=64",
                              "voxel_gi_reblur_blur_radius=-1",
                              "voxel_gi_reblur_specular_prepass_radius=129",
                              "voxel_gi_restir_spatial_samples=5",
                              "voxel_gi_restir_spatial_samples=0",
                              "voxel_gi_sampling_phase=64",
                              "voxel_gi_method=restir",
                              "voxel_gi_tracing=hardware",
                              "voxel_gi_denoiser=relax",
                              "voxel_gi_shadows=true",
                              "shadow_map_resolution=0",
                              "voxel_gi_analytic_lighting=invalid",
                              "voxel_gi_environment_lighting=1",
                              "voxel_gi_emissive_lighting=0"};

    for (const char* input : rejected)
    {
        SCOPED_TRACE(input);

        std::istringstream stream(std::string("voxel_gi_indirect_intensity=2\n") + input);

        platform::ConfigLoader config(stream);

        VoxelGIRuntimeSettings settings;

        settings.shadowMapResolution = 128;

        EXPECT_FALSE(LoadVoxelGIRuntimeSettings(config, settings));

        EXPECT_EQ(settings.shadowMapResolution, 128u);

        EXPECT_EQ(settings.cone.indirectIntensity, 1.0f);
    }
}

TEST(VoxelGIRuntimeSettings, IndirectDiffuseSwitchesLiveAsContent)
{
    VoxelGIRuntimeSettings settings;
    ASSERT_TRUE(ApplyVoxelGIPreset(VoxelGIPreset::Optimal, settings));
    EXPECT_TRUE(settings.cone.indirectDiffuse);
    settings.cone.indirectDiffuse   = false;
    settings.cone.specularOcclusion = false;
    EXPECT_EQ(GetVoxelGIPreset(settings), VoxelGIPreset::Optimal);
    ASSERT_TRUE(ApplyVoxelGIPreset(VoxelGIPreset::Optimal, settings));
    EXPECT_FALSE(settings.cone.indirectDiffuse);
    EXPECT_FALSE(settings.cone.specularOcclusion);
    std::istringstream     stream("voxel_gi_indirect_diffuse=false\n");
    platform::ConfigLoader config(stream);
    VoxelGIRuntimeSettings loaded;
    ASSERT_TRUE(LoadVoxelGIRuntimeSettings(config, loaded));
    EXPECT_FALSE(loaded.cone.indirectDiffuse);
}


TEST(VoxelGIRuntimeSettings, OptimalPreservesLightingAndFallsBackWithoutNRDStorageImages)
{
    VoxelGIRuntimeSettings settings;
    settings.cone.environmentLighting = false;
    ASSERT_TRUE(ApplyVoxelGIPreset(VoxelGIPreset::Optimal, settings));
    EXPECT_TRUE(settings.cone.restirGI);
    EXPECT_TRUE(settings.cone.restirHistory);
    EXPECT_FALSE(settings.cone.restirSpatial);
    EXPECT_FALSE(settings.cone.environmentLighting);
    RHIGPUInfo gpu;
    gpu.supportStorageImageWithoutFormat = false;
    ResolveVoxelGIAutomaticProvider(settings, gpu);
    EXPECT_EQ(GetGIDenoiser(settings.cone), GIDenoiser::Off);
}

TEST(VoxelGIRuntimeSettings, PerPixelReuseAndCoverageAreIndependentOfReblur)
{
    VoxelGISettings settings;
    settings.restirGI      = true;
    settings.restirHistory = true;
    for (const GIDenoiser denoiser : {GIDenoiser::Off, GIDenoiser::Reblur})
    {
        SetGIDenoiser(settings, denoiser);
        EXPECT_TRUE(settings.UsesReceiverReuse());
        settings.perPixelSamples = 1.f;
        EXPECT_EQ(settings.ReceiverGrid({13, 9}), glm::uvec3(13, 9, 1));
        settings.perPixelSamples = .5f;
        EXPECT_EQ(settings.ReceiverGrid({13, 9}), glm::uvec3(7, 9, 2));
        settings.perPixelSamples = .25f;
        EXPECT_EQ(settings.ReceiverGrid({13, 9}), glm::uvec3(7, 5, 4));
    }
    settings.indirectDiffuse = false;
    EXPECT_FALSE(settings.UsesReceiverReuse());
}
TEST(VoxelGIRuntimeSettings, EveryCombinationRoundTripsThroughEngineConfigAndZenAppArguments)
{
    for (uint32_t method = 0; method < static_cast<uint32_t>(GIMethod::Count); ++method)
    {
        for (uint32_t tracing = 0; tracing < static_cast<uint32_t>(GITracing::Count); ++tracing)
        {
            if (!IsGITracingOffered(static_cast<GITracing>(tracing)))
            {
                continue;
            }
            for (uint32_t denoiser = 0; denoiser < static_cast<uint32_t>(GIDenoiser::Count); ++denoiser)
            {
                for (uint32_t shadows = 0; shadows < static_cast<uint32_t>(GIShadows::Count); ++shadows)
                {
                    VoxelGIRuntimeSettings settings;
                    ASSERT_TRUE(ApplyVoxelGIPreset(VoxelGIPreset::Optimal, settings));
                    settings.optimal = false;
                    SetGITracing(settings.cone, static_cast<GITracing>(tracing));
                    SetGIDenoiser(settings.cone, static_cast<GIDenoiser>(denoiser));
                    SetGIShadows(settings.cone, static_cast<GIShadows>(shadows));
                    settings.cone.perPixelSamples = shadows == 0u ? 0.25f : 0.5f;
                    settings.cone.diffuseCache    = false;
                    if (GetGIDenoiser(settings.cone) == GIDenoiser::Reblur)
                    {
                        settings.cone.reblurSettings = {42, 0, 12.5f, 0.0f, 18.25f, false};
                    }
                    settings.cone.restirHistory     = method == 0u;
                    settings.cone.indirectIntensity = 0.75f;
                    settings.cone.sampleLocalLights = shadows != 0u;
                    EXPECT_EQ(GetGIMethod(settings.cone), static_cast<GIMethod>(method));
                    EXPECT_EQ(GetGITracing(settings.cone), static_cast<GITracing>(tracing));
                    EXPECT_EQ(GetGIDenoiser(settings.cone), static_cast<GIDenoiser>(denoiser));
                    EXPECT_EQ(GetGIShadows(settings.cone), static_cast<GIShadows>(shadows));

                    const std::string      text = FormatGIConfig(settings, true);
                    std::istringstream     stream(text);
                    platform::ConfigLoader config(stream);
                    VoxelGIRuntimeSettings loaded;
                    ASSERT_TRUE(LoadVoxelGIRuntimeSettings(config, loaded)) << text;
                    EXPECT_EQ(loaded, settings) << text;

                    // ZenApp turns --gi-<name>=<value> into the option's engine.cfg line.
                    std::istringstream arguments(FormatGIArguments(settings, true));
                    std::string        argument;
                    std::string        lines;
                    while (arguments >> argument)
                    {
                        ASSERT_TRUE(argument.starts_with("--gi-")) << argument;
                        const size_t          equals = argument.find('=');
                        const GIConfigOption* option = FindGIConfigArgument(argument.substr(5, equals - 5));
                        ASSERT_NE(option, nullptr) << argument;
                        lines += std::string(option->key) + "=" + argument.substr(equals + 1) + "\n";
                    }
                    EXPECT_EQ(lines, text);
                }
            }
        }
    }
    // The optimal configuration writes only the preset and the content.
    VoxelGIRuntimeSettings optimal;
    ASSERT_TRUE(ApplyVoxelGIPreset(VoxelGIPreset::Optimal, optimal));
    optimal.cone.emissiveLighting  = false;
    optimal.cone.sampleLocalLights = true;
    const std::string text         = FormatGIConfig(optimal, false);
    EXPECT_NE(text.find("voxel_gi_preset=optimal\n"), std::string::npos);
    EXPECT_NE(text.find("voxel_gi_enabled=false\n"), std::string::npos);
    EXPECT_EQ(text.find("voxel_gi_method"), std::string::npos);
    std::istringstream     stream(text);
    platform::ConfigLoader config(stream);
    VoxelGIRuntimeSettings loaded;
    ASSERT_TRUE(LoadVoxelGIRuntimeSettings(config, loaded));
    EXPECT_EQ(loaded, optimal);
}

TEST(VoxelGIRuntimeSettings, OptionTableNamesAreUniqueAndFound)
{
    std::span<const GIConfigOption> options = GetGIConfigOptions();
    for (const GIConfigOption& option : options)
    {
        const std::string name = GetGIConfigArgumentName(option);
        EXPECT_EQ(name.find('_'), std::string::npos) << name;
        EXPECT_EQ(FindGIConfigArgument(name), &option) << name;
    }
    EXPECT_STREQ(FindGIConfigArgument("shadow-map-resolution")->key, "shadow_map_resolution");
    EXPECT_EQ(FindGIConfigArgument("voxel-resolution"), nullptr);
    EXPECT_EQ(FindGIConfigArgument("mode"), nullptr);
    EXPECT_EQ(FindGIConfigArgument("rt-shadows"), nullptr);
    EXPECT_EQ(FindGIConfigArgument("history-response"), nullptr);
}

TEST(VoxelGIRuntimeSettings, SavingReplacesOnlyTheGIOptionsOfAnEngineConfig)
{
    VoxelGIRuntimeSettings settings;
    ASSERT_TRUE(ApplyVoxelGIPreset(VoxelGIPreset::Optimal, settings));
    const std::string before = "model_base_path=Models\n# GI below\nvoxel_gi_enabled=true\nvoxel_gi_preset=custom\n"
                               "# voxel_gi_backend=auto\nvoxel_gi_rt_shadows=false\nenvironment_intensity=1.0\n"
                               "voxel_gi_method=per-pixel\nvoxel_gi_restir=true\n";
    const std::string after  = UpdateGIConfigText(before, settings, true);
    EXPECT_EQ(after, "model_base_path=Models\n# GI below\n" + FormatGIConfig(settings, true)
                         + "# voxel_gi_backend=auto\nenvironment_intensity=1.0\n");
    EXPECT_EQ(UpdateGIConfigText(after, settings, true), after);
    EXPECT_EQ(UpdateGIConfigText("default_model=Sponza\n", settings, false),
              "default_model=Sponza\n\n" + FormatGIConfig(settings, false));
}

TEST(VoxelGIRuntimeSettings, RejectsInvalidEnumsAndNonFiniteAPIValues)
{
    VoxelGIRuntimeSettings settings;

    settings.asyncCompute = static_cast<platform::AsyncComputeMode>(99);

    EXPECT_FALSE(ValidateVoxelGIRuntimeSettings(settings));

    settings                        = {};

    settings.cone.indirectIntensity = std::numeric_limits<float>::infinity();

    EXPECT_FALSE(ValidateVoxelGIRuntimeSettings(settings));
}

} // namespace
