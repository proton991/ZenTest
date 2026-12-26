#include "Graphics/RenderCore/GISettings.h"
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

TEST(GIRuntimeSettings, ReloadRejectsInvalidValuesWithoutPartiallyApplying)
{
    const char* rejected[] = {"async_compute=invalid",
                              "gi_per_pixel_samples=0",
                              "gi_per_pixel_samples=0.75",
                              "gi_per_pixel_samples=2",
                              "gi_diffuse_cache=invalid",
                              "gi_reblur_history_frames=0",
                              "gi_reblur_stabilization_frames=64",
                              "gi_reblur_blur_radius=-1",
                              "gi_reblur_specular_prepass_radius=129",
                              "gi_restir_spatial_samples=5",
                              "gi_restir_spatial_samples=0",
                              "gi_sampling_phase=64",
                              "gi_method=restir",
                              "gi_tracing=hardware",
                              "gi_denoiser=relax",
                              "gi_shadows=true",
                              "shadow_map_resolution=0",
                              "gi_analytic_lighting=invalid",
                              "gi_environment_lighting=1",
                              "gi_emissive_lighting=0"};

    for (const char* input : rejected)
    {
        SCOPED_TRACE(input);

        std::istringstream stream(std::string("gi_indirect_intensity=2\n") + input);

        platform::ConfigLoader config(stream);

        GIRuntimeSettings settings;

        settings.shadowMapResolution = 128;

        EXPECT_FALSE(LoadGIRuntimeSettings(config, settings));

        EXPECT_EQ(settings.shadowMapResolution, 128u);

        EXPECT_EQ(settings.lighting.indirectIntensity, 1.0f);
    }
}

TEST(GIRuntimeSettings, IndirectDiffuseSwitchesLiveAsContent)
{
    GIRuntimeSettings settings;
    ASSERT_TRUE(ApplyGIPreset(GIPreset::Optimal, settings));
    EXPECT_TRUE(settings.lighting.indirectDiffuse);
    settings.lighting.indirectDiffuse   = false;
    settings.lighting.specularOcclusion = false;
    EXPECT_EQ(GetGIPreset(settings), GIPreset::Optimal);
    ASSERT_TRUE(ApplyGIPreset(GIPreset::Optimal, settings));
    EXPECT_FALSE(settings.lighting.indirectDiffuse);
    EXPECT_FALSE(settings.lighting.specularOcclusion);
    std::istringstream     stream("gi_indirect_diffuse=false\n");
    platform::ConfigLoader config(stream);
    GIRuntimeSettings      loaded;
    ASSERT_TRUE(LoadGIRuntimeSettings(config, loaded));
    EXPECT_FALSE(loaded.lighting.indirectDiffuse);
}


TEST(GIRuntimeSettings, OptimalPreservesLightingAndFallsBackWithoutNRDStorageImages)
{
    GIRuntimeSettings settings;
    settings.lighting.environmentLighting = false;
    ASSERT_TRUE(ApplyGIPreset(GIPreset::Optimal, settings));
    EXPECT_TRUE(settings.lighting.restirGI);
    EXPECT_TRUE(settings.lighting.restirHistory);
    EXPECT_FALSE(settings.lighting.restirSpatial);
    EXPECT_FALSE(settings.lighting.environmentLighting);
    RHIGPUInfo gpu;
    gpu.supportStorageImageWithoutFormat = false;
    ResolveGIAutomaticProvider(settings, gpu);
    EXPECT_EQ(GetGIDenoiser(settings.lighting), GIDenoiser::Off);
}

TEST(GIRuntimeSettings, PerPixelReuseAndCoverageAreIndependentOfReblur)
{
    GISettings settings;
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
TEST(GIRuntimeSettings, EveryCombinationRoundTripsThroughEngineConfigAndZenAppArguments)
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
                    GIRuntimeSettings settings;
                    ASSERT_TRUE(ApplyGIPreset(GIPreset::Optimal, settings));
                    settings.optimal = false;
                    SetGITracing(settings.lighting, static_cast<GITracing>(tracing));
                    SetGIDenoiser(settings.lighting, static_cast<GIDenoiser>(denoiser));
                    SetGIShadows(settings.lighting, static_cast<GIShadows>(shadows));
                    settings.lighting.perPixelSamples = shadows == 0u ? 0.25f : 0.5f;
                    settings.lighting.diffuseCache    = false;
                    if (GetGIDenoiser(settings.lighting) == GIDenoiser::Reblur)
                    {
                        settings.lighting.reblurSettings = {42, 0, 12.5f, 0.0f, 18.25f, false};
                    }
                    settings.lighting.restirHistory     = method == 0u;
                    settings.lighting.indirectIntensity = 0.75f;
                    settings.lighting.sampleLocalLights = shadows != 0u;
                    EXPECT_EQ(GetGIMethod(settings.lighting), static_cast<GIMethod>(method));
                    EXPECT_EQ(GetGITracing(settings.lighting), static_cast<GITracing>(tracing));
                    EXPECT_EQ(GetGIDenoiser(settings.lighting), static_cast<GIDenoiser>(denoiser));
                    EXPECT_EQ(GetGIShadows(settings.lighting), static_cast<GIShadows>(shadows));

                    const std::string      text = FormatGIConfig(settings, true);
                    std::istringstream     stream(text);
                    platform::ConfigLoader config(stream);
                    GIRuntimeSettings      loaded;
                    ASSERT_TRUE(LoadGIRuntimeSettings(config, loaded)) << text;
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
    GIRuntimeSettings optimal;
    ASSERT_TRUE(ApplyGIPreset(GIPreset::Optimal, optimal));
    optimal.lighting.emissiveLighting  = false;
    optimal.lighting.sampleLocalLights = true;
    const std::string text             = FormatGIConfig(optimal, false);
    EXPECT_NE(text.find("gi_preset=optimal\n"), std::string::npos);
    EXPECT_NE(text.find("gi_enabled=false\n"), std::string::npos);
    EXPECT_EQ(text.find("gi_method"), std::string::npos);
    std::istringstream     stream(text);
    platform::ConfigLoader config(stream);
    GIRuntimeSettings      loaded;
    ASSERT_TRUE(LoadGIRuntimeSettings(config, loaded));
    EXPECT_EQ(loaded, optimal);
}

TEST(GIRuntimeSettings, OptionTableNamesAreUniqueAndFound)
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

TEST(GIRuntimeSettings, SavingReplacesOnlyTheGIOptionsOfAnEngineConfig)
{
    GIRuntimeSettings settings;
    ASSERT_TRUE(ApplyGIPreset(GIPreset::Optimal, settings));
    const std::string before = "model_base_path=Models\n# GI below\nvoxel_gi_enabled=true\ngi_preset=custom\n"
                               "voxel_gi_normal_bias_voxels=1.5\nvoxel_gi_restir=false\n"
                               "# gi_backend=auto\ngi_rt_shadows=false\nenvironment_intensity=1.0\n"
                               "gi_method=per-pixel\ngi_restir=true\n";
    const std::string after  = UpdateGIConfigText(before, settings, true);
    EXPECT_EQ(after.find("voxel_gi_"), std::string::npos);
    EXPECT_EQ(after, "model_base_path=Models\n# GI below\n" + FormatGIConfig(settings, true)
                         + "# gi_backend=auto\nenvironment_intensity=1.0\n");
    EXPECT_EQ(UpdateGIConfigText(after, settings, true), after);
    EXPECT_EQ(UpdateGIConfigText("default_model=Sponza\n", settings, false),
              "default_model=Sponza\n\n" + FormatGIConfig(settings, false));
}

TEST(GIRuntimeSettings, RejectsInvalidEnumsAndNonFiniteAPIValues)
{
    GIRuntimeSettings settings;

    settings.asyncCompute = static_cast<platform::AsyncComputeMode>(99);

    EXPECT_FALSE(ValidateGIRuntimeSettings(settings));

    settings                            = {};

    settings.lighting.indirectIntensity = std::numeric_limits<float>::infinity();

    EXPECT_FALSE(ValidateGIRuntimeSettings(settings));
}

TEST(GIRuntimeSettings, CacheBackendAliasConflictsPrecedenceAndCanonicalSerialization)
{
    // 1. Default without explicit override inherits enabled (HashGrid).
    {
        std::istringstream     stream("gi_preset=custom\n");
        platform::ConfigLoader config(stream);
        GIRuntimeSettings      loaded;
        ASSERT_TRUE(LoadGIRuntimeSettings(config, loaded));
        EXPECT_TRUE(loaded.lighting.diffuseCache);
    }

    // 2. Alias alone maps none -> false and hash-grid -> true, turning optimal off.
    struct CacheBackendAliasCase
    {
        const char* name;
        bool        expected;
    };
    const CacheBackendAliasCase aliasCases[] = {{"none", false}, {"hash-grid", true}};
    for (const CacheBackendAliasCase& entry : aliasCases)
    {
        const char* name     = entry.name;
        const bool  expected = entry.expected;
        SCOPED_TRACE(name);
        std::istringstream     stream(std::string("gi_cache_backend=") + name + "\n");
        platform::ConfigLoader config(stream);
        GIRuntimeSettings      loaded;
        ASSERT_TRUE(LoadGIRuntimeSettings(config, loaded));
        EXPECT_EQ(loaded.lighting.diffuseCache, expected);
        EXPECT_FALSE(loaded.optimal);

        // Canonical output writes only gi_diffuse_cache, never a second backend key.
        const std::string formatted = FormatGIConfig(loaded, true);
        EXPECT_NE(formatted.find(expected ? "gi_diffuse_cache=true\n" : "gi_diffuse_cache=false\n"), std::string::npos);
        EXPECT_EQ(formatted.find("gi_cache_backend"), std::string::npos);
    }

    // 3. Matching legacy + alias in same layer succeed regardless of order.
    const char* agreements[] = {
        "voxel_gi_diffuse_cache=false\ngi_cache_backend=none\n", "gi_diffuse_cache=true\nvoxel_gi_cache_backend=hash-grid\n",
        "gi_diffuse_cache=false\ngi_cache_backend=none\n",       "gi_cache_backend=none\ngi_diffuse_cache=false\n",
        "gi_diffuse_cache=true\ngi_cache_backend=hash-grid\n",   "gi_cache_backend=hash-grid\ngi_diffuse_cache=true\n"};
    for (const char* input : agreements)
    {
        SCOPED_TRACE(input);
        std::istringstream     stream(input);
        platform::ConfigLoader config(stream);
        GIRuntimeSettings      loaded;
        ASSERT_TRUE(LoadGIRuntimeSettings(config, loaded));
        EXPECT_EQ(loaded.lighting.diffuseCache, std::string_view(input).find("hash-grid") != std::string_view::npos);
    }

    // 4. Conflicting legacy + alias in same layer are rejected regardless of order without partial mutation.
    const char* conflicts[] = {"voxel_gi_diffuse_cache=false\ngi_cache_backend=hash-grid\n",
                               "gi_diffuse_cache=true\ngi_cache_backend=none\n",
                               "gi_cache_backend=none\ngi_diffuse_cache=true\n",
                               "gi_diffuse_cache=false\ngi_cache_backend=hash-grid\n",
                               "gi_cache_backend=hash-grid\ngi_diffuse_cache=false\n",
                               "gi_cache_backend=sharc\n",
                               "gi_cache_backend=\n"};
    for (const char* input : conflicts)
    {
        SCOPED_TRACE(input);
        std::istringstream     stream(std::string("gi_indirect_intensity=3\n") + input);
        platform::ConfigLoader config(stream);
        GIRuntimeSettings      loaded;
        loaded.lighting.indirectIntensity = 1.5f;
        loaded.lighting.diffuseCache      = true;
        EXPECT_FALSE(LoadGIRuntimeSettings(config, loaded));
        EXPECT_FLOAT_EQ(loaded.lighting.indirectIntensity, 1.5f);
        EXPECT_TRUE(loaded.lighting.diffuseCache);
    }

    // 5. Higher-priority override layer supersedes inherited setting across spellings.
    {
        GIRuntimeSettings inherited;
        inherited.lighting.diffuseCache = true;
        std::istringstream     overrideStream("gi_cache_backend=none\n");
        platform::ConfigLoader overrideConfig(overrideStream);
        GIRuntimeSettings      result;
        ASSERT_TRUE(LoadGIRuntimeSettings(overrideConfig, result, &inherited));
        EXPECT_FALSE(result.lighting.diffuseCache);

        std::istringstream     reEnableStream("gi_diffuse_cache=true\n");
        platform::ConfigLoader reEnableConfig(reEnableStream);
        ASSERT_TRUE(LoadGIRuntimeSettings(reEnableConfig, result, &result));
        EXPECT_TRUE(result.lighting.diffuseCache);
    }

    // 6. Argument lookup resolves alias, and UpdateGIConfigText replaces alias lines with canonical output.
    const GIConfigOption* aliasOpt = FindGIConfigArgument("cache-backend");
    ASSERT_NE(aliasOpt, nullptr);
    EXPECT_STREQ(aliasOpt->key, "gi_cache_backend");
    GIRuntimeSettings canonical;
    canonical.lighting.diffuseCache = false;
    const std::string updated       = UpdateGIConfigText("model_base_path=Models\ngi_cache_backend=none\n", canonical, true);
    EXPECT_EQ(updated.find("gi_cache_backend"), std::string::npos);
    EXPECT_NE(updated.find("gi_diffuse_cache=false\n"), std::string::npos);
}

} // namespace
