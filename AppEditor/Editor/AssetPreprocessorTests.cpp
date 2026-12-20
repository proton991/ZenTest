#include "Editor/Services/AssetPreprocessor.h"
#include "ZenAsset/Reader/Assembly.h"
#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>

namespace zen::editor
{
namespace
{
std::string Text(const std::filesystem::path& path)
{
    const std::u8string text = path.generic_u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::string ReadBytes(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    std::string   content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return content;
}

void Finish(AssetPreprocessor& build)
{
    const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (build.IsRunning() && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        build.Poll();
    }
    EXPECT_FALSE(build.IsRunning());
}
} // namespace

TEST(AssetPreprocessor, SingleAndMultipleSourcesBuildNativeAssemblyOutsideEditor)
{
    std::error_code             error;
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path(error)
        / ("ZenPreprocess test " + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ASSERT_FALSE(error);
    ASSERT_TRUE(std::filesystem::create_directory(directory, error));
    const std::filesystem::path source = directory / "one model.obj";
    const std::filesystem::path second = directory / "second model.obj";
    std::ofstream(source) << "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    std::ofstream(second) << "v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n";
    AssetPreprocessor build;
    build.outputDirectory = Text(directory / "cooked output");
    ASSERT_TRUE(build.AddSource(Text(source)));
    EXPECT_FALSE(build.AddSource(Text(source)));
    EXPECT_FALSE(build.AddSource(Text(directory / "missing.fbx")));
    ASSERT_TRUE(build.Start()) << build.GetStatusText();
    EXPECT_FLOAT_EQ(build.GetProgress(), 0.0f);
    EXPECT_FALSE(build.Start());
    EXPECT_TRUE(build.IsRunning());
    Finish(build);
    ASSERT_TRUE(build.Succeeded()) << build.GetLog();
    EXPECT_FLOAT_EQ(build.GetProgress(), 1.0f);
    EXPECT_EQ(build.GetProgressText(), "Complete");
    EXPECT_NE(build.GetLog().find("zenasset-progress-v1 0 importing"), std::string::npos);
    EXPECT_NE(build.GetLog().find("zenasset-progress-v1 4294967295 publishing"), std::string::npos);
    zenasset::AssemblyReadResult single = zenasset::ReadAssembly(build.GetOutput());
    ASSERT_TRUE(single.status.Succeeded()) << single.status.message;
    ASSERT_EQ(single.assembly->models.size(), 1);
    const std::filesystem::path model =
        std::filesystem::path(build.GetOutput()).parent_path() / single.assembly->models[0].path;
    const zenasset::SceneMetadataResult metadata = zenasset::ReadSceneMetadata(Text(model));
    ASSERT_TRUE(metadata.status.Succeeded()) << metadata.status.message;
    const zenasset::TextureSettings& textures = metadata.metadata.processing.textures;
    EXPECT_TRUE(textures.generateMipmaps && textures.compressBC7 && textures.compressBC5Normals
                && textures.compressBC4Occlusion);
    EXPECT_TRUE(single.assembly->instances[0].submitLights);
    ASSERT_TRUE(build.AddSource(Text(second)));
    ASSERT_TRUE(build.Start());
    Finish(build);
    ASSERT_TRUE(build.Succeeded()) << build.GetLog();
    zenasset::AssemblyReadResult both = zenasset::ReadAssembly(build.GetOutput());
    ASSERT_TRUE(both.status.Succeeded()) << both.status.message;
    EXPECT_EQ(both.assembly->models.size(), 2);
    EXPECT_EQ(both.assembly->counts.triangles, 2);
    EXPECT_EQ(both.assembly->models[0].identity, single.assembly->models[0].identity);
    EXPECT_EQ(zenasset::VerifyAssemblyDependencies(build.GetOutput(), *both.assembly).code, zenasset::StatusCode::Success);
    {
        std::ofstream large(second, std::ios::trunc);
        large << "v 0 0 0\nv 2 0 0\nv 0 2 0\n";
        for (uint32_t face = 0; face < 200000; ++face)
        {
            large << "f 1 2 3\n";
        }
    }
    ASSERT_TRUE(build.Start());
    build.Cancel();
    EXPECT_FALSE(build.IsRunning());
    EXPECT_FALSE(build.Succeeded());
    EXPECT_LT(build.GetProgress(), 1.0f);
    EXPECT_EQ(build.GetProgressText(), "Cancelled");
    zenasset::AssemblyReadResult cancelled = zenasset::ReadAssembly(build.GetOutput());
    ASSERT_TRUE(cancelled.status.Succeeded());
    EXPECT_EQ(*cancelled.assembly, *both.assembly);
    std::ofstream(second, std::ios::trunc) << "invalid obj";
    ASSERT_TRUE(build.Start());
    Finish(build);
    EXPECT_FALSE(build.Succeeded());
    zenasset::AssemblyReadResult retained = zenasset::ReadAssembly(build.GetOutput());
    ASSERT_TRUE(retained.status.Succeeded());
    EXPECT_EQ(*retained.assembly, *both.assembly);
    single.assembly.reset();
    both.assembly.reset();
    cancelled.assembly.reset();
    retained.assembly.reset();
    std::filesystem::remove_all(directory, error);
    EXPECT_FALSE(error);
}

TEST(AssetPreprocessor, RejectsInvalidRequestBeforeStarting)
{
    AssetPreprocessor build;
    EXPECT_FALSE(build.Start());
    EXPECT_FALSE(build.IsRunning());
    EXPECT_FALSE(build.AddSource(std::string("bad\0path.obj", 12)));
    build.inputMode    = AssetPreprocessor::InputMode::Manifest;
    build.manifestPath = std::string("bad\0manifest.json", 17);
    EXPECT_FALSE(build.Start());
    EXPECT_FALSE(build.IsRunning());
    build.Cancel();
    EXPECT_FALSE(build.Succeeded());
}

TEST(AssetPreprocessor, ManifestModeBuildsV2PlacementsAndRejectsInvalidManifests)
{
    std::error_code             error;
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path(error)
        / ("ZenPreprocess manifest " + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ASSERT_FALSE(error);
    const std::filesystem::path manifestDir = directory / "manifest dir";
    const std::filesystem::path modelsDir   = directory / "source models";
    ASSERT_TRUE(std::filesystem::create_directories(manifestDir, error));
    ASSERT_FALSE(error);
    ASSERT_TRUE(std::filesystem::create_directories(modelsDir, error));
    ASSERT_FALSE(error);

    const std::filesystem::path propSource = modelsDir / "spaced prop.obj";
    std::ofstream(propSource, std::ios::binary) << "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";

    const std::filesystem::path manifestPath = manifestDir / "scene build.json";
    const std::string           manifestJson = R"({
        "version":2, "outputDirectory":"../cooked manifest output", "assembly":"placed_scene.zenscene",
        "jobs":[{"key":"prop","source":"../source models/spaced prop.obj"}],
        "instances":[
            {"key":"first","model":"prop","transform":[1,0,0,0,0,1,0,0,0,0,1,0,1,2,3,1]},
            {"key":"second","model":"prop","transform":[1,0,0,0,0,1,0,0,0,0,1,0,4,5,6,1],"submitLights":false}
        ]})";
    std::ofstream(manifestPath, std::ios::binary) << manifestJson;

    AssetPreprocessor build;
    build.inputMode       = AssetPreprocessor::InputMode::Manifest;
    build.manifestPath    = Text(manifestPath);
    build.outputDirectory = Text(directory / "ignored output");
    build.name            = "ignored_name";
    ASSERT_TRUE(build.Start()) << build.GetStatusText();
    Finish(build);
    ASSERT_TRUE(build.Succeeded()) << build.GetLog();

    const std::filesystem::path expectedOutput =
        (directory / "cooked manifest output" / "placed_scene.zenscene").lexically_normal();
    EXPECT_EQ(build.GetOutput(), Text(expectedOutput));
    EXPECT_EQ(ReadBytes(manifestPath), manifestJson);

    zenasset::AssemblyReadResult built = zenasset::ReadAssembly(build.GetOutput());
    ASSERT_TRUE(built.status.Succeeded()) << built.status.message;
    ASSERT_EQ(built.assembly->models.size(), 1u);
    ASSERT_EQ(built.assembly->instances.size(), 2u);
    EXPECT_EQ(built.assembly->instances[0].transform[3], zenasset::Vec4(1, 2, 3, 1));
    EXPECT_EQ(built.assembly->instances[1].transform[3], zenasset::Vec4(4, 5, 6, 1));
    EXPECT_FALSE(built.assembly->instances[1].submitLights);
    EXPECT_TRUE(zenasset::VerifyAssemblyDependencies(build.GetOutput(), *built.assembly).Succeeded());

    // The small manifest fits. Its model reservation must still be rejected by the child process.
    build.planningBudgetMiB = 1;
    ASSERT_TRUE(build.Start()) << build.GetStatusText();
    Finish(build);
    EXPECT_FALSE(build.Succeeded());
    EXPECT_NE(build.GetLog().find("model job 0 (prop)"), std::string::npos);
    EXPECT_EQ(ReadBytes(manifestPath), manifestJson);

    build.planningBudgetMiB = 0;
    EXPECT_FALSE(build.Start());
    EXPECT_TRUE(build.GetLog().empty());
    build.planningBudgetMiB                 = 64;
    const std::filesystem::path badManifest = manifestDir / "invalid.json";
    build.manifestPath                      = Text(badManifest);
    std::ofstream(badManifest) << "{not valid json";
    EXPECT_FALSE(build.Start());
    std::ofstream(badManifest) << R"({"version":1,"outputDirectory":"out",
        "jobs":[{"source":"../source models/spaced prop.obj","output":"prop.zenasset"}]})";
    EXPECT_FALSE(build.Start());
    EXPECT_FALSE(build.IsRunning());
    EXPECT_FALSE(build.Succeeded());
    const zenasset::AssemblyReadResult preserved = zenasset::ReadAssembly(Text(expectedOutput));
    ASSERT_TRUE(preserved.status.Succeeded()) << preserved.status.message;
    EXPECT_EQ(*preserved.assembly, *built.assembly);

    built.assembly.reset();
    std::filesystem::remove_all(directory, error);
    EXPECT_FALSE(error);
}
} // namespace zen::editor
