#pragma once
#include "ZenAsset/Processor/World.h"
#include "ZenAsset/Processor/Assembly.h"
#include "ZenAsset/Reader/Assembly.h"
#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>

namespace zen::test
{
inline zenasset::Scene AssemblyTriangle(const std::string& name, bool sparseUV, bool deform = false)
{
    zenasset::Scene scene;
    scene.name           = name;
    scene.sourcePath     = "missing-source/" + name + ".gltf";
    scene.sourceDocument = "{\"source\":\"" + name + "\"}";
    scene.vertices.resize(3);
    scene.vertices[1].pos.x = 1;
    scene.vertices[2].pos.y = 1;
    for (zenasset::Vertex& vertex : scene.vertices)
    {
        vertex.normal  = zenasset::Vec4(0, 0, 1, 0);
        vertex.tangent = zenasset::Vec4(1, 0, 0, 1);
        vertex.weight0 = zenasset::Vec4(1, 0, 0, 0);
    }
    scene.indices            = {0, 1, 2};
    scene.vertexTexCoordSets = sparseUV ? std::vector<uint64_t>{0, 7} : std::vector<uint64_t>{1};
    scene.vertexTexCoords.resize(3);
    for (zenasset::VertexTextureCoordinates& coordinates : scene.vertexTexCoords)
    {
        coordinates = sparseUV ? zenasset::VertexTextureCoordinates{zenasset::Vec2(.2f), zenasset::Vec2(.7f)}
                               : zenasset::VertexTextureCoordinates{zenasset::Vec2(.4f)};
    }
    // Canonical rows may omit trailing sets; the assembly must zero-fill them.
    if (sparseUV)
    {
        scene.vertexTexCoords[2].resize(1);
    }
    std::shared_ptr<zenasset::ImagePixels> pixels = std::make_shared<zenasset::ImagePixels>();
    pixels->width = pixels->height = 1;
    pixels->bytes                  = {uint8_t(sparseUV ? 32 : 64), 128, 192, 255};
    scene.images.push_back({"image-" + name, pixels});
    scene.samplers.resize(1);
    scene.textures.resize(2);
    scene.textures[0].image        = zenasset::ImageId{0};
    scene.textures[0].sampler      = zenasset::SamplerId{0};
    scene.textures[0].linearSource = zenasset::TextureId{1};
    scene.textures[0].format       = zenasset::PixelFormat::RGBA8Srgb;
    scene.textures[1].image        = zenasset::ImageId{0};
    scene.materials.resize(1);
    zenasset::MaterialAsset& material           = scene.materials[0];
    material.name                               = "material-" + name;
    material.m_pBaseColorTexture                = zenasset::TextureId{0};
    material.texCoordSets.baseColor             = sparseUV ? 1 : 0;
    material.features.clearcoatTexture.texture  = zenasset::TextureId{1};
    material.features.clearcoatTexture.texCoord = sparseUV ? 1 : 0;
    scene.meshes.resize(1);
    scene.meshes[0].name = "mesh-" + name;
    zenasset::MeshPrimitiveAsset primitive;
    primitive.vertexCount = primitive.indexCount = 3;
    primitive.material                           = zenasset::MaterialId{0};
    primitive.materialSlot                       = 0;
    primitive.bounds                             = zenasset::Bounds(zenasset::Vec3(0), zenasset::Vec3(1, 1, 0));
    scene.meshes[0].primitives.push_back(primitive);
    scene.nodes.resize(3);
    scene.nodes[0].name               = "mesh-node-" + name;
    scene.nodes[0].mesh               = zenasset::MeshId{0};
    scene.nodes[0].translation.x      = sparseUV ? 2.0f : 1.0f;
    scene.nodes[0].materials          = {zenasset::MaterialId{0}};
    scene.nodes[0].children           = {zenasset::NodeId{1}};
    scene.nodes[1].name               = "joint-light-camera-" + name;
    scene.nodes[1].parent             = zenasset::NodeId{0};
    scene.nodes[1].morphWeightsSource = zenasset::NodeId{0};
    scene.nodes[1].camera             = zenasset::CameraId{0};
    scene.nodes[1].light              = zenasset::LightId{0};
    // Definitions outside the selected scene remain unparented and uninstantiated.
    scene.nodes[2].name = "unselected-root-" + name;
    scene.roots         = {zenasset::NodeId{0}};
    scene.cameras.resize(1);
    scene.lights.resize(1);
    scene.lights[0].intensity = 3;
    scene.imageBasedLights.resize(1);
    scene.imageBasedLights[0].name      = "environment-" + name;
    scene.imageBasedLights[0].intensity = sparseUV ? 2.0f : 4.0f;
    scene.imageBasedLights[0].irradianceCoefficients.resize(9, zenasset::Vec3(.5f));
    std::shared_ptr<zenasset::EnvironmentCubePixels> cube = std::make_shared<zenasset::EnvironmentCubePixels>();
    cube->size = cube->mipLevels = 1;
    cube->rgba32FloatMipFaces.resize(6);
    for (std::vector<zenasset::Vec4>& face : cube->rgba32FloatMipFaces)
    {
        face.push_back(zenasset::Vec4(1));
    }
    scene.imageBasedLights[0].specular = cube;
    scene.imageBasedLight              = 0;
    scene.materialVariants             = {"night"};
    scene.variantPrimitives.push_back({0, 0, {0}});
    scene.extraVertexAttributes.push_back(
        {0, 0, "_CUSTOM", -1, 1, 5126, false, zenasset::VertexAttributeDomain::PrimitiveVertex, {1, 2, 3}});
    if (deform)
    {
        scene.nodes[0].skin         = zenasset::SkinId{0};
        scene.nodes[0].morphWeights = {.25f};
        scene.skins.push_back({"skin-" + name, 1, {1}, {zenasset::Mat4(1)}});
        scene.meshes[0].primitives[0].influences.resize(3, {{0, 1}});
        scene.morphPrimitives.resize(1);
        scene.morphPrimitives[0].targets.resize(1);
        zenasset::MorphTargetAsset& morph = scene.morphPrimitives[0].targets[0];
        morph.positions.resize(3, zenasset::Vec3(.1f, 0, 0));
        morph.texCoords.resize(scene.vertexTexCoordSets.size());
        for (std::vector<zenasset::Vec2>& set : morph.texCoords)
        {
            set.resize(3, zenasset::Vec2(.05f));
        }
        zenasset::AnimationAsset clip;
        clip.name = "clip-" + name;
        clip.samplers.push_back({zenasset::AnimationInterpolation::Linear, 3, {0, 1}, {0, 0, 0, 1, 0, 0}});
        clip.samplers.push_back({zenasset::AnimationInterpolation::Linear, 1, {0, 1}, {.2f, .8f}});
        clip.channels.push_back({0,
                                 0,
                                 zenasset::AnimationPath::Translation,
                                 {zenasset::AnimatedObject::Node, 0, zenasset::AnimatedProperty::Translation, 3}});
        const zenasset::AnimatedObject   objects[] = {zenasset::AnimatedObject::Material, zenasset::AnimatedObject::Camera,
                                                      zenasset::AnimatedObject::Light, zenasset::AnimatedObject::Environment};
        const zenasset::AnimatedProperty properties[] = {
            zenasset::AnimatedProperty::Roughness, zenasset::AnimatedProperty::CameraFov,
            zenasset::AnimatedProperty::LightIntensity, zenasset::AnimatedProperty::EnvironmentIntensity};
        for (uint32_t index = 0; index < 4; ++index)
        {
            clip.channels.push_back({1, 0, zenasset::AnimationPath::Property, {objects[index], 0, properties[index], 1}});
        }
        scene.animations.push_back(std::move(clip));
    }
    return scene;
}

struct AssemblyFiles
{
    void Open()
    {
        const int64_t stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        directory           = std::filesystem::temp_directory_path() / ("zen_assembly_tests_" + std::to_string(stamp));
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        ASSERT_FALSE(error) << error.message();
        path = directory / "scene.zenscene";
    }

    ~AssemblyFiles()
    {
        std::error_code error;
        if (!directory.empty())
        {
            std::filesystem::remove_all(directory, error);
        }
        EXPECT_FALSE(error) << error.message();
    }

    void WriteModels(bool deform = false)
    {
        for (uint32_t index = 0; index < 2; ++index)
        {
            const std::string key = index == 0 ? "first" : "second";
            ASSERT_NO_FATAL_FAILURE(StoreModel(index, AssemblyTriangle(key, index == 0, deform)));
        }
        assembly.instances.push_back({"one", "first"});
        zenasset::AssemblyInstance second{"two", "second"};
        second.transform[0].x = second.transform[1].y = second.transform[2].z = 2;
        second.transform[3].x                                                 = 10;
        second.submitLights                                                   = false;
        assembly.instances.push_back(second);
        zenasset::AssemblyInstance repeat{"three", "first"};
        repeat.transform[3].x = -4;
        assembly.instances.push_back(repeat);
        assembly.camera      = {"two", 0};
        assembly.environment = {"two", 0};
        WriteAssembly();
    }

    void StoreModel(uint32_t index, const zenasset::Scene& scene, const zenasset::SceneWriteOptions& options = {})
    {
        const std::string           key       = index == 0 ? "first" : "second";
        const std::filesystem::path modelPath = directory / (key + ".zenasset");
        const zenasset::Status      written   = zenasset::WriteScene(modelPath.string(), scene, options);
        ASSERT_TRUE(written.Succeeded()) << written.message;
        const zenasset::PackageResult package = zenasset::OpenPackage(modelPath.string());
        ASSERT_TRUE(package.status.Succeeded()) << package.status.message;
        zenasset::AssemblyModel model;
        model.key                         = key;
        model.path                        = modelPath.filename().string();
        model.identity                    = package.package->Identity();
        const zenasset::Status summarized = zenasset::SummarizeAssemblyModel(scene, model);
        ASSERT_TRUE(summarized.Succeeded()) << summarized.message;
        if (index == assembly.models.size())
        {
            assembly.models.push_back(std::move(model));
        }
        else
        {
            assembly.models[index] = std::move(model);
        }
    }

    void WriteAssembly()
    {
        const zenasset::Status finalized = zenasset::FinalizeAssembly(assembly);
        ASSERT_TRUE(finalized.Succeeded()) << finalized.message;
        const zenasset::Status written = zenasset::WriteAssembly(path.string(), assembly);
        ASSERT_TRUE(written.Succeeded()) << written.message;
    }


    void WriteAdjacentCells(bool ground = false, bool treeOnlyInEast = false)
    {
        ASSERT_NO_FATAL_FAILURE(WriteModels());
        if (ground)
        {
            zenasset::Scene floor                = AssemblyTriangle("floor", true);
            floor.vertices[1].pos.x              = 8;
            floor.vertices[2].pos                = zenasset::Vec4(0, 0, 8, 1);
            floor.meshes[0].primitives[0].bounds = {{0, 0, 0}, {8, 0, 8}};
            ASSERT_NO_FATAL_FAILURE(StoreModel(0, floor));
            WriteAssembly();
        }
        if (treeOnlyInEast)
        {
            // A new base map and a second, byte-identical view from the west.
            zenasset::Scene tree = AssemblyTriangle("second", false);
            tree.images.push_back(AssemblyTriangle("first", true).images[0]);
            zenasset::TextureAsset shared = tree.textures.front();
            shared.image                  = zenasset::ImageId{1};
            shared.linearSource           = {};
            tree.textures.push_back(shared);
            tree.materials[0].m_pEmissiveTexture = zenasset::TextureId{2};
            ASSERT_NO_FATAL_FAILURE(StoreModel(1, tree));
            WriteAssembly();
        }
        zenasset::WorldIndex world;
        world.name                           = "blocks";
        world.cellMeters                     = 120;
        world.origin                         = {1000000.015625, 0, -1000000.015625};
        world.gridZ                          = -60;
        const zenasset::PackageResult source = zenasset::OpenPackage(path.string());
        ASSERT_TRUE(source.status.Succeeded());
        world.source = source.package->Identity();
        for (const zenasset::AssemblyModel& model : assembly.models)
        {
            world.models.push_back({model.key, model.path, model.identity});
        }
        for (int32_t x = -1; x <= 0; ++x)
        {
            zenasset::WorldCell cell;
            cell.x      = x;
            cell.models = {0, 1};
            zenasset::SceneAssembly local;
            local.name      = zenasset::CellName(cell);
            local.models    = assembly.models;
            local.instances = {{"car_" + local.name, "first"}, {"tree_" + local.name, "second"}};
            if (treeOnlyInEast && x < 0)
            {
                local.instances.pop_back();
                local.models.pop_back();
                cell.models.pop_back();
            }
            for (zenasset::AssemblyInstance& instance : local.instances)
            {
                instance.submitLights = false;
            }
            if (ground)
            {
                // The second mesh is an upright wall at x=[4,5], z=1.
                local.instances[1].transform[3] = zenasset::Vec4(3, 0, 1, 1);
            }
            ASSERT_TRUE(zenasset::FinalizeAssembly(local).Succeeded());
            cell.placements                  = static_cast<uint32_t>(local.instances.size());
            cell.bounds                      = local.bounds;
            const std::filesystem::path temp = directory / (local.name + ".zenscene");
            ASSERT_TRUE(zenasset::WriteAssembly(temp.string(), local).Succeeded());
            {
                const zenasset::PackageResult stored = zenasset::OpenPackage(temp.string());
                ASSERT_TRUE(stored.status.Succeeded());
                cell.assembly = stored.package->Identity();
            }
            std::error_code error;
            std::filesystem::rename(temp, directory / zenasset::CellFileName(cell), error);
            ASSERT_FALSE(error) << error.message();
            world.cells.push_back(cell);
        }
        path                           = directory / "blocks.zenworld";
        const zenasset::Status written = zenasset::WriteWorld(path.string(), world);
        ASSERT_TRUE(written.Succeeded()) << written.message;
    }

    std::filesystem::path   directory;
    std::filesystem::path   path;
    zenasset::SceneAssembly assembly;
};
} // namespace zen::test
