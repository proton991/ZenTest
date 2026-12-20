#include "ZenRender/Scene/Math.h"
#include "AssetLib/SceneLoader.h"
#include "AssetLib/WorldStream.h"
#include "Systems/SceneEditor.h"
#include "../../Support/AssemblyFiles.h"
#include "AssetLib/SceneGeometryPages.h"
#include "Graphics/RenderCore/GeometryStreaming.h"
#include "ZenAsset/Processor/GeometryPages.h"
#include "AssetLib/SceneAssetIO.h"
#include "AssetLib/SceneRuntimeBuilder.h"
#include "ZenAsset/Processor/Assembly.h"
#include "ZenAsset/Reader/Assembly.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>

using namespace zen;

namespace
{
using zen::test::AssemblyTriangle;

class SceneAssemblyTest : public testing::Test, protected zen::test::AssemblyFiles
{
protected:
    void SetUp() override
    {
        Open();
    }

    void VerifyCrossPackageImageSharing(bool indexedDirectory)
    {
        zenasset::Scene first  = AssemblyTriangle("first", true);
        zenasset::Scene second = AssemblyTriangle("second", false);
        if (indexedDirectory)
        {
            const uint8_t    seeds[2]  = {32, 64};
            zenasset::Scene* models[2] = {&first, &second};
            for (uint32_t model = 0; model < 2; ++model)
            {
                std::shared_ptr<zenasset::ImagePixels> mipPixels = std::make_shared<zenasset::ImagePixels>();
                mipPixels->width                                 = 2;
                mipPixels->height                                = 2;
                mipPixels->mips = {std::vector<uint8_t>(16, seeds[model]), std::vector<uint8_t>(4, seeds[model])};
                models[model]->images[0].pixels = std::move(mipPixels);
            }
        }
        // Preserve the different original pixels as a negative control with equal names.
        first.images[0].name = second.images[0].name = "different";
        for (zenasset::Scene* model : {&first, &second})
        {
            model->images.push_back({"shared", first.images[0].pixels});
            model->textures.resize(3);
            model->textures[2].image                              = zenasset::ImageId{1};
            model->textures[2].sampler                            = zenasset::SamplerId{0};
            model->materials[0].features.clearcoatTexture.texture = zenasset::TextureId{2};
        }
        zenasset::SceneWriteOptions options;
        options.directoryLayout  = indexedDirectory;
        options.indexedImageMips = indexedDirectory;
        ASSERT_NO_FATAL_FAILURE(StoreModel(0, first, options));
        ASSERT_NO_FATAL_FAILURE(StoreModel(1, second, options));
        assembly.instances.push_back({"one", "first"});
        assembly.instances.push_back({"two", "second"});
        ASSERT_NO_FATAL_FAILURE(WriteAssembly());
        const asset::SceneLoadResult loaded = asset::LoadScene(path.string());
        ASSERT_TRUE(loaded.scene) << loaded.error;
        ASSERT_TRUE(loaded.asset);
        const asset::SceneAsset& canonical = *loaded.asset;
        ASSERT_EQ(canonical.images.size(), 4u);
        ASSERT_EQ(canonical.textures.size(), 6u);
        ASSERT_EQ(canonical.materials.size(), 2u);
        EXPECT_EQ(canonical.images[1].name, "first/shared");
        EXPECT_EQ(canonical.images[3].name, "second/shared");
        EXPECT_EQ(canonical.images[1].pixels.Get(), canonical.images[3].pixels.Get());
        EXPECT_NE(canonical.images[0].pixels.Get(), canonical.images[2].pixels.Get());
        for (uint32_t model = 0; model < 2; ++model)
        {
            const uint32_t view = 3 * model + 2;
            EXPECT_EQ(canonical.materials[model].features.clearcoatTexture.texture.value, view);
            EXPECT_EQ(canonical.textures[view].image.value, 2 * model + 1);
            EXPECT_EQ(canonical.textures[view].sampler.value, model);
            SharedPtr<const asset::ImagePixels, MultiThreadCounter> lease;
            ASSERT_TRUE(asset::ResolveImagePixels(canonical.images[2 * model].pixels, lease));
            const HeapVector<uint8_t>& base = asset::GetImageBaseBytes(*lease);
            ASSERT_EQ(base.size(), indexedDirectory ? 16u : 4u);
            EXPECT_EQ(base[0], model == 0 ? 32u : 64u);
        }

        asset::SceneImportRequest request{path.string()};
        request.retainCanonicalAsset   = false;
        request.deferIndexedPayloads   = true;
        asset::SceneLoadResult runtime = asset::LoadScene(request);
        ASSERT_TRUE(runtime.scene) << runtime.error;
        const HeapVector<sg::Texture*>& textures = runtime.scene->scene->GetComponents<sg::Texture>();
        ASSERT_GE(textures.size(), canonical.textures.size()); // Runtime also appends its built-in defaults.
        const SharedPtr<const asset::ImagePixels, MultiThreadCounter> descriptor = textures[5]->pixels;
        ASSERT_TRUE(descriptor);
        EXPECT_EQ(textures[2]->pixels.Get(), descriptor.Get());
        ASSERT_TRUE(descriptor->payloadSource);
        EXPECT_TRUE(descriptor->bytes.empty());
        runtime.scene.Reset();

        asset::ImagePayloadCost cost;
        ASSERT_TRUE(descriptor->payloadSource->GetCost(cost));
        EXPECT_EQ(cost.indexed, indexedDirectory);
        EXPECT_GT(cost.storedBytes, 0u);
        EXPECT_GT(cost.canonicalBytes, 0u);

        std::atomic<bool>       cancelled{true};
        asset::ImageReadRequest cancelledRequest;
        cancelledRequest.cancelled                   = &cancelled;
        const asset::ImageReadResult cancelledResult = descriptor->payloadSource->ReadLevels(cancelledRequest);
        EXPECT_FALSE(cancelledResult.pixels);
        EXPECT_EQ(cancelledResult.storedBytesRead, 0u);
        EXPECT_EQ(cancelledResult.decodedBytes, 0u);
        EXPECT_FALSE(cancelledResult.error.empty());

        asset::ImageReadRequest tinyBudget;
        tinyBudget.maxBytes                     = 1;
        const asset::ImageReadResult tinyResult = descriptor->payloadSource->ReadLevels(tinyBudget);
        EXPECT_FALSE(tinyResult.pixels);
        EXPECT_EQ(tinyResult.storedBytesRead, 0u);
        EXPECT_EQ(tinyResult.decodedBytes, 0u);
        EXPECT_FALSE(tinyResult.error.empty());

        asset::ImageReadRequest coarseRequest;
        coarseRequest.firstLevel                  = 1;
        coarseRequest.levelCount                  = 1;
        const asset::ImageReadResult coarseResult = descriptor->payloadSource->ReadLevels(coarseRequest);
        if (indexedDirectory)
        {
            ASSERT_TRUE(coarseResult.pixels) << coarseResult.error;
            EXPECT_GT(coarseResult.storedBytesRead, 0u);
            EXPECT_EQ(coarseResult.decodedBytes, 4u);
            EXPECT_EQ(coarseResult.pixels->width, 1u);
            EXPECT_EQ(coarseResult.pixels->height, 1u);
            ASSERT_EQ(coarseResult.pixels->mips.size(), 1u);
            ASSERT_EQ(coarseResult.pixels->mips[0].size(), 4u);
            EXPECT_EQ(coarseResult.pixels->mips[0][0], 32u);
        }
        else
        {
            EXPECT_FALSE(coarseResult.pixels);
            EXPECT_EQ(coarseResult.storedBytesRead, 0u);
            EXPECT_EQ(coarseResult.decodedBytes, 0u);
            EXPECT_FALSE(coarseResult.error.empty());
        }

        asset::ImageReadRequest boundedWhole;
        boundedWhole.maxBytes                    = cost.canonicalBytes + cost.storedBytes + 4096u;
        const asset::ImageReadResult wholeResult = descriptor->payloadSource->ReadLevels(boundedWhole);
        ASSERT_TRUE(wholeResult.pixels) << wholeResult.error;
        EXPECT_GT(wholeResult.storedBytesRead, 0u);
        EXPECT_EQ(wholeResult.decodedBytes, indexedDirectory ? 20u : 4u);

        SharedPtr<const asset::ImagePixels, MultiThreadCounter> runtimeLease;
        ASSERT_TRUE(asset::ResolveImagePixels(descriptor, runtimeLease));
        ASSERT_EQ(runtimeLease->mips.size(), indexedDirectory ? 2u : 0u);
        const HeapVector<uint8_t>& base = asset::GetImageBaseBytes(*runtimeLease);
        ASSERT_EQ(base.size(), indexedDirectory ? 16u : 4u);
        EXPECT_EQ(base[0], 32u);
    }

};
} // namespace

TEST_F(SceneAssemblyTest, SharesRepeatedGeometryAndRemapsMixedMaterialAndUVTables)
{
    ASSERT_NO_FATAL_FAILURE(WriteModels());
    const asset::SceneLoadResult loaded = asset::LoadScene(path.string());
    ASSERT_TRUE(loaded.scene) << loaded.error;
    ASSERT_TRUE(loaded.asset);
    EXPECT_EQ(loaded.format, "zenscene");
    const asset::SceneAsset& canonical = *loaded.asset;
    EXPECT_TRUE(canonical.sourceDocument.empty());
    ASSERT_EQ(canonical.vertices.size(), 6u);
    ASSERT_EQ(canonical.indices.size(), 6u);
    for (uint32_t index = 0; index < 6; ++index)
    {
        EXPECT_EQ(canonical.indices[index], index);
    }
    ASSERT_EQ(canonical.vertexTexCoordSets.size(), 3u);
    EXPECT_EQ(canonical.vertexTexCoordSets[0], 0u);
    EXPECT_EQ(canonical.vertexTexCoordSets[1], 1u);
    EXPECT_EQ(canonical.vertexTexCoordSets[2], 7u);
    for (uint32_t index = 0; index < 6; ++index)
    {
        ASSERT_EQ(canonical.vertexTexCoords[index].size(), 3u);
        EXPECT_EQ(canonical.vertexTexCoords[index][0], index < 3 ? Vec2(.2f) : Vec2(0));
        EXPECT_EQ(canonical.vertexTexCoords[index][1], index < 3 ? Vec2(0) : Vec2(.4f));
        EXPECT_EQ(canonical.vertexTexCoords[index][2], index < 2 ? Vec2(.7f) : Vec2(0));
    }
    ASSERT_EQ(canonical.meshes.size(), 2u);
    ASSERT_EQ(canonical.materials.size(), 2u);
    ASSERT_EQ(canonical.images.size(), 2u);
    ASSERT_EQ(canonical.textures.size(), 4u);
    ASSERT_EQ(canonical.samplers.size(), 2u);
    for (uint32_t model = 0; model < 2; ++model)
    {
        const asset::MeshPrimitiveAsset& primitive = canonical.meshes[model].primitives[0];
        EXPECT_EQ(primitive.firstVertex, 3 * model);
        EXPECT_EQ(primitive.firstIndex, 3 * model);
        EXPECT_EQ(primitive.material.value, model);
        EXPECT_EQ(canonical.materials[model].m_pBaseColorTexture.value, 2 * model);
        EXPECT_EQ(canonical.materials[model].features.clearcoatTexture.texture.value, 2 * model + 1);
        EXPECT_EQ(canonical.materials[model].texCoordSets.baseColor, model == 0 ? 2u : 1u);
        EXPECT_EQ(canonical.materials[model].features.clearcoatTexture.texCoord, model == 0 ? 2u : 1u);
        EXPECT_EQ(canonical.textures[2 * model].linearSource.value, 2 * model + 1);
        EXPECT_EQ(canonical.textures[2 * model].image.value, model);
        EXPECT_EQ(canonical.textures[2 * model].sampler.value, model);
    }
    ASSERT_EQ(canonical.materialVariants.size(), 2u);
    ASSERT_EQ(canonical.variantPrimitives.size(), 2u);
    for (uint32_t model = 0; model < 2; ++model)
    {
        EXPECT_NE(canonical.materialVariants[model].find(model == 0 ? "first" : "second"), std::string::npos);
        EXPECT_EQ(canonical.variantPrimitives[model].mesh, model);
        ASSERT_EQ(canonical.variantPrimitives[model].materials.size(), 2u);
        EXPECT_EQ(canonical.variantPrimitives[model].materials[model], static_cast<int32_t>(model));
        EXPECT_EQ(canonical.variantPrimitives[model].materials[1 - model], -1);
        EXPECT_EQ(canonical.extraVertexAttributes[model].mesh, model);
    }
    EXPECT_EQ(loaded.scene->scene->GetRenderableCount(), 3u);
    const HeapVector<sg::Node*>& nodes = loaded.scene->scene->GetRenderableNodes();
    HeapVector<float>            positions;
    for (const sg::Node* node : nodes)
    {
        positions.push_back(node->GetData().modelMatrix[3].x);
    }
    std::sort(positions.begin(), positions.end());
    EXPECT_EQ(positions[0], -2);
    EXPECT_EQ(positions[1], 2);
    EXPECT_EQ(positions[2], 12);
    EXPECT_EQ(loaded.scene->normalizationCenter, Vec3(6, 1, 0));
    EXPECT_EQ(loaded.scene->normalizationScale, 1.0f / 16);
}

TEST_F(SceneAssemblyTest, GeometryPagesFollowModelOrderAndRejectStaleRevisions)
{
    ASSERT_NO_FATAL_FAILURE(WriteModels());
    for (uint32_t model = 0; model < 2; ++model)
    {
        zenasset::Scene grid  = AssemblyTriangle(assembly.models[model].key, model == 0);
        const uint32_t  width = model == 0 ? 5 : 9;
        grid.extraVertexAttributes.clear();
        grid.vertexTexCoords.clear();
        grid.indices.clear();
        const zenasset::Vertex base = grid.vertices.front();
        grid.vertices.assign(width * width, base);
        for (uint32_t i = 0; i < grid.vertices.size(); ++i)
        {
            const uint32_t    x      = i % width;
            const uint32_t    y      = i / width;
            zenasset::Vertex& vertex = grid.vertices[i];
            vertex.pos               = zenasset::Vec4(float(x) / (width - 1), float(y) / (width - 1), 0, 1);
            vertex.uv0               = zenasset::Vec2(vertex.pos.x, vertex.pos.y);
            vertex.uv1               = zenasset::Vec2(0.7f);
            if (x && y)
            {
                grid.indices.insert(grid.indices.end(), {i - width - 1, i - width, i, i - width - 1, i, i - 1});
            }
        }
        grid.meshes[0].primitives[0].vertexCount = static_cast<uint32_t>(grid.vertices.size());
        grid.meshes[0].primitives[0].indexCount  = static_cast<uint32_t>(grid.indices.size());
        ASSERT_NO_FATAL_FAILURE(StoreModel(model, grid));
        const zenasset::PackageResult package = zenasset::OpenPackage((directory / assembly.models[model].path).string());
        ASSERT_TRUE(package.status.Succeeded());
        const zenasset::Status written =
            zenasset::WriteGeometryPages((directory / (assembly.models[model].key + ".zengeo")).string(), package.package);
        ASSERT_TRUE(written.Succeeded()) << written.message;
    }
    ASSERT_NO_FATAL_FAILURE(WriteAssembly());
    asset::SceneImportRequest request{path.string()};
    request.geometryPageDirectory       = directory.string();
    const asset::SceneLoadResult loaded = asset::LoadScene(request);
    ASSERT_TRUE(loaded.scene) << loaded.error;
    ASSERT_TRUE(loaded.asset);
    EXPECT_EQ(loaded.asset->meshes[1].primitives.front().firstVertex, 0u);
    ASSERT_TRUE(loaded.scene->geometryPages);
    const HeapVector<asset::GeometryModel>& models = loaded.scene->geometryPages->models;
    ASSERT_EQ(models.size(), 2u);
    EXPECT_EQ(loaded.scene->scene->GetRenderableCount(), 3u);
    for (uint32_t i = 0; i < models.size(); ++i)
    {
        EXPECT_EQ(models[i].firstMesh, i);
        EXPECT_EQ(models[i].revision, assembly.models[i].identity);
        const std::span<const zenasset::GeometryLevel> levels = models[i].pages.Levels();
        ASSERT_GE(levels.size(), 2u);
        EXPECT_EQ(levels[0].vertexCount, i == 0 ? 25u : 81u);
    }
    EXPECT_EQ(models[0].uvSlots[1], 2u);
    EXPECT_EQ(models[1].uvSlots[0], 1u);
    const asset::SceneGeometryPages& pages = *loaded.scene->geometryPages;
    ASSERT_EQ(pages.sections.size(), 2u);
    EXPECT_EQ(pages.sections[0].placements.size(), 2u);
    EXPECT_EQ(pages.sections[1].placements.size(), 1u);
    EXPECT_LT(loaded.scene->vertices.size(), loaded.asset->vertices.size());
    EXPECT_LT(loaded.scene->indices.size(), loaded.asset->indices.size());
    const sg::SceneAssetData& data = loaded.scene->scene->GetAssetData();
    ASSERT_EQ(data.vertexTexCoords.size(), loaded.scene->vertices.size());
    size_t indexCount = 0;
    for (const asset::GeometrySection& range : pages.sections)
    {
        const zenasset::GeometryLevel& coarse  = pages.Levels(range).back();
        indexCount                            += coarse.indexCount;
        const uint32_t            baseVertex   = static_cast<uint32_t>(loaded.scene->vertices.size());
        zenasset::Cancellation    stop;
        const rc::GeometryPayload detail =
            rc::GeometryPayload::Read(models[range.model], range.firstPage, baseVertex, 3, {}, stop);
        ASSERT_TRUE(detail.status.Succeeded()) << detail.status.message;
        ASSERT_EQ(detail.uv.size(), pages.Levels(range).front().vertexCount * 3);
        ASSERT_EQ(detail.streams.indices.size(), pages.Levels(range).front().indexCount);
        for (uint32_t absolute : detail.streams.indices)
        {
            ASSERT_GE(absolute, baseVertex);
            const uint32_t vertex = absolute - baseVertex;
            ASSERT_LT(vertex, detail.streams.vertices.size());
            EXPECT_EQ(detail.uv[3 * vertex + range.model], Vec2(detail.streams.vertices[vertex].pos));
            EXPECT_EQ(detail.uv[3 * vertex + 2], range.model == 0 ? Vec2(0.7f) : Vec2(0));
        }
        stop.Cancel();
        EXPECT_EQ(rc::GeometryPayload::Read(models[range.model], range.firstPage, baseVertex, 3, {}, stop).status.code,
                  zenasset::StatusCode::Cancelled);
        for (const sg::SubMesh* sub : range.bindings)
        {
            EXPECT_EQ(sub->GetIndexCount(), coarse.indexCount);
            EXPECT_EQ(sub->GetFirstIndex(), range.fallback.firstIndex);
            EXPECT_EQ(sub->GetMaterialIndex(), range.model);
        }
        for (uint32_t i = 0; i < coarse.indexCount; ++i)
        {
            const uint32_t vertex = loaded.scene->indices[range.fallback.firstIndex + i];
            ASSERT_LT(vertex, loaded.scene->vertices.size());
            const Vec3 point(loaded.scene->vertices[vertex].pos);
            ASSERT_EQ(data.vertexTexCoords[vertex].size(), 3u);
            EXPECT_EQ(data.vertexTexCoords[vertex][range.model], Vec2(point));
            EXPECT_EQ(data.vertexTexCoords[vertex][2], range.model == 0 ? Vec2(0.7f) : Vec2(0));
        }
    }
    EXPECT_EQ(loaded.scene->indices.size(), indexCount);
    request.path                        = (directory / assembly.models[0].path).string();
    request.retainCanonicalAsset        = false;
    const asset::SceneLoadResult single = asset::LoadScene(request);
    ASSERT_TRUE(single.scene) << single.error;
    ASSERT_TRUE(single.scene->geometryPages);
    ASSERT_EQ(single.scene->geometryPages->models.size(), 1u);
    EXPECT_EQ(single.scene->geometryPages->models.front().uvSlots[1], 1u);
    ASSERT_NO_FATAL_FAILURE(StoreModel(0, AssemblyTriangle("edited", true)));
    const asset::SceneLoadResult stale = asset::LoadScene(request);
    EXPECT_FALSE(stale.scene);
    EXPECT_EQ(stale.status, asset::SceneImportStatus::InvalidData);
    request.geometryPageDirectory.clear();
    EXPECT_TRUE(asset::LoadScene(request).scene);
}

TEST_F(SceneAssemblyTest, LargerGeometryLoadsFirstWithoutChangingResourceOrInstanceOrder)
{
    ASSERT_NO_FATAL_FAILURE(WriteModels(true));
    zenasset::Scene second                    = AssemblyTriangle("second", false, true);
    second.indices                            = {0, 1, 2, 0, 1, 2};
    second.meshes[0].primitives[0].indexCount = 6;
    ASSERT_NO_FATAL_FAILURE(StoreModel(1, second));
    ASSERT_NO_FATAL_FAILURE(WriteAssembly());

    const asset::SceneLoadResult loaded = asset::LoadScene(path.string());
    ASSERT_TRUE(loaded.scene) << loaded.error;
    ASSERT_TRUE(loaded.asset);
    const asset::SceneAsset& canonical = *loaded.asset;
    ASSERT_EQ(canonical.meshes.size(), 2u);
    const asset::MeshPrimitiveAsset& firstPrimitive  = canonical.meshes[0].primitives[0];
    const asset::MeshPrimitiveAsset& secondPrimitive = canonical.meshes[1].primitives[0];
    EXPECT_EQ(firstPrimitive.firstVertex, 3u);
    EXPECT_EQ(firstPrimitive.firstIndex, 6u);
    EXPECT_EQ(secondPrimitive.firstVertex, 0u);
    EXPECT_EQ(secondPrimitive.firstIndex, 0u);
    for (uint32_t model = 0; model < 2; ++model)
    {
        const asset::MeshPrimitiveAsset& primitive = canonical.meshes[model].primitives[0];
        EXPECT_EQ(primitive.material.value, model);
        EXPECT_EQ(canonical.materials[model].m_pBaseColorTexture.value, 2 * model);
        EXPECT_EQ(canonical.textures[2 * model].image.value, model);
        EXPECT_EQ(canonical.morphPrimitives[model].mesh, model);
        EXPECT_EQ(canonical.extraVertexAttributes[model].mesh, model);
        EXPECT_EQ(canonical.variantPrimitives[model].mesh, model);
        for (uint32_t index = 0; index < primitive.indexCount; ++index)
        {
            EXPECT_EQ(canonical.indices[primitive.firstIndex + index], primitive.firstVertex + index % 3);
        }
    }
    EXPECT_EQ(canonical.vertexTexCoords[firstPrimitive.firstVertex][0], Vec2(.2f));
    EXPECT_EQ(canonical.vertexTexCoords[firstPrimitive.firstVertex][2], Vec2(.7f));
    EXPECT_EQ(canonical.vertexTexCoords[secondPrimitive.firstVertex][1], Vec2(.4f));
    ASSERT_EQ(canonical.roots.size(), 3u);
    EXPECT_EQ(canonical.nodes[canonical.roots[0].value].name, "one");
    EXPECT_EQ(canonical.nodes[canonical.roots[1].value].name, "two");
    EXPECT_EQ(canonical.nodes[canonical.roots[2].value].name, "three");
    EXPECT_EQ(canonical.nodes[canonical.roots[0].value + 1].mesh.value, 0u);
    EXPECT_EQ(canonical.nodes[canonical.roots[1].value + 1].mesh.value, 1u);
    EXPECT_EQ(canonical.nodes[canonical.roots[2].value + 1].mesh.value, 0u);
    EXPECT_EQ(loaded.scene->scene->GetRenderableCount(), 3u);
    EXPECT_EQ(canonical.preferredCameraNode, static_cast<int32_t>(canonical.roots[1].value + 2));
    EXPECT_EQ(canonical.imageBasedLight, 1);
}

TEST_F(SceneAssemblyTest, StaticModelKeepsItsCoordinatesInVertexStreamsAndPublishesBuildDiagnostics)
{
    zenasset::SceneWriteOptions options;
    options.metadata.diagnostics.push_back(
        {zenasset::DiagnosticSeverity::Warning, zenasset::StatusCode::InvalidData, "first.gltf", "clip", "Dropped a clip"});
    ASSERT_NO_FATAL_FAILURE(StoreModel(0, AssemblyTriangle("first", false), options));
    assembly.instances.push_back({"one", "first"});
    ASSERT_NO_FATAL_FAILURE(WriteAssembly());
    const asset::SceneLoadResult loaded = asset::LoadScene(path.string());
    ASSERT_TRUE(loaded.scene) << loaded.error;
    ASSERT_EQ(loaded.diagnostics.size(), 1u);
    EXPECT_EQ(loaded.diagnostics[0].severity, asset::SceneDiagnosticSeverity::Warning);
    EXPECT_EQ(loaded.diagnostics[0].object, "first/clip");
    EXPECT_EQ(loaded.diagnostics[0].message, "Dropped a clip");
    // One set fits uv0, so neither the composed asset nor a static runtime scene needs a second stream.
    ASSERT_TRUE(loaded.asset);
    EXPECT_TRUE(loaded.asset->vertexTexCoords.empty());
    ASSERT_EQ(loaded.asset->vertices.size(), 3u);
    EXPECT_EQ(loaded.asset->vertices[0].uv0, Vec2(.4f));
    const sg::SceneAssetData& data = loaded.scene->scene->GetAssetData();
    EXPECT_TRUE(data.deformations.empty());
    EXPECT_TRUE(data.bindVertices.empty());
    EXPECT_TRUE(data.bindVertexTexCoords.empty());
    EXPECT_TRUE(data.vertexTexCoords.empty());
    ASSERT_EQ(loaded.scene->vertices.size(), 3u);
    EXPECT_EQ(loaded.scene->vertices[0].uv0, Vec2(.4f));
}

TEST_F(SceneAssemblyTest, UninstantiatedSkinnedNodeKeepsAStaticTransferWithoutCoordinateRows)
{
    zenasset::Scene model = AssemblyTriangle("first", false);
    // The skinned definition is outside the selected scene, so no instance deforms.
    model.nodes[2].mesh = zenasset::MeshId{0};
    model.nodes[2].skin = zenasset::SkinId{0};
    model.skins.push_back({"skin-first", 1, {1}, {zenasset::Mat4(1)}});
    model.meshes[0].primitives[0].influences.resize(3, {{0, 1}});
    ASSERT_NO_FATAL_FAILURE(StoreModel(0, model));
    assembly.instances.push_back({"one", "first"});
    ASSERT_NO_FATAL_FAILURE(WriteAssembly());
    asset::SceneImportRequest request{path.string()};
    request.retainCanonicalAsset        = false;
    const asset::SceneLoadResult loaded = asset::LoadScene(request);
    ASSERT_TRUE(loaded.scene) << loaded.error;
    const sg::SceneAssetData& data = loaded.scene->scene->GetAssetData();
    EXPECT_TRUE(data.deformations.empty());
    EXPECT_TRUE(data.bindVertices.empty());
    EXPECT_TRUE(data.vertexTexCoords.empty());
    ASSERT_EQ(loaded.scene->vertices.size(), 3u);
    EXPECT_EQ(loaded.scene->vertices[0].uv0, Vec2(.4f));
}

TEST_F(SceneAssemblyTest, RuntimeOnlyLoadsPreserveGeometryAndLeaseNativeImages)
{
    ASSERT_NO_FATAL_FAILURE(WriteModels());
    const asset::SceneLoadResult reference = asset::LoadScene(path.string());
    ASSERT_TRUE(reference.scene) << reference.error;
    asset::SceneImportRequest request{path.string()};
    request.retainCanonicalAsset   = false;
    asset::SceneLoadResult runtime = asset::LoadScene(request);
    ASSERT_TRUE(runtime.scene) << runtime.error;
    EXPECT_FALSE(runtime.asset);
    EXPECT_EQ(runtime.scene->vertices.size(), reference.scene->vertices.size());
    EXPECT_EQ(runtime.scene->indices.size(), reference.scene->indices.size());
    EXPECT_TRUE(std::equal(runtime.scene->indices.begin(), runtime.scene->indices.end(), reference.scene->indices.begin()));
    for (size_t vertex = 0; vertex < runtime.scene->vertices.size(); ++vertex)
    {
        EXPECT_EQ(runtime.scene->vertices[vertex].pos, reference.scene->vertices[vertex].pos);
        EXPECT_EQ(runtime.scene->vertices[vertex].uv0, reference.scene->vertices[vertex].uv0);
        EXPECT_EQ(runtime.scene->vertices[vertex].uv1, reference.scene->vertices[vertex].uv1);
    }
    const HeapVector<sg::Texture*>& textures = runtime.scene->scene->GetComponents<sg::Texture>();
    ASSERT_FALSE(textures.empty());
    const SharedPtr<const asset::ImagePixels, MultiThreadCounter> descriptor = textures[0]->pixels;
    ASSERT_TRUE(descriptor);
    EXPECT_TRUE(descriptor->payloadSource);
    EXPECT_TRUE(descriptor->bytes.empty());
    runtime.scene.Reset();
    SharedPtr<const asset::ImagePixels, MultiThreadCounter> lease;
    ASSERT_TRUE(asset::ResolveImagePixels(descriptor, lease));
    EXPECT_EQ(lease->bytes.size(), 4u);
    EXPECT_FALSE(lease->payloadSource);
    lease.Reset();
    EXPECT_TRUE(descriptor->bytes.empty());
    request.path                        = (directory / "first.zenasset").string();
    const asset::SceneLoadResult single = asset::LoadScene(request);
    ASSERT_TRUE(single.scene) << single.error;
    EXPECT_FALSE(single.asset);
    EXPECT_FALSE(single.scene->vertices.empty());
}

TEST_F(SceneAssemblyTest, PreservesAuthoredLightsAndUsesExplicitInstanceSelections)
{
    ASSERT_NO_FATAL_FAILURE(WriteModels());
    const asset::SceneLoadResult loaded = asset::LoadScene(path.string());
    ASSERT_TRUE(loaded.scene) << loaded.error;
    ASSERT_TRUE(loaded.asset);
    uint32_t authored  = 0;
    uint32_t submitted = 0;
    for (const asset::NodeAsset& node : loaded.asset->nodes)
    {
        authored  += node.light.IsValid() ? 1u : 0u;
        submitted += node.light.IsValid() && node.submitLight ? 1u : 0u;
    }
    EXPECT_EQ(authored, 3u);
    EXPECT_EQ(submitted, 2u);
    EXPECT_EQ(loaded.scene->scene->GetComponents<sg::Light>().size(), 2u);
    ASSERT_GE(loaded.asset->preferredCameraNode, 0);
    EXPECT_EQ(loaded.scene->scene->GetAssetData().preferredCameraNode, loaded.asset->preferredCameraNode);
    ASSERT_NE(loaded.scene->scene->GetSelectedCamera(), nullptr);
    EXPECT_EQ(loaded.scene->scene->GetSelectedCamera()->worldMatrix[3].x, 12);
    const asset::NodeAsset& cameraNode = loaded.asset->nodes[loaded.asset->preferredCameraNode];
    EXPECT_TRUE(cameraNode.camera.IsValid());
    bool found = false;
    for (const UniquePtr<sg::Node>& node : loaded.scene->scene->GetNodes())
    {
        if (node->GetIndex() == static_cast<uint32_t>(loaded.asset->preferredCameraNode))
        {
            EXPECT_EQ(node->GetData().modelMatrix[3].x, 12);
            found = true;
        }
    }
    EXPECT_TRUE(found);
    ASSERT_GE(loaded.asset->imageBasedLight, 0);
    EXPECT_EQ(loaded.asset->imageBasedLights[loaded.asset->imageBasedLight].intensity, 4);
    EXPECT_EQ(loaded.scene->scene->GetAssetData().imageBasedLight, loaded.asset->imageBasedLight);
    assembly.camera      = {};
    assembly.environment = {};
    ASSERT_NO_FATAL_FAILURE(WriteAssembly());
    const asset::SceneLoadResult unselected = asset::LoadScene(path.string());
    ASSERT_TRUE(unselected.scene) << unselected.error;
    EXPECT_EQ(unselected.asset->preferredCameraNode, -1);
    EXPECT_EQ(unselected.asset->imageBasedLight, -1);
    EXPECT_TRUE(unselected.scene->scene->GetAssetData().explicitCameraSelection);
    EXPECT_EQ(unselected.scene->scene->GetSelectedCamera(), nullptr);
}

TEST_F(SceneAssemblyTest, CameraSelectionRequiresAnInstantiatedNodeAndSkipsUnselectedDefinitions)
{
    ASSERT_NO_FATAL_FAILURE(WriteModels());
    zenasset::Scene inactive = AssemblyTriangle("second", false);
    inactive.nodes[1].camera = {};
    inactive.nodes[2].camera = zenasset::CameraId{0};
    ASSERT_NO_FATAL_FAILURE(StoreModel(1, inactive));
    ASSERT_NO_FATAL_FAILURE(WriteAssembly());
    const asset::SceneLoadResult missing = asset::LoadScene(path.string());
    EXPECT_EQ(missing.status, asset::SceneImportStatus::InvalidData);
    EXPECT_FALSE(missing.asset);
    EXPECT_FALSE(missing.scene);

    zenasset::Scene active = AssemblyTriangle("second", false);
    std::swap(active.nodes[1], active.nodes[2]);
    active.nodes[0].children = {zenasset::NodeId{2}};
    active.nodes[1].camera   = zenasset::CameraId{0};
    ASSERT_NO_FATAL_FAILURE(StoreModel(1, active));
    ASSERT_NO_FATAL_FAILURE(WriteAssembly());
    const asset::SceneLoadResult selected = asset::LoadScene(path.string());
    ASSERT_TRUE(selected.scene) << selected.error;
    ASSERT_NE(selected.scene->scene->GetSelectedCamera(), nullptr);
    EXPECT_EQ(selected.scene->scene->GetSelectedCamera()->worldMatrix[3].x, 12);
    ASSERT_GE(selected.asset->preferredCameraNode, 0);
    const asset::NodeAsset& node = selected.asset->nodes[selected.asset->preferredCameraNode];
    EXPECT_NE(node.name.find("joint-light-camera-second"), std::string::npos);
}

TEST_F(SceneAssemblyTest, LegacyWriterRejectsAssemblyPoliciesWithoutPublishingPartialOutput)
{
    ASSERT_NO_FATAL_FAILURE(WriteModels());
    const asset::SceneLoadResult assemblyScene = asset::LoadScene(path.string());
    ASSERT_TRUE(assemblyScene.asset) << assemblyScene.error;
    const std::filesystem::path    flattened = directory / "flattened.zenasset";
    const asset::SceneImportReport rejected  = asset::WriteSceneAssetFile(flattened.string(), *assemblyScene.asset);
    EXPECT_EQ(rejected.status, asset::SceneImportStatus::UnsupportedFeature);
    EXPECT_FALSE(std::filesystem::exists(flattened));

    const asset::SceneLoadResult single = asset::LoadScene((directory / "first.zenasset").string());
    ASSERT_TRUE(single.asset) << single.error;
    EXPECT_FALSE(single.asset->explicitCameraSelection);
    EXPECT_EQ(single.asset->preferredCameraNode, -1);
    asset::SceneAsset lightPolicy = *single.asset;
    ASSERT_TRUE(lightPolicy.nodes[1].light.IsValid());
    lightPolicy.nodes[1].submitLight             = false;
    const std::filesystem::path    lights        = directory / "light-policy.zenasset";
    const asset::SceneImportReport rejectedLight = asset::WriteSceneAssetFile(lights.string(), lightPolicy);
    EXPECT_EQ(rejectedLight.status, asset::SceneImportStatus::UnsupportedFeature);
    EXPECT_FALSE(std::filesystem::exists(lights));
}

TEST_F(SceneAssemblyTest, RelocatesWithoutSourcesAndRejectsChangedDependenciesTransactionally)
{
    ASSERT_NO_FATAL_FAILURE(WriteModels());
    const std::filesystem::path relocated = directory / "relocated";
    std::error_code             error;
    std::filesystem::create_directories(relocated, error);
    ASSERT_FALSE(error);
    for (const char* name : {"scene.zenscene", "first.zenasset", "second.zenasset"})
    {
        std::filesystem::rename(directory / name, relocated / name, error);
        ASSERT_FALSE(error) << error.message();
    }
    path                                  = relocated / "scene.zenscene";
    const asset::SceneLoadResult previous = asset::LoadScene(path.string());
    ASSERT_TRUE(previous.scene) << previous.error;
    zenasset::Scene changed          = AssemblyTriangle("second", false);
    changed.vertices[1].pos.x        = .5f;
    const zenasset::Status rewritten = zenasset::WriteScene((relocated / "second.zenasset").string(), changed);
    ASSERT_TRUE(rewritten.Succeeded()) << rewritten.message;
    const asset::SceneLoadResult failed = asset::LoadScene(path.string());
    EXPECT_NE(failed.status, asset::SceneImportStatus::Success);
    EXPECT_FALSE(failed.scene);
    EXPECT_FALSE(failed.asset);
    EXPECT_EQ(previous.scene->scene->GetRenderableCount(), 3u);
    EXPECT_EQ(previous.asset->vertices[4].pos.x, 1);
    asset::SceneImportRequest cancelled{path.string()};
    cancelled.control = SharedPtr<asset::SceneImportControl, MultiThreadCounter>(new asset::SceneImportControl);
    cancelled.control->Cancel();
    const asset::SceneLoadResult stopped = asset::LoadScene(cancelled);
    EXPECT_EQ(stopped.status, asset::SceneImportStatus::Cancelled);
    EXPECT_FALSE(stopped.scene);
    EXPECT_FALSE(stopped.asset);
}

TEST_F(SceneAssemblyTest, RemapsSkinsMorphsAndTypedAnimationTargetsForRepeatedInstances)
{
    ASSERT_NO_FATAL_FAILURE(WriteModels(true));
    const asset::SceneLoadResult loaded = asset::LoadScene(path.string());
    ASSERT_TRUE(loaded.scene) << loaded.error;
    ASSERT_TRUE(loaded.asset);
    const asset::SceneAsset& canonical = *loaded.asset;
    EXPECT_EQ(canonical.vertices.size(), 6u);
    ASSERT_EQ(canonical.skins.size(), 3u);
    ASSERT_EQ(canonical.animations.size(), 3u);
    ASSERT_EQ(canonical.morphPrimitives.size(), 2u);
    for (const asset::NodeAsset& node : canonical.nodes)
    {
        if (node.mesh.IsValid())
        {
            ASSERT_TRUE(node.skin.IsValid());
            ASSERT_EQ(node.children.size(), 1u);
            const asset::SkinAsset& skin = canonical.skins[node.skin.value];
            ASSERT_EQ(skin.joints.size(), 1u);
            EXPECT_EQ(skin.joints[0], node.children[0].value);
            EXPECT_EQ(skin.skeleton, static_cast<int32_t>(node.children[0].value));
            EXPECT_EQ(canonical.nodes[node.children[0].value].morphWeightsSource.value,
                      static_cast<uint32_t>(&node - canonical.nodes.data()));
        }
    }
    for (const asset::AnimationAsset& clip : canonical.animations)
    {
        ASSERT_EQ(clip.channels.size(), 5u);
        const asset::NodeAsset& meshNode = canonical.nodes[clip.channels[0].node];
        EXPECT_TRUE(meshNode.mesh.IsValid());
        EXPECT_EQ(clip.channels[0].target.index, clip.channels[0].node);
        const asset::NodeAsset& child = canonical.nodes[meshNode.children[0].value];
        EXPECT_EQ(clip.channels[1].target.index, meshNode.materials[0].value);
        EXPECT_EQ(clip.channels[2].target.index, child.camera.value);
        EXPECT_EQ(clip.channels[3].target.index, child.light.value);
        EXPECT_LT(clip.channels[4].target.index, canonical.imageBasedLights.size());
    }
    for (const asset::MorphPrimitiveAsset& morph : canonical.morphPrimitives)
    {
        ASSERT_EQ(morph.targets.size(), 1u);
        ASSERT_EQ(morph.targets[0].texCoords.size(), 3u);
        const uint32_t absent = morph.mesh == 0 ? 1 : 0;
        EXPECT_TRUE(morph.targets[0].texCoords[absent].empty());
    }
}

TEST_F(SceneAssemblyTest, SharesIdenticalCookedImagesAcrossPackagesWhileKeepingSlotsAndDifferingPixelsDistinct)
{
    VerifyCrossPackageImageSharing(false);
}

TEST_F(SceneAssemblyTest, SharesIdenticalIndexedDirectoryImagesAcrossPackagesWhileKeepingSlotsDistinct)
{
    VerifyCrossPackageImageSharing(true);
}

TEST_F(SceneAssemblyTest, IndexedRuntimeCanReadSharedTailWithoutTouchingCorruptFinePixels)
{
    zenasset::Scene                        first  = AssemblyTriangle("first", true);
    zenasset::Scene                        second = AssemblyTriangle("second", false);
    std::shared_ptr<zenasset::ImagePixels> pixels = std::make_shared<zenasset::ImagePixels>();
    pixels->width = pixels->height = 256;
    pixels->mips.resize(3);
    pixels->mips[0].resize(256 * 256 * 4, 17);
    pixels->mips[1].resize(128 * 128 * 4, 29);
    pixels->mips[2].resize(64 * 64 * 4, 41);
    first.images[0] = second.images[0] = {"shared", pixels};
    zenasset::SceneWriteOptions options;
    options.directoryLayout = options.indexedImageMips = true;
    ASSERT_NO_FATAL_FAILURE(StoreModel(0, first, options));
    ASSERT_NO_FATAL_FAILURE(StoreModel(1, second, options));
    assembly.instances.push_back({"one", "first"});
    assembly.instances.push_back({"two", "second"});
    ASSERT_NO_FATAL_FAILURE(WriteAssembly());

    // With raw chunks the file midpoint lies well inside the first (largest) level.
    const zenasset::PackageResult package = zenasset::OpenPackage((directory / "first.zenasset").string());
    ASSERT_TRUE(package.status.Succeeded());
    std::filesystem::path part;
    uint64_t              storedBytes = 0;
    for (const zenasset::ResourceRecord& record : package.package->Resources())
    {
        if (record.type == zenasset::ResourceType::Image)
        {
            ASSERT_EQ(record.codec, zenasset::TransportCodec::MipRanges);
            storedBytes = record.storedBytes;
            part        = directory / package.package->PartPath(record.id);
        }
    }
    ASSERT_GT(storedBytes, pixels->mips[0].size());
    ASSERT_LT(storedBytes, 2 * pixels->mips[0].size());
    {
        std::fstream file(part, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(static_cast<std::streamoff>(storedBytes / 2));
        file.put('x');
        file.close();
        ASSERT_TRUE(file.good());
    }
    asset::SceneImportRequest request{path.string()};
    request.retainCanonicalAsset = false;
    EXPECT_FALSE(asset::LoadScene(request).scene);
    request.deferIndexedPayloads  = true;
    asset::SceneLoadResult loaded = asset::LoadScene(request);
    ASSERT_TRUE(loaded.scene) << loaded.error;
    const HeapVector<sg::Texture*>& textures = loaded.scene->scene->GetComponents<sg::Texture>();
    ASSERT_GE(textures.size(), 4u);
    const SharedPtr<const asset::ImagePixels, MultiThreadCounter> descriptor = textures[0]->pixels;
    ASSERT_TRUE(descriptor && descriptor->payloadSource);
    EXPECT_EQ(descriptor.Get(), textures[2]->pixels.Get());
    loaded.scene.Reset();

    asset::ImageReadRequest range;
    range.firstLevel                  = 2;
    range.levelCount                  = 1;
    range.maxBytes                    = 128 * 1024;
    const asset::ImageReadResult tail = descriptor->payloadSource->ReadLevels(range);
    ASSERT_TRUE(tail.pixels) << tail.error;
    ASSERT_EQ(tail.pixels->width, 64u);
    ASSERT_EQ(tail.pixels->mips.size(), 1u);
    EXPECT_EQ(tail.decodedBytes, pixels->mips[2].size());
    EXPECT_LT(tail.storedBytesRead, storedBytes / 8);
    ASSERT_EQ(tail.pixels->mips[0].size(), pixels->mips[2].size());
    EXPECT_EQ(tail.pixels->mips[0].back(), 41u);
    range.firstLevel                  = 0;
    range.maxBytes                    = 4u << 20;
    const asset::ImageReadResult fine = descriptor->payloadSource->ReadLevels(range);
    EXPECT_FALSE(fine.pixels);
    EXPECT_FALSE(fine.error.empty());
    EXPECT_EQ(tail.pixels->mips[0].back(), 41u);
}


TEST(WorldPartition, MovingRenderOriginPreservesLocalDetailAcrossReversalsAndTeleports)
{
    for (double offset : {0., 100., 10000., 1000000.})
    {
        const glm::dvec3  anchor(offset + .015625, 8, -offset);
        asset::WorldFrame frame{anchor, anchor, .125};
        const glm::dvec3  east = anchor + glm::dvec3(120.00390625, 1, -2);
        const glm::dvec3  west = anchor - glm::dvec3(120, 0, 0);
        ASSERT_TRUE(frame.Follow(east, 120));
        EXPECT_FLOAT_EQ(frame.Relative(east).x, .00390625f / 8);
        EXPECT_EQ(frame.Absolute(frame.Relative(east)), east);
        const glm::dvec3 snapped = frame.origin;
        ASSERT_TRUE(frame.Follow(anchor + glm::dvec3(58, 0, 0), 120));
        EXPECT_EQ(frame.origin, snapped);
        ASSERT_TRUE(frame.Follow(west, 120));
        EXPECT_EQ(frame.Relative(west), Vec3(0));
        ASSERT_TRUE(frame.Follow(anchor + glm::dvec3(1e6, 0, -1e6), 120));
        EXPECT_LE(glm::length(frame.Relative(anchor + glm::dvec3(1e6, 0, -1e6))), 11.f);
        ASSERT_TRUE(frame.Follow(anchor, 120));
        EXPECT_EQ(frame.origin, anchor);
        EXPECT_FALSE(frame.Follow(glm::dvec3(std::numeric_limits<double>::infinity()), 120));
        EXPECT_FALSE(frame.Follow(glm::dvec3(1e100), 0));
        EXPECT_FALSE(frame.Follow(glm::dvec3(1e100), 120));
        EXPECT_EQ(frame.origin, anchor);
    }
}

TEST(WorldPartition, OverhangsSweptInterestsAndIndependentReleaseDistances)
{
    zenasset::WorldIndex world;
    world.cellMeters = 120;
    world.gridZ      = -60;
    world.cells.resize(4);
    world.cells[0].persistent = true;
    for (int32_t i = 1; i < 4; ++i)
    {
        world.cells[i].x      = i - 2;
        world.cells[i].bounds = {{-60, -1, -10}, {60, 10, 10}};
    }
    world.cells[1].bounds.max.x = 66;
    HeapVector<asset::WorldActivation> selected, moved;
    for (double base : {0., 100., 10000., 1000000.015625})
    {
        world.origin           = {base, base, -base};
        const glm::dvec3 point = asset::WorldOrigin(world) + glm::dvec3(5.999, 3, 0);
        zenasset::Mat4   local, relative;
        local[3].x = 59.875f;
        ASSERT_TRUE(asset::RelativePlacement(local, asset::RelativeCellOrigin(world, world.cells[1], point), relative));
        EXPECT_FLOAT_EQ(relative[3].x, -6.124f);
        EXPECT_FLOAT_EQ(relative[3].y, -3);
        asset::WorldInterest       view{point, 0., 8.};
        const asset::WorldInterest destination{point + glm::dvec3(180, 0, 0), 0., 0., asset::WorldCollision};
        const asset::WorldInterest interests[] = {view, destination};
        ASSERT_TRUE(asset::SelectWorldCells(world, interests, {}, selected).Succeeded());
        ASSERT_EQ(selected.size(), 4u);
        EXPECT_EQ(selected[0].uses, asset::WorldRender | asset::WorldCollision);
        EXPECT_EQ(selected[1].uses, asset::WorldRender);
        EXPECT_EQ(selected[3].uses, asset::WorldCollision);
        view.position.x += .002;
        view.uses        = asset::WorldRender | asset::WorldNavigation;
        ASSERT_TRUE(asset::SelectWorldCells(world, {&view, 1}, {selected.data(), selected.size()}, moved).Succeeded());
        ASSERT_EQ(moved.size(), 3u);
        EXPECT_EQ(moved[1].uses, asset::WorldRender);
        EXPECT_EQ(moved[2].uses, view.uses);
        view.position.x += 8;
        ASSERT_TRUE(asset::SelectWorldCells(world, {&view, 1}, {selected.data(), selected.size()}, moved).Succeeded());
        ASSERT_EQ(moved.size(), 2u);
        EXPECT_EQ(moved[1].cell, 2u);
        view.position.x        += 300;
        view.metersPerSecond.x  = -500;
        view.leadSeconds        = 1;
        ASSERT_TRUE(asset::SelectWorldCells(world, {&view, 1}, {}, moved).Succeeded());
        EXPECT_EQ(moved.size(), 4u);
    }
}


namespace
{
zenasset::Status WaitForRead(asset::WorldStream& world)
{
    zenasset::Status                            status;
    const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (status.Succeeded() && world.Loading() && std::chrono::steady_clock::now() < end)
    {
        std::this_thread::yield();
        status = world.Poll();
    }
    EXPECT_FALSE(world.Loading());
    return status;
}
} // namespace

TEST_F(SceneAssemblyTest, OnlyNewlyRenderedModelsRequireAnUploadBeforeAcceptance)
{
    ASSERT_NO_FATAL_FAILURE(WriteAdjacentCells(false, true));
    asset::WorldStream world;
    ASSERT_TRUE(world.Open(path.string(), 4u << 20).Succeeded());
    const glm::dvec3     origin  = asset::WorldOrigin(*world.Directory());
    asset::WorldInterest views[] = {{origin + glm::dvec3(-60, 0, 0), 4, 8},
                                    {origin + glm::dvec3(60, 0, 0), 4, 8, asset::WorldCollision}};
    ASSERT_TRUE(world.Prime(views[0], zenasset::Cancellation{}).Succeeded());
    ASSERT_TRUE(world.Request(views).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    ASSERT_EQ(world.Prepared()->openedModels, 1u);
    ASSERT_TRUE(world.Resolve(world.Prepared()->generation, true));
    views[1].uses = asset::WorldRender;
    for (bool accept : {false, true})
    {
        ASSERT_TRUE(world.Request(views).Succeeded());
        ASSERT_TRUE(WaitForRead(world).Succeeded());
        ASSERT_TRUE(world.Prepared());
        EXPECT_EQ(world.Prepared()->openedModels, 0u);
        const uint64_t generation = world.Prepared()->generation;
        EXPECT_TRUE(world.TakeUploads(generation - 1).empty());
        EXPECT_FALSE(world.Resolve(generation, true));
        HeapVector<asset::WorldModelUpload> uploads = world.TakeUploads(generation);
        ASSERT_EQ(uploads.size(), 1u);
        EXPECT_EQ(uploads[0].model, 1u);
        const asset::LoadedScene& model = *uploads[0].source;
        ASSERT_EQ(model.scene->GetRenderableCount(), 1u);
        EXPECT_EQ(model.indices.size(), 3u);
        EXPECT_EQ(model.scene->GetRenderableNodes()[0]->GetData().modelMatrix[3].x, 1.0f);
        ASSERT_TRUE(world.Resolve(generation, accept));
    }
    ASSERT_TRUE(world.Request({views + 1, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    EXPECT_TRUE(world.TakeUploads(world.Prepared()->generation).empty());
    EXPECT_TRUE(world.Resolve(world.Prepared()->generation, true));
}

TEST_F(SceneAssemblyTest, GrowingInterestPublishesUsefulInFlightCellsBeforeTheExtension)
{
    ASSERT_NO_FATAL_FAILURE(WriteAdjacentCells());
    asset::WorldStream world;
    ASSERT_TRUE(world.Open(path.string(), 4u << 20).Succeeded());
    const glm::dvec3           origin  = asset::WorldOrigin(*world.Directory());
    const asset::WorldInterest views[] = {{origin + glm::dvec3(-60, 0, 0), 4, 8}, {origin + glm::dvec3(60, 0, 0), 4, 8}};
    ASSERT_TRUE(world.Request({views, 1}).Succeeded());
    ASSERT_TRUE(world.Request(views).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    EXPECT_EQ(world.Prepared()->cells.size(), 1u);
    ASSERT_TRUE(world.Resolve(world.Prepared()->generation, true));
    EXPECT_TRUE(world.Loading());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    EXPECT_EQ(world.Prepared()->cells.size(), 2u);
    EXPECT_EQ(world.Prepared()->openedModels, 0u);
    EXPECT_EQ(world.Prepared()->openedCells, 1u);
}

TEST_F(SceneAssemblyTest, WorldTransitionsPinSharedRevisionsUntilTheLastCellAndSkipStaleReads)
{
    ASSERT_NO_FATAL_FAILURE(WriteAdjacentCells());
    asset::WorldStream world;
    ASSERT_TRUE(world.Open(path.string(), 4u << 20).Succeeded());
    const glm::dvec3           origin  = asset::WorldOrigin(*world.Directory());
    const asset::WorldInterest views[] = {{origin + glm::dvec3(-60, 0, 0), 4, 8}, {origin + glm::dvec3(60, 0, 0), 4, 8}};
    ASSERT_TRUE(world.Request({views, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    const uint64_t first = world.Prepared()->generation;
    ASSERT_TRUE(world.Resolve(first, true));
    ASSERT_EQ(world.Active().models.size(), 2u);
    ASSERT_TRUE(world.Active().models.contains(0) && world.Active().models.contains(1));
    const std::weak_ptr<const zenasset::Scene>   car  = world.Active().models.find(0)->second.scene;
    const std::weak_ptr<const zenasset::Package> tree = world.Active().models.find(1)->second.package;
    ASSERT_TRUE(world.Request(views).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    EXPECT_EQ(world.Prepared()->openedModels, 0u);
    EXPECT_EQ(world.Prepared()->models.find(0)->second.references, 2u);
    EXPECT_EQ(world.Prepared()->models.find(1)->second.package, tree.lock());
    EXPECT_EQ(world.Prepared()->retainedBytes, world.Active().retainedBytes + world.Prepared()->addedBytes);
    EXPECT_FALSE(world.Resolve(first, true));
    ASSERT_TRUE(world.Resolve(world.Prepared()->generation, false));
    EXPECT_EQ(world.Active().generation, first);
    ASSERT_TRUE(world.Request(views).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    ASSERT_TRUE(world.Resolve(world.Prepared()->generation, true));
    ASSERT_TRUE(world.Request({views + 1, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    ASSERT_TRUE(world.Resolve(world.Prepared()->generation, true));
    EXPECT_EQ(world.Active().models.find(0)->second.scene, car.lock());
    EXPECT_EQ(world.Active().models.find(1)->second.references, 1u);
    EXPECT_EQ(world.Active().openedCells, 0u);
    ASSERT_TRUE(world.Request({views, 1}).Succeeded());
    ASSERT_TRUE(world.Request({}).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    EXPECT_TRUE(world.Prepared()->cells.empty());
    ASSERT_TRUE(world.Resolve(world.Prepared()->generation, true));
    EXPECT_TRUE(car.expired());
    EXPECT_TRUE(tree.expired());
    EXPECT_EQ(world.Active().retainedBytes, 0u);
    ASSERT_TRUE(world.Request(views).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    EXPECT_EQ(world.Prepared()->openedModels, 2u);
    ASSERT_TRUE(world.Resolve(world.Prepared()->generation, true));
    ASSERT_TRUE(world.Request({views, 1}).Succeeded());
    // Shutdown owns cancellation and joining even when a transition is outstanding.
}

TEST_F(SceneAssemblyTest, MissingCellAndInsufficientDecodeSpaceLeaveTheLiveSetIntact)
{
    ASSERT_NO_FATAL_FAILURE(WriteAdjacentCells());
    asset::WorldStream world;
    ASSERT_TRUE(world.Open(path.string(), 4u << 20).Succeeded());
    const glm::dvec3           origin  = asset::WorldOrigin(*world.Directory());
    const asset::WorldInterest views[] = {{origin + glm::dvec3(-60, 0, 0), 4, 8}, {origin + glm::dvec3(60, 0, 0), 4, 8}};
    ASSERT_TRUE(world.Request({views, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    ASSERT_TRUE(world.Resolve(world.Prepared()->generation, true));
    const uint64_t     generation = world.Active().generation;
    asset::WorldStream limited;
    ASSERT_TRUE(limited.Open(path.string(), world.DirectoryBytes() + world.Active().retainedBytes - 1).Succeeded());
    ASSERT_TRUE(limited.Request({views, 1}).Succeeded());
    EXPECT_EQ(WaitForRead(limited).code, zenasset::StatusCode::ResourceLimit);
    EXPECT_FALSE(limited.Prepared());
    EXPECT_TRUE(limited.Active().cells.empty());
    std::error_code error;
    ASSERT_TRUE(std::filesystem::remove(directory / zenasset::CellFileName(world.Directory()->cells[1]), error));
    ASSERT_TRUE(world.Request(views).Succeeded());
    EXPECT_FALSE(WaitForRead(world).Succeeded());
    EXPECT_EQ(world.Active().generation, generation);
    EXPECT_FALSE(world.Prepared());
    EXPECT_TRUE(world.Active().cells.contains(0));
    ASSERT_TRUE(world.Request(views).Succeeded());
    EXPECT_FALSE(world.Loading());
    // A different interest takes effect immediately despite the failed read.
    ASSERT_TRUE(world.Request({}).Succeeded());
    ASSERT_TRUE(WaitForRead(world).Succeeded());
    ASSERT_TRUE(world.Prepared());
    ASSERT_TRUE(world.Resolve(world.Prepared()->generation, true));
    EXPECT_TRUE(world.Active().cells.empty());
}


TEST_F(SceneAssemblyTest, LoadedWorldUsesTheSameFrameForOneCellAndTwo)
{
    ASSERT_NO_FATAL_FAILURE(WriteAdjacentCells());
    asset::SceneImportRequest request{path.string()};
    request.retainCanonicalAsset = false;
    request.world.center         = Vec3(-20, 0, 0);
    request.world.scale          = .125f;
    request.world.eye            = Vec3(-5, 0, 0);
    for (double radius : {8., 150.})
    {
        request.world.radiusMeters    = radius;
        asset::SceneLoadResult loaded = asset::LoadScene(request);
        ASSERT_TRUE(loaded.scene) << loaded.error;
        ASSERT_TRUE(loaded.scene->world);
        ASSERT_EQ(loaded.scene->world->Active().cells.size(), radius < 120 ? 1u : 2u);
        sg::Scene& scene = *loaded.scene->scene;
        sys::SceneEditor::ApplySceneFrame(&scene, loaded.scene->normalizationCenter, loaded.scene->normalizationScale);
        ASSERT_EQ(scene.GetRenderableCount(), radius < 120 ? 2u : 4u);
        const sg::Node* car = scene.GetRenderableNodes()[0];
        EXPECT_FLOAT_EQ(car->GetData().modelMatrix[3].x, -4.75f);
        if (radius > 120)
        {
            EXPECT_FLOAT_EQ(scene.GetRenderableNodes()[2]->GetData().modelMatrix[3].x, 10.25f);
        }
    }
}


TEST_F(SceneAssemblyTest, PlayerTravelRequiresLandingAndAcceptanceAcrossUnloadAndReload)
{
    ASSERT_NO_FATAL_FAILURE(WriteAdjacentCells(true));
    asset::WorldStream stream;
    ASSERT_TRUE(stream.Open(path.string(), 4u << 20).Succeeded());
    const glm::dvec3           origin = asset::WorldOrigin(*stream.Directory());
    const glm::dvec3           west   = origin + glm::dvec3(-57, 0, 1);
    const glm::dvec3           east   = origin + glm::dvec3(63, 0, 1);
    const glm::dvec3           wall   = origin + glm::dvec3(64.25, 0, 1);
    const asset::WorldInterest view{west, 4, 6};
    sys::WorldActors&          actors = stream.Actors();
    ASSERT_TRUE(actors.Insert("player", {west}));
    EXPECT_FALSE(actors.Insert("player", {east}));
    ASSERT_TRUE(actors.Link("player", "optional"));
    const sys::WorldActor* player = actors.Find("player");
    ASSERT_NE(player, nullptr);
    ASSERT_TRUE(actors.Travel("player", east));
    ASSERT_TRUE(stream.Request({&view, 1}).Succeeded());
    ASSERT_TRUE(actors.Travel("player", wall));
    ASSERT_TRUE(stream.Request({&view, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(stream).Succeeded());
    ASSERT_TRUE(stream.Prepared());
    EXPECT_EQ(stream.Prepared()->cells.size(), 2u);
    ASSERT_TRUE(stream.Resolve(stream.Prepared()->generation, true));
    EXPECT_EQ(actors.State(), sys::TravelState::Obstructed);
    EXPECT_EQ(player->position, west);
    ASSERT_TRUE(actors.Travel("player", east + glm::dvec3(0, .25, 0)));
    ASSERT_TRUE(stream.Request({&view, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(stream).Succeeded());
    ASSERT_TRUE(stream.Prepared());
    ASSERT_TRUE(stream.Prepared()->landing.clear);
    ASSERT_TRUE(stream.Resolve(stream.Prepared()->generation, false));
    EXPECT_EQ(player->position, west);
    ASSERT_TRUE(stream.Request({&view, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(stream).Succeeded());
    ASSERT_TRUE(stream.Prepared());
    ASSERT_TRUE(stream.Resolve(stream.Prepared()->generation, true));
    EXPECT_EQ(player->position, east);
    EXPECT_EQ(actors.State(), sys::TravelState::Arrived);
    ASSERT_TRUE(stream.Request({&view, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(stream).Succeeded());
    ASSERT_TRUE(stream.Prepared());
    ASSERT_TRUE(stream.Resolve(stream.Prepared()->generation, true));
    EXPECT_EQ(stream.Active().Uses(1), asset::WorldCollision | asset::WorldSimulation);
    EXPECT_EQ(stream.Active().Uses(0), asset::WorldRender);
    actors.ReleaseControl();
    ASSERT_TRUE(stream.Request({&view, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(stream).Succeeded());
    ASSERT_TRUE(stream.Prepared());
    ASSERT_TRUE(stream.Resolve(stream.Prepared()->generation, true));
    EXPECT_EQ(stream.Active().cells.size(), 1u);
    EXPECT_FALSE(actors.Find(player->neighbor));
    ASSERT_TRUE(actors.Travel("player", west));
    ASSERT_TRUE(stream.Request({&view, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(stream).Succeeded());
    ASSERT_TRUE(stream.Prepared());
    actors.CancelTravel();
    ASSERT_TRUE(stream.Resolve(stream.Prepared()->generation, true));
    EXPECT_EQ(player->position, east);
    ASSERT_TRUE(actors.Travel("player", east));
    ASSERT_TRUE(stream.Request({&view, 1}).Succeeded());
    ASSERT_TRUE(WaitForRead(stream).Succeeded());
    ASSERT_TRUE(stream.Prepared());
    ASSERT_TRUE(stream.Resolve(stream.Prepared()->generation, true));
    EXPECT_EQ(actors.Find("player"), player);
    EXPECT_EQ(player->neighbor, "optional");
    EXPECT_EQ(actors.State(), sys::TravelState::Arrived);
}
