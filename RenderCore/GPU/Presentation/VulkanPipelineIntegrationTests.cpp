#include "Graphics/RenderCore/V2/RenderConfig.h"
#include "Platform/FileSystem.h"
#include "ZenRHI/RHICommandListExecutor.h"
#include "ZenRHI/TestSupport/Validation.h"
#include <gtest/gtest.h>

namespace
{
using namespace zen;

void CheckVoxelWorkgroups()
{
    RHICommandListExecutor rhi(CreateRHI(rc::RenderConfig::GetInstance().rhiDevice), RHIExecutionMode::eInline);
    const RHIGPUInfo&      deviceInfo = rhi.QueryGPUInfo();
    constexpr uint32_t     dimension  = 9;
    const RHIFlags<RHIPipelineStageFlagBits> transfer(RHIPipelineStageFlagBits::eTransfer);
    const RHIFlags<RHIPipelineStageFlagBits> compute(RHIPipelineStageFlagBits::eComputeShader);

    RHICommandListPtr commands(RHICommandList::Create(rhi.GetCommandContext(RHICommandContextType::eGraphics)));
    HeapVector<RHIResourcePtr<RHIBuffer>> buffers;
    for (uint32_t invocations : {64u, 128u, 256u, 512u})
    {
        if (invocations > deviceInfo.maxComputeWorkGroupInvocations)
        {
            continue;
        }

        SCOPED_TRACE(invocations);
        RHIGPUInfo policyInfo                     = deviceInfo;
        policyInfo.maxComputeWorkGroupInvocations = invocations;
        const glm::uvec3 size                     = rc::ResolveVoxelVolumeWorkgroupSize(policyInfo);
        const glm::uvec3 groups                   = rc::GetVoxelVolumeDispatchGroups(dimension, policyInfo);

        RHIShaderCreateInfo shaderInfo{};
        shaderInfo.stageFlags.SetFlag(RHIShaderStageFlagBits::eCompute);
        shaderInfo.spirv = MakeRefCountPtr<RHIShaderGroupSPIRV>();
        shaderInfo.spirv->SetStageSPIRV(RHIShaderStage::eCompute,
                                        platform::FileSystem::LoadSpvFile("VoxelGI/clear_owners.comp.spv"));
        shaderInfo.specializationConstants = {{ZEN_VOXEL_VOLUME_GROUP_X_ID, static_cast<int>(size.x)},
                                              {ZEN_VOXEL_VOLUME_GROUP_Y_ID, static_cast<int>(size.y)},
                                              {ZEN_VOXEL_VOLUME_GROUP_Z_ID, static_cast<int>(size.z)}};
        RHIResourcePtr<RHIShader> shader   = RHIResourcePtr<RHIShader>::Adopt(rhi.CreateShader(shaderInfo));
        ASSERT_NE(shader.Get(), nullptr);
        RHIResourcePtr<RHIPipeline> pipeline =
            RHIResourcePtr<RHIPipeline>::Adopt(rhi.CreatePipeline(RHIComputePipelineCreateInfo{shader.Get()}));
        ASSERT_NE(pipeline.Get(), nullptr);

        // The class owners are stacked along z in voxel_surface_class.glsl.
        RHIResourcePtr<RHITexture> volumes[2];
        RHIBatchedShaderParameters parameters;
        for (uint32_t volume = 0; volume < 2; ++volume)
        {
            RHITextureCreateInfo info{};
            info.type   = RHITextureType::e3D;
            info.format = DataFormat::eR32UInt;
            info.width = info.height = dimension;
            info.depth               = volume == 0 ? dimension : dimension * ZEN_VOXEL_SURFACE_CLASSES;
            info.usageFlags.SetFlags(RHITextureUsageFlagBits::eStorage, RHITextureUsageFlagBits::eTransferDst,
                                     RHITextureUsageFlagBits::eTransferSrc);
            volumes[volume]     = RHIResourcePtr<RHITexture>::Adopt(rhi.CreateTexture(info));
            RHITexture* texture = volumes[volume].Get();
            ASSERT_NE(texture, nullptr);
            const RHITextureSubresourceRange range = texture->GetSubResourceRange();
            RHITextureTransition             clear{RHIAccessMode::eNone,   RHIAccessMode::eReadWrite,     texture,
                                                   RHITextureUsage::eNone, RHITextureUsage::eTransferDst, range};
            commands->AddTransitions(RHIFlags<RHIPipelineStageFlagBits>(RHIPipelineStageFlagBits::eTopOfPipe), transfer, {}, {},
                                     MakeVecView(clear));
            commands->ClearTexture(texture, Color(0.0f), range);
            RHITextureTransition write{RHIAccessMode::eReadWrite,     RHIAccessMode::eReadWrite, texture,
                                       RHITextureUsage::eTransferDst, RHITextureUsage::eStorage, range};
            commands->AddTransitions(transfer, compute, {}, {}, MakeVecView(write));

            const RHIShaderResourceDescriptor* binding =
                shader->GetSRDByLocation(kGlobalBindlessHeapIndex + 1, volume == 0 ? 0 : 2);
            ASSERT_NE(binding, nullptr);
            parameters.AddResourceParam(*binding, texture->GetDefaultView(), nullptr, 0);
        }
        commands->BindPipeline(pipeline.Get());
        commands->SetShaderParameters(parameters);
        commands->Dispatch(groups.x, groups.y, groups.z);

        for (const RHIResourcePtr<RHITexture>& volume : volumes)
        {
            RHITextureTransition read{RHIAccessMode::eReadWrite, RHIAccessMode::eRead,          volume.Get(),
                                      RHITextureUsage::eStorage, RHITextureUsage::eTransferSrc, volume->GetSubResourceRange()};
            commands->AddTransitions(compute, transfer, {}, {}, MakeVecView(read));
            RHIBufferCreateInfo info{};
            info.size         = uint64_t(dimension) * dimension * volume->GetDepth() * sizeof(uint32_t);
            info.allocateType = RHIBufferAllocateType::eCPURead;
            info.usageFlags.SetFlag(RHIBufferUsageFlagBits::eTransferDstBuffer);
            buffers.push_back(RHIResourcePtr<RHIBuffer>::Adopt(rhi.CreateBuffer(info)));
            ASSERT_NE(buffers.back().Get(), nullptr);
            RHIBufferTextureCopyRegion copy{};
            copy.textureSubresources.aspect.SetFlag(RHITextureAspectFlagBits::eColor);
            copy.textureSize = {dimension, dimension, volume->GetDepth()};
            commands->CopyTextureToBuffer(volume.Get(), buffers.back().Get(), MakeVecView(copy));
        }
    }

    RHICommandList* lists[] = {commands.get()};
    ASSERT_EQ(rhi.SubmitCommandLists(lists), RHISubmissionResult::eSuccess);
    rhi.WaitDeviceIdle();
    for (const RHIResourcePtr<RHIBuffer>& buffer : buffers)
    {
        const uint32_t* values = reinterpret_cast<const uint32_t*>(buffer->Map());
        ASSERT_NE(values, nullptr);
        for (uint64_t voxel = 0; voxel < buffer->GetRequiredSize() / sizeof(uint32_t); ++voxel)
        {
            EXPECT_EQ(values[voxel], UINT32_MAX) << voxel;
        }
        buffer->Unmap();
    }
}

TEST(VulkanPipelineIntegrationTest, SpecializedVoxelWorkgroupsClearAnEntireNonAlignedVolume)
{
    test::ScopedValidationCounter counting;
    const uint64_t                before = test::GetProcessValidationErrors();
    CheckVoxelWorkgroups();
    EXPECT_EQ(test::GetProcessValidationErrors(), before);
}
} // namespace
