constexpr uint32_t kMaxPassListNodes = 512;

bool CompareNodeIds(const RDGNodeMetrics& first, const RDGNodeMetrics& second)
{
    return first.id < second.id;
}

// A recorded pass can still be bypassed. Check the actual dependencies between the two passes.
uint32_t CountPassDependencies(RenderDevice&       device,
                               NameID              producerName,
                               NameID              consumerName,
                               RDGDependencyReason reason = RDGDependencyReason::eVersionProducer)
{
    RDG_ID producer, consumer;
    for (const RDGNodeMetrics& node : device.GetRDGMetrics().GetLastSnapshot().nodes)
    {
        if (node.name == producerName)
        {
            producer = node.id;
        }
        if (node.name == consumerName)
        {
            consumer = node.id;
        }
    }
    uint32_t dependencies = 0;
    for (const RDGDependency& edge : device.GetCurrentFrameRDG()->GetDependencies())
    {
        dependencies += uint32_t(edge.source == producer && edge.destination == consumer && edge.reason == reason);
    }
    return dependencies;
}

// Live scene-graph passes of one rendered frame in recording order, without uploads and readbacks, as
// one comma-separated list, from the RDG metrics snapshot. `queues` names each pass's planned queue for
// diagnostics and documentation.
std::string CaptureLiveScenePasses(RenderDevice&     device,
                                   RendererServer&   server,
                                   const RenderView& view,
                                   bool&             submitted,
                                   std::string&      queues)
{
    std::string passes;
    submitted                           = server.DispatchRenderWorkloads(view) == RenderFrameResult::eSubmitted;
    const RDGMetricsSnapshot&  snapshot = device.GetRDGMetrics().GetLastSnapshot();
    HeapVector<RDGNodeMetrics> nodes;
    for (const RDGNodeMetrics& node : snapshot.nodes)
    {
        // The blend fixture uses neither volume scattering nor transmission.
        EXPECT_NE(node.name, "InitializeScattering");
        EXPECT_NE(node.name, "InitializeRefraction");
        if (node.type != RDGNodeType::eTransferPass)
        {
            nodes.push_back(node);
        }
    }
    // Execution order depends on the submission mode; node identities follow recording order.
    std::sort(nodes.begin(), nodes.end(), CompareNodeIds);
    submitted = submitted && snapshot.sceneDispatch && snapshot.nodes.size() < kMaxPassListNodes;
    queues.clear();
    for (const RDGNodeMetrics& node : nodes)
    {
        // The offscreen capture must distinguish feature owners even when the pass list is unchanged.
        if (node.name == "OffScreen" || node.name == "ReceiverCoverage")
        {
            EXPECT_EQ(node.instanceLabel.ToString(), "GBuffer");
        }
        else if (node.name == "PerPixelDiffuseShade")
        {
            EXPECT_EQ(node.instanceLabel.ToString(), "PerPixelGI");
        }
        else if (node.name == "ForwardToneMap")
        {
            EXPECT_EQ(node.instanceLabel.ToString(), "ToneMapping");
        }
        passes += (passes.empty() ? "" : ", ") + node.name.ToString();
        queues += node.name.ToString() + "@" + RHIQueueName(node.plannedQueue) + " ";
    }
    return passes;
}

// Co-located lamps have the same geometric and material response. Red is the
// largest channel for each, so weighting by peak energy must reconstruct red
// exactly. Half of the residual energy contains green, exposing actual sampling.
TEST_P(RayQueryIntegrationTest, SampledLocalLightsPreserveDirectEnergy)
{
    if (SupportsHybridRayTracingPipeline(device->GetGPUInfo()) && device->GetGPUInfo().rayQuery.IsUsable())
    {
        ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
        RendererServer&          server = *device->GetRendererServer();
        ForwardBlendSceneFixture fixture(*device);
        ASSERT_TRUE(fixture.Init(1, false, 2, true));
        ASSERT_TRUE(fixture.scene->SetVoxelBounds(sg::AABB(Vec3(-2, -2, -5), Vec3(2, 2, 0))));
        ASSERT_TRUE(fixture.scene->SetInstanceEnabled(0, false));
        ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, false));
        ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
        for (uint32_t i = 1; i <= 4; ++i)
        {
            SceneLight lamp;
            lamp.position          = Vec3(0, 0, -1.5f);
            lamp.color             = Vec3(1, i <= 2 ? 1.0f : 0.0f, 0);
            lamp.intensity         = static_cast<float>(i);
            lamp.indirectIntensity = 0;
            ASSERT_NE(fixture.scene->GetLights().Add(lamp), 0u);
        }
        constexpr uint32_t side  = 192;
        constexpr uint32_t bytes = side * side * sizeof(uint32_t);
        rc::TextureFormat  format;
        format.width = format.height = side;
        format.depth                 = 1;
        format.format                = DataFormat::eR8G8B8A8UNORM;
        RHITexture* color            = device->CreateTextureColorRT(format, {.copyUsage = true}, "SampledLocalLights");
        format.format                = DataFormat::eD32SFloat;
        RHITexture* depth            = device->CreateTextureDepthStencilRT(format, {}, "SampledLocalLightsDepth");
        textures.push_back(color);
        textures.push_back(depth);
        ASSERT_NE(color, nullptr);
        ASSERT_NE(depth, nullptr);
        RHIFlags<RHIBufferUsageFlagBits> storage;
        storage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
        RHIBuffer*       packed   = Buffer(bytes, storage, nullptr, RHIBufferAllocateType::eGPU);
        RHIBuffer*       readback = Buffer(bytes, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
                                           nullptr, RHIBufferAllocateType::eCPURead);
        const RenderView view{color, depth, side, side};
        server.SetRenderOption(RenderOption::eVoxelGI);
        // The GPU fixture shares the renderer with the next test, including on fatal assertions.
        struct RestoreGISettings
        {
            RendererServer&        server;
            VoxelGIRuntimeSettings previous;
            ~RestoreGISettings()
            {
                EXPECT_TRUE(server.ApplyVoxelGISettings(previous));
            }
        } restore{server, server.GetVoxelGISettings()};
        VoxelGIRuntimeSettings settings = restore.previous;
        SetGITracing(settings.cone, GITracing::RayTracingPipeline);
        SetGIShadows(settings.cone, GIShadows::RayTracedReuse);
        settings.cone.indirectDiffuse = false;
        settings.cone.reflections     = VoxelGISettings::Reflections::Off;
        HeapVector<uint32_t> full;
        for (bool sampled : {false, true})
        {
            settings.cone.sampleLocalLights = sampled;
            ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
            ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
            device->WaitForPreviousFrames();
            ReadForwardBlendPixels(*device, color, packed, readback);
            ASSERT_FALSE(HasFatalFailure());
            const HeapVector<uint32_t> pixels = ReadStaticBuffer<uint32_t>(readback);
            ASSERT_EQ(pixels.size(), side * side);
            if (!sampled)
            {
                full = pixels;
            }
            else
            {
                uint32_t lit         = 0;
                uint32_t green       = 0;
                int      maxRedError = 0;
                for (size_t i = 0; i < pixels.size(); ++i)
                {
                    if ((full[i] & 255u) > 0u)
                    {
                        ++lit;
                        const int error  = int(pixels[i] & 255u) - int(full[i] & 255u);
                        maxRedError      = std::max(maxRedError, std::abs(error));
                        green           += uint32_t((pixels[i] & 0xff00u) > (full[i] & 0xff00u));
                    }
                }
                ASSERT_GT(lit, 1000u);
                EXPECT_LE(maxRedError, 1);
                EXPECT_NEAR(double(green) / double(lit), .5, 3.0 / std::sqrt(double(lit)));
            }
            device->NextFrame();
        }
    }
}

TEST_P(RayQueryIntegrationTest, PerPixelDiffuseConnectionsPreserveEnergy)
{
    device->GetShaderProgramManager().StoreProgram(
        ZEN_NEW() ComputeFileSP(device, "DiffuseConnectionCheckSP", "GI/Calibration/diffuse_connection_check.comp.spv"));
    constexpr uint32_t               samples = 16384u;
    constexpr uint32_t               bytes   = 3u * samples * sizeof(Vec4);
    RHIFlags<RHIBufferUsageFlagBits> storage;
    storage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
    RHIBuffer* output   = Buffer(bytes, storage, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* readback = Buffer(bytes, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer), nullptr,
                                 RHIBufferAllocateType::eCPURead);
    ASSERT_NE(output, nullptr);
    ASSERT_NE(readback, nullptr);
    RenderGraph& graph = *device->GetCurrentFrameRDG();
    ASSERT_TRUE(graph.Begin());
    RDGComputePassDesc pass;
    pass.SetShaderProgramName("DiffuseConnectionCheckSP");
    pass.BindStorageBuffer("Results", output, RDGContentGuarantee::eFullWrite);
    graph.AddComputePass(std::move(pass)).RecordPassCommands([](RDGPassCmdEncoder& encoder) {
        encoder.Dispatch(samples / 64u, 1, 1);
    });
    graph.AddTransferPass("ReadDiffuseConnectionChecks").CopyBuffer(output, readback, {0, 0, bytes});
    ASSERT_TRUE(graph.End()) << graph.GetResult().message;
    ASSERT_TRUE(device->ExecuteRenderGraph(graph));
    device->WaitForIdle();
    const HeapVector<Vec4> results = ReadStaticBuffer<Vec4>(readback);
    ASSERT_EQ(results.size(), 3u * samples);
    glm::dvec4 mean(0);
    glm::dvec4 reflected(0);
    glm::dvec4 proposals(0);
    for (uint32_t index = 0; index < samples; ++index)
    {
        const Vec4& result  = results[index];
        reflected          += glm::dvec4(results[samples + index]);
        proposals          += glm::dvec4(results[2u * samples + index]);
        ASSERT_GE(result.w, 0.0f) << "Invalid cosine sample, blocked light leak or emission weighted by albedo";
        mean += glm::dvec4(result);
    }
    // A white furnace exposes lost energy at grazing angles and bias from
    // retrying a sample below the surface instead of counting it as zero.
    reflected /= double(samples);
    EXPECT_NEAR(reflected.x, 1.0 - std::log(2.0), .001);
    EXPECT_NEAR(reflected.y, 1.0 - .5 * std::log(3.0), .001);
    EXPECT_NEAR(reflected.z, .25, .001);
    EXPECT_NEAR(reflected.w, 1.0 - .5 * std::log(3.0), .001);
    proposals /= double(samples);
    EXPECT_NEAR(proposals.x, proposals.y, .003);
    // Clipping the cosine proposal removes a quarter of the furnace but leaves the entire cap visible.
    EXPECT_NEAR(proposals.z, .75, .001);
    EXPECT_NEAR(proposals.w, .25, .001);
    mean /= double(samples);
    // The cap and residual reconstruct unit radiance. The partially visible
    // lamp adds (1, .5, 0) before applying the hit response and emission.
    EXPECT_NEAR(mean.w, 1.0, 1e-5);
    EXPECT_NEAR(mean.x, .75, .02);
    EXPECT_NEAR(mean.y, 1.0, .02);
    EXPECT_NEAR(mean.z, 1.0, .02);
}

TEST_P(RayQueryIntegrationTest, HybridGIFramePassListsArePinned)
{
    if (SupportsHybridRayTracingPipeline(device->GetGPUInfo()) && device->GetGPUInfo().rayQuery.IsUsable())
    {
        ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
        RendererServer&          server = *device->GetRendererServer();
        ForwardBlendSceneFixture fixture(*device);
        ASSERT_TRUE(fixture.Init(1, false, 2, true));
        ASSERT_TRUE(fixture.scene->SetVoxelBounds(sg::AABB(Vec3(-2, -2, -5), Vec3(2, 2, 0))));
        ASSERT_TRUE(fixture.scene->SetEnvironmentLighting(.5f, 0, true, false));
        sg::MaterialData glossy = fixture.scene->GetMaterialsData()[1];
        glossy.roughnessFactor  = .18f;
        ASSERT_TRUE(fixture.scene->UpdateMaterial(1, glossy));
        SceneLight light;
        light.type            = SceneLightType::eDirectional;
        light.direction       = Vec3(0, 0, -1);
        light.intensity       = 1;
        light.castsShadows    = true;
        const LightId lightId = fixture.scene->GetLights().Add(light);
        ASSERT_NE(lightId, 0u);
        constexpr uint32_t side = 96;
        rc::TextureFormat  format;
        format.width = format.height = side;
        format.depth                 = 1;
        format.format                = DataFormat::eR8G8B8A8UNORM;
        RHITexture* color            = device->CreateTextureColorRT(format, {}, "PassListColor");
        format.format                = DataFormat::eD32SFloat;
        RHITexture* depth            = device->CreateTextureDepthStencilRT(format, {}, "PassListDepth");
        textures.push_back(color);
        textures.push_back(depth);
        ASSERT_NE(color, nullptr);
        ASSERT_NE(depth, nullptr);
        const RenderView  view{color, depth, side, side};
        RDGMetricsOptions metrics;
        metrics.logging.enabled      = true;
        metrics.logging.sampleEvery  = 1;
        metrics.logging.minInterval  = std::chrono::milliseconds(0);
        metrics.maxNodeDetails       = kMaxPassListNodes;
        metrics.includeTransferNodes = true;
        device->GetRDGMetrics().Configure(metrics);

        server.SetRenderOption(RenderOption::eVoxelGI);
        // The GPU fixture shares the renderer with the next test, including on fatal assertions.
        struct RestoreGISettings
        {
            RendererServer&        server;
            VoxelGIRuntimeSettings previous;
            ~RestoreGISettings()
            {
                EXPECT_TRUE(server.ApplyVoxelGISettings(previous));
            }
        } restore{server, server.GetVoxelGISettings()};
        VoxelGIRuntimeSettings settings = restore.previous;

        settings.optimal                = false;
        SetGITracing(settings.cone, GITracing::RayTracingPipeline);
        SetGIShadows(settings.cone, GIShadows::RayTracedReuse);
        SetGIDenoiser(settings.cone, GIDenoiser::Off);
        settings.cone.restirGI        = false;
        settings.cone.perPixelSamples = 1.f;
        ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
        bool                      submitted = false;
        std::string               queues;
        DeferredLightingRenderer& lighting = *server.RequestDeferredLightingRenderer();
        GICapture                 crop{{43, 45, 11, 5}};
        const uint64_t            bytes     = GICapture::Bytes(crop.region, view, device->GetGPUInfo());
        const bool                supported = bytes != 0 && SupportsReceiverCoverage(device->GetGPUInfo(), side, side);
        if (supported)
        {
            RHIFlags<RHIBufferUsageFlagBits> usage;
            usage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer,
                           RHIBufferUsageFlagBits::eTransferDstBuffer);
            crop.output = Buffer(uint32_t(bytes), usage, nullptr, RHIBufferAllocateType::eGPU);
            crop.readback =
                Buffer(uint32_t(bytes), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer), nullptr,
                       RHIBufferAllocateType::eCPURead);
            ASSERT_NE(crop.output, nullptr);
            ASSERT_NE(crop.readback, nullptr);
        }

        ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
        device->WaitForPreviousFrames();
        device->NextFrame();
        const HybridGIRenderer* hybrid = lighting.GetHybridGI();
        ASSERT_NE(hybrid, nullptr);
        const uint32_t sampleFrame = 1024u * settings.cone.samplingPhase;
        const uint64_t environment = fixture.scene->GetEnvironmentRevision();
        for (uint32_t step = 0; step < 4; ++step)
        {
            // TAA can run with raw per-pixel lighting and no GI history.
            const bool taa = step < 2;
            lighting.SetTemporalAAEnabled(taa);
            // Keep the same source-only storage while switching GI sky lighting on, off and on.
            settings.cone.specularOcclusion     = step == 0;
            settings.cone.environmentLighting   = step != 2;
            settings.cone.diffuseCache          = step != 1;
            settings.cone.freezeDiffuseSampling = step >= 2;
            ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
            if (!settings.cone.environmentLighting)
            {
                // Precache declines this recording. The submitted retry must still set up the disabled sources.
                ASSERT_TRUE(server.PrecacheSceneView(view));
            }
            lighting.SetGICapture(crop);
            const uint32_t    frame  = hybrid->GetFrame();
            const std::string passes = CaptureLiveScenePasses(*device, server, view, submitted, queues);
            ASSERT_TRUE(submitted);
            EXPECT_EQ(lighting.WasTemporalAAResolved(), taa);
            EXPECT_EQ(hybrid->GetSamplingFrame(), settings.cone.freezeDiffuseSampling ? sampleFrame : sampleFrame + frame);
            if (step >= 2)
            {
                EXPECT_EQ(fixture.scene->GetEnvironmentRevision(), environment);
                EXPECT_GT(CountPassDependencies(*device, "EnvironmentSourceSetup", "EnvironmentSourceCenters"), 0u);
            }
            // The cache can be released and enabled again on a declined precache recording.
            EXPECT_EQ(passes.find("DiffuseCacheUpdate") != std::string::npos, settings.cone.diffuseCache);
            EXPECT_EQ(passes.find("DiffuseCacheResolve") != std::string::npos, settings.cone.diffuseCache);
            if (settings.cone.diffuseCache)
            {
                EXPECT_GT(CountPassDependencies(*device, "PerPixelDiffuseTrace", "DiffuseCacheUpdate"), 0u);
                if (settings.cone.specularOcclusion)
                {
                    EXPECT_GT(CountPassDependencies(*device, "PerPixelSpecularTrace", "DiffuseCacheUpdate"), 0u);
                }
                // Resolve consumes the samples and clears the same slots for the next update.
                EXPECT_GT(CountPassDependencies(*device, "DiffuseCacheUpdate", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterWrite),
                          0u);
                EXPECT_GT(CountPassDependencies(*device, "PerPixelDiffuseShade", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterRead),
                          0u);
            }
            EXPECT_GE(CountPassDependencies(*device, "PerPixelDiffuseTrace", "PerPixelDiffuseShade"), 1u);
            EXPECT_GE(CountPassDependencies(*device, "PerPixelDiffuseShade", "SceneLighting"), 2u);
            EXPECT_EQ(passes.find("WorldCacheResolve"), std::string::npos);
            EXPECT_EQ(CountPassDependencies(*device, "EnvironmentSources", "PerPixelDiffuseShade"), 1u);
            EXPECT_EQ(passes.find("PerPixelSpecularTrace") != std::string::npos, settings.cone.specularOcclusion);
            if (settings.cone.specularOcclusion)
            {
                EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularTrace", "PerPixelSpecularShade"), 1u);
                EXPECT_GE(CountPassDependencies(*device, "EnvironmentSources", "PerPixelSpecularShade"), 1u);
                EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularShade", "SceneLighting"), 1u);
            }
            EXPECT_EQ(lighting.WasGICaptureRecorded(), supported);
            device->WaitForPreviousFrames();
            if (supported)
            {
                const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(crop.readback);
                ASSERT_GE(pixels.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
                EXPECT_EQ(pixels[10].w, -1.f);
                EXPECT_EQ(pixels[18].z, 1.f);
                if (!settings.cone.environmentLighting)
                {
                    EXPECT_EQ(Vec3(pixels[8]), Vec3(0.f));
                }
                EXPECT_NEAR(pixels[2].x, pixels[5].x + pixels[6].x, 1e-5f);
            }
            device->NextFrame();
        }
#if ZEN_ENABLE_REBLUR
        if (device->GetGPUInfo().supportStorageImageWithoutFormat)
        {
            SetGIDenoiser(settings.cone, GIDenoiser::Reblur);
            settings.cone.freezeDiffuseSampling = false;
            for (uint32_t step = 0; step < 6; ++step)
            {
                SCOPED_TRACE(step);
                // Accumulate two jittered frames, then toggle TAA with REBLUR still active.
                const bool taa = step < 2 || step == 4;
                lighting.SetTemporalAAEnabled(taa);
                // Coats need an independent guide. Edit the same material
                // in place to exercise both transitions without resizing.
                const bool coated = step == 2 || step == 3;
                if (step == 2 || step == 4)
                {
                    sg::MaterialData material = glossy;
                    if (coated)
                    {
                        material.clearcoatSheenSpecular.x = 1.0f;
                        material.clearcoatSheenSpecular.y = 0.04f;
                    }
                    ASSERT_TRUE(fixture.scene->UpdateMaterial(1, material));
                    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
                }
                settings.cone.specularOcclusion = step != 5;
                settings.cone.restirGI          = true;
                settings.cone.restirHistory     = true;
                settings.cone.restirSpatial     = step == 4;
                settings.cone.perPixelSamples   = step >= 4 ? 0.25f : 1.0f;
                settings.cone.reblurSettings    = step == 3 ? ReblurSettings{1, 0, 0, 0, 0, false} : ReblurSettings{};
                ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
                if (step == 0)
                {
                    ASSERT_TRUE(server.PrecacheSceneView(view));
                }
                lighting.SetGICapture(crop);
                const std::string passes = CaptureLiveScenePasses(*device, server, view, submitted, queues);
                ASSERT_TRUE(submitted);
                ASSERT_TRUE(hybrid->GetRecordedSettings().reblur);
                EXPECT_EQ(lighting.WasTemporalAAResolved(), taa);
                EXPECT_EQ(passes.find("PerPixelTemporal"), std::string::npos);
                EXPECT_EQ(passes.find("Clear (f)") != std::string::npos, step != 1);
                EXPECT_EQ(passes.find("REBLUR_Specular - Temporal accumulation") != std::string::npos, coated);
                EXPECT_EQ(passes.find("Temporal stabilization") != std::string::npos, step != 3);
                EXPECT_EQ(passes.find("Pre-pass") != std::string::npos, step != 3);

                EXPECT_EQ(passes.find("PerPixelReSTIR,"), std::string::npos);
                if (step == 4)
                {
                    EXPECT_GE(CountPassDependencies(*device, "PerPixelDiffuseShade", "PerPixelReSTIRSpatial"), 1u);
                }
                EXPECT_EQ(passes.find("PerPixelReSTIRSpatial") != std::string::npos, step == 4);
                const char* producer = step == 4 ? "PerPixelReSTIRSpatial" : "PerPixelDiffuseShade";
                EXPECT_GE(CountPassDependencies(*device, producer, step >= 4 ? "PerPixelReconstruct" : "REBLURPrepare"), 1u);
                EXPECT_GE(CountPassDependencies(*device, "REBLURResolve", "SceneLighting"), 2u);
                device->WaitForPreviousFrames();
                if (supported)
                {
                    const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(crop.readback);
                    ASSERT_GE(pixels.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
                    EXPECT_EQ(pixels[27].w > 0.f, taa);
                    if (step == 1)
                    {
                        // Static receiver motion must cancel the raster offset exactly once.
                        EXPECT_NEAR(pixels[26].x, float(crop.region.x), 0.001f);
                        EXPECT_NEAR(pixels[26].y, float(crop.region.y), 0.001f);
                        EXPECT_GT(pixels[27].w, 1.f);
                    }
                    EXPECT_GT(glm::length(Vec3(pixels[9])), 0.f);
                    EXPECT_NEAR(pixels[2].x, pixels[5].x + pixels[6].x, 1e-5f);
                    EXPECT_TRUE(std::isfinite(pixels[3].x));
                }
                device->NextFrame();
            }
        }
#endif

        lighting.SetTemporalAAEnabled(false);
        lighting.SetGICapture({});
        // A shadow inspection skips scene culling and lighting. Its submission
        // must not advance or invalidate the previous view's hybrid history.
        const HybridGIRenderer* previous = server.RequestDeferredLightingRenderer()->GetHybridGI();
        ASSERT_NE(previous, nullptr);
        ASSERT_TRUE(previous->IsHistoryValid());
        const uint32_t frame      = previous->GetFrame();
        RenderView     inspection = view;
        ++inspection.historyId;
        DebugSelection shadow{DebugOutput::eShadow};
        shadow.lightId = lightId;
        server.SetRenderingSelection(RenderAlgorithm::eVoxelGI, shadow);
        ASSERT_EQ(server.DispatchRenderWorkloads(inspection), RenderFrameResult::eSubmitted);
        EXPECT_TRUE(server.GetDebugOutputDescription().available) << server.GetDebugOutputDescription().reason;
        device->WaitForPreviousFrames();
        device->NextFrame();
        EXPECT_TRUE(previous->IsHistoryValid());
        EXPECT_EQ(previous->GetFrame(), frame);
        server.SetRenderingSelection(RenderAlgorithm::eVoxelGI, {});
    }
}
