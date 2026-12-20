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
        else if (node.name == "HybridTrace")
        {
            EXPECT_EQ(node.instanceLabel.ToString(), "PixelGather");
        }
        else if (node.name == "ScreenProbeGather")
        {
            EXPECT_EQ(node.instanceLabel.ToString(), "ScreenProbeGather");
        }
        else if (node.name == "ScreenProbePlacement")
        {
            EXPECT_EQ(node.instanceLabel.ToString(), "ScreenProbe");
        }
        else if (node.name == "GlossyTraceHits")
        {
            EXPECT_EQ(node.instanceLabel.ToString(), "GlossyReflections");
        }
        else if (node.name == "WorldCacheResolve")
        {
            EXPECT_EQ(node.instanceLabel.ToString(), "WorldRadianceCache");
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

bool CheckLiveSceneFrame(RenderDevice& device, RendererServer& server, const RenderView& view, const std::string& expected)
{
    bool              submitted = false;
    std::string       queues;
    const std::string passes = CaptureLiveScenePasses(device, server, view, submitted, queues);
    if (submitted)
    {
        EXPECT_EQ(passes, expected) << queues;
        device.WaitForPreviousFrames();
        device.NextFrame();
    }
    return submitted;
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
        settings.resolution             = 64;
        SetGIMethod(settings.cone, GIMethod::ScreenProbes);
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
        ZEN_NEW() ComputeFileSP(device, "DiffuseConnectionCheckSP", "VoxelGI/Calibration/diffuse_connection_check.comp.spv"));
    constexpr uint32_t               samples = 16384u;
    constexpr uint32_t               bytes   = 2u * samples * sizeof(Vec4);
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
    ASSERT_EQ(results.size(), 2u * samples);
    glm::dvec4 mean(0);
    glm::dvec2 reflected(0);
    for (uint32_t index = 0; index < samples; ++index)
    {
        const Vec4& result  = results[index];
        reflected          += glm::dvec2(results[samples + index]);
        ASSERT_NE(result.w, -5.f) << "Young diffuse support crossed a parallel plane or expanded a mature signal";
        ASSERT_NE(result.w, -4.f) << "Single-trial reconstruction lost energy or mature contrast was blurred";
        ASSERT_NE(result.w, -3.f) << "Mixed receiver reprojection lost support or reused incompatible coverage";
        ASSERT_NE(result.w, -2.f) << "Projected depth failed to distinguish a sloped plane from a nearer parallel layer";
        ASSERT_GE(result.w, 0.0f) << "Invalid cosine PDF, blocked light leak or emission weighted by albedo";
        mean += glm::dvec4(result);
    }
    // A white furnace exposes lost energy at grazing angles and bias from
    // retrying a sample below the surface instead of counting it as zero.
    reflected /= double(samples);
    EXPECT_NEAR(reflected.x, 1.0 - std::log(2.0), .001);
    EXPECT_NEAR(reflected.y, 1.0 - .5 * std::log(3.0), .001);
    mean /= double(samples);
    // The cap and residual reconstruct unit radiance. The partially visible
    // lamp adds (1, .5, 0) before applying the hit response and emission.
    EXPECT_NEAR(mean.w, 1.0, 1e-5);
    EXPECT_NEAR(mean.x, .75, .02);
    EXPECT_NEAR(mean.y, 1.0, .02);
    EXPECT_NEAR(mean.z, 1.0, .02);
}

void CheckGICapture(RHIBuffer* readback, bool temporal, bool taa)
{
    const HeapVector<Vec4> records = ReadStaticBuffer<Vec4>(readback);
    ASSERT_GE(records.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
    // A small off-center, non-workgroup-aligned crop entirely inside the glossy backdrop.
    // Its first and last pixels are both on the glossy lattice.
    for (size_t index : {size_t(0), records.size() - ZEN_GI_CAPTURE_COMPONENTS})
    {
        const Vec4*    p  = records.data() + index;
        const uint32_t id = std::bit_cast<uint32_t>(p[13].w);
        EXPECT_NE(id, 0u);
        EXPECT_NEAR(p[13].z, -4.5f, .001f);
        EXPECT_EQ(p[15], Vec4(float(id)));
        EXPECT_GT(p[0].x, 0.f);
        EXPECT_NEAR(p[0].x, p[1].x + p[3].x + p[4].x + p[5].x + p[6].x, 1e-5f);
        EXPECT_GT(p[21].w, 0.f);
        EXPECT_EQ(p[18].z > 0.f, temporal);
        EXPECT_EQ(p[27].w > 0.f, taa);
    }
}

// The target frame flow of each GI tier (RenderPipelineHardeningPlan.md, "Final frame flow"): ReLAX
// denoising at half GI resolution; HW RT with RT pipelines and ReSTIR; Compute with the settled field.
// Steady-state live passes are pinned in recording order, so a new, removed or reordered pass changes
// this list and that table deliberately.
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
        // Exercise glossy tracing and filtering on real receivers in both native backends;
        // an all-rough fixture only dispatches threads that skip that work.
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

        // Steady state of a static scene: shadow maps, the field, voxelization and the radiance cache are
        // current, so only per-frame work is live. HW: ray-traced GI, environment guide, ReSTIR, ReLAX and
        // receiver visibility before deferred lighting. Compute: field trace and ReLAX; map shadows are cached.
        const std::string hardwarePasses =
            "GBufferFrustumCull, OffScreen, HybridDownsample, "
            "HybridGuidePrepare, HybridTrace, HybridGuideFinish, ReSTIRTemporal, ReSTIRSpatialDiffuse0, "
            "ReSTIRSpatialReflection0, ReSTIRSpatialDiffuse1, ReSTIRSpatialReflection1, GIDenoisePreblur, "
            "GIDenoiseTemporal, GIDenoiseHistoryFix, "
            "GIDenoiseAtrous0, GIDenoiseAtrous1, GIDenoiseAtrous2, HybridReconstruct, "
            "GIDenoiseStabilize, ReceiverVisibilityCoarse, ReceiverVisibility, ForwardBackground, SceneLighting, "
            "ForwardOpaqueDisplay, ForwardHiZ, ForwardCull, ForwardPrefix, ForwardCullScan, ForwardEmit, "
            "ForwardTranslucent, ForwardToneMap";
        const std::string computePasses = "GBufferFrustumCull, OffScreen, HybridDownsample, HybridTrace, "
                                          "GIDenoisePreblur, GIDenoiseTemporal, GIDenoiseHistoryFix, GIDenoiseAtrous0, "
                                          "GIDenoiseAtrous1, GIDenoiseAtrous2, HybridReconstruct, GIDenoiseStabilize, "
                                          "ForwardBackground, SceneLighting, ForwardOpaqueDisplay, ForwardHiZ, ForwardCull, "
                                          "ForwardPrefix, ForwardCullScan, ForwardEmit, ForwardTranslucent, ForwardToneMap";

        const std::string nativeGIPasses =
            "WorldCacheResolve, ScreenProbePlacement, ScreenProbeAdaptive, ScreenProbeProposal, "
            "ScreenProbeTrace, ScreenProbeIntegrate, ScreenProbeSpatialHorizontal, ScreenProbeSpatialVertical, ScreenProbeSpread, "
            "ScreenProbePrefilter, "
            "ScreenProbeSpecularSpatial, GlossyTrace, GlossyTemporal, GlossySpatial, "
            "ScreenProbeGather, ScreenProbeGatherSpecular, "
            "DiffuseGIFilter, GlossyUncovered, ";
        // Hardware seeds each tile in the first trace. Field shading still needs a separate setup.
        std::string fill = "WorldCacheLighting, WorldCacheStart, ";
        for (uint32_t bounce = 0; bounce < 4; ++bounce)
        {
            fill += "WorldCacheShade, ";
        }
        std::string nativePasses = "GBufferFrustumCull, OffScreen, " + fill + nativeGIPasses
                                 + hardwarePasses.substr(hardwarePasses.find("ReceiverVisibilityCoarse"));
        // The hardware probe trace fuses hit sampling into ScreenProbeProposal, then traces and shades its
        // recorded samples before temporal integration accumulates them. Hardware glossy reflections
        // likewise separate record-only tracing from opaque shading and indirect rare-bounce continuation.
        nativePasses.replace(nativePasses.find("ScreenProbeTrace, "), std::string_view("ScreenProbeTrace, ").size(),
                             "ScreenProbeTraceHits, ScreenProbeShadeHits, ScreenProbeShadeMiss, ");
        nativePasses.replace(nativePasses.find("GlossyTrace, "), std::string_view("GlossyTrace, ").size(),
                             "GlossyTraceHits, GlossyShadeHits, GlossyBounce, ");
        // Hardware probes leave the environment's source tiles to per-pixel shadow rays; DiffuseGIFilter
        // writes both the residual sky history and the composed lit sky output.
        const std::string nativeWithoutSky = nativePasses;
        nativePasses.insert(nativePasses.find("ScreenProbePrefilter"), "ScreenProbeSourceCenters, ScreenProbeSources, ");
        const std::string nativeComputePasses = "GBufferFrustumCull, OffScreen, " + fill + nativeGIPasses
                                              + computePasses.substr(computePasses.find("ForwardBackground"));
        const bool        budgetAvailable     = device->GetGPUMemoryStats().budgetAvailable;
        for (uint32_t tier = 0; tier < 14; ++tier)
        {
            // A movable light is an ordinary light for GI; screen probes do not run a separate world-cache prior pass.
            const bool gather       = tier == 13;
            const bool movableLight = tier == 12;
            if (movableLight)
            {
                light.movable = true;
                ASSERT_TRUE(fixture.scene->GetLights().Update(lightId, light));
            }
            const bool noSky = tier == 8;
            // Exercise both direct resolves with and without temporal accumulation.
            const bool temporalOnly    = tier == 10;
            const bool unfilteredField = tier == 11;
            const bool temporal        = tier != 9 && !unfilteredField;
            const bool spatial         = temporal && !temporalOnly;
            const bool hardware        = tier < 3 || (tier >= 7 && !unfilteredField);
            const bool native          = tier == 1 || tier == 2 || tier == 4 || tier == 5 || (tier >= 8 && !gather);
            const bool pixelWorldCache = tier == 6 || tier == 7 || gather;
            const bool diffuseOnly     = tier == 1 || tier == 5;
            SCOPED_TRACE(tier);
            SCOPED_TRACE(hardware ? "HW RT tier" : "Compute tier");
            VoxelGIRuntimeSettings settings = server.GetVoxelGISettings();
            settings.resolution             = 64;
            settings.cone.rayProvider = hardware ? VoxelGISettings::RayProvider::Hardware : VoxelGISettings::RayProvider::Voxel;
            settings.cone.rayTracingPipeline     = hardware;
            settings.cone.worldRadianceCache     = native || pixelWorldCache;
            settings.cone.screenProbeGI          = native;
            settings.cone.worldCacheSeed         = movableLight;
            settings.cone.specularOcclusion      = !diffuseOnly;
            settings.cone.environmentLighting    = !noSky;
            settings.cone.restirGI               = hardware;
            settings.cone.pixelResolutionDivisor = 2;
            // Ray-traced shadows with reuse, as the optimal configuration: a coarse grid, then refinement.
            SetGIShadows(settings.cone, GIShadows::RayTracedReuse);
            if (gather)
            {
                SetGIMethod(settings.cone, GIMethod::PixelGather);
            }
            settings.cone.temporal        = temporal;
            settings.cone.filter          = spatial;
            settings.cone.worldCacheReuse = true;
            settings.cone.skyGuideHistory = true;
            settings.cone.SetHistoryDefaults();
            server.RequestDeferredLightingRenderer()->SetDeterministicGuideCapture(false);
            ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
            server.SetRenderOption(RenderOption::eVoxelGI);
            // Warm up until GI renders from a settled field, then require two identical steady frames.
            bool settled = false;
            for (uint32_t frame = 0; frame < 256 && !settled; ++frame)
            {
                ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
                device->WaitForPreviousFrames();
                device->NextFrame();
                settled = frame >= 8 && server.GetRenderingStatus().effective == RenderAlgorithm::eVoxelGI
                       && !server.IsPreparingGI() && !server.IsRefiningGI();
            }
            ASSERT_TRUE(settled);
            EXPECT_EQ(server.RequestVoxelGI()->UsesHardwareQueries(), hardware);
            EXPECT_EQ(server.RequestVoxelGI()->UsesRayTracingPipeline(), hardware);
            EXPECT_EQ(server.RequestVoxelGI()->UsesFieldTraversal(), !hardware);
            bool              submitted = false;
            std::string       queues;
            const std::string first = CaptureLiveScenePasses(*device, server, view, submitted, queues);
            ASSERT_TRUE(submitted);
            if (pixelWorldCache)
            {
                EXPECT_EQ(CountPassDependencies(*device, "WorldCacheResolve", "HybridTrace") != 0, budgetAvailable);
                server.RequestDeferredLightingRenderer()->SetDeterministicGuideCapture(true);
            }
            device->WaitForPreviousFrames();
            device->NextFrame();
            const std::string second = CaptureLiveScenePasses(*device, server, view, submitted, queues);
            ASSERT_TRUE(submitted);
            if (pixelWorldCache)
            {
                EXPECT_EQ(CountPassDependencies(*device, "WorldCacheResolve", "HybridTrace") != 0, budgetAvailable);
            }
            if (native && budgetAvailable)
            {
                if (hardware && !diffuseOnly)
                {
                    // Each counter is reset before its first atomic update.
                    constexpr RDGDependencyReason update = RDGDependencyReason::eWriteAfterWrite;
                    EXPECT_EQ(CountPassDependencies(*device, "ScreenProbeResetArgs", "GlossyTraceHits", update), 2u);
                    // Both primary and direct records must reach the continuation shader.
                    EXPECT_EQ(CountPassDependencies(*device, "GlossyTraceHits", "GlossyBounce"), 2u);
                }
                if (!spatial)
                {
                    EXPECT_GE(CountPassDependencies(*device, "ScreenProbeResolve", "ScreenProbeGather"), 1u);
                }
                if (!diffuseOnly)
                {
                    const NameID output = spatial ? "GlossySpatial" : "GlossyResolve";
                    if (temporal)
                    {
                        EXPECT_GE(CountPassDependencies(*device, "GlossyTemporal", output), 3u);
                    }
                    else
                    {
                        EXPECT_EQ(second.find("GlossyTemporal"), std::string::npos);
                    }
                    const NameID consumer = temporal ? "ScreenProbeGatherSpecularGlossy" : "ScreenProbeGatherSpecular";
                    EXPECT_GE(CountPassDependencies(*device, output, consumer), 1u);
                }
                if (temporal)
                {
                    // Both diffuse signals and the gathered probe noise feed pixel history before scene lighting.
                    EXPECT_EQ(CountPassDependencies(*device, "ScreenProbeGather", "DiffuseGIFilter"), 3u);
                    EXPECT_EQ(CountPassDependencies(*device, "DiffuseGIFilter", "SceneLighting"), 2u);
                }
                else
                {
                    EXPECT_GE(CountPassDependencies(*device, "ScreenProbeGather", "SceneLighting"), 2u);
                }
            }
            device->WaitForPreviousFrames();
            device->NextFrame();
            RecordProperty(hardware ? "hardware_queues" : "compute_queues", queues);
            EXPECT_EQ(first, second);
            const HybridGIRenderer* hybrid = server.RequestDeferredLightingRenderer()->GetHybridGI();
            if (native && !budgetAvailable)
            {
                EXPECT_EQ(hybrid->GetWorldCacheCapacity(), 0u);
                EXPECT_EQ(hybrid->GetScreenProbeCount(), 0u);
                EXPECT_EQ(hybrid->GetGIExtent(), glm::uvec2(side));
                EXPECT_NE(second.find("HybridTrace"), std::string::npos);
                EXPECT_EQ(second.find("ScreenProbeGather"), std::string::npos);
                EXPECT_EQ(second.find("DiffuseGIFilter"), std::string::npos);
                continue;
            }
            std::string expected = noSky    ? nativeWithoutSky
                                 : native   ? (hardware ? nativePasses : nativeComputePasses)
                                 : hardware ? hardwarePasses
                                            : computePasses;
            if (SupportsReceiverCoverage(device->GetGPUInfo(), side, side))
            {
                expected.insert(expected.find("OffScreen, ") + std::string_view("OffScreen, ").size(), "ReceiverCoverage, ");
            }
            if (pixelWorldCache)
            {
                if (budgetAvailable)
                {
                    expected.insert(expected.find(hardware ? "HybridGuidePrepare" : "HybridTrace"),
                                    fill + "WorldCacheResolve, ");
                }
                EXPECT_EQ(hybrid->GetWorldCacheCapacity() != 0u, budgetAvailable);
                EXPECT_EQ(hybrid->GetScreenProbeCount(), 0u);
            }
            if (gather && budgetAvailable)
            {
                expected.insert(expected.find("GIDenoiseAtrous0"), "GIDenoiseAntiFirefly, ");
                expected.erase(expected.find("GIDenoiseAtrous2, "), std::string_view("GIDenoiseAtrous2, ").size());
                // The traced reflection sky leaves the material's environment term as a signed difference.
                expected.insert(expected.find("ReceiverVisibilityCoarse"), "HybridSpecularDifference, ");
                EXPECT_EQ(hybrid->GetGIExtent(), glm::uvec2(side / 2u));
            }
            if (!temporal)
            {
                expected.erase(expected.find("DiffuseGIFilter, "), std::string_view("DiffuseGIFilter, ").size());
            }
            if (!spatial)
            {
                constexpr std::string_view probeAxes =
                    "ScreenProbeSpatialHorizontal, ScreenProbeSpatialVertical, ScreenProbeSpread, ";
                expected.replace(expected.find(probeAxes), probeAxes.size(), "ScreenProbeResolve, ");
                constexpr std::string_view spatialPass = "GlossyTemporal, GlossySpatial, ";
                expected.replace(expected.find(spatialPass), spatialPass.size(),
                                 temporalOnly ? "GlossyTemporal, GlossyResolve, " : "GlossyResolve, ");
            }
            if (diffuseOnly)
            {
                const size_t firstSpecular = expected.find("ScreenProbePrefilter");
                expected.erase(firstSpecular, expected.find("ScreenProbeGather") - firstSpecular);
                expected.erase(expected.find("ScreenProbeGatherSpecular, "),
                               std::string_view("ScreenProbeGatherSpecular, ").size());
                expected.erase(expected.find("GlossyUncovered, "), std::string_view("GlossyUncovered, ").size());
            }
            if (native && !diffuseOnly)
            {
                if (temporal)
                {
                    const std::string_view previous = "ScreenProbeGatherSpecular, DiffuseGIFilter, ";
                    expected.replace(expected.find(previous), previous.size(),
                                     "DiffuseGIFilter, ScreenProbeGatherSpecularRough, ScreenProbeGatherSpecularGlossy, ");
                }
            }
            EXPECT_EQ(second, expected) << queues;
            if ((tier == 2u || temporalOnly) && budgetAvailable)
            {
                // A young estimate can still need the clamp even with spatial filtering.
                // The complete history becomes eligible for skipping it after a held view.
                for (uint32_t extra = 0; extra < 4; ++extra)
                {
                    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
                    device->WaitForPreviousFrames();
                    device->NextFrame();
                }
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, expected));
            }
            if (tier == 2u && budgetAvailable)
            {
                // A held camera alone must not suppress the response to a changed light or sky.
                EXPECT_GT(hybrid->GetStationaryReceiverFrames(), 1u);
                light.intensity = 1.5f;
                ASSERT_TRUE(fixture.scene->GetLights().Update(lightId, light));
                std::string editedExpected = expected;
                editedExpected.insert(editedExpected.find("WorldCacheLighting"), "LightOccluders, ");
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, editedExpected));
                EXPECT_EQ(hybrid->GetStationaryReceiverFrames(), 0u);
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, expected));
                EXPECT_EQ(hybrid->GetStationaryReceiverFrames(), 1u);

                // Rotating the environment changes source directions but leaves the light occluders intact.
                ASSERT_TRUE(fixture.scene->SetEnvironmentLighting(.5f, 45, true, false));
                std::string rotatedExpected = expected;
                rotatedExpected.insert(rotatedExpected.find("ScreenProbeSourceCenters"), "ScreenProbeSourceSetup, ");
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, rotatedExpected));
                EXPECT_EQ(hybrid->GetStationaryReceiverFrames(), 0u);
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, expected));
                EXPECT_EQ(hybrid->GetStationaryReceiverFrames(), 1u);

                ASSERT_TRUE(fixture.scene->SetEnvironmentLighting(.5f, 0, true, false));
                light.intensity = 1.0f;
                ASSERT_TRUE(fixture.scene->GetLights().Update(lightId, light));
            }
            if ((tier == 2u || tier == 4u || tier == 9u) && budgetAvailable)
            {
                // Cover both probe backends and TAA alone. Jitter moves raster samples
                // even when the scene camera is stationary on successive frames.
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
                        Buffer(uint32_t(bytes), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
                               nullptr, RHIBufferAllocateType::eCPURead);
                    ASSERT_NE(crop.output, nullptr);
                    ASSERT_NE(crop.readback, nullptr);
                }
                for (uint32_t frame = 0; frame < 3; ++frame)
                {
                    const bool taa = frame < 2;
                    lighting.SetTemporalAAEnabled(taa);
                    // Reject a wrapped crop between two valid submissions. The retry
                    // has TAA disabled and must not contain the first capture's history.
                    crop.region.x = frame == 1 ? UINT32_MAX : 43u;
                    lighting.SetGICapture(crop);
                    const std::string passes   = CaptureLiveScenePasses(*device, server, view, submitted, queues);
                    const bool        captured = lighting.WasGICaptureRecorded();
                    ASSERT_TRUE(submitted);
                    EXPECT_EQ(captured, supported && frame != 1);
                    EXPECT_EQ(passes.find("CaptureGI") != std::string::npos, captured);
                    EXPECT_EQ(lighting.WasTemporalAAResolved(), taa);
                    EXPECT_EQ(passes.find("TemporalAA") != std::string::npos, taa);
                    EXPECT_NE(passes.find("ScreenProbeGather"), std::string::npos);
                    EXPECT_EQ(passes.find("DiffuseGIFilter") != std::string::npos, temporal);
                    EXPECT_EQ(passes.find("GlossyTemporal") != std::string::npos, temporal);
                    EXPECT_EQ(passes.find("ScreenProbeTemporal"), std::string::npos);
                    EXPECT_EQ(passes.find("JointReconstruction"), std::string::npos);
                    if (temporal)
                    {
                        EXPECT_GT(hybrid->GetRecordedSettings().anchoredProbeHistoryFrames, 1u);
                        EXPECT_EQ(hybrid->GetStationaryReceiverFrames(), frame == 1u ? 1u : 0u);
                    }
                    else
                    {
                        EXPECT_EQ(hybrid->GetRecordedSettings().anchoredProbeHistoryFrames, 1u);
                    }
                    device->WaitForPreviousFrames();
                    if (captured)
                    {
                        CheckGICapture(crop.readback, temporal, taa);
                    }
                    device->NextFrame();
                }
                // A capture applies to one dispatch even while its buffers are still alive.
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, expected));
                EXPECT_FALSE(lighting.WasGICaptureRecorded());
                if (tier == 9u)
                {
                    // Transition from an unfiltered gather with a warm world cache to independent frames.
                    settings.cone.worldCacheReuse = false;
                    ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
                    uint32_t sampleFrame = 0u;
                    for (uint32_t frame = 0; frame < 2u; ++frame)
                    {
                        const std::string passes = CaptureLiveScenePasses(*device, server, view, submitted, queues);
                        ASSERT_TRUE(submitted);
                        EXPECT_NE(passes.find("WorldCacheInitialize"), std::string::npos);
                        EXPECT_NE(passes.find("ScreenProbeShadeCurrent"), std::string::npos);
                        EXPECT_EQ(passes.find("ScreenProbeShadeMiss"), std::string::npos);
                        EXPECT_EQ(passes.find("DiffuseGIFilter"), std::string::npos);
                        if (frame > 0u)
                        {
                            EXPECT_EQ(hybrid->GetSamplingFrame(), sampleFrame);
                        }
                        sampleFrame = hybrid->GetSamplingFrame();
                        device->WaitForPreviousFrames();
                        device->NextFrame();
                    }
                    SetGIMethod(settings.cone, GIMethod::PerPixelDiffuse);
                    const uint64_t environment = fixture.scene->GetEnvironmentRevision();
                    for (uint32_t step = 0; step < 4; ++step)
                    {
                        // Keep the same source-only storage while switching GI sky lighting on, off and on.
                        settings.cone.specularOcclusion     = step == 0;
                        settings.cone.environmentLighting   = step != 2;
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
                        EXPECT_EQ(hybrid->GetSamplingFrame(),
                                  settings.cone.freezeDiffuseSampling ? sampleFrame : sampleFrame + frame);
                        if (step >= 2)
                        {
                            EXPECT_EQ(fixture.scene->GetEnvironmentRevision(), environment);
                            EXPECT_GT(CountPassDependencies(*device, "ScreenProbeSourceSetup", "ScreenProbeSourceCenters"), 0u);
                        }
                        // Both primary lobes must work without a world table or probe placement.
                        EXPECT_GE(CountPassDependencies(*device, "PerPixelDiffuseTrace", "PerPixelDiffuseShade"), 1u);
                        EXPECT_GE(CountPassDependencies(*device, "PerPixelDiffuseShade", "SceneLighting"), 2u);
                        EXPECT_EQ(CountPassDependencies(*device, "WorldCacheResolve", "PerPixelDiffuseShade"), 0u);
                        EXPECT_EQ(CountPassDependencies(*device, "WorldCacheResolve", "PerPixelDiffuseTrace"), 0u);
                        EXPECT_EQ(hybrid->GetWorldCacheCapacity(), 0u);
                        EXPECT_EQ(hybrid->GetScreenProbeCount(), 0u);
                        EXPECT_EQ(passes.find("WorldCacheResolve"), std::string::npos);
                        EXPECT_EQ(CountPassDependencies(*device, "ScreenProbeSources", "PerPixelDiffuseShade"), 1u);
                        EXPECT_EQ(passes.find("ScreenProbeGather,"), std::string::npos);
                        EXPECT_EQ(passes.find("HybridTrace"), std::string::npos);
                        EXPECT_EQ(passes.find("DiffuseGIFilter"), std::string::npos);
                        EXPECT_EQ(passes.find("GlossyTraceHits"), std::string::npos);
                        EXPECT_EQ(passes.find("ScreenProbePlacement"), std::string::npos);
                        EXPECT_EQ(passes.find("PerPixelSpecularTrace") != std::string::npos, settings.cone.specularOcclusion);
                        if (settings.cone.specularOcclusion)
                        {
                            EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularTrace", "PerPixelSpecularShade"), 1u);
                            EXPECT_GE(CountPassDependencies(*device, "ScreenProbeSources", "PerPixelSpecularShade"), 1u);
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
                    // Submit a static fully covered receiver, decline its next
                    // recording, then retry. Only submitted trials may carry mass.
                    const VoxelGIRuntimeSettings rawSettings = settings;
                    settings.cone.freezeDiffuseSampling      = false;
                    settings.cone.historyFrames              = 2;
                    settings.cone.atrousPasses               = 2;
                    Vec3 previousReflection(0.f);
                    for (uint32_t step = 0; step < 7; ++step)
                    {
                        SCOPED_TRACE(step);
                        // Step 3 changes only the sample count. Both histories must restart at one frame.
                        const bool spatial                   = step >= 4;
                        settings.cone.perPixelSamples        = step < 3 ? 1u : 2u;
                        settings.cone.specularOcclusion      = !spatial || step == 6;
                        settings.cone.roughReflectionSpatial = step == 1 || step >= 5;
                        SetGIDenoiser(settings.cone, !spatial    ? GIDenoiser::Temporal
                                                     : step == 6 ? GIDenoiser::Spatial
                                                                 : GIDenoiser::Spatiotemporal);
                        ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
                        const uint32_t frame = hybrid->GetFrame();
                        if (step == 1)
                        {
                            ASSERT_TRUE(server.PrecacheSceneView(view));
                            EXPECT_EQ(hybrid->GetFrame(), frame);
                        }
                        lighting.SetGICapture(crop);
                        const std::string passes = CaptureLiveScenePasses(*device, server, view, submitted, queues);
                        ASSERT_TRUE(submitted);
                        EXPECT_EQ(hybrid->GetSamplingFrame(), sampleFrame + frame * settings.cone.perPixelSamples);
                        EXPECT_EQ(passes.find("PerPixelDiffuseTemporal") != std::string::npos,
                                  supported && (step == 4 || step == 5));
                        EXPECT_EQ(passes.find("PerPixelTemporal") != std::string::npos, supported && !spatial);
                        if (supported && !spatial)
                        {
                            // The temporal pass consumes and finishes the raw image in place.
                            EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularShade", "PerPixelTemporal",
                                                            RDGDependencyReason::eWriteAfterWrite),
                                      1u);
                            EXPECT_GE(CountPassDependencies(*device, "PerPixelTemporal", "SceneLighting"), 1u);
                        }
                        EXPECT_EQ(passes.find("PerPixelDiffuseSpatial") != std::string::npos, spatial);
                        EXPECT_EQ(passes.find("GlossyTemporal"), std::string::npos);
                        EXPECT_EQ(passes.find("PerPixelSpecularShade") != std::string::npos, settings.cone.specularOcclusion);
                        const bool filterReflection = supported && step == 1;
                        EXPECT_EQ(passes.find("PerPixelSpecularSpatial") != std::string::npos, filterReflection);
                        if (filterReflection)
                        {
                            EXPECT_GE(CountPassDependencies(*device, "PerPixelTemporal", "PerPixelSpecularSpatial",
                                                            RDGDependencyReason::eWriteAfterWrite),
                                      1u);
                            EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularSpatial", "SceneLighting"), 1u);
                        }
                        EXPECT_EQ(passes.find("ScreenProbeSpecularSpatial"), std::string::npos);
                        EXPECT_EQ(passes.find("ScreenProbeSpatialHorizontal"), std::string::npos);
                        EXPECT_EQ(passes.find("DiffuseGIFilter"), std::string::npos);
                        EXPECT_FALSE(lighting.WasTemporalAAResolved());
                        EXPECT_EQ(hybrid->GetWorldCacheCapacity(), 0u);
                        device->WaitForPreviousFrames();
                        if (supported)
                        {
                            const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(crop.readback);
                            ASSERT_GE(pixels.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
                            const bool reused = step == 1 || step == 2 || step == 5;
                            EXPECT_EQ(pixels[18].z, 1.0f);
                            EXPECT_EQ(pixels[19].w, 1.0f);
                            EXPECT_NEAR(pixels[18].w, reused ? 1.0f : 0.0f, .001f);
                            // The raw reflection contains this frame's compact light. Only
                            // the residual can enter the two-frame history on the accepted side.
                            if (!spatial)
                            {
                                const Vec3 source(pixels[22]);
                                const Vec3 residual = Vec3(pixels[23]) - source;
                                const Vec3 expectedReflection =
                                    source + (reused ? (previousReflection + residual) * .5f : residual);
                                EXPECT_EQ(pixels[21].w, reused ? 2.f : 1.f);
                                EXPECT_EQ(pixels[24].w, reused ? .5f : 0.f);
                                EXPECT_LT(glm::length(Vec3(pixels[24]) - expectedReflection), .001f);
                                previousReflection = Vec3(pixels[24]) - source;
                            }
                            for (uint32_t channel = 0; channel < 2; ++channel)
                            {
                                EXPECT_NEAR(pixels[18][channel], reused ? 2.0f : 1.0f, .001f);
                                EXPECT_NEAR(pixels[16 + channel].w, reused ? .5f : 0.0f, .001f);
                                if (!reused)
                                {
                                    EXPECT_EQ(Vec3(pixels[16 + channel]), Vec3(pixels[19 + channel]));
                                }
                                if (!spatial)
                                {
                                    EXPECT_NEAR(pixels[8 + channel].x, pixels[16 + channel].x, .001f);
                                }
                            }
                        }
                        device->NextFrame();
                    }
#if ZEN_ENABLE_REBLUR
                    if (device->GetGPUInfo().supportStorageImageWithoutFormat)
                    {
                        settings = rawSettings;
                        SetGIDenoiser(settings.cone, GIDenoiser::Reblur);
                        settings.cone.freezeDiffuseSampling = false;
                        for (uint32_t step = 0; step < 6; ++step)
                        {
                            SCOPED_TRACE(step);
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
                            settings.cone.reblurSettings = step == 3 ? ReblurSettings{1, 0, 0, 0, 0, false} : ReblurSettings{};
                            ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
                            if (step == 0)
                            {
                                ASSERT_TRUE(server.PrecacheSceneView(view));
                            }
                            lighting.SetGICapture(crop);
                            const std::string passes = CaptureLiveScenePasses(*device, server, view, submitted, queues);
                            ASSERT_TRUE(submitted);
                            ASSERT_TRUE(hybrid->GetRecordedSettings().reblur);
                            EXPECT_EQ(passes.find("PerPixelTemporal"), std::string::npos);
                            EXPECT_EQ(passes.find("Clear (f)") != std::string::npos, step != 1);
                            EXPECT_EQ(passes.find("REBLUR_Specular - Temporal accumulation") != std::string::npos, coated);
                            EXPECT_EQ(passes.find("Temporal stabilization") != std::string::npos, step != 3);
                            EXPECT_EQ(passes.find("Pre-pass") != std::string::npos, step != 3);
                            EXPECT_GE(CountPassDependencies(*device, "PerPixelDiffuseShade", "REBLURPrepare"), 2u);
                            EXPECT_GE(CountPassDependencies(*device, "REBLURResolve", "SceneLighting"), 2u);
                            device->WaitForPreviousFrames();
                            if (supported)
                            {
                                const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(crop.readback);
                                ASSERT_GE(pixels.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
                                EXPECT_GT(glm::length(Vec3(pixels[9])), 0.f);
                                EXPECT_NEAR(pixels[2].x, pixels[5].x + pixels[6].x, 1e-5f);
                                EXPECT_TRUE(std::isfinite(pixels[3].x));
                            }
                            device->NextFrame();
                        }
                    }
#endif
                    // The diffuse hit shader may read only resolved records. The legacy
                    // reuse switch cannot override the selected higher-bounce mode.
                    settings                          = rawSettings;
                    settings.cone.worldCacheBudgetMiB = 1;
                    SetGIDenoiser(settings.cone, GIDenoiser::Temporal);
                    for (uint32_t step = 0; step < 6; ++step)
                    {
                        SCOPED_TRACE(step);
                        const bool persistent         = step >= 2;
                        settings.cone.higherBounces   = persistent ? GIHigherBounces::Persistent : GIHigherBounces::Fresh;
                        settings.cone.worldCacheReuse = !persistent;
                        if (step == 4)
                        {
                            settings.cone.indirectIntensity *= .5f;
                        }
                        if (step == 5)
                        {
                            settings.cone.analyticLighting = !settings.cone.analyticLighting;
                        }
                        ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
                        if (step == 3)
                        {
                            ASSERT_TRUE(server.PrecacheSceneView(view));
                        }
                        lighting.SetGICapture(step == 1 ? GICapture{} : crop);
                        const std::string passes = CaptureLiveScenePasses(*device, server, view, submitted, queues);
                        ASSERT_TRUE(submitted);
                        EXPECT_TRUE(hybrid->GetRecordedSettings().UsesHigherBounces());
                        EXPECT_EQ(hybrid->GetRecordedSettings().worldCacheReuse, persistent);
                        const uint32_t capacity = hybrid->GetWorldCacheCapacity();
                        EXPECT_GT(capacity, 0u);
                        EXPECT_LE(uint64_t(capacity) * WorldCacheBytesPerCell(ZEN_WORLD_HIGHER_RECORDS)
                                      + WorldCacheLightingBytes,
                                  1u << 20);
                        // Intensity is applied at the receiver. A new lighting policy
                        // invalidates both the receiver and the unscaled world records.
                        EXPECT_EQ(passes.find("WorldCacheInitialize") != std::string::npos, step <= 2 || step == 5);
                        EXPECT_GE(CountPassDependencies(*device, "WorldCacheResolve", "PerPixelDiffuseShade"), 1u);
                        EXPECT_EQ(CountPassDependencies(*device, "WorldCacheResolve", "PerPixelDiffuseTrace"), 0u);
                        EXPECT_EQ(passes.find("GlossyTraceHits"), std::string::npos);
                        device->WaitForPreviousFrames();
                        if (supported && step != 1)
                        {
                            const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(crop.readback);
                            ASSERT_GE(pixels.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
                            EXPECT_NEAR(pixels[18].w, step == 3 ? 1.f : 0.f, .001f);
                            EXPECT_TRUE(pixels[25].w == -1.f || pixels[25].w == 0.f || pixels[25].w == 1.f);
                            if (pixels[25].w <= 0.f)
                            {
                                EXPECT_EQ(Vec3(pixels[25]), Vec3(0.f));
                            }
                        }
                        device->NextFrame();
                    }
                    settings = rawSettings;
                    // Return at the same extent with specular, filter and history off.
                    SetGIMethod(settings.cone, GIMethod::ScreenProbes);
                    ASSERT_TRUE(server.ApplyVoxelGISettings(settings));
                    lighting.SetGICapture(crop);
                    const std::string restored = CaptureLiveScenePasses(*device, server, view, submitted, queues);
                    ASSERT_TRUE(submitted);
                    EXPECT_NE(restored.find("ScreenProbeGather,"), std::string::npos);
                    EXPECT_EQ(lighting.WasGICaptureRecorded(), supported);
                    device->WaitForPreviousFrames();
                    if (supported)
                    {
                        const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(crop.readback);
                        ASSERT_GE(pixels.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
                        EXPECT_GT(pixels[10].w, 0.f);
                        EXPECT_NEAR(pixels[2].x, pixels[5].x + pixels[6].x, 1e-5f);
                    }
                    device->NextFrame();
                }
            }
            if (native)
            {
                EXPECT_EQ(hybrid->GetGIExtent(), glm::uvec2(side));
                EXPECT_EQ(hybrid->GetScreenProbeCount(), 72u);
                EXPECT_NE(hybrid->GetWorldCacheCapacity(), 0u);
            }
        }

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
