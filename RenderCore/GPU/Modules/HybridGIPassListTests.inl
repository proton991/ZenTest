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
        if (node.name == "OffScreen")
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
            "ScreenProbeTrace, ScreenProbeTemporal, ScreenProbeSpatialHorizontal, ScreenProbeSpatialVertical, ScreenProbeSpread, "
            "ScreenProbePrefilter, "
            "ScreenProbeSpecularSpatial, GlossyTrace, GlossyTemporal, GlossySpatial, "
            "ScreenProbeGather, ScreenProbeGatherSpecular, "
            "ScreenProbeHistory, GlossyUncovered, ";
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
        // Hardware probes leave the environment's source tiles to per-pixel shadow rays; ScreenProbeHistory
        // writes both the residual sky history and the composed lit sky output.
        const std::string nativeWithoutSky = nativePasses;
        nativePasses.insert(nativePasses.find("ScreenProbePrefilter"), "ScreenProbeSourcesCoarse, ScreenProbeSources, ");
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
            const bool spatial         = !temporalOnly && !unfilteredField;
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
            settings.cone.temporal               = temporal;
            settings.cone.filter                 = spatial;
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
                    EXPECT_GE(CountPassDependencies(*device, "GlossyTemporal", output), 3u);
                    const NameID consumer = temporal ? "ScreenProbeGatherSpecularGlossy" : "ScreenProbeGatherSpecular";
                    EXPECT_GE(CountPassDependencies(*device, output, consumer), 1u);
                }
                if (temporal)
                {
                    // Both diffuse signals and the gathered probe noise feed pixel history before scene lighting.
                    EXPECT_EQ(CountPassDependencies(*device, "ScreenProbeGather", "ScreenProbeHistory"), 3u);
                    EXPECT_EQ(CountPassDependencies(*device, "ScreenProbeHistory", "SceneLighting"), 2u);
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
                EXPECT_EQ(second.find("ScreenProbeHistory"), std::string::npos);
                continue;
            }
            std::string expected = noSky    ? nativeWithoutSky
                                 : native   ? (hardware ? nativePasses : nativeComputePasses)
                                 : hardware ? hardwarePasses
                                            : computePasses;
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
                expected.erase(expected.find("ScreenProbeHistory, "), std::string_view("ScreenProbeHistory, ").size());
            }
            if (!spatial)
            {
                constexpr std::string_view probeAxes =
                    "ScreenProbeSpatialHorizontal, ScreenProbeSpatialVertical, ScreenProbeSpread, ";
                expected.replace(expected.find(probeAxes), probeAxes.size(), "ScreenProbeResolve, ");
                constexpr std::string_view spatialPass = "GlossySpatial, ";
                expected.replace(expected.find(spatialPass), spatialPass.size(), "GlossyResolve, ");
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
                    const std::string_view previous = "ScreenProbeGatherSpecular, ScreenProbeHistory, ";
                    expected.replace(expected.find(previous), previous.size(),
                                     "ScreenProbeHistory, ScreenProbeGatherSpecularRough, ScreenProbeGatherSpecularGlossy, ");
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
                // A light edit reactivates neighborhood clamping and rebuilds only the occluder table.
                light.intensity = 1.5f;
                ASSERT_TRUE(fixture.scene->GetLights().Update(lightId, light));
                std::string editedExpected = expected;
                editedExpected.insert(editedExpected.find("WorldCacheLighting"), "LightOccluders, ");
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, editedExpected));
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, expected));

                // Rotating the environment changes source directions but leaves the light occluders intact.
                ASSERT_TRUE(fixture.scene->SetEnvironmentLighting(.5f, 45, true, false));
                std::string rotatedExpected = expected;
                rotatedExpected.insert(rotatedExpected.find("ScreenProbeSourcesCoarse"), "ScreenProbeSourceSetup, ");
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, rotatedExpected));
                ASSERT_TRUE(CheckLiveSceneFrame(*device, server, view, expected));

                ASSERT_TRUE(fixture.scene->SetEnvironmentLighting(.5f, 0, true, false));
                light.intensity = 1.0f;
                ASSERT_TRUE(fixture.scene->GetLights().Update(lightId, light));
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
