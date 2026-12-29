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
        else if (node.name == "PerPixelDiffuseShade" || node.name == "PerPixelDiffuseLighting"
                 || node.name == "PerPixelDiffuseLayers" || node.name == "PerPixelSpecularLighting"
                 || node.name == "PerPixelReSTIRTemporal")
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
        ASSERT_TRUE(fixture.scene->SetSceneBounds(sg::AABB(Vec3(-2, -2, -5), Vec3(2, 2, 0))));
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
        server.SetRenderOption(RenderOption::eRayTracedGI);
        // The GPU fixture shares the renderer with the next test, including on fatal assertions.
        struct RestoreGISettings
        {
            RendererServer&   server;
            GIRuntimeSettings previous;
            ~RestoreGISettings()
            {
                EXPECT_TRUE(server.ApplyGISettings(previous));
            }
        } restore{server, server.GetGISettings()};
        GIRuntimeSettings settings = restore.previous;
        SetGITracing(settings.lighting, GITracing::RayTracingPipeline);
        SetGIShadows(settings.lighting, GIShadows::RayTracedReuse);
        settings.lighting.indirectDiffuse = false;
        settings.lighting.reflections     = GISettings::Reflections::Off;
        HeapVector<uint32_t> full;
        for (bool sampled : {false, true})
        {
            settings.lighting.sampleLocalLights = sampled;
            ASSERT_TRUE(server.ApplyGISettings(settings));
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
    constexpr uint32_t               roots   = 64u;
    constexpr uint32_t               bytes   = (11u * samples + roots) * sizeof(Vec4);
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
    ASSERT_EQ(results.size(), 11u * samples + roots);
    for (uint32_t root = 0; root < roots; ++root)
    {
        const Vec4& covered = results[11u * samples + root];
        EXPECT_EQ(covered, Vec4(1)) << "Missing cache root or locked proposal at pixel " << root
                                    << " (full, half, quarter, partial quarter tile)";
    }
    glm::dvec4 mean(0);
    glm::dvec4 reflected(0);
    glm::dvec4 proposals(0);
    glm::dvec4 cache(0);
    glm::dvec4 rectangle(0);
    glm::dvec4 side(0);
    glm::dvec4 warped(0);
    glm::dvec4 glossySide(0);
    glm::dvec4 imagePatch(0);
    glm::dvec4 competing(0);
    glm::dvec4 virtualLight(0);
    for (uint32_t index = 0; index < samples; ++index)
    {
        const Vec4& result  = results[index];
        reflected          += glm::dvec4(results[samples + index]);
        proposals          += glm::dvec4(results[2u * samples + index]);
        cache              += glm::dvec4(results[3u * samples + index]);
        rectangle          += glm::dvec4(results[4u * samples + index]);
        virtualLight       += glm::dvec4(results[5u * samples + index]);
        side               += glm::dvec4(results[6u * samples + index]);
        warped             += glm::dvec4(results[7u * samples + index]);
        glossySide          += glm::dvec4(results[8u * samples + index]);
        imagePatch          += glm::dvec4(results[9u * samples + index]);
        competing           += glm::dvec4(results[10u * samples + index]);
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
    // Both fixtures must retain their energy. A cosine-only draw for either
    // small cap would have a second moment above 2,500 even with a correct mean.
    cache /= double(samples);
    EXPECT_NEAR(cache.x, 1.0, .003);
    EXPECT_NEAR(cache.y, 1.0, .02);
    EXPECT_NEAR(cache.z, 1.0, .02);
    EXPECT_LT(cache.w, 200.0);
    // Both weaker lamp cores have a known cosine integral. The sum of
    // their normalized second moments is about 161 for the bounded
    // inverse-square proposal, over 680 for uniform enclosure cones.
    competing /= double(samples);
    EXPECT_NEAR(competing.x, 1.0, .003);
    EXPECT_NEAR(competing.y, 1.0, .02);
    EXPECT_NEAR(competing.z, 1.0, .02);
    EXPECT_LT(competing.w, 200.);
    // Differential form factor to a parallel rectangle at unit distance.
    // Integrate z^2/(pi*r^4) over [-a,a] x [-b,b] independently of the sampler.
    const double a = 0.5, b = 0.25;
    const double u = std::sqrt(1.0 + a * a), v = std::sqrt(1.0 + b * b);
    const double projected  = 2.0 / glm::pi<double>() * (a / u * std::atan(b / u) + b / v * std::atan(a / v));
    rectangle              /= double(samples);
    EXPECT_NEAR(rectangle.x, 1.0, .002);
    EXPECT_NEAR(rectangle.y, projected, .002);
    EXPECT_GT(rectangle.z, 0.0);
    EXPECT_EQ(rectangle.w, 1.0);
    // The same rectangle with clipped specular images and overlapping
    // sphere cones. Each cap has cosine mass axis.z * radius^2 at unit distance.
    imagePatch /= double(samples);
    EXPECT_NEAR(imagePatch.x, 1., .003);
    EXPECT_NEAR(imagePatch.y, projected, .002);
    EXPECT_NEAR(imagePatch.z, .25, .002);
    EXPECT_NEAR(imagePatch.w, .96 * .25 * .25, .002);
    // Orthographic projection maps the unit slope disk to an ellipse with
    // semiaxes s / sqrt(1 + s*s). Its area divided by pi is the cosine mass.
    constexpr double sx = .4, sy = .125;
    const double     aperture  = sx * sy / std::sqrt((1.0 + sx * sx) * (1.0 + sy * sy));
    virtualLight              /= double(samples);
    EXPECT_NEAR(virtualLight.x, 1.0, .003);
    EXPECT_NEAR(virtualLight.y, aperture, .002);
    EXPECT_GT(virtualLight.z, 0.0);
    EXPECT_NEAR(virtualLight.w, .5 * (.5 + aperture), .003);
    // Integrate z/(pi * (1+y*y+z*z)^2) over a perpendicular rectangle.
    const double nearEdge  = std::hypot(1., .25);
    const double farEdge   = std::hypot(1., 2.25);
    const double sideMass  = (std::atan(1. / nearEdge) / nearEdge - std::atan(1. / farEdge) / farEdge) / glm::pi<double>();
    side                  /= double(samples);
    EXPECT_NEAR(side.x, 1., .003);
    EXPECT_NEAR(side.y, sideMass, .002);
    EXPECT_GT(side.z, 0.);
    EXPECT_GT(side.w, 0.);
    // The projected disk is clipped to x in [-.8*h,h] on every chord.
    // Its normalized first moment is the integral of .5*(1-.8^2)*(1-y^2)/pi.
    const double right      = std::hypot(1., 1.2);
    const double top        = std::hypot(1., .5);
    const double halfPanel  = (1.2 / right * std::atan(.5 / right) + .5 / top * std::atan(1.2 / top)) / glm::pi<double>();
    warped                 /= double(samples);
    EXPECT_NEAR(warped.x, .9, .003);
    EXPECT_NEAR(warped.y, halfPanel, .002);
    EXPECT_NEAR(warped.z, 2. * (1. - .8 * .8) / (3. * glm::pi<double>()), .002);
    EXPECT_GT(warped.w, 0.);
    // With alpha=1 and N.V=.5, the GGX integrand in (azimuth, z) is
    // z / (2*pi*(z+.5)). Integrate z analytically between the two edges
    // of x=1 and use midpoint quadrature over |azimuth| <= pi/4.
    constexpr uint32_t steps      = 64u;
    double             glossyMass = 0.;
    for (uint32_t step = 0; step < steps; ++step)
    {
        const double c   = std::cos((step + .5) * glm::pi<double>() / (4. * steps));
        const double lo  = .25 * c / std::hypot(1., .25 * c);
        const double hi  = 2.25 * c / std::hypot(1., 2.25 * c);
        glossyMass      += hi - lo - .5 * std::log((hi + .5) / (lo + .5));
    }
    glossySide /= double(samples);
    EXPECT_NEAR(glossySide.x, 1. - .5 * std::log(3.), .003);
    EXPECT_NEAR(glossySide.y, glossyMass / (4. * steps), .002);
    EXPECT_GT(glossySide.z, 0.);
    EXPECT_GT(glossySide.w, 0.);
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
        ASSERT_TRUE(fixture.scene->SetSceneBounds(sg::AABB(Vec3(-2, -2, -5), Vec3(2, 2, 0))));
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

        server.SetRenderOption(RenderOption::eRayTracedGI);
        // The GPU fixture shares the renderer with the next test, including on fatal assertions.
        struct RestoreGISettings
        {
            RendererServer&   server;
            GIRuntimeSettings previous;
            ~RestoreGISettings()
            {
                EXPECT_TRUE(server.ApplyGISettings(previous));
            }
        } restore{server, server.GetGISettings()};
        GIRuntimeSettings settings = restore.previous;

        settings.optimal           = false;
        SetGITracing(settings.lighting, GITracing::RayTracingPipeline);
        SetGIShadows(settings.lighting, GIShadows::RayTracedReuse);
        SetGIDenoiser(settings.lighting, GIDenoiser::Off);
        settings.lighting.restirGI        = false;
        settings.lighting.perPixelSamples = 1.f;
        ASSERT_TRUE(server.ApplyGISettings(settings));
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
        const uint32_t sampleFrame = 1024u * settings.lighting.samplingPhase;
        const uint64_t environment = fixture.scene->GetEnvironmentRevision();
        for (uint32_t step = 0; step < 4; ++step)
        {
            // TAA can run with raw per-pixel lighting and no GI history.
            const bool taa = step < 2;
            lighting.SetTemporalAAEnabled(taa);
            // Keep the same source-only storage while switching GI sky lighting on, off and on.
            settings.lighting.specularOcclusion     = step == 0;
            settings.lighting.environmentLighting   = step != 2;
            settings.lighting.diffuseCache          = step != 1;
            settings.lighting.freezeDiffuseSampling = step >= 2;
            ASSERT_TRUE(server.ApplyGISettings(settings));
            if (!settings.lighting.environmentLighting)
            {
                // Precache declines this recording. The submitted retry must still set up the disabled sources.
                ASSERT_TRUE(server.PrecacheSceneView(view));
            }
            lighting.SetGICapture(crop);
            const uint32_t    frame  = hybrid->GetFrame();
            const std::string passes = CaptureLiveScenePasses(*device, server, view, submitted, queues);
            ASSERT_TRUE(submitted);
            EXPECT_EQ(lighting.WasTemporalAAResolved(), taa);
            EXPECT_EQ(hybrid->GetSamplingFrame(), settings.lighting.freezeDiffuseSampling ? sampleFrame : sampleFrame + frame);
            if (step >= 2)
            {
                EXPECT_EQ(fixture.scene->GetEnvironmentRevision(), environment);
                EXPECT_GT(CountPassDependencies(*device, "EnvironmentSourceSetup", "EnvironmentSourceCenters"), 0u);
            }
            // The cache can be released and enabled again on a declined precache recording.
            EXPECT_EQ(passes.find("DiffuseCacheUpdate") != std::string::npos, settings.lighting.diffuseCache);
            EXPECT_EQ(passes.find("DiffuseCacheResolve") != std::string::npos, settings.lighting.diffuseCache);
            if (settings.lighting.diffuseCache)
            {
                EXPECT_GT(CountPassDependencies(*device, "PerPixelDiffuseTrace", "DiffuseCacheUpdate"), 0u);
                if (settings.lighting.specularOcclusion)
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
            EXPECT_EQ(passes.find("PerPixelReSTIRTemporal"), std::string::npos);
            EXPECT_GE(CountPassDependencies(*device, "PerPixelDiffuseTrace", "PerPixelDiffuseShade"), 1u);
            EXPECT_GE(CountPassDependencies(*device, "PerPixelDiffuseShade", "SceneLighting"), 2u);
            EXPECT_EQ(passes.find("WorldCacheResolve"), std::string::npos);
            EXPECT_EQ(CountPassDependencies(*device, "EnvironmentSources", "PerPixelDiffuseShade"), 1u);
            EXPECT_EQ(passes.find("PerPixelSpecularTrace") != std::string::npos, settings.lighting.specularOcclusion);
            if (settings.lighting.specularOcclusion)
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
                if (!settings.lighting.environmentLighting)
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
            SetGIDenoiser(settings.lighting, GIDenoiser::Reblur);
            settings.lighting.freezeDiffuseSampling = false;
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
                        // Turn the half-alpha layers into cutouts. The same glossy
                        // receiver now uses the binary reflection path.
                        sg::MaterialData foreground    = fixture.scene->GetMaterialsData()[0];
                        foreground.surfaceProperties.x = .75f;
                        foreground.surfaceProperties.y = static_cast<float>(sg::AlphaMode::Mask);
                        ASSERT_TRUE(fixture.scene->UpdateMaterial(0, foreground));
                    }
                    ASSERT_TRUE(fixture.scene->UpdateMaterial(1, material));
                    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
                }
                settings.lighting.specularOcclusion = step != 5;
                settings.lighting.restirGI          = true;
                settings.lighting.restirHistory     = true;
                settings.lighting.restirSpatial     = step == 4;
                settings.lighting.perPixelSamples   = step >= 4 ? 0.25f : 1.0f;
                settings.lighting.reblurSettings    = step == 3 ? ReblurSettings{1, 0, 0, 0, 0, false} : ReblurSettings{};
                ASSERT_TRUE(server.ApplyGISettings(settings));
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
                // All six frames use the cache and ReSTIR, with no lighting edit
                // requiring both traces before the cache can resolve.
                const bool fused    = device->GetGPUInfo().rayTracing.invocationReorder != RHIShaderInvocationReorder::eNone;
                const bool specular = settings.lighting.specularOcclusion;
                // Only the second frame has eligible full-rate, stable history.
                // Material edits and a fractional receiver grid use native passes.
                const RHIGPUInfo& gpu      = device->GetGPUInfo();
                const char*       disabled = std::getenv("ZEN_DISABLE_SURFACE_GI");
                const bool        enabled  = disabled == nullptr || std::string_view(disabled) != "1";
                const bool        surface  = step == 1 && fused && enabled && gpu.rayTracing.indirect
                                          && gpu.supportComputeSubgroupBallot && gpu.supportBufferInt64Atomics
                                          && gpu.IsTraceRaysWithinLimits(side * side, 1u, 1u)
                                          && gpu.maxStorageBufferRange >= ZEN_SURFACE_SLOTS * ZEN_SURFACE_RECORD_BYTES;
                const char* diffuse = surface ? "SurfaceTrace" : (fused ? "PerPixelDiffuseLighting" : "PerPixelDiffuseShade");
                // The pass list excludes transfers. Check their edges on the complete snapshot.
                EXPECT_EQ(CountPassDependencies(*device, "SurfaceReset", "SurfaceRequest"), surface ? 1u : 0u);
                EXPECT_EQ(
                    CountPassDependencies(*device, "SurfaceClear", "SurfaceRequest", RDGDependencyReason::eWriteAfterWrite),
                    surface ? 1u : 0u);
                EXPECT_EQ(passes.find("SurfaceRequest") != std::string::npos, surface);
                EXPECT_EQ(passes.find("SurfaceSchedule") != std::string::npos, surface);
                EXPECT_EQ(passes.find("SurfaceTrace") != std::string::npos, surface);
                EXPECT_EQ(passes.find("SurfaceEvaluate") != std::string::npos, surface);
                EXPECT_EQ(passes.find("PerPixelDiffuseLighting") != std::string::npos, fused && !surface);
                EXPECT_EQ(passes.find("PerPixelDiffuseTrace") != std::string::npos, !fused);
                EXPECT_EQ(passes.find("PerPixelDiffuseShade") != std::string::npos, !fused);
                EXPECT_EQ(passes.find("PerPixelSpecularTrace") != std::string::npos, !fused && specular);
                EXPECT_EQ(passes.find("PerPixelSpecularShade") != std::string::npos, !fused && specular);
                EXPECT_EQ(passes.find("PerPixelSpecularLighting") != std::string::npos, fused && specular);
                EXPECT_EQ(passes.find("PerPixelReSTIRTemporal") != std::string::npos, fused && !surface);
                const char* temporal = surface ? "SurfaceEvaluate" : (fused ? "PerPixelReSTIRTemporal" : diffuse);
                // The first two frames have four alpha layers. Switching the same
                // geometry to cutouts must remove both queue stages immediately.
                const bool layered = fused && !surface && step < 2;
                EXPECT_EQ(passes.find("DiffuseLayerSetup") != std::string::npos, layered);
                EXPECT_EQ(passes.find("PerPixelDiffuseLayers") != std::string::npos, layered);
                if (layered)
                {
                    // The indirect count and the emitted addresses must both be visible.
                    EXPECT_GE(CountPassDependencies(*device, diffuse, "PerPixelDiffuseLayers"), 2u);
                }
                if (surface)
                {
                    // The trace reads the job addresses and the paired counter,
                    // which also supplies its indirect dispatch dimensions.
                    EXPECT_EQ(CountPassDependencies(*device, "SurfaceRequest", "SurfaceSchedule"), 2u);
                    EXPECT_EQ(CountPassDependencies(*device, "SurfaceRequest", "SurfaceSchedule",
                                                    RDGDependencyReason::eWriteAfterWrite),
                              1u);
                    EXPECT_EQ(CountPassDependencies(*device, "SurfaceSchedule", diffuse), 2u);
                    // Reset initializes both the table and the destination reservoir.
                    EXPECT_EQ(CountPassDependencies(*device, "SurfaceReset", diffuse, RDGDependencyReason::eWriteAfterWrite),
                              2u);
                    EXPECT_TRUE(device->GetCurrentFrameRDG()->GetWarnings().empty());
                    // Evaluation reads the updated field, receiver packets and weights.
                    // Only the destination reservoir is updated in place.
                    EXPECT_EQ(CountPassDependencies(*device, diffuse, temporal), 3u);
                    EXPECT_EQ(CountPassDependencies(*device, diffuse, temporal, RDGDependencyReason::eWriteAfterWrite), 1u);
                    EXPECT_GE(CountPassDependencies(*device, diffuse, "DiffuseCacheUpdate"), 1u);
                }
                else if (fused)
                {
                    // Temporal reuse reads completed weights and updates the draw and bounce image in place.
                    const char* fresh = layered ? "PerPixelDiffuseLayers" : diffuse;
                    EXPECT_EQ(CountPassDependencies(*device, fresh, temporal), 1u);
                    EXPECT_EQ(CountPassDependencies(*device, fresh, temporal, RDGDependencyReason::eWriteAfterWrite), 2u);
                    EXPECT_GE(CountPassDependencies(*device, diffuse, "DiffuseCacheUpdate"), 1u);
                }
                if (step == 4)
                {
                    EXPECT_GE(CountPassDependencies(*device, temporal, "PerPixelReSTIRSpatial"), 1u);
                }
                EXPECT_EQ(passes.find("PerPixelReSTIRSpatial") != std::string::npos, step == 4);
                const char* producer = step == 4 ? "PerPixelReSTIRSpatial" : temporal;
                const char* consumer = step >= 4 ? "PerPixelReconstruct" : "REBLURPrepare";
                EXPECT_GE(CountPassDependencies(*device, producer, consumer), 1u);
                if (fused && specular)
                {
                    EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularLighting", "DiffuseCacheUpdate"), 1u);
                    EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularLighting", consumer), 1u);
                }
                if (!fused && step >= 2 && specular)
                {
                    // Both the indirect count and the emitted paths must reach the final strip.
                    EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularShade", "PerPixelSpecularLast"), 2u);
                    EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularLast", consumer), 1u);
                }
                else
                {
                    EXPECT_EQ(passes.find("PerPixelSpecularLast"), std::string::npos);
                }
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
        server.SetRenderingSelection(RenderAlgorithm::eRayTracedGI, shadow);
        ASSERT_EQ(server.DispatchRenderWorkloads(inspection), RenderFrameResult::eSubmitted);
        EXPECT_TRUE(server.GetDebugOutputDescription().available) << server.GetDebugOutputDescription().reason;
        device->WaitForPreviousFrames();
        device->NextFrame();
        EXPECT_TRUE(previous->IsHistoryValid());
        EXPECT_EQ(previous->GetFrame(), frame);
        server.SetRenderingSelection(RenderAlgorithm::eRayTracedGI, {});

        if (device->GetGPUInfo().supportFragmentStoresAndAtomics)
        {
            // Force forward opaque shading. The interpolated normal would reflect
            // the center ray below the triangle without the receiver correction.
            ASSERT_TRUE(fixture.scene->SetInstanceEnabled(0, false));
            ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, false));
            glossy.materialProperties.w = 1.0f;
            glossy.roughnessFactor      = 0.0f;
            ASSERT_TRUE(fixture.scene->UpdateMaterial(1, glossy));
            for (asset::Vertex& vertex : fixture.vertices)
            {
                vertex.normal = Vec4(.96f, 0, .28f, 0);
            }
            ASSERT_TRUE(fixture.scene->UpdateVertices(0, MakeVecView(std::as_const(fixture.vertices))));
            ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());

            constexpr uint32_t               captureBytes = side * side * ZEN_LIGHTING_CAPTURE_BYTES_PER_PIXEL;
            RHIFlags<RHIBufferUsageFlagBits> usage;
            usage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
            RHIBuffer* output = Buffer(captureBytes, usage, nullptr, RHIBufferAllocateType::eGPU);
            RHIBuffer* readback =
                Buffer(captureBytes, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer), nullptr,
                       RHIBufferAllocateType::eCPURead);
            ASSERT_NE(output, nullptr);
            ASSERT_NE(readback, nullptr);
            SetGIDenoiser(settings.lighting, GIDenoiser::Off);
            settings.lighting.specularOcclusion = true;
            settings.lighting.perPixelSamples   = 1.0f;
            Vec3 reference(0);
            for (GIShadows shadows : {GIShadows::RayTracedReuse, GIShadows::ShadowMaps})
            {
                SetGIShadows(settings.lighting, shadows);
                ASSERT_TRUE(server.ApplyGISettings(settings));
                lighting.SetLightingCapture(output, readback);
                const std::string passes   = CaptureLiveScenePasses(*device, server, view, submitted, queues);
                const bool        captured = lighting.WasLightingCaptureRecorded();
                lighting.SetLightingCapture(nullptr, nullptr);
                ASSERT_TRUE(submitted && captured);
                ASSERT_NE(passes.find("ForwardOpaque"), std::string::npos);
                if (shadows == GIShadows::ShadowMaps)
                {
                    // Forward shadow-map frames reuse the 1x1 empty visibility texture instead of clearing a full target.
                    for (const RDGNodeMetrics& node : device->GetRDGMetrics().GetLastSnapshot().nodes)
                    {
                        EXPECT_NE(node.name, "ClearLightVisibility");
                    }
                }
                else
                {
                    // A declined static frame (PrecacheSceneView) must preserve cached LightOccluders.
                    device->WaitForPreviousFrames();
                    device->NextFrame();
                    ASSERT_TRUE(server.PrecacheSceneView(view));
                    const std::string afterDecline = CaptureLiveScenePasses(*device, server, view, submitted, queues);
                    ASSERT_TRUE(submitted);
                    EXPECT_EQ(afterDecline.find("LightOccluders"), std::string::npos);
                }
                device->WaitForPreviousFrames();
                const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(readback);
                constexpr uint32_t     center = (side / 2 * side + side / 2) * ZEN_LIGHTING_CAPTURE_COMPONENTS;
                ASSERT_GT(pixels.size(), center + 3);
                const Vec3 specular(pixels[center + 3]);
                if (shadows == GIShadows::RayTracedReuse)
                {
                    ASSERT_GT(glm::length(specular), 0.0f);
                    reference = specular;
                }
                else
                {
                    EXPECT_NEAR(glm::length(specular - reference), 0.0f, 1e-5f);
                }
                device->NextFrame();
            }
        }
    }
}

TEST_P(RayQueryIntegrationTest, HybridGIReceiverMotionAndInactiveLifetime)
{
    if (!SupportsHybridRayTracingPipeline(device->GetGPUInfo()) || !device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Hardware ray tracing pipeline unavailable on this device";
    }
    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    if (device->GetShaderProgramManager().RequestShaderProgram("RadianceCacheReadbackSP") == nullptr)
    {
        device->GetShaderProgramManager().StoreProgram(
            ZEN_NEW() ComputeFileSP(device, "RadianceCacheReadbackSP", "Tests/radiance_cache_readback.comp.spv"));
    }
    RendererServer&          server = *device->GetRendererServer();
    ForwardBlendSceneFixture fixture(*device);
    ASSERT_TRUE(fixture.Init(1, false, 2, true));
    ASSERT_TRUE(fixture.scene->SetSceneBounds(sg::AABB(Vec3(-2, -2, -5), Vec3(2, 2, 0))));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(0, false));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, false));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());

    constexpr uint32_t side      = 96;
    constexpr uint32_t smallSide = 64;
    rc::TextureFormat  format;
    format.width = format.height = side;
    format.depth                 = 1;
    format.format                = DataFormat::eR8G8B8A8UNORM;
    RHITexture* color            = device->CreateTextureColorRT(format, {}, "Phase1Color");
    format.format                = DataFormat::eD32SFloat;
    RHITexture* depth            = device->CreateTextureDepthStencilRT(format, {}, "Phase1Depth");
    format.width = format.height = smallSide;
    format.format                = DataFormat::eR8G8B8A8UNORM;
    RHITexture* smallColor       = device->CreateTextureColorRT(format, {}, "Phase1SmallColor");
    format.format                = DataFormat::eD32SFloat;
    RHITexture* smallDepth       = device->CreateTextureDepthStencilRT(format, {}, "Phase1SmallDepth");
    textures.push_back(color);
    textures.push_back(depth);
    textures.push_back(smallColor);
    textures.push_back(smallDepth);
    ASSERT_NE(color, nullptr);
    ASSERT_NE(depth, nullptr);
    ASSERT_NE(smallColor, nullptr);
    ASSERT_NE(smallDepth, nullptr);

    const RenderView view{color, depth, side, side};
    const RenderView smallView{smallColor, smallDepth, smallSide, smallSide};
    server.SetRenderOption(RenderOption::eRayTracedGI);

    struct RestoreState
    {
        RendererServer&           server;
        DeferredLightingRenderer& lighting;
        GIRuntimeSettings         previous;
        bool                      previousTAA;
        ~RestoreState()
        {
            lighting.SetGICapture({});
            lighting.SetTemporalAAEnabled(previousTAA);
            server.SetRenderOption(RenderOption::eRayTracedGI);
            EXPECT_TRUE(server.ApplyGISettings(previous));
        }
    };
    DeferredLightingRenderer& lighting = *server.RequestDeferredLightingRenderer();
    RestoreState              restore{server, lighting, server.GetGISettings(), lighting.IsTemporalAAEnabled()};

    GIRuntimeSettings settings = restore.previous;
    settings.optimal           = false;
    SetGITracing(settings.lighting, GITracing::RayTracingPipeline);
    SetGIShadows(settings.lighting, GIShadows::RayTracedReuse);
#if ZEN_ENABLE_REBLUR
    const bool useReblur = device->GetGPUInfo().supportStorageImageWithoutFormat;
#else
    const bool useReblur = false;
#endif
    SetGIDenoiser(settings.lighting, useReblur ? GIDenoiser::Reblur : GIDenoiser::Off);
    settings.lighting.restirGI          = true;
    settings.lighting.restirHistory     = true;
    settings.lighting.specularOcclusion = false;
    settings.lighting.perPixelSamples   = 1.0f;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    lighting.SetTemporalAAEnabled(true);

    GICapture      crop{{side / 2u, side / 2u, 1u, 1u}};
    const uint64_t captureBytes = GICapture::Bytes(crop.region, view, device->GetGPUInfo());
    const bool     hasCapture   = captureBytes != 0 && SupportsReceiverCoverage(device->GetGPUInfo(), side, side);
    if (hasCapture)
    {
        RHIFlags<RHIBufferUsageFlagBits> usage;
        usage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer,
                       RHIBufferUsageFlagBits::eTransferDstBuffer);
        crop.output = Buffer(uint32_t(captureBytes), usage, nullptr, RHIBufferAllocateType::eGPU);
        crop.readback =
            Buffer(uint32_t(captureBytes), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
                   nullptr, RHIBufferAllocateType::eCPURead);
        ASSERT_NE(crop.output, nullptr);
        ASSERT_NE(crop.readback, nullptr);
    }

    // Warm two stationary frames so HybridGI and TAA both hold valid prior state.
    for (uint32_t step = 0; step < 2; ++step)
    {
        ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
        device->WaitForPreviousFrames();
        device->NextFrame();
    }
    const HybridGIRenderer* hybrid = lighting.GetHybridGI();
    ASSERT_NE(hybrid, nullptr);
    ASSERT_TRUE(hybrid->IsHistoryValid());

    // 1. Move the opaque backdrop. GI still reports geometry_or_opacity, while
    // receiver motion stays valid for TAA (no full-screen TAA age reset).
    constexpr float moveX = 0.25f;
    ASSERT_TRUE(fixture.scene->SetInstanceTransform(2, glm::translate(Mat4(1.0f), Vec3(moveX, 0.0f, 0.0f))));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    if (hasCapture)
    {
        lighting.SetGICapture(crop);
    }
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_STREQ(hybrid->GetResetReason(), "geometry_or_opacity");
    device->WaitForPreviousFrames();
    if (hasCapture)
    {
        const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(crop.readback);
        ASSERT_GE(pixels.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
        const float expectedDeltaPx = moveX * std::sqrt(3.0f) * float(side / 2u) / 4.5f;
        EXPECT_GT(pixels[27].w, 1.0f);
        EXPECT_NEAR(pixels[26].x, float(crop.region.x) - expectedDeltaPx, 0.05f);
        EXPECT_NEAR(pixels[26].y, float(crop.region.y), 0.05f);
    }
    device->NextFrame();

    // 2. Hide instance 2, move it while hidden, then re-enable. The newly
    // visible surface must not inherit a stale PreviousModel from before hiding.
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(2, false));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    device->NextFrame();

    ASSERT_TRUE(fixture.scene->SetInstanceTransform(2, glm::translate(Mat4(1.0f), Vec3(-moveX, 0.0f, 0.0f))));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(2, true));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    if (hasCapture)
    {
        lighting.SetGICapture(crop);
    }
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    if (hasCapture)
    {
        const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(crop.readback);
        ASSERT_GE(pixels.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
        EXPECT_NEAR(pixels[26].x, float(crop.region.x), 0.05f);
        EXPECT_NEAR(pixels[26].y, float(crop.region.y), 0.05f);
    }
    device->NextFrame();

    // 3. Resize invalidates history cleanly in Prepare before OffScreen runs.
    ASSERT_EQ(server.DispatchRenderWorkloads(smallView), RenderFrameResult::eSubmitted);
    EXPECT_STREQ(hybrid->GetResetReason(), "resize");
    EXPECT_EQ(hybrid->GetGIExtent(), glm::uvec2(smallSide, smallSide));
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_EQ(server.DispatchRenderWorkloads(smallView), RenderFrameResult::eSubmitted);
    EXPECT_STREQ(hybrid->GetResetReason(), "none");
    device->WaitForPreviousFrames();
    device->NextFrame();

    // 4. Declined PBR switch (via PrecacheSceneView) must preserve live GI history
    // and REBLUR allocations; a submitted PBR switch marks inactive and releases REBLUR.
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_TRUE(hybrid->IsHistoryValid());
    const uint32_t                         frameBeforeDecline = hybrid->GetFrame();
    const RHIGPUMemoryStats::CategoryStats activeStats =
        device->GetGPUMemoryStats().GetCategory(RHIGPUMemoryCategory::eGIHistory);
    const uint64_t historyBytesActive = activeStats.deviceLocalAllocationBytes - activeStats.retiringDeviceLocalBytes;

    server.SetRenderOption(RenderOption::ePBR);
    ASSERT_TRUE(server.PrecacheSceneView(view));
    EXPECT_TRUE(hybrid->IsHistoryValid());
    EXPECT_EQ(hybrid->GetFrame(), frameBeforeDecline);
    if (useReblur)
    {
        const RHIGPUMemoryStats::CategoryStats declineStats =
            device->GetGPUMemoryStats().GetCategory(RHIGPUMemoryCategory::eGIHistory);
        EXPECT_EQ(declineStats.deviceLocalAllocationBytes - declineStats.retiringDeviceLocalBytes, historyBytesActive);
    }

    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(hybrid->IsHistoryValid());
    EXPECT_STREQ(hybrid->GetResetReason(), "inactive");
    device->WaitForPreviousFrames();
    for (uint32_t step = 0; step < 6; ++step)
    {
        device->NextFrame();
        device->CollectCompletedResources();
    }
    if (useReblur)
    {
        const RHIGPUMemoryStats::CategoryStats pbrStats =
            device->GetGPUMemoryStats().GetCategory(RHIGPUMemoryCategory::eGIHistory);
        EXPECT_LT(pbrStats.deviceLocalAllocationBytes - pbrStats.retiringDeviceLocalBytes, historyBytesActive);
    }
}

TEST_P(RayQueryIntegrationTest, HybridGISpecGlossTinyAnisotropyAndSubFP16PreviousW)
{
    if (!SupportsHybridRayTracingPipeline(device->GetGPUInfo()) || !device->GetGPUInfo().rayQuery.IsUsable()
        || !SupportsReceiverCoverage(device->GetGPUInfo(), 96u, 96u))
    {
        GTEST_SKIP() << "Hardware ray tracing pipeline and receiver coverage are required";
    }
    device->GetShaderProgramManager().StoreProgram(
        ZEN_NEW() ComputeFileSP(device, "SceneGBufferReadbackSP", "Tests/scene_gbuffer_readback.comp.spv"));
    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    ASSERT_TRUE(device->PrepareForSceneReplacement());
    ForwardBlendSceneFixture fixture(*device);
    ASSERT_TRUE(fixture.Init(1, false, 2, true));
    ASSERT_TRUE(fixture.scene->SetSceneBounds(sg::AABB(Vec3(-2, -2, -5), Vec3(2, 2, 0))));
    // Hide translucent quads so instance 2 (opaque backdrop at z = -4.5) fills the center.
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(0, false));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, false));

    // 1. KHR_materials_pbrSpecularGlossiness with glTF default metallicFactor = 1.0f must
    // encode metallic = 0.0 in GBuffer and trace valid diffuse GI instead of skipping it.
    sg::MaterialData specGloss     = fixture.scene->GetMaterialsData()[1];
    specGloss.metallicFactor       = 1.0f;
    specGloss.roughnessFactor      = 1.0f;
    specGloss.surfaceProperties.w  = 1.0f;
    specGloss.materialProperties.w = 1.0f;
    specGloss.diffuseFactor        = Vec4(0.75f, 0.55f, 0.35f, 1.0f);
    specGloss.baseColorFactor      = specGloss.diffuseFactor;
    specGloss.specularGlossiness   = Vec4(0.85f, 0.75f, 0.50f, 0.85f);
    ASSERT_TRUE(fixture.scene->UpdateMaterial(1, specGloss));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());

    constexpr uint32_t side = 96;
    rc::TextureFormat  format;
    format.width      = side;
    format.height     = side;
    format.depth      = 1;
    format.format     = DataFormat::eR8G8B8A8UNORM;
    RHITexture* color = device->CreateTextureColorRT(format, {.copyUsage = true}, "Phase2SpecGlossColor");
    format.format     = DataFormat::eD32SFloat;
    RHITexture* depth = device->CreateTextureDepthStencilRT(format, {}, "Phase2SpecGlossDepth");
    textures.push_back(color);
    textures.push_back(depth);
    ASSERT_NE(color, nullptr);
    ASSERT_NE(depth, nullptr);

    RendererServer&           server   = *device->GetRendererServer();
    DeferredLightingRenderer& lighting = *server.RequestDeferredLightingRenderer();
    struct RestoreState
    {
        RendererServer&           server;
        DeferredLightingRenderer& lighting;
        GIRuntimeSettings         previous;
        bool                      previousTAA;
        ~RestoreState()
        {
            lighting.SetGICapture({});
            lighting.SetTemporalAAEnabled(previousTAA);
            server.SetRenderOption(RenderOption::eRayTracedGI);
            EXPECT_TRUE(server.ApplyGISettings(previous));
        }
    };
    RestoreState restore{server, lighting, server.GetGISettings(), lighting.IsTemporalAAEnabled()};

    server.SetRenderOption(RenderOption::eRayTracedGI);
    lighting.SetTemporalAAEnabled(false);

    GIRuntimeSettings settings = restore.previous;
    settings.optimal           = false;
    SetGITracing(settings.lighting, GITracing::RayTracingPipeline);
    SetGIShadows(settings.lighting, GIShadows::RayTracedReuse);
    SetGIDenoiser(settings.lighting, GIDenoiser::Off);
    settings.lighting.perPixelSamples     = 1.0f;
    settings.lighting.diffuseCache        = false;
    settings.lighting.restirGI            = false;
    settings.lighting.restirHistory       = false;
    settings.lighting.specularOcclusion   = true;
    settings.lighting.environmentLighting = true;
    ASSERT_TRUE(server.ApplyGISettings(settings));

    const RenderView view{color, depth, side, side};
    GICapture        crop{{side / 2u, side / 2u, 1u, 1u}};
    const uint64_t   bytes = GICapture::Bytes(crop.region, view, device->GetGPUInfo());
    ASSERT_GT(bytes, 0u);
    RHIFlags<RHIBufferUsageFlagBits> storageUsage;
    storageUsage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer,
                          RHIBufferUsageFlagBits::eTransferDstBuffer);
    const RHIFlags<RHIBufferUsageFlagBits> readbackUsage(RHIBufferUsageFlagBits::eTransferDstBuffer);
    crop.output   = Buffer(static_cast<uint32_t>(bytes), storageUsage, nullptr, RHIBufferAllocateType::eGPU);
    crop.readback = Buffer(static_cast<uint32_t>(bytes), readbackUsage, nullptr, RHIBufferAllocateType::eCPURead);
    ASSERT_NE(crop.output, nullptr);
    ASSERT_NE(crop.readback, nullptr);

    lighting.SetGICapture(crop);
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    {
        const HeapVector<Vec4> pixels = ReadStaticBuffer<Vec4>(crop.readback);
        ASSERT_GE(pixels.size(), size_t(ZEN_GI_CAPTURE_COMPONENTS));
        EXPECT_FLOAT_EQ(pixels[14].w, 0.0f);
        EXPECT_NEAR(pixels[11].w, 0.15f, 1.0f / 255.0f);
        EXPECT_GT(pixels[19].w, 0.5f);
    }
    lighting.SetGICapture({});
    device->NextFrame();

    // 2. Opaque surface with sub-quantized tiny anisotropy (< 0.5 / 127) and azimuth near pi
    // must not clobber offscreen_roughness.a to 1.0 (which collides with IsCutoutReceiver).
    // 3. A receiver whose previous-frame clip W is sub-FP16 positive (4.77e-7) must emit
    // negative outPosition.w and finite zero outMotion (matching NRD, TAA, and ReSTIR).
    sg::MaterialData tinyAniso      = fixture.scene->GetMaterialsData()[1];
    tinyAniso.surfaceProperties.w   = 0.0f;
    tinyAniso.metallicFactor        = 0.0f;
    tinyAniso.roughnessFactor       = 0.4f;
    tinyAniso.materialProperties.w  = 1.0f;
    tinyAniso.iridescenceAnisotropy = Vec4(100.0f, 400.0f, 0.001f, 3.1415f);
    ASSERT_TRUE(fixture.scene->UpdateMaterial(1, tinyAniso));
    // Place instance 2 at z = -4.77e-7 in frame 1 (camera at z = 0 looking -Z -> previous clip W = +4.77e-7 < 1e-6).
    ASSERT_TRUE(fixture.scene->SetInstanceTransform(2, glm::translate(Mat4(1.0f), Vec3(0.0f, 0.0f, 4.5f - 5e-7f))));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    device->NextFrame();

    // Move instance 2 back in front of the camera (z = -4.5) so inPreviousClip.w = +4.77e-7.
    ASSERT_TRUE(fixture.scene->SetInstanceTransform(2, Mat4(1.0f)));
    ASSERT_TRUE(fixture.scene->Update());
    RHISampler*    sampler    = device->CreateSampler({});
    const uint32_t gbufBytes  = side * side * 8u * sizeof(glm::uvec4);
    RHIBuffer*     gbufPacked = Buffer(gbufBytes, storageUsage, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer*     gbufRead   = Buffer(gbufBytes, readbackUsage, nullptr, RHIBufferAllocateType::eCPURead);
    ASSERT_NE(sampler, nullptr);
    ASSERT_NE(gbufPacked, nullptr);
    ASSERT_NE(gbufRead, nullptr);

    RenderGraph graph(device->GetRDGContext(), "Phase2ReceiverEncodingCheck");
    ASSERT_TRUE(graph.Begin());
    const GBufferDraws draws        = SceneCullingFeature::Cull(graph, lighting, *fixture.scene, view, true);
    GBufferTextures    surfaces     = GBufferFeature::Draw(graph, lighting, *fixture.scene, view, draws);

    const NameID       readNames[8] = {"normalMap",   "albedoMap", "materialMap", "emissionMap",
                                       "receiverMap", "motionMap", "positionMap", "depthMap"};
    const RDGTexture   inputs[8]    = {surfaces.normal,   surfaces.albedo, surfaces.roughness, surfaces.emissiveOcclusion,
                                       surfaces.receiver, surfaces.motion, surfaces.position,  surfaces.depth};
    RDGComputePassDesc readPass;
    readPass.SetShaderProgramName("SceneGBufferReadbackSP");
    for (uint32_t i = 0; i < 8; ++i)
    {
        readPass.BindSampledTexture(readNames[i], sampler, inputs[i]);
    }
    readPass.BindStorageBuffer("GBufferPixels", gbufPacked, RDGContentGuarantee::eFullWrite);
    graph.AddComputePass(std::move(readPass)).RecordPassCommands([](RDGPassCmdEncoder& encoder) {
        encoder.Dispatch((side + 7u) / 8u, (side + 7u) / 8u, 1u);
    });
    graph.AddTransferPass("ReadPhase2GBuffer").CopyBuffer(gbufPacked, gbufRead, {0, 0, gbufBytes}).NeverCull();
    ASSERT_TRUE(graph.End());
    ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;
    lighting.OnRenderGraphExecuted(RenderFrameResult::eSubmitted);
    device->FlushRHIThread();
    device->WaitForIdle();

    const HeapVector<glm::uvec4> gbuf   = ReadStaticBuffer<glm::uvec4>(gbufRead);
    const size_t                 center = (size_t(side / 2u) * side + side / 2u) * 8u;
    ASSERT_LT(center + 7u, gbuf.size());
    const Vec4 mr  = glm::uintBitsToFloat(gbuf[center + 2u]);
    const Vec4 mot = glm::uintBitsToFloat(gbuf[center + 5u]);
    const Vec4 pos = glm::uintBitsToFloat(gbuf[center + 6u]);
    EXPECT_FLOAT_EQ(mr.z, 0.0f);
    EXPECT_FLOAT_EQ(mr.w, 0.0f);
    EXPECT_LT(pos.w, 0.0f);
    EXPECT_FLOAT_EQ(mot.x, 0.0f);
    EXPECT_FLOAT_EQ(mot.y, 0.0f);
}

TEST_P(RayQueryIntegrationTest, HybridGIBinaryReflectionStripParity)
{
    if (!SupportsHybridRayTracingPipeline(device->GetGPUInfo()) || !device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Hardware ray tracing pipeline unavailable on this device";
    }
#if !ZEN_ENABLE_REBLUR
    GTEST_SKIP() << "REBLUR disabled in this build";
#else
    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    RendererServer&          server = *device->GetRendererServer();
    ForwardBlendSceneFixture fixture(*device);
    // Purely opaque binary scene spanning 4 strips at 104x104 (rows=32: 0..31, 32..63, 64..95, 96..103).
    ASSERT_TRUE(fixture.Init(1, false, 2, true));
    ASSERT_TRUE(fixture.scene->SetSceneBounds(sg::AABB(Vec3(-12.0f, -12.0f, -12.0f), Vec3(12.0f, 12.0f, 12.0f))));

    // Primary mirror rays hit the glossy metal behind the camera, then reflect toward the off-screen floor.
    sg::MaterialData glossyMat     = fixture.scene->GetMaterialsData()[0];
    glossyMat.baseColorFactor      = Vec4(0.95f, 0.72f, 0.30f, 1.0f);
    glossyMat.metallicFactor       = 1.0f;
    glossyMat.roughnessFactor      = 0.25f;
    glossyMat.materialProperties.y = 0.0f;
    glossyMat.materialProperties.z = 1.0f;
    glossyMat.materialProperties.w = 0.0f;
    glossyMat.surfaceProperties.y  = static_cast<float>(sg::AlphaMode::Opaque);
    ASSERT_TRUE(fixture.scene->UpdateMaterial(0, glossyMat));

    // Material 1 (instance 2): primary mirror shifted down so strip 0 (y=0..31) is empty sky
    // while strips 1..3 (y=32..103) cross strip boundary y=63/64 and the partial strip y=96..103.
    sg::MaterialData mirrorMat     = fixture.scene->GetMaterialsData()[1];
    mirrorMat.baseColorFactor      = Vec4(0.95f, 0.92f, 0.88f, 1.0f);
    mirrorMat.metallicFactor       = 1.0f;
    mirrorMat.roughnessFactor      = 0.02f;
    mirrorMat.materialProperties.y = 0.0f;
    mirrorMat.materialProperties.z = 1.0f;
    mirrorMat.materialProperties.w = 0.0f;
    mirrorMat.surfaceProperties.y  = static_cast<float>(sg::AlphaMode::Opaque);
    ASSERT_TRUE(fixture.scene->UpdateMaterial(1, mirrorMat));

    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(0, true));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, true));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(2, true));
    ASSERT_TRUE(fixture.scene->SetInstanceTransform(0, glm::translate(Mat4(1.0f), Vec3(0.0f, -2.0f, -2.0f))
                                                           * glm::rotate(Mat4(1.0f), glm::pi<float>(), Vec3(0.0f, 1.0f, 0.0f))
                                                           * glm::scale(Mat4(1.0f), Vec3(10.0f, 10.0f, 1.0f))));
    ASSERT_TRUE(
        fixture.scene->SetInstanceTransform(1, glm::translate(Mat4(1.0f), Vec3(0.0f, -4.5f, 0.0f))
                                                   * glm::rotate(Mat4(1.0f), -glm::half_pi<float>(), Vec3(1.0f, 0.0f, 0.0f))
                                                   * glm::scale(Mat4(1.0f), Vec3(12.0f, 12.0f, 1.0f))));
    ASSERT_TRUE(fixture.scene->SetInstanceTransform(2, glm::translate(Mat4(1.0f), Vec3(0.0f, -1.2f, 0.0f))
                                                           * glm::scale(Mat4(1.0f), Vec3(2.5f, 1.2f, 1.0f))));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    ASSERT_EQ(fixture.scene->GetRayTransmissionMode(), RayTransmissionMode::Binary);

    SceneLight upperLight{};
    upperLight.type         = SceneLightType::ePoint;
    upperLight.position     = Vec3(0.0f, 0.2f, -1.0f);
    upperLight.color        = Vec3(1.0f, 0.95f, 0.9f);
    upperLight.intensity    = 25.0f;
    upperLight.range        = 30.0f;
    upperLight.castsShadows = true;
    ASSERT_NE(fixture.scene->GetLights().Add(upperLight), 0u);
    SceneLight lowerLight = upperLight;
    lowerLight.position   = Vec3(0.0f, -8.5f, -1.0f);
    lowerLight.intensity  = 40.0f;
    ASSERT_NE(fixture.scene->GetLights().Add(lowerLight), 0u);
    ASSERT_TRUE(fixture.scene->SetEnvironmentLighting(0.0f, 0.0f, false, false));
    ASSERT_TRUE(fixture.scene->Update());

    constexpr uint32_t side = 104u;
    rc::TextureFormat  format;
    format.width = format.height = side;
    format.depth                 = 1u;
    format.format                = DataFormat::eR8G8B8A8UNORM;
    RHITexture* color            = device->CreateTextureColorRT(format, {}, "Phase5StripColor");
    format.format                = DataFormat::eD32SFloat;
    RHITexture* depth            = device->CreateTextureDepthStencilRT(format, {}, "Phase5StripDepth");
    textures.push_back(color);
    textures.push_back(depth);
    ASSERT_NE(color, nullptr);
    ASSERT_NE(depth, nullptr);

    DeferredLightingRenderer& lighting = *server.RequestDeferredLightingRenderer();
    struct RestoreState
    {
        RendererServer&           server;
        DeferredLightingRenderer& lighting;
        GIRuntimeSettings         previous;
        bool                      previousTAA;
        ~RestoreState()
        {
            lighting.SetHybridCapture(nullptr, nullptr);
            lighting.SetTemporalAAEnabled(previousTAA);
            server.SetRenderOption(RenderOption::eRayTracedGI);
            EXPECT_TRUE(server.ApplyGISettings(previous));
        }
    };
    RestoreState restore{server, lighting, server.GetGISettings(), lighting.IsTemporalAAEnabled()};

    RDGMetricsOptions metrics;
    metrics.logging.enabled      = true;
    metrics.logging.sampleEvery  = 1;
    metrics.logging.minInterval  = std::chrono::milliseconds(0);
    metrics.maxNodeDetails       = kMaxPassListNodes;
    metrics.includeTransferNodes = true;
    device->GetRDGMetrics().Configure(metrics);

    server.SetRenderOption(RenderOption::eRayTracedGI);
    lighting.SetTemporalAAEnabled(false);

    const uint32_t                   captureBytes = side * side * ZEN_HYBRID_CAPTURE_COMPONENTS * sizeof(Vec4);
    RHIFlags<RHIBufferUsageFlagBits> storageUsage;
    storageUsage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
    RHIBuffer* captureOut  = Buffer(captureBytes, storageUsage, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* captureRead = Buffer(captureBytes, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
                                    nullptr, RHIBufferAllocateType::eCPURead);
    ASSERT_NE(captureOut, nullptr);
    ASSERT_NE(captureRead, nullptr);

    // Fresh views share one exact inline reference. The queue carries continuations with the cache off
    // and unresolved first surfaces with a cold cache.
    HeapVector<Vec3> inlineSpecular;
    inlineSpecular.resize(size_t(side) * side);
    for (uint32_t passIndex = 0u; passIndex < 3u; ++passIndex)
    {
        SCOPED_TRACE(passIndex);
        const bool        queued   = passIndex != 0u;
        const bool        cache    = passIndex == 2u;
        GIRuntimeSettings settings = restore.previous;
        settings.optimal           = false;
        SetGITracing(settings.lighting, GITracing::RayTracingPipeline);
        SetGIShadows(settings.lighting, GIShadows::RayTraced);
        SetGIDenoiser(settings.lighting, queued ? GIDenoiser::Reblur : GIDenoiser::Off);
        settings.lighting.perPixelSamples       = 1.0f;
        settings.lighting.diffuseCache          = cache;
        settings.lighting.restirGI              = false;
        settings.lighting.restirHistory         = false;
        settings.lighting.restirSpatial         = false;
        settings.lighting.specularOcclusion     = true;
        settings.lighting.environmentLighting   = false;
        settings.lighting.freezeDiffuseSampling = false;
        settings.lighting.samplingPhase         = 0u;
        ASSERT_TRUE(server.ApplyGISettings(settings));

        RenderView view{color, depth, side, side};
        view.historyId = 100u + passIndex;
        ASSERT_TRUE(server.PrecacheSceneView(view));
        HybridGIRenderer* hybrid = lighting.GetHybridGI();
        ASSERT_NE(hybrid, nullptr);
        ASSERT_EQ(hybrid->GetFrame(), 0u);
        lighting.SetHybridCapture(captureOut, captureRead);

        bool              submitted = false;
        std::string       queues;
        const std::string passes = CaptureLiveScenePasses(*device, server, view, submitted, queues);
        ASSERT_TRUE(submitted);
        ASSERT_TRUE(hybrid->WasCaptureRecorded());
        const RadianceCacheStats stats = hybrid->GetRadianceCacheStats();
        ASSERT_EQ(stats.active, cache);
        if (cache)
        {
            ASSERT_NE(stats.lastResetReason, RadianceCacheResetReason::eNone);
        }
        if (queued)
        {
            EXPECT_NE(passes.find("ReflectionWorkSetup"), std::string::npos);
            EXPECT_NE(passes.find("PerPixelSpecularLast"), std::string::npos);
            EXPECT_GE(CountPassDependencies(*device, "PerPixelSpecularShade", "PerPixelSpecularLast"), 2u);
        }
        else
        {
            EXPECT_EQ(passes.find("PerPixelSpecularLast"), std::string::npos);
        }
        device->WaitForPreviousFrames();

        const HeapVector<Vec4> captured = ReadStaticBuffer<Vec4>(captureRead);
        ASSERT_EQ(captured.size(), size_t(side) * side * ZEN_HYBRID_CAPTURE_COMPONENTS);
        float maxAbsDiff = 0.0f;
        for (size_t i = 0u; i < inlineSpecular.size(); ++i)
        {
            const Vec3 value(captured[i * ZEN_HYBRID_CAPTURE_COMPONENTS + 4u]);
            EXPECT_TRUE(std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z));
            if (queued)
            {
                const Vec3 diff = glm::abs(value - inlineSpecular[i]);
                maxAbsDiff      = std::max(maxAbsDiff, glm::max(diff.x, glm::max(diff.y, diff.z)));
            }
            else
            {
                inlineSpecular[i] = value;
            }
        }
        if (queued)
        {
            EXPECT_LE(maxAbsDiff, 1e-4f);
        }
        lighting.SetHybridCapture(nullptr, nullptr);
        device->NextFrame();
    }

    uint32_t emptyStripNonZero   = 0u;
    uint32_t strip1NonZero       = 0u;
    uint32_t strip2NonZero       = 0u;
    uint32_t partialStripNonZero = 0u;
    for (uint32_t y = 0u; y < side; ++y)
    {
        for (uint32_t x = 0u; x < side; ++x)
        {
            const bool nz = glm::length(inlineSpecular[size_t(y) * side + x]) > 1e-4f;
            if (y < 32u && nz)
            {
                ++emptyStripNonZero;
            }
            else if (y >= 32u && y < 64u && nz)
            {
                ++strip1NonZero;
            }
            else if (y >= 64u && y < 96u && nz)
            {
                ++strip2NonZero;
            }
            else if (y >= 96u && nz)
            {
                ++partialStripNonZero;
            }
        }
    }
    EXPECT_EQ(emptyStripNonZero, 0u);
    EXPECT_GT(strip1NonZero, 0u);
    EXPECT_GT(strip2NonZero, 0u);
    EXPECT_GT(partialStripNonZero, 0u);
#endif
}

bool HasRecordedPassName(RenderDevice& device, NameID passName)
{
    bool found = false;
    for (const RDGNodeMetrics& node : device.GetRDGMetrics().GetLastSnapshot().nodes)
    {
        if (node.name == passName)
        {
            found = true;
            break;
        }
    }
    return found;
}

struct DiffuseCacheTestSlice
{
    uint32_t   keys[4]{};
    glm::uvec4 values[4]{};
    uint32_t   meta[4]{};
};

bool DispatchDiffuseCacheResolveSteps(RenderDevice& device,
                                      RHIBuffer*    cacheBuf,
                                      RHIBuffer*    updateBuf,
                                      RHIBuffer*    stageBuf,
                                      RHIBuffer*    readBuf,
                                      uint32_t      steps,
                                      uint32_t      lightingChanged,
                                      uint32_t      epoch,
                                      uint32_t      startFramesSince)
{
    struct ResolveConstants
    {
        uint32_t lightingChanged;
        uint32_t lightingEpoch;
        uint32_t framesSinceChange;
    };
    constexpr uint32_t kValuesOffset = ZEN_GI_CACHE_SLOTS * sizeof(uint32_t);
    constexpr uint32_t kMetaOffset   = kValuesOffset + ZEN_GI_CACHE_SLOTS * sizeof(glm::uvec4);
    constexpr uint32_t cacheBytes    = kMetaOffset + ZEN_GI_CACHE_SLOTS * sizeof(uint32_t);
    constexpr uint32_t updateBytes   = RadianceCache::kUpdateBytes;
    RenderGraph&       graph         = *device.GetCurrentFrameRDG();
    bool               ok            = graph.Begin();
    if (ok)
    {
        if (steps == 0u)
        {
            graph.AddTransferPass("InitCacheTest")
                .ClearBuffer(cacheBuf, 0, cacheBytes)
                .ClearBuffer(updateBuf, 0, updateBytes)
                .CopyBuffer(stageBuf, cacheBuf, {offsetof(DiffuseCacheTestSlice, keys), 0, sizeof(DiffuseCacheTestSlice::keys)})
                .CopyBuffer(stageBuf, cacheBuf,
                            {offsetof(DiffuseCacheTestSlice, values), kValuesOffset, sizeof(DiffuseCacheTestSlice::values)})
                .CopyBuffer(stageBuf, cacheBuf,
                            {offsetof(DiffuseCacheTestSlice, meta), kMetaOffset, sizeof(DiffuseCacheTestSlice::meta)});
        }
        else
        {
            for (uint32_t s = 0u; s < steps; ++s)
            {
                RDGComputePassDesc pass;
                pass.SetShaderProgramName("DiffuseCacheResolveSP");
                pass.BindStorageBuffer("DiffuseCache", cacheBuf);
                pass.BindStorageBuffer("DiffuseUpdates", updateBuf);
                const ResolveConstants pc{s == 0u ? lightingChanged : 0u, epoch, startFramesSince + s};
                graph.AddComputePass(std::move(pass)).RecordPassCommands([pc](RDGPassCmdEncoder& encoder) {
                    encoder.SetPushConstants(pc);
                    encoder.Dispatch(ZEN_GI_CACHE_SLOTS / ZEN_GI_CACHE_RESOLVE_SIZE, 1u, 1u);
                });
            }
        }
        graph.AddTransferPass("ReadCacheTest")
            .CopyBuffer(cacheBuf, readBuf, {0, offsetof(DiffuseCacheTestSlice, keys), sizeof(DiffuseCacheTestSlice::keys)})
            .CopyBuffer(cacheBuf, readBuf,
                        {kValuesOffset, offsetof(DiffuseCacheTestSlice, values), sizeof(DiffuseCacheTestSlice::values)})
            .CopyBuffer(cacheBuf, readBuf,
                        {kMetaOffset, offsetof(DiffuseCacheTestSlice, meta), sizeof(DiffuseCacheTestSlice::meta)});
        ok = graph.End() && device.ExecuteRenderGraph(graph);
        if (ok)
        {
            device.WaitForIdle();
        }
    }
    return ok;
}

TEST_P(RayQueryIntegrationTest, DiffuseCacheEpochsAndLightingResetPolicy)
{
    if (!SupportsHybridRayTracingPipeline(device->GetGPUInfo()) || !device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Hardware ray tracing pipeline unavailable on this device";
    }
    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    if (device->GetShaderProgramManager().RequestShaderProgram("RadianceCacheReadbackSP") == nullptr)
    {
        device->GetShaderProgramManager().StoreProgram(
            ZEN_NEW() ComputeFileSP(device, "RadianceCacheReadbackSP", "Tests/radiance_cache_readback.comp.spv"));
    }
    RendererServer&          server = *device->GetRendererServer();
    ForwardBlendSceneFixture fixture(*device);
    ASSERT_TRUE(fixture.Init(1, false, 2, true));
    ASSERT_TRUE(fixture.scene->SetSceneBounds(sg::AABB(Vec3(-2, -2, -5), Vec3(2, 2, 0))));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(0, false));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, false));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());

    SceneLight lamp;
    lamp.type         = SceneLightType::ePoint;
    lamp.position     = Vec3(0.0f, 0.25f, -1.5f);
    lamp.color        = Vec3(1.0f, 0.9f, 0.8f);
    lamp.intensity    = 10.0f;
    lamp.castsShadows = true;
    const LightId lid = fixture.scene->GetLights().Add(lamp);
    ASSERT_NE(lid, 0u);

    constexpr uint32_t side = 96u;
    rc::TextureFormat  format;
    format.width = format.height = side;
    format.depth                 = 1u;
    format.format                = DataFormat::eR8G8B8A8UNORM;
    RHITexture* color            = device->CreateTextureColorRT(format, {}, "CachePolicyColor");
    format.format                = DataFormat::eD32SFloat;
    RHITexture* depth            = device->CreateTextureDepthStencilRT(format, {}, "CachePolicyDepth");
    textures.push_back(color);
    textures.push_back(depth);
    ASSERT_NE(color, nullptr);
    ASSERT_NE(depth, nullptr);

    DeferredLightingRenderer& lighting = *server.RequestDeferredLightingRenderer();
    struct RestoreState
    {
        RendererServer&           server;
        DeferredLightingRenderer& lighting;
        GIRuntimeSettings         previous;
        bool                      previousTAA;
        ~RestoreState()
        {
            lighting.SetTemporalAAEnabled(previousTAA);
            server.SetRenderOption(RenderOption::eRayTracedGI);
            EXPECT_TRUE(server.ApplyGISettings(previous));
        }
    } restore{server, lighting, server.GetGISettings(), lighting.IsTemporalAAEnabled()};

    RDGMetricsOptions metrics;
    metrics.logging.enabled      = true;
    metrics.logging.sampleEvery  = 1;
    metrics.logging.minInterval  = std::chrono::milliseconds(0);
    metrics.maxNodeDetails       = kMaxPassListNodes;
    metrics.includeTransferNodes = true;
    device->GetRDGMetrics().Configure(metrics);

    GIRuntimeSettings settings = restore.previous;
    settings.optimal           = false;
    SetGITracing(settings.lighting, GITracing::RayTracingPipeline);
    SetGIShadows(settings.lighting, GIShadows::RayTraced);
    SetGIDenoiser(settings.lighting, GIDenoiser::Off);
    settings.lighting.perPixelSamples     = 1.0f;
    settings.lighting.diffuseCache        = true;
    settings.lighting.restirGI            = false;
    settings.lighting.specularOcclusion   = false;
    settings.lighting.environmentLighting = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    server.SetRenderOption(RenderOption::eRayTracedGI);
    lighting.SetTemporalAAEnabled(false);

    RenderView view{color, depth, side, side};
    view.historyId = 200u;

    // Frame 0 initializes cache; Frame 1 keeps it warm without resetting.
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    EXPECT_TRUE(HasRecordedPassName(*device, "LightOcclusionCells"));
    device->WaitForPreviousFrames();
    device->NextFrame();

    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    EXPECT_FALSE(HasRecordedPassName(*device, "LightOcclusionCells"));
    device->WaitForPreviousFrames();
    device->NextFrame();

    // Smooth micro-motion (0.05 mm) bumps lightingRevision without resetting the cache.
    lamp.position.x += 0.00005f;
    ASSERT_TRUE(fixture.scene->GetLights().Update(lid, lamp));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    // Even a motion small enough to keep irradiance history changes
    // the segments covered by the local light's shadow mask.
    EXPECT_TRUE(HasRecordedPassName(*device, "LightOcclusionCells"));
    EXPECT_GT(
        CountPassDependencies(*device, "LightOcclusionCells", "DiffuseCacheUpdate", RDGDependencyReason::eVersionProducer), 0u);
    device->WaitForPreviousFrames();
    device->NextFrame();

    // With specular off both update bindings alias the diffuse trace. The
    // current solve must feed shading without depending on a shade output.
    lamp.position.x += 0.3f;
    ASSERT_TRUE(fixture.scene->GetLights().Update(lid, lamp));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    EXPECT_GT(CountPassDependencies(*device, "PerPixelDiffuseTrace", "DiffuseCacheUpdate"), 0u);
    EXPECT_GT(
        CountPassDependencies(*device, "DiffuseCacheResolve", "PerPixelDiffuseShade", RDGDependencyReason::eVersionProducer),
        0u);
    device->WaitForPreviousFrames();
    device->NextFrame();

    // A uniform gain applies once on submission, even after a declined preview.
    lamp.intensity = 0.01f;
    ASSERT_TRUE(fixture.scene->GetLights().Update(lid, lamp));
    ASSERT_TRUE(server.PrecacheSceneView(view));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "DiffuseCacheRescale"));
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    device->WaitForPreviousFrames();
    device->NextFrame();

    // A simultaneous position change rules out reusing the old solution.
    lamp.intensity   = 10.0f;
    lamp.position.x += 0.1f;
    ASSERT_TRUE(fixture.scene->GetLights().Update(lid, lamp));
    ASSERT_TRUE(server.PrecacheSceneView(view));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    device->WaitForPreviousFrames();
    device->NextFrame();

    // Next static frame stays warm without another reset.
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "DiffuseCacheRescale"));
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    device->WaitForPreviousFrames();
    device->NextFrame();

    // A coincident environment rotation invalidates even subcell lamp motion.
    lamp.position.x += 0.00005f;
    ASSERT_TRUE(fixture.scene->GetLights().Update(lid, lamp));
    ASSERT_TRUE(fixture.scene->SetEnvironmentLighting(1.0f, 45.0f, true, false));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    device->WaitForPreviousFrames();
    device->NextFrame();

    // Direct DiffuseCacheResolveSP epoch-eviction, confidence drop & static-persistence contract check.
    constexpr uint32_t               cacheBytes  = ZEN_GI_CACHE_SLOTS * (2u * sizeof(uint32_t) + sizeof(glm::uvec4));
    constexpr uint32_t               updateBytes = RadianceCache::kUpdateBytes;
    RHIFlags<RHIBufferUsageFlagBits> storageRW;
    storageRW.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer,
                       RHIBufferUsageFlagBits::eTransferDstBuffer);
    RHIBuffer* cacheBuf  = Buffer(cacheBytes, storageRW, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* updateBuf = Buffer(updateBytes, storageRW, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* readBuf =
        Buffer(sizeof(DiffuseCacheTestSlice), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
               nullptr, RHIBufferAllocateType::eCPURead);
    RHIBuffer* stageBuf =
        Buffer(sizeof(DiffuseCacheTestSlice), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferSrcBuffer),
               nullptr, RHIBufferAllocateType::eCPUWrite);
    ASSERT_NE(cacheBuf, nullptr);
    ASSERT_NE(updateBuf, nullptr);
    ASSERT_NE(readBuf, nullptr);
    ASSERT_NE(stageBuf, nullptr);

    const uint32_t        packedTenRG  = glm::packHalf2x16(Vec2(10.0f, 10.0f));
    const uint32_t        packedCntFrm = glm::packHalf2x16(Vec2(16.0f, 32.0f));
    const glm::uvec4      seededValue  = {packedTenRG, packedTenRG, packedTenRG, packedCntFrm};
    DiffuseCacheTestSlice initialSlice{};
    for (uint32_t i = 0u; i < 3u; ++i)
    {
        initialSlice.keys[i]   = 101u + i;
        initialSlice.values[i] = seededValue;
        initialSlice.meta[i]   = (1u << 8u) | 0u;
    }
    initialSlice.values[1].w = glm::packHalf2x16(Vec2(-16.0f, -32.0f));
    void* mapped = stageBuf->Map();
    ASSERT_NE(mapped, nullptr);
    std::memcpy(mapped, &initialSlice, sizeof(initialSlice));
    stageBuf->Unmap();

    ASSERT_TRUE(DispatchDiffuseCacheResolveSteps(*device, cacheBuf, updateBuf, stageBuf, readBuf, 0u, 0u, 1u, 32u));
    // 5 idle resolves at epoch=2 (stale vs epoch=1): cells survive 5 idle frames with
    // early-termination confidence dropped to 0 immediately, then evict on the 6th.
    ASSERT_TRUE(DispatchDiffuseCacheResolveSteps(*device, cacheBuf, updateBuf, stageBuf, readBuf, 5u, 1u, 2u, 0u));
    HeapVector<DiffuseCacheTestSlice> out = ReadStaticBuffer<DiffuseCacheTestSlice>(readBuf);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].keys[0], 101u);
    EXPECT_EQ(out[0].meta[0] & 0xffu, 5u);
    EXPECT_EQ(out[0].values[0].x, 0u);
    EXPECT_EQ(out[0].values[0].y, 0u);
    EXPECT_EQ(out[0].values[0].z, 0u);
    EXPECT_FLOAT_EQ(glm::unpackHalf2x16(out[0].values[0].w).x, 0.0f);
    EXPECT_LE(glm::unpackHalf2x16(out[0].values[0].w).y, 5.01f);

    ASSERT_TRUE(DispatchDiffuseCacheResolveSteps(*device, cacheBuf, updateBuf, stageBuf, readBuf, 1u, 0u, 2u, 5u));
    out = ReadStaticBuffer<DiffuseCacheTestSlice>(readBuf);
    EXPECT_EQ(out[0].keys[0], 0u);
    EXPECT_EQ(out[0].values[0].x, 0u);
    EXPECT_EQ(out[0].keys[2], 0u);

    // A small translation leaves the indirect epoch intact. An unvisited
    // slot may supply incident light but never its old outgoing estimate.
    ASSERT_TRUE(DispatchDiffuseCacheResolveSteps(*device, cacheBuf, updateBuf, stageBuf, readBuf, 0u, 0u, 1u, 32u));
    ASSERT_TRUE(DispatchDiffuseCacheResolveSteps(*device, cacheBuf, updateBuf, stageBuf, readBuf, 1u, 1u, 1u, 0u));
    out = ReadStaticBuffer<DiffuseCacheTestSlice>(readBuf);
    EXPECT_EQ(out[0].values[0].x, packedTenRG);
    EXPECT_LT(glm::unpackHalf2x16(out[0].values[0].w).x, 0.0f);
    const Vec2 mixedAfterMove = glm::unpackHalf2x16(out[0].values[1].w);
    EXPECT_LT(mixedAfterMove.x, 0.0f);
    EXPECT_GT(mixedAfterMove.y, 0.0f);
    EXPECT_EQ(out[0].values[1].x, packedTenRG);
    for (uint32_t i = 1u; i < ZEN_GI_CACHE_RESPONSIVE_FRAMES; ++i)
    {
        ASSERT_TRUE(DispatchDiffuseCacheResolveSteps(*device, cacheBuf, updateBuf, stageBuf, readBuf, 1u, 1u, 1u, 0u));
    }
    out = ReadStaticBuffer<DiffuseCacheTestSlice>(readBuf);
    EXPECT_EQ(out[0].keys[0], 0u);

    // Re-seed at epoch=1 and advance 31 idle static frames at epoch=1: still alive with
    // intact sample confidence; 32nd evicts key, value and metadata.
    ASSERT_TRUE(DispatchDiffuseCacheResolveSteps(*device, cacheBuf, updateBuf, stageBuf, readBuf, 0u, 0u, 1u, 32u));
    ASSERT_TRUE(DispatchDiffuseCacheResolveSteps(*device, cacheBuf, updateBuf, stageBuf, readBuf, 31u, 0u, 1u, 32u));
    out = ReadStaticBuffer<DiffuseCacheTestSlice>(readBuf);
    EXPECT_EQ(out[0].keys[0], 101u);
    EXPECT_EQ(out[0].meta[0] & 0xffu, 31u);
    EXPECT_FLOAT_EQ(glm::unpackHalf2x16(out[0].values[0].w).x, 16.0f);

    ASSERT_TRUE(DispatchDiffuseCacheResolveSteps(*device, cacheBuf, updateBuf, stageBuf, readBuf, 1u, 0u, 1u, 32u));
    out = ReadStaticBuffer<DiffuseCacheTestSlice>(readBuf);
    EXPECT_EQ(out[0].keys[0], 0u);
    EXPECT_EQ(out[0].values[0].x, 0u);
    EXPECT_EQ(out[0].meta[0], 0u);

    // Verify both FP32 atomicAdd and CAS fallback production SPIR-V variants compile/load cleanly under Vulkan validation.
    ComputeFileSP casVariant(device, "DiffuseCacheUpdateCasParityCheckSP",
                             "GI/RadianceCache/HashGrid/hash_grid_update.comp.spv");
    EXPECT_NE(casVariant.GetShader(), nullptr);
    if (device->GetGPUInfo().supportBufferFloat32AtomicAdd)
    {
        ComputeFileSP atomicVariant(device, "DiffuseCacheUpdateAtomicParityCheckSP",
                                    "GI/RadianceCache/HashGrid/hash_grid_update.comp.atomic.spv");
        EXPECT_NE(atomicVariant.GetShader(), nullptr);
    }
}

struct RadianceCacheSlotReadback
{
    uint32_t   key{0};
    uint32_t   meta{0};
    uint32_t   pad0{0};
    uint32_t   pad1{0};
    glm::uvec4 value{0};
};
static_assert(sizeof(RadianceCacheSlotReadback) == 32u);

bool SeedRadianceCacheSlot0(RenderDevice& device,
                            RHIBuffer*    cacheBuf,
                            RHIBuffer*    stageBuf,
                            uint32_t      key,
                            glm::uvec4    value,
                            uint32_t      meta)
{
    struct SeedPayload
    {
        uint32_t   key;
        uint32_t   pad[3];
        glm::uvec4 value;
        uint32_t   meta;
    };
    const SeedPayload payload{key, {}, value, meta};
    void*             mapped = stageBuf->Map();
    bool              ok     = mapped != nullptr;
    if (ok)
    {
        std::memcpy(mapped, &payload, sizeof(payload));
        stageBuf->Unmap();
        constexpr uint32_t kValuesOffset = ZEN_GI_CACHE_SLOTS * sizeof(uint32_t);
        constexpr uint32_t kMetaOffset   = kValuesOffset + ZEN_GI_CACHE_SLOTS * sizeof(glm::uvec4);
        RenderGraph&       graph         = *device.GetCurrentFrameRDG();
        ok                               = graph.Begin();
        if (ok)
        {
            graph.AddTransferPass("SeedRadianceCacheSlot0")
                .CopyBuffer(stageBuf, cacheBuf, {offsetof(SeedPayload, key), 0u, sizeof(uint32_t)})
                .CopyBuffer(stageBuf, cacheBuf, {offsetof(SeedPayload, value), kValuesOffset, sizeof(glm::uvec4)})
                .CopyBuffer(stageBuf, cacheBuf, {offsetof(SeedPayload, meta), kMetaOffset, sizeof(uint32_t)});
            ok = graph.End() && device.ExecuteRenderGraph(graph);
            if (ok)
            {
                device.WaitForIdle();
            }
        }
    }
    return ok;
}

bool ReadRadianceCacheSlot(RenderDevice&              device,
                           RHIBuffer*                 cacheBuf,
                           RHIBuffer*                 outBuf,
                           RHIBuffer*                 readBuf,
                           uint32_t                   slot,
                           RadianceCacheSlotReadback& result)
{
    RenderGraph& graph = *device.GetCurrentFrameRDG();
    bool         ok    = graph.Begin();
    if (ok)
    {
        RDGComputePassDesc pass;
        pass.SetShaderProgramName("RadianceCacheReadbackSP");
        pass.SetPassTag("RadianceCacheReadback");
        pass.BindStorageBuffer("DiffuseCache", cacheBuf);
        pass.BindStorageBuffer("ReadbackSlot", outBuf, RDGContentGuarantee::eFullWrite);
        graph.AddComputePass(std::move(pass)).RecordPassCommands([slot](RDGPassCmdEncoder& encoder) {
            encoder.SetPushConstants(slot);
            encoder.Dispatch(1u, 1u, 1u);
        });
        graph.AddTransferPass("CopyRadianceCacheSlot").CopyBuffer(outBuf, readBuf, {0u, 0u, sizeof(RadianceCacheSlotReadback)});
        ok = graph.End() && device.ExecuteRenderGraph(graph);
        if (ok)
        {
            device.WaitForIdle();
            const HeapVector<RadianceCacheSlotReadback> rows = ReadStaticBuffer<RadianceCacheSlotReadback>(readBuf);
            ok                                               = rows.size() == 1u;
            if (ok)
            {
                result = rows[0];
            }
        }
    }
    return ok;
}

bool ReadRadianceCacheSlot0(RenderDevice&              device,
                            RHIBuffer*                 cacheBuf,
                            RHIBuffer*                 outBuf,
                            RHIBuffer*                 readBuf,
                            RadianceCacheSlotReadback& result)
{
    return ReadRadianceCacheSlot(device, cacheBuf, outBuf, readBuf, 0u, result);
}

TEST_P(RayQueryIntegrationTest, RadianceCacheTransactionalLifetimeAndViews)
{
    if (!SupportsHybridRayTracingPipeline(device->GetGPUInfo()) || !device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Hardware ray tracing pipeline unavailable on this device";
    }
    if (device->GetShaderProgramManager().RequestShaderProgram("RadianceCacheReadbackSP") == nullptr)
    {
        device->GetShaderProgramManager().StoreProgram(
            ZEN_NEW() ComputeFileSP(device, "RadianceCacheReadbackSP", "Tests/radiance_cache_readback.comp.spv"));
    }

    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    RendererServer&          server = *device->GetRendererServer();
    ForwardBlendSceneFixture fixture(*device);
    ASSERT_TRUE(fixture.Init(1, false, 2, true));
    ASSERT_TRUE(fixture.scene->SetSceneBounds(sg::AABB(Vec3(-2, -2, -5), Vec3(2, 2, 0))));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(0, false));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, false));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());

    constexpr uint32_t side      = 96u;
    constexpr uint32_t smallSide = 64u;
    rc::TextureFormat  format;
    format.width = format.height = side;
    format.depth                 = 1u;
    format.format                = DataFormat::eR8G8B8A8UNORM;
    RHITexture* color            = device->CreateTextureColorRT(format, {}, "CacheTxColor");
    format.format                = DataFormat::eD32SFloat;
    RHITexture* depth            = device->CreateTextureDepthStencilRT(format, {}, "CacheTxDepth");
    format.width = format.height = smallSide;
    format.format                = DataFormat::eR8G8B8A8UNORM;
    RHITexture* smallColor       = device->CreateTextureColorRT(format, {}, "CacheTxSmallColor");
    format.format                = DataFormat::eD32SFloat;
    RHITexture* smallDepth       = device->CreateTextureDepthStencilRT(format, {}, "CacheTxSmallDepth");
    textures.push_back(color);
    textures.push_back(depth);
    textures.push_back(smallColor);
    textures.push_back(smallDepth);
    ASSERT_NE(color, nullptr);
    ASSERT_NE(depth, nullptr);
    ASSERT_NE(smallColor, nullptr);
    ASSERT_NE(smallDepth, nullptr);

    RHIFlags<RHIBufferUsageFlagBits> storageSrc;
    storageSrc.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer);
    RHIBuffer* stageBuf = Buffer(64u, RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferSrcBuffer), nullptr,
                                 RHIBufferAllocateType::eCPUWrite);
    RHIBuffer* outBuf   = Buffer(sizeof(RadianceCacheSlotReadback), storageSrc, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* readBuf =
        Buffer(sizeof(RadianceCacheSlotReadback), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
               nullptr, RHIBufferAllocateType::eCPURead);
    ASSERT_NE(stageBuf, nullptr);
    ASSERT_NE(outBuf, nullptr);
    ASSERT_NE(readBuf, nullptr);

    DeferredLightingRenderer& lighting = *server.RequestDeferredLightingRenderer();
    struct RestoreState
    {
        RendererServer&           server;
        DeferredLightingRenderer& lighting;
        GIRuntimeSettings         previous;
        bool                      previousTAA;
        ~RestoreState()
        {
            lighting.SetTemporalAAEnabled(previousTAA);
            server.SetRenderOption(RenderOption::eRayTracedGI);
            EXPECT_TRUE(server.ApplyGISettings(previous));
        }
    } restore{server, lighting, server.GetGISettings(), lighting.IsTemporalAAEnabled()};

    RDGMetricsOptions metrics;
    metrics.logging.enabled      = true;
    metrics.logging.sampleEvery  = 1;
    metrics.logging.minInterval  = std::chrono::milliseconds(0);
    metrics.maxNodeDetails       = kMaxPassListNodes;
    metrics.includeTransferNodes = true;
    device->GetRDGMetrics().Configure(metrics);

    GIRuntimeSettings settings = restore.previous;
    settings.optimal           = false;
    SetGITracing(settings.lighting, GITracing::RayTracingPipeline);
    SetGIShadows(settings.lighting, GIShadows::RayTraced);
    SetGIDenoiser(settings.lighting, GIDenoiser::Off);
    settings.lighting.perPixelSamples     = 1.0f;
    settings.lighting.diffuseCache        = true;
    settings.lighting.restirGI            = true;
    settings.lighting.restirHistory       = true;
    settings.lighting.specularOcclusion   = false;
    settings.lighting.environmentLighting = true;
    ASSERT_TRUE(fixture.scene->SetEnvironmentLighting(1.0f, 0.0f, true, false));
    ASSERT_TRUE(server.ApplyGISettings(settings));
    server.SetRenderOption(RenderOption::eRayTracedGI);
    lighting.SetTemporalAAEnabled(false);

    RenderView viewA{color, depth, side, side};
    viewA.historyId = 301u;
    RenderView smallViewA{smallColor, smallDepth, smallSide, smallSide};
    smallViewA.historyId = 301u;
    RenderView viewB{color, depth, side, side};
    viewB.historyId = 302u;
    RenderView viewC{color, depth, side, side};
    viewC.historyId = 303u;

    // Warm viewA (frame 0 initializes, frame 1 runs warm).
    for (uint32_t i = 0u; i < 2u; ++i)
    {
        ASSERT_EQ(server.DispatchRenderWorkloads(viewA), RenderFrameResult::eSubmitted);
        EXPECT_EQ(HasRecordedPassName(*device, "EnvironmentSourceOccluders"), i == 1u);
        if (i == 1u)
        {
            EXPECT_GT(CountPassDependencies(*device, "EnvironmentSourceOccluders", "EnvironmentSourceCenters"), 0u);
        }
        device->WaitForPreviousFrames();
        device->NextFrame();
    }
    HybridGIRenderer* hybridA = lighting.GetHybridGI();
    ASSERT_NE(hybridA, nullptr);
    RHIBuffer* const cacheBufA   = RadianceCacheTestAccess::CommittedCache(*hybridA);
    RHIBuffer* const updatesBufA = RadianceCacheTestAccess::CommittedUpdates(*hybridA);
    ASSERT_NE(cacheBufA, nullptr);
    ASSERT_NE(updatesBufA, nullptr);

    // Seed slot 0 with a synthetic key (never hashed by scene geometry) and known value + confidence.
    const uint32_t   seededKeyA   = 0x5a5a1234u;
    const glm::uvec4 seededValueA = {glm::packHalf2x16(Vec2(2.0f, 3.0f)), glm::packHalf2x16(Vec2(4.0f, 5.0f)),
                                     glm::packHalf2x16(Vec2(6.0f, 7.0f)), glm::packHalf2x16(Vec2(12.0f, 20.0f))};
    const uint32_t   seededMetaA  = (RadianceCacheTestAccess::CommittedEpoch(*hybridA) << 8u) | 0u;
    ASSERT_TRUE(SeedRadianceCacheSlot0(*device, cacheBufA, stageBuf, seededKeyA, seededValueA, seededMetaA));

    // 1. Decline a switch to None, return to HashGrid on the same view: GPU value & confidence survive.
    settings.lighting.diffuseCache = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_TRUE(server.PrecacheSceneView(viewA));
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybridA), cacheBufA);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedMode(*hybridA), RadianceCacheMode::eHashGrid);

    settings.lighting.diffuseCache = true;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_EQ(server.DispatchRenderWorkloads(viewA), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    EXPECT_FALSE(HasRecordedPassName(*device, "EnvironmentSourceOccluders"));
    device->WaitForPreviousFrames();
    device->NextFrame();
    RadianceCacheSlotReadback readback{};
    ASSERT_TRUE(ReadRadianceCacheSlot0(*device, cacheBufA, outBuf, readBuf, readback));
    EXPECT_EQ(readback.key, seededKeyA);
    EXPECT_EQ(readback.value, seededValueA);
    EXPECT_FLOAT_EQ(glm::unpackHalf2x16(readback.value.w).x, 12.0f);

    // 2. Decline a candidate storage replacement: committed buffers & GPU cell survive.
    RadianceCacheTestAccess::SetForceReplacement(*hybridA, true);
    ASSERT_TRUE(server.PrecacheSceneView(viewA));
    RadianceCacheTestAccess::SetForceReplacement(*hybridA, false);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybridA), cacheBufA);
    ASSERT_EQ(server.DispatchRenderWorkloads(viewA), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_TRUE(ReadRadianceCacheSlot0(*device, cacheBufA, outBuf, readBuf, readback));
    EXPECT_EQ(readback.key, seededKeyA);
    EXPECT_EQ(readback.value, seededValueA);

    // 3. Declined resize rolls back cleanly; submitted resize invalidates parent & clears table WITHOUT reallocating buffers.
    const Mat4       submittedCamera = RadianceCacheTestAccess::PreviousCamera(*hybridA);
    const uint32_t   phase           = hybridA->GetFrame();
    RHIBuffer* const previous        = RadianceCacheTestAccess::PreviousReservoir(*hybridA);
    RHIBuffer* const next            = RadianceCacheTestAccess::NextReservoir(*hybridA);
    ASSERT_NE(previous, nullptr);
    ASSERT_NE(next, nullptr);
    ASSERT_NE(previous, next);
    fixture.camera.SetFieldOfView(48.0f);
    fixture.camera.UpdateAspect(1.0f);
    ASSERT_TRUE(server.PrecacheSceneView(smallViewA));
    EXPECT_NE(RasterCamera(smallViewA, *fixture.scene).projViewMatrix, submittedCamera);
    EXPECT_EQ(RadianceCacheTestAccess::PreviousCamera(*hybridA), submittedCamera);
    EXPECT_EQ(hybridA->GetFrame(), phase);
    EXPECT_EQ(RadianceCacheTestAccess::PreviousReservoir(*hybridA), previous);
    EXPECT_EQ(RadianceCacheTestAccess::NextReservoir(*hybridA), next);
    fixture.camera.SetFieldOfView(60.0f);
    fixture.camera.UpdateAspect(1.0f);
    EXPECT_TRUE(hybridA->IsHistoryValid());
    EXPECT_EQ(hybridA->GetGIExtent(), glm::uvec2(side, side));
    ASSERT_EQ(server.DispatchRenderWorkloads(viewA), RenderFrameResult::eSubmitted);
    EXPECT_EQ(hybridA->GetFrame(), phase + 1u);
    EXPECT_EQ(RadianceCacheTestAccess::PreviousReservoir(*hybridA), next);
    EXPECT_EQ(RadianceCacheTestAccess::NextReservoir(*hybridA), previous);
    EXPECT_STREQ(hybridA->GetResetReason(), "none");
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_TRUE(ReadRadianceCacheSlot0(*device, cacheBufA, outBuf, readBuf, readback));
    EXPECT_EQ(readback.key, seededKeyA);
    EXPECT_EQ(readback.value, seededValueA);

    ASSERT_EQ(server.DispatchRenderWorkloads(smallViewA), RenderFrameResult::eSubmitted);
    EXPECT_STREQ(hybridA->GetResetReason(), "resize");
    EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybridA), cacheBufA);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedUpdates(*hybridA), updatesBufA);
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_TRUE(ReadRadianceCacheSlot0(*device, cacheBufA, outBuf, readBuf, readback));
    EXPECT_EQ(readback.key, 0u);

    // Grow directly from a submitted small view. The cached indirect groups must be rebuilt.
    ASSERT_EQ(server.DispatchRenderWorkloads(viewA), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "EnvironmentSourceSetup"));
    EXPECT_FALSE(HasRecordedPassName(*device, "EnvironmentSourceOccluders"));
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybridA), cacheBufA);
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_EQ(server.DispatchRenderWorkloads(smallViewA), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "EnvironmentSourceSetup"));
    device->WaitForPreviousFrames();
    device->NextFrame();

    // 4. Declined explicit reset stays pending until the submitted frame consumes it.
    ASSERT_TRUE(SeedRadianceCacheSlot0(*device, cacheBufA, stageBuf, seededKeyA, seededValueA, seededMetaA));
    RadianceCacheTestAccess::RequestReset(*hybridA);
    ASSERT_TRUE(server.PrecacheSceneView(smallViewA));
    ASSERT_TRUE(ReadRadianceCacheSlot0(*device, cacheBufA, outBuf, readBuf, readback));
    EXPECT_EQ(readback.key, seededKeyA);
    ASSERT_EQ(server.DispatchRenderWorkloads(smallViewA), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_TRUE(ReadRadianceCacheSlot0(*device, cacheBufA, outBuf, readBuf, readback));
    EXPECT_EQ(readback.key, 0u);

    // 5. Two independent views: disabling viewB does not disturb viewA's committed GPU cell.
    ASSERT_TRUE(SeedRadianceCacheSlot0(*device, cacheBufA, stageBuf, seededKeyA, seededValueA, seededMetaA));
    for (uint32_t i = 0u; i < 2u; ++i)
    {
        ASSERT_EQ(server.DispatchRenderWorkloads(viewB), RenderFrameResult::eSubmitted);
        device->WaitForPreviousFrames();
        device->NextFrame();
    }
    HybridGIRenderer* hybridB = lighting.GetHybridGI();
    ASSERT_NE(hybridB, nullptr);
    ASSERT_NE(hybridB, hybridA);
    RHIBuffer* const cacheBufB = RadianceCacheTestAccess::CommittedCache(*hybridB);
    ASSERT_NE(cacheBufB, nullptr);
    ASSERT_NE(cacheBufB, cacheBufA);

    settings.lighting.diffuseCache = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_EQ(server.DispatchRenderWorkloads(viewB), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    device->NextFrame();
    EXPECT_EQ(RadianceCacheTestAccess::CommittedMode(*hybridB), RadianceCacheMode::eNone);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybridB), nullptr);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedMode(*hybridA), RadianceCacheMode::eHashGrid);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybridA), cacheBufA);

    settings.lighting.diffuseCache = true;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_EQ(server.DispatchRenderWorkloads(smallViewA), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_TRUE(ReadRadianceCacheSlot0(*device, cacheBufA, outBuf, readBuf, readback));
    EXPECT_EQ(readback.key, seededKeyA);
    EXPECT_EQ(readback.value, seededValueA);

    // Re-enabling viewB starts cleared with ResetDiffuseCache.
    ASSERT_EQ(server.DispatchRenderWorkloads(viewB), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    device->WaitForPreviousFrames();
    device->NextFrame();

    // 6. Submitted off/on switch on viewA retires old pair and cold-starts on re-enable.
    settings.lighting.diffuseCache = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_EQ(server.DispatchRenderWorkloads(smallViewA), RenderFrameResult::eSubmitted);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedMode(*hybridA), RadianceCacheMode::eNone);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybridA), nullptr);
    device->WaitForPreviousFrames();
    device->NextFrame();

    settings.lighting.diffuseCache = true;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_EQ(server.DispatchRenderWorkloads(smallViewA), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    ASSERT_NE(RadianceCacheTestAccess::CommittedCache(*hybridA), nullptr);
    device->WaitForPreviousFrames();
    device->NextFrame();

    // Changing a caster keeps the source directions but invalidates their depths.
    // A declined build cannot publish the next set of depths.
    ASSERT_TRUE(fixture.scene->SetInstanceTransform(2, glm::translate(Mat4(1.0f), Vec3(0.1f, 0.0f, 0.0f))));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    ASSERT_EQ(server.DispatchRenderWorkloads(smallViewA), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "EnvironmentSourceSetup"));
    EXPECT_FALSE(HasRecordedPassName(*device, "EnvironmentSourceOccluders"));
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_TRUE(server.PrecacheSceneView(smallViewA));
    ASSERT_EQ(server.DispatchRenderWorkloads(smallViewA), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "EnvironmentSourceSetup"));
    EXPECT_FALSE(HasRecordedPassName(*device, "EnvironmentSourceOccluders"));
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_EQ(server.DispatchRenderWorkloads(smallViewA), RenderFrameResult::eSubmitted);
    EXPECT_GT(CountPassDependencies(*device, "EnvironmentSourceOccluders", "EnvironmentSourceCenters"), 0u);
    device->WaitForPreviousFrames();
    device->NextFrame();

    // 7. Teardown with work in flight: submit viewC and destroy immediately without WaitForPreviousFrames.
    ASSERT_EQ(server.DispatchRenderWorkloads(viewC), RenderFrameResult::eSubmitted);
    lighting.InvalidateScene();
    device->WaitForPreviousFrames();
    for (uint32_t i = 0u; i < 6u; ++i)
    {
        device->NextFrame();
        device->CollectCompletedResources();
    }
}

uint32_t CountNamedPassNodes(RenderDevice& device, NameID passName)
{
    uint32_t count = 0u;
    for (const RDGNodeMetrics& node : device.GetRDGMetrics().GetLastSnapshot().nodes)
    {
        if (node.name == passName)
        {
            ++count;
        }
    }
    return count;
}

uint32_t CountAllNamedPassDependencies(RenderDevice&       device,
                                       NameID              producerName,
                                       NameID              consumerName,
                                       RDGDependencyReason reason)
{
    HeapVector<RDG_ID> producers;
    HeapVector<RDG_ID> consumers;
    for (const RDGNodeMetrics& node : device.GetRDGMetrics().GetLastSnapshot().nodes)
    {
        if (node.name == producerName)
        {
            producers.push_back(node.id);
        }
        if (node.name == consumerName)
        {
            consumers.push_back(node.id);
        }
    }
    uint32_t matched = 0u;
    for (const RDGDependency& edge : device.GetCurrentFrameRDG()->GetDependencies())
    {
        if (edge.reason != reason)
        {
            continue;
        }
        const bool isProducer = std::find(producers.begin(), producers.end(), edge.source) != producers.end();
        const bool isConsumer = std::find(consumers.begin(), consumers.end(), edge.destination) != consumers.end();
        if (isProducer && isConsumer)
        {
            ++matched;
        }
    }
    return matched;
}

TEST_P(RayQueryIntegrationTest, RadianceCacheModuleGraphContractsAndModes)
{
    if (!SupportsHybridRayTracingPipeline(device->GetGPUInfo()) || !device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Hardware ray tracing pipeline unavailable on this device";
    }
    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    if (device->GetShaderProgramManager().RequestShaderProgram("RadianceCacheReadbackSP") == nullptr)
    {
        device->GetShaderProgramManager().StoreProgram(
            ZEN_NEW() ComputeFileSP(device, "RadianceCacheReadbackSP", "Tests/radiance_cache_readback.comp.spv"));
    }
    RendererServer&          server = *device->GetRendererServer();
    ForwardBlendSceneFixture fixture(*device);
    ASSERT_TRUE(fixture.Init(1, false, 2, true, true));
    ASSERT_TRUE(fixture.scene->SetSceneBounds(sg::AABB(Vec3(-2, -2, -5), Vec3(2, 2, 0))));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(0, false));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, false));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    ASSERT_EQ(fixture.scene->GetRayTransmissionMode(), RayTransmissionMode::Binary);

    SceneLight lamp;
    lamp.type         = SceneLightType::ePoint;
    lamp.position     = Vec3(0.0f, 0.25f, -1.5f);
    lamp.intensity    = 1.0f;
    const LightId lid = fixture.scene->GetLights().Add(lamp);
    ASSERT_NE(lid, 0u);

    // Odd extent 95x95 exercises partial 8x8 workgroups, partial 32x32 update stride blocks,
    // partial reflection strips and partial reduced-rate receiver grids (0.5 and 0.25).
    constexpr uint32_t oddSide = 95u;
    rc::TextureFormat  format;
    format.width = format.height = oddSide;
    format.depth                 = 1u;
    format.format                = DataFormat::eR8G8B8A8UNORM;
    RHITexture* color            = device->CreateTextureColorRT(format, {}, "CacheModColor");
    format.format                = DataFormat::eD32SFloat;
    RHITexture* depth            = device->CreateTextureDepthStencilRT(format, {}, "CacheModDepth");
    textures.push_back(color);
    textures.push_back(depth);
    ASSERT_NE(color, nullptr);
    ASSERT_NE(depth, nullptr);

    DeferredLightingRenderer& lighting = *server.RequestDeferredLightingRenderer();
    struct RestoreState
    {
        RendererServer&           server;
        DeferredLightingRenderer& lighting;
        GIRuntimeSettings         previous;
        bool                      previousTAA;
        ~RestoreState()
        {
            lighting.SetTemporalAAEnabled(previousTAA);
            server.SetRenderOption(RenderOption::eRayTracedGI);
            EXPECT_TRUE(server.ApplyGISettings(previous));
        }
    } restore{server, lighting, server.GetGISettings(), lighting.IsTemporalAAEnabled()};

    RDGMetricsOptions metrics;
    metrics.logging.enabled      = true;
    metrics.logging.sampleEvery  = 1;
    metrics.logging.minInterval  = std::chrono::milliseconds(0);
    metrics.maxNodeDetails       = kMaxPassListNodes;
    metrics.includeTransferNodes = true;
    device->GetRDGMetrics().Configure(metrics);

    server.SetRenderOption(RenderOption::eRayTracedGI);
    lighting.SetTemporalAAEnabled(false);

    GIRuntimeSettings settings = restore.previous;
    settings.optimal           = false;
    SetGITracing(settings.lighting, GITracing::RayTracingPipeline);
    SetGIShadows(settings.lighting, GIShadows::RayTraced);
    SetGIDenoiser(settings.lighting, GIDenoiser::Off);
    settings.lighting.perPixelSamples     = 1.0f;
    settings.lighting.diffuseCache        = true;
    settings.lighting.restirGI            = false;
    settings.lighting.specularOcclusion   = true;
    settings.lighting.environmentLighting = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));

    RenderView view{color, depth, oddSide, oddSide};
    view.historyId = 401u;

    // 1. Cold start with inline specular: verify ResetDiffuseCache -> readers, trace -> update,
    // update -> resolve, and all shade readers -> resolve WAR edges.
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    EXPECT_TRUE(HasRecordedPassName(*device, "DiffuseCacheUpdate"));
    EXPECT_TRUE(HasRecordedPassName(*device, "DiffuseCacheResolve"));
    EXPECT_FALSE(HasRecordedPassName(*device, "PerPixelSpecularLast"));
    const ShaderProgram* groupedUpdate =
        device->GetShaderProgramManager().RequestShaderProgram("DiffuseCacheUpdateBinarySPGrouped");
    ASSERT_NE(groupedUpdate, nullptr);
    const uint64_t pipelineHitsBefore = device->GetRDGContext().GetPipelineCacheMetrics().hits;
    EXPECT_NE(device->GetRDGContext().GetOrCreateComputePipeline(groupedUpdate->GetShader()), nullptr);
    EXPECT_EQ(device->GetRDGContext().GetPipelineCacheMetrics().hits, pipelineHitsBefore + 1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "ResetDiffuseCache", "PerPixelSpecularShade",
                                            RDGDependencyReason::eVersionProducer),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "ResetDiffuseCache", "PerPixelDiffuseShade",
                                            RDGDependencyReason::eVersionProducer),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "ResetDiffuseCache", "DiffuseCacheUpdate",
                                            RDGDependencyReason::eVersionProducer),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelDiffuseTrace", "DiffuseCacheUpdate",
                                            RDGDependencyReason::eVersionProducer),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelSpecularTrace", "DiffuseCacheUpdate",
                                            RDGDependencyReason::eVersionProducer),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheUpdate", "DiffuseCacheResolve",
                                            RDGDependencyReason::eWriteAfterWrite),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheUpdate", "DiffuseCacheResolve",
                                            RDGDependencyReason::eWriteAfterRead),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelDiffuseShade", "DiffuseCacheResolve",
                                            RDGDependencyReason::eWriteAfterRead),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelSpecularShade", "DiffuseCacheResolve",
                                            RDGDependencyReason::eWriteAfterRead),
              1u);
    HybridGIRenderer* hybrid = lighting.GetHybridGI();
    ASSERT_NE(hybrid, nullptr);
    const RadianceCacheStats coldStats = hybrid->GetRadianceCacheStats();
    EXPECT_TRUE(coldStats.active);
    EXPECT_EQ(coldStats.mode, RadianceCacheMode::eHashGrid);
    EXPECT_EQ(coldStats.lastResetReason, RadianceCacheResetReason::eInitial);
    EXPECT_EQ(coldStats.logicalBytes, uint64_t(RadianceCache::kCacheBytes) + uint64_t(RadianceCache::kUpdateBytes));
    EXPECT_GE(coldStats.allocatedBytes, coldStats.logicalBytes);
    EXPECT_EQ(coldStats.transientBytes, 0u);
    EXPECT_EQ(coldStats.peakReplacementBytes, 0u);
    RHIBuffer* const stableCache   = RadianceCacheTestAccess::CommittedCache(*hybrid);
    RHIBuffer* const stableUpdates = RadianceCacheTestAccess::CommittedUpdates(*hybrid);
    device->WaitForPreviousFrames();
    device->NextFrame();

    // 2. Steady-state warm frame: no ResetDiffuseCache, preserved WAR/RAW edges, zero allocation growth.
    const RHIGPUMemoryStats::CategoryStats memBeforeWarm =
        device->GetGPUMemoryStats().GetCategory(RHIGPUMemoryCategory::eGIHistory);
    const uint64_t liveBeforeWarm = memBeforeWarm.deviceLocalAllocationBytes - memBeforeWarm.retiringDeviceLocalBytes;
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    EXPECT_TRUE(HasRecordedPassName(*device, "DiffuseCacheUpdate"));
    EXPECT_TRUE(HasRecordedPassName(*device, "DiffuseCacheResolve"));
    EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelDiffuseTrace", "DiffuseCacheUpdate",
                                            RDGDependencyReason::eVersionProducer),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheUpdate", "DiffuseCacheResolve",
                                            RDGDependencyReason::eWriteAfterWrite),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheUpdate", "DiffuseCacheResolve",
                                            RDGDependencyReason::eWriteAfterRead),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelDiffuseShade", "DiffuseCacheResolve",
                                            RDGDependencyReason::eWriteAfterRead),
              1u);
    EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelSpecularShade", "DiffuseCacheResolve",
                                            RDGDependencyReason::eWriteAfterRead),
              1u);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybrid), stableCache);
    EXPECT_EQ(RadianceCacheTestAccess::CommittedUpdates(*hybrid), stableUpdates);
    const RHIGPUMemoryStats::CategoryStats memAfterWarm =
        device->GetGPUMemoryStats().GetCategory(RHIGPUMemoryCategory::eGIHistory);
    EXPECT_EQ(memAfterWarm.deviceLocalAllocationBytes - memAfterWarm.retiringDeviceLocalBytes, liveBeforeWarm);
    device->WaitForPreviousFrames();
    device->NextFrame();

    // 3. Queued binary specular (REBLUR on): EVERY PerPixelSpecularShade and PerPixelSpecularLast strip
    // must precede DiffuseCacheResolve via WAR, and DiffuseCacheResolve must NOT block REBLURPrepare.
#if ZEN_ENABLE_REBLUR
    if (device->GetGPUInfo().supportStorageImageWithoutFormat)
    {
        SetGIDenoiser(settings.lighting, GIDenoiser::Reblur);
        ASSERT_TRUE(server.ApplyGISettings(settings));
        ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
        const uint32_t firstStrips = CountNamedPassNodes(*device, "PerPixelSpecularShade");
        const uint32_t lastStrips  = CountNamedPassNodes(*device, "PerPixelSpecularLast");
        ASSERT_GT(firstStrips, 0u);
        ASSERT_EQ(firstStrips, lastStrips);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelSpecularShade", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterRead),
                  firstStrips);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelSpecularLast", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterRead),
                  lastStrips);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelDiffuseShade", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterRead),
                  1u);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheUpdate", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterWrite),
                  1u);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheUpdate", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterRead),
                  1u);
        EXPECT_EQ(CountAllNamedPassDependencies(*device, "DiffuseCacheResolve", "REBLURPrepare",
                                                RDGDependencyReason::eVersionProducer),
                  0u);
        EXPECT_EQ(CountAllNamedPassDependencies(*device, "DiffuseCacheResolve", "REBLURPrepare",
                                                RDGDependencyReason::eWriteAfterRead),
                  0u);
        EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybrid), stableCache);
        device->WaitForPreviousFrames();
        device->NextFrame();

        // A new lighting epoch reverses the cache dependency for every strip.
        lamp.position.x += 0.3f;
        ASSERT_TRUE(fixture.scene->GetLights().Update(lid, lamp));
        ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
        EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
        EXPECT_EQ(CountNamedPassNodes(*device, "DiffuseCacheUpdate"), 1u);
        EXPECT_EQ(CountNamedPassNodes(*device, "DiffuseCacheResolve"), 1u);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelSpecularTrace", "DiffuseCacheUpdate",
                                                RDGDependencyReason::eVersionProducer),
                  1u);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheResolve", "PerPixelSpecularShade",
                                                RDGDependencyReason::eVersionProducer),
                  firstStrips);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheResolve", "PerPixelSpecularLast",
                                                RDGDependencyReason::eVersionProducer),
                  lastStrips);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheResolve", "PerPixelDiffuseShade",
                                                RDGDependencyReason::eVersionProducer),
                  1u);
        device->WaitForPreviousFrames();
        device->NextFrame();
    }
#endif

    // 4. Reduced-rate grids (0.5 and 0.25) on odd 95x95 partial edges reuse table without reallocation.
    SetGIDenoiser(settings.lighting, GIDenoiser::Off);
    for (const float rate : {0.5f, 0.25f})
    {
        settings.lighting.perPixelSamples = rate;
        ASSERT_TRUE(server.ApplyGISettings(settings));
        ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
        EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
        EXPECT_TRUE(HasRecordedPassName(*device, "PerPixelReconstruct"));
        EXPECT_TRUE(HasRecordedPassName(*device, "DiffuseCacheUpdate"));
        EXPECT_TRUE(HasRecordedPassName(*device, "DiffuseCacheResolve"));
        EXPECT_EQ(RadianceCacheTestAccess::CommittedCache(*hybrid), stableCache);
        device->WaitForPreviousFrames();
        device->NextFrame();

        ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
        EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
        EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheUpdate", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterWrite),
                  1u);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "DiffuseCacheUpdate", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterRead),
                  1u);
        EXPECT_GE(CountAllNamedPassDependencies(*device, "PerPixelDiffuseShade", "DiffuseCacheResolve",
                                                RDGDependencyReason::eWriteAfterRead),
                  1u);
        device->WaitForPreviousFrames();
        device->NextFrame();
    }

    // 5. No-cache mode (both inline and queued specular): zero cache passes and zero cache bytes.
    settings.lighting.perPixelSamples = 1.0f;
    settings.lighting.diffuseCache    = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    EXPECT_FALSE(HasRecordedPassName(*device, "DiffuseCacheUpdate"));
    EXPECT_FALSE(HasRecordedPassName(*device, "DiffuseCacheResolve"));
    EXPECT_TRUE(HasRecordedPassName(*device, "PerPixelDiffuseShade"));
    EXPECT_TRUE(HasRecordedPassName(*device, "PerPixelSpecularShade"));
    const RadianceCacheStats offStats = hybrid->GetRadianceCacheStats();
    EXPECT_FALSE(offStats.active);
    EXPECT_EQ(offStats.mode, RadianceCacheMode::eNone);
    EXPECT_EQ(offStats.logicalBytes, 0u);
    EXPECT_EQ(offStats.allocatedBytes, 0u);
    device->WaitForPreviousFrames();
    device->NextFrame();

#if ZEN_ENABLE_REBLUR
    if (device->GetGPUInfo().supportStorageImageWithoutFormat)
    {
        SetGIDenoiser(settings.lighting, GIDenoiser::Reblur);
        ASSERT_TRUE(server.ApplyGISettings(settings));
        ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
        EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
        EXPECT_FALSE(HasRecordedPassName(*device, "DiffuseCacheUpdate"));
        EXPECT_FALSE(HasRecordedPassName(*device, "DiffuseCacheResolve"));
        EXPECT_TRUE(HasRecordedPassName(*device, "PerPixelSpecularLast"));
        device->WaitForPreviousFrames();
        device->NextFrame();
    }
#endif
}

struct HashGridDepositWorkItem
{
    uint32_t key{0u};
    uint32_t pad0{0u};
    uint32_t pad1{0u};
    uint32_t pad2{0u};
    Vec4     indirect{0.0f};
    Vec4     outgoing{0.0f};
};
static_assert(sizeof(HashGridDepositWorkItem) == 48u);

constexpr uint32_t kHashGridParityBuckets = 7u;
constexpr uint32_t kHashGridParitySlots   = kHashGridParityBuckets * 16u;

struct HashGridParitySnapshot
{
    uint32_t   keys[kHashGridParitySlots]{};
    glm::uvec4 values[kHashGridParitySlots]{};
    uint32_t   meta[kHashGridParitySlots]{};
    uint32_t   tags[kHashGridParitySlots]{};
    uint32_t   records[kHashGridParitySlots]{};
    glm::uvec2 counts[kHashGridParitySlots]{};
    uint32_t   sums[ZEN_GI_CACHE_SUM_CHANNELS * kHashGridParitySlots]{};
};

// The readback covers the first buckets and the first block of deposit records.
// Resolving must make both available for new keys on the very next frame.
void ExpectClearedHashGridRecords(const HashGridParitySnapshot& snapshot)
{
    for (uint32_t s = 0u; s < kHashGridParitySlots; ++s)
    {
        if (glm::unpackHalf2x16(snapshot.values[s].w).y >= 0.0f)
        {
            EXPECT_EQ(snapshot.tags[s], 0u) << "lingering tag at slot " << s;
        }
        EXPECT_EQ(snapshot.records[s], 0u) << "lingering record at slot " << s;
        EXPECT_EQ(snapshot.counts[s], glm::uvec2(0u)) << "lingering counts in record " << s;
        for (uint32_t c = 0u; c < ZEN_GI_CACHE_SUM_CHANNELS; ++c)
        {
            EXPECT_EQ(snapshot.sums[ZEN_GI_CACHE_SUM_CHANNELS * s + c], 0u) << "lingering sum in record " << s << " ch " << c;
        }
    }
}

uint32_t MakeHashGridBucketKey(uint32_t bucket, uint32_t tag)
{
    return (tag << 20u) | ((bucket & 0xffffu) << 4u) | (tag & 0xfu);
}

void UnpackHashGridSlot(const glm::uvec4& val, Vec3& indirect, Vec3& outgoing, float& samples, float& updates)
{
    const Vec2 indRG    = glm::unpackHalf2x16(val.x);
    const Vec2 indBOutR = glm::unpackHalf2x16(val.y);
    const Vec2 outGB    = glm::unpackHalf2x16(val.z);
    const Vec2 cntFrm   = glm::unpackHalf2x16(val.w);
    indirect            = Vec3(indRG.x, indRG.y, indBOutR.x);
    outgoing            = Vec3(indBOutR.y, outGB.x, outGB.y);
    samples             = cntFrm.x;
    updates             = cntFrm.y;
}

bool RunHashGridDepositAndResolveStep(RenderDevice&                              device,
                                      NameID                                     depositProgram,
                                      RHIBuffer*                                 cacheBuf,
                                      RHIBuffer*                                 updateBuf,
                                      RHIBuffer*                                 workStageBuf,
                                      RHIBuffer*                                 workGpuBuf,
                                      RHIBuffer*                                 readBuf,
                                      const HeapVector<HashGridDepositWorkItem>& items,
                                      bool                                       clearTables,
                                      uint32_t                                   resolveSteps,
                                      uint32_t                                   lightingChanged,
                                      uint32_t                                   epoch,
                                      uint32_t                                   startAge,
                                      HashGridParitySnapshot&                    snapshot)
{
    struct ResolveConstants
    {
        uint32_t lightingChanged;
        uint32_t lightingEpoch;
        uint32_t framesSinceChange;
    };
    const uint32_t itemCount = static_cast<uint32_t>(items.size());
    bool           ok        = true;
    if (itemCount > 0u)
    {
        void* mapped = workStageBuf->Map();
        ok           = mapped != nullptr;
        if (ok)
        {
            std::memcpy(mapped, items.data(), size_t(itemCount) * sizeof(HashGridDepositWorkItem));
            workStageBuf->Unmap();
        }
    }
    if (ok)
    {
        constexpr uint32_t kValuesOffset = ZEN_GI_CACHE_SLOTS * sizeof(uint32_t);
        constexpr uint32_t kMetaOffset   = kValuesOffset + ZEN_GI_CACHE_SLOTS * sizeof(glm::uvec4);
        constexpr uint32_t kRecordsOffset = ZEN_GI_CACHE_SLOTS * sizeof(uint32_t);
        constexpr uint32_t kCountsOffset  = 2u * kRecordsOffset;
        constexpr uint32_t kSumsOffset    = kCountsOffset + ZEN_GI_CACHE_DEPOSITS * sizeof(glm::uvec2);
        RenderGraph&       graph         = *device.GetCurrentFrameRDG();
        ok                               = graph.Begin();
        if (ok)
        {
            if (clearTables)
            {
                graph.AddTransferPass("ClearParityCache")
                    .ClearBuffer(cacheBuf, 0u, cacheBuf->GetRequiredSize())
                    .ClearBuffer(updateBuf, 0u, updateBuf->GetRequiredSize());
            }
            if (itemCount > 0u)
            {
                const uint32_t copyBytes = itemCount * sizeof(HashGridDepositWorkItem);
                graph.AddTransferPass("UploadParityWork").CopyBuffer(workStageBuf, workGpuBuf, {0u, 0u, copyBytes});
                RDGComputePassDesc deposit;
                deposit.SetShaderProgramName(depositProgram);
                deposit.SetPassTag("ParityDeposit");
                deposit.BindStorageBuffer("DiffuseCache", cacheBuf);
                deposit.BindStorageBuffer("DiffuseUpdates", updateBuf);
                deposit.BindStorageBuffer("DepositWorkItems", workGpuBuf);
                const uint32_t groups = (itemCount + 63u) / 64u;
                graph.AddComputePass(std::move(deposit)).RecordPassCommands([itemCount, groups](RDGPassCmdEncoder& encoder) {
                    encoder.SetPushConstants(itemCount);
                    encoder.Dispatch(groups, 1u, 1u);
                });
            }
            for (uint32_t step = 0u; step < resolveSteps; ++step)
            {
                RDGComputePassDesc resolve;
                resolve.SetShaderProgramName("DiffuseCacheResolveSP");
                resolve.SetPassTag("ParityResolve");
                resolve.BindStorageBuffer("DiffuseCache", cacheBuf);
                resolve.BindStorageBuffer("DiffuseUpdates", updateBuf);
                const ResolveConstants pc{step == 0u ? lightingChanged : 0u, epoch, startAge + step};
                graph.AddComputePass(std::move(resolve)).RecordPassCommands([pc](RDGPassCmdEncoder& encoder) {
                    encoder.SetPushConstants(pc);
                    encoder.Dispatch(ZEN_GI_CACHE_SLOTS / ZEN_GI_CACHE_RESOLVE_SIZE, 1u, 1u);
                });
            }
            graph.AddTransferPass("ReadParitySnapshot")
                .CopyBuffer(cacheBuf, readBuf,
                            {0u, offsetof(HashGridParitySnapshot, keys), sizeof(HashGridParitySnapshot::keys)})
                .CopyBuffer(cacheBuf, readBuf,
                            {kValuesOffset, offsetof(HashGridParitySnapshot, values), sizeof(HashGridParitySnapshot::values)})
                .CopyBuffer(cacheBuf, readBuf,
                            {kMetaOffset, offsetof(HashGridParitySnapshot, meta), sizeof(HashGridParitySnapshot::meta)})
                .CopyBuffer(updateBuf, readBuf,
                            {0u, offsetof(HashGridParitySnapshot, tags), sizeof(HashGridParitySnapshot::tags)})
                .CopyBuffer(
                    updateBuf, readBuf,
                    {kRecordsOffset, offsetof(HashGridParitySnapshot, records), sizeof(HashGridParitySnapshot::records)})
                .CopyBuffer(updateBuf, readBuf,
                            {kCountsOffset, offsetof(HashGridParitySnapshot, counts), sizeof(HashGridParitySnapshot::counts)})
                .CopyBuffer(updateBuf, readBuf,
                            {kSumsOffset, offsetof(HashGridParitySnapshot, sums), sizeof(HashGridParitySnapshot::sums)})
                .NeverCull();
            ok = graph.End() && device.ExecuteRenderGraph(graph);
            if (ok)
            {
                device.WaitForIdle();
                const HeapVector<HashGridParitySnapshot> rows = ReadStaticBuffer<HashGridParitySnapshot>(readBuf);
                ok                                            = rows.size() == 1u;
                if (ok)
                {
                    snapshot = rows[0];
                }
            }
        }
    }
    return ok;
}

TEST_P(RayQueryIntegrationTest, RadianceCacheCasAndAtomicExecutionParity)
{
    if (!SupportsHybridRayTracingPipeline(device->GetGPUInfo()))
    {
        GTEST_SKIP() << "Hardware ray tracing pipeline unavailable on this device";
    }
    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    ShaderProgramManager& programs = device->GetShaderProgramManager();
    if (programs.RequestShaderProgram("RadianceCacheDepositCasTestSP") == nullptr)
    {
        programs.StoreProgram(
            ZEN_NEW() ComputeFileSP(device, "RadianceCacheDepositCasTestSP", "Tests/radiance_cache_deposit_test.comp.spv"));
    }
    const bool hasNativeAtomic = device->GetGPUInfo().supportBufferFloat32AtomicAdd;
    if (hasNativeAtomic && programs.RequestShaderProgram("RadianceCacheDepositAtomicTestSP") == nullptr)
    {
        programs.StoreProgram(ZEN_NEW() ComputeFileSP(device, "RadianceCacheDepositAtomicTestSP",
                                                      "Tests/radiance_cache_deposit_test.comp.atomic.spv"));
    }

    constexpr uint32_t               kMaxItems   = 3u * 65536u + 1024u;
    static_assert(kMaxItems <= ZEN_GI_CACHE_DEPOSITS);
    constexpr uint32_t               cacheBytes  = RadianceCache::kCacheBytes;
    constexpr uint32_t               updateBytes = RadianceCache::kUpdateBytes;
    RHIFlags<RHIBufferUsageFlagBits> storageRW;
    storageRW.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer,
                       RHIBufferUsageFlagBits::eTransferDstBuffer);
    RHIBuffer* cacheBuf  = Buffer(cacheBytes, storageRW, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* updateBuf = Buffer(updateBytes, storageRW, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* workGpuBuf =
        Buffer(kMaxItems * sizeof(HashGridDepositWorkItem), storageRW, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* workStageBuf = Buffer(kMaxItems * sizeof(HashGridDepositWorkItem),
                                     RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferSrcBuffer), nullptr,
                                     RHIBufferAllocateType::eCPUWrite);
    RHIBuffer* readBuf =
        Buffer(sizeof(HashGridParitySnapshot), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
               nullptr, RHIBufferAllocateType::eCPURead);
    ASSERT_NE(cacheBuf, nullptr);
    ASSERT_NE(updateBuf, nullptr);
    ASSERT_NE(workGpuBuf, nullptr);
    ASSERT_NE(workStageBuf, nullptr);
    ASSERT_NE(readBuf, nullptr);

    // Build deterministic Frame 0 workload exercising buckets 0..6 simultaneously.
    HeapVector<HashGridDepositWorkItem> frame0;
    Vec3                                b0IndSum(0.0f);
    Vec3                                b0OutSum(0.0f);
    // Bucket 0: 256 concurrent deposits to the same key across 4 workgroups.
    for (uint32_t i = 0u; i < 256u; ++i)
    {
        const Vec3 ind(0.1f + 0.01f * float(i % 17u), 0.25f + 0.005f * float(i % 13u), 0.5f + 0.0025f * float(i % 11u));
        const Vec3 out(1.5f + 0.02f * float(i % 19u), 0.75f + 0.01f * float(i % 7u), 0.125f + 0.005f * float(i % 23u));
        b0IndSum += ind;
        b0OutSum += out;
        frame0.push_back({MakeHashGridBucketKey(0u, 1u), 0u, 0u, 0u, Vec4(ind, 0.0f), Vec4(out, 0.0f)});
    }
    const Vec3 b0IndMean = b0IndSum / 256.0f;
    const Vec3 b0OutMean = b0OutSum / 256.0f;

    // Bucket 1: 8 distinct keys x 16 threads each (interleaved).
    for (uint32_t rep = 0u; rep < 16u; ++rep)
    {
        for (uint32_t t = 1u; t <= 8u; ++t)
        {
            const Vec3 ind(0.5f * float(t), 0.25f * float(t), 0.125f * float(t));
            const Vec3 out(1.25f * float(t), 0.75f * float(t), 10.0f - float(t));
            frame0.push_back({MakeHashGridBucketKey(1u, t), 0u, 0u, 0u, Vec4(ind, 0.0f), Vec4(out, 0.0f)});
        }
    }

    // Bucket 2: 20 distinct keys racing for 16 ways x 8 threads each (interleaved).
    for (uint32_t rep = 0u; rep < 8u; ++rep)
    {
        for (uint32_t t = 1u; t <= 20u; ++t)
        {
            const Vec3 ind(0.25f * float(t), 0.5f * float(t), 0.75f * float(t));
            const Vec3 out(1.0f * float(t), 0.125f * float(t), 0.0625f * float(t));
            frame0.push_back({MakeHashGridBucketKey(2u, t), 0u, 0u, 0u, Vec4(ind, 0.0f), Vec4(out, 0.0f)});
        }
    }

    // Bucket 3: FP16 saturation (> 65504.0f).
    for (uint32_t i = 0u; i < 8u; ++i)
    {
        frame0.push_back({MakeHashGridBucketKey(3u, 1u), 0u, 0u, 0u, Vec4(100000.0f, 70000.0f, 65504.0f, 0.0f),
                          Vec4(200000.0f, 65505.0f, 12345.0f, 0.0f)});
    }

    // Bucket 4: valid zero (key 1, 16 diffuse), majority directional (key 2, 10 dir + 6 diff -> negative),
    // and minority directional (key 3, 2 dir + 14 diff also rejects outgoing).
    for (uint32_t i = 0u; i < 16u; ++i)
    {
        frame0.push_back({MakeHashGridBucketKey(4u, 1u), 0u, 0u, 0u, Vec4(0.0f), Vec4(0.0f)});
        frame0.push_back({MakeHashGridBucketKey(4u, 2u), i < 10u ? 1u : 0u, 0u, 0u, Vec4(0.5f, 1.0f, 1.5f, 0.0f),
                          Vec4(2.0f, 3.0f, 4.0f, 0.0f)});
        frame0.push_back({MakeHashGridBucketKey(4u, 3u), i < 2u ? 1u : 0u, 0u, 0u, Vec4(0.25f, 0.5f, 0.75f, 0.0f),
                          Vec4(1.0f, 1.5f, 2.0f, 0.0f)});
    }

    // Bucket 5: two keys (kPersist and kIdle) for multi-frame staging reuse, epoch change & expiry.
    const uint32_t kPersist = MakeHashGridBucketKey(5u, 1u);
    const uint32_t kIdle    = MakeHashGridBucketKey(5u, 2u);
    const uint32_t kReuse   = MakeHashGridBucketKey(5u, 3u);
    for (uint32_t i = 0u; i < 8u; ++i)
    {
        frame0.push_back({kPersist, 0u, 0u, 0u, Vec4(1.0f, 2.0f, 3.0f, 0.0f), Vec4(4.0f, 5.0f, 6.0f, 0.0f)});
        frame0.push_back({kIdle, 0u, 0u, 0u, Vec4(7.0f, 8.0f, 9.0f, 0.0f), Vec4(10.0f, 11.0f, 12.0f, 0.0f)});
    }

    // Three hot keys straddle the old packed count overflow. Use exact powers of two.
    for (uint32_t tag = 1u; tag <= 3u; ++tag)
    {
        for (uint32_t i = 0; i < 65534u + tag; ++i)
        {
            frame0.push_back({MakeHashGridBucketKey(6u, tag), 0u, 0u, 0u, Vec4(0.5f), Vec4(2.0f)});
        }
    }
    ASSERT_LE(frame0.size(), kMaxItems);
    HeapVector<HashGridDepositWorkItem> frame1Persist;
    // The two diffuse samples see the previous RGB incident field, including
    // directional deposits. The bright third sample only affects the next field.
    const uint32_t mixedKey = MakeHashGridBucketKey(4u, 2u);
    frame1Persist.push_back({mixedKey, 0u, 0u, 0u, Vec4(0.0f, 0.0f, 0.0f, 0.5f), Vec4(0.125f, 0.125f, 0.125f, 0.25f)});
    frame1Persist.push_back({mixedKey, 0u, 0u, 0u, Vec4(0.0f, 0.0f, 0.0f, 0.25f), Vec4(0.375f, 0.375f, 0.375f, 1.5f)});
    frame1Persist.push_back({mixedKey, 1u, 0u, 0u, Vec4(8.5f, 9.0f, 9.5f, 1.0f), Vec4(64.0f)});
    frame1Persist.push_back({MakeHashGridBucketKey(4u, 3u), 0u, 0u, 0u, Vec4(1.0f), Vec4(0.0f)});
    frame1Persist.push_back({MakeHashGridBucketKey(6u, 2u), 1u, 0u, 0u, Vec4(0.5f), Vec4(1.0f)});
    for (uint32_t i = 0u; i < 8u; ++i)
    {
        frame1Persist.push_back({kPersist, 0u, 0u, 0u, Vec4(1.0f, 2.0f, 3.0f, 0.0f), Vec4(4.0f, 5.0f, 6.0f, 0.0f)});
    }
    // One black diffuse observation and seven directional ones. Only the
    // first is a new observation of the mixed outgoing signal.
    HeapVector<HashGridDepositWorkItem> mixedFollowUp;
    mixedFollowUp.push_back({mixedKey, 0u, 0u, 0u, Vec4(0.0f), Vec4(0.0f)});
    for (uint32_t i = 0u; i < 7u; ++i)
    {
        mixedFollowUp.push_back({mixedKey, 1u, 0u, 0u, Vec4(8.0f), Vec4(16.0f)});
    }
    HeapVector<HashGridDepositWorkItem> frame2Epoch2;
    for (uint32_t i = 0u; i < 4u; ++i)
    {
        frame2Epoch2.push_back({kPersist, 0u, 0u, 0u, Vec4(0.25f, 0.5f, 0.75f, 0.0f), Vec4(1.5f, 2.5f, 3.5f, 0.0f)});
    }
    HeapVector<HashGridDepositWorkItem> frame4Reuse;
    for (uint32_t i = 0u; i < 4u; ++i)
    {
        frame4Reuse.push_back({kReuse, 0u, 0u, 0u, Vec4(2.0f, 1.0f, 0.5f, 0.0f), Vec4(3.0f, 2.0f, 1.0f, 0.0f)});
    }

    HashGridParitySnapshot casSnap0{};
    HashGridParitySnapshot atomicSnap0{};
    const uint32_t         variantCount = hasNativeAtomic ? 2u : 1u;
    for (uint32_t variant = 0u; variant < variantCount; ++variant)
    {
        const NameID program =
            variant == 0u ? NameID("RadianceCacheDepositCasTestSP") : NameID("RadianceCacheDepositAtomicTestSP");
        SCOPED_TRACE(program.CStr());
        HashGridParitySnapshot snap0{};
        ASSERT_TRUE(RunHashGridDepositAndResolveStep(*device, program, cacheBuf, updateBuf, workStageBuf, workGpuBuf, readBuf,
                                                     frame0, true, 1u, 0u, 1u, 32u, snap0));
        if (variant == 0u)
        {
            casSnap0 = snap0;
        }
        else
        {
            atomicSnap0 = snap0;
        }

        ExpectClearedHashGridRecords(snap0);

        // Bucket 0: single contended key.
        {
            uint32_t found = 0u;
            for (uint32_t i = 0u; i < 16u; ++i)
            {
                if (snap0.keys[i] != 0u)
                {
                    ++found;
                    EXPECT_EQ(snap0.keys[i], MakeHashGridBucketKey(0u, 1u));
                    EXPECT_EQ(snap0.meta[i], 1u << 8u);
                    Vec3  ind, out;
                    float samples, updates;
                    UnpackHashGridSlot(snap0.values[i], ind, out, samples, updates);
                    EXPECT_FLOAT_EQ(samples, 256.0f);
                    EXPECT_FLOAT_EQ(updates, 1.0f);
                    for (int c = 0; c < 3; ++c)
                    {
                        EXPECT_NEAR(ind[c], b0IndMean[c], 2e-3f);
                        EXPECT_NEAR(out[c], b0OutMean[c], 4e-3f);
                    }
                }
            }
            EXPECT_EQ(found, 1u);
        }

        // Bucket 1: all 8 distinct keys present with zero cross-key contribution.
        {
            uint32_t mask = 0u;
            for (uint32_t i = 16u; i < 32u; ++i)
            {
                const uint32_t k = snap0.keys[i];
                if (k != 0u)
                {
                    const uint32_t t = k >> 20u;
                    ASSERT_GE(t, 1u);
                    ASSERT_LE(t, 8u);
                    EXPECT_EQ(k, MakeHashGridBucketKey(1u, t));
                    EXPECT_EQ(mask & (1u << t), 0u) << "duplicate key " << t;
                    mask |= (1u << t);
                    Vec3  ind, out;
                    float samples, updates;
                    UnpackHashGridSlot(snap0.values[i], ind, out, samples, updates);
                    EXPECT_FLOAT_EQ(samples, 16.0f);
                    EXPECT_NEAR(ind.x, 0.5f * float(t), 5e-3f);
                    EXPECT_NEAR(ind.y, 0.25f * float(t), 5e-3f);
                    EXPECT_NEAR(ind.z, 0.125f * float(t), 5e-3f);
                    EXPECT_NEAR(out.x, 1.25f * float(t), 1e-2f);
                    EXPECT_NEAR(out.y, 0.75f * float(t), 1e-2f);
                    EXPECT_NEAR(out.z, 10.0f - float(t), 1e-2f);
                }
            }
            EXPECT_EQ(mask, 0x1feu);
        }

        // Bucket 2: 16 distinct legitimate winning keys from 1..20, zero corruption or cross-key mix.
        {
            uint32_t mask  = 0u;
            uint32_t count = 0u;
            for (uint32_t i = 32u; i < 48u; ++i)
            {
                const uint32_t k = snap0.keys[i];
                ASSERT_NE(k, 0u);
                const uint32_t t = k >> 20u;
                ASSERT_GE(t, 1u);
                ASSERT_LE(t, 20u);
                EXPECT_EQ(k, MakeHashGridBucketKey(2u, t));
                EXPECT_EQ(mask & (1u << t), 0u) << "duplicate full-bucket key " << t;
                mask |= (1u << t);
                ++count;
                Vec3  ind, out;
                float samples, updates;
                UnpackHashGridSlot(snap0.values[i], ind, out, samples, updates);
                EXPECT_FLOAT_EQ(samples, 8.0f);
                EXPECT_NEAR(ind.x, 0.25f * float(t), 2e-2f);
                EXPECT_NEAR(ind.y, 0.5f * float(t), 2e-2f);
                EXPECT_NEAR(ind.z, 0.75f * float(t), 2e-2f);
                EXPECT_NEAR(out.x, 1.0f * float(t), 3e-2f);
                EXPECT_NEAR(out.y, 0.125f * float(t), 1e-2f);
                EXPECT_NEAR(out.z, 0.0625f * float(t), 1e-2f);
            }
            EXPECT_EQ(count, 16u);
        }

        // Bucket 3: FP16 saturation clamped cleanly to 65504 without Inf/NaN.
        {
            uint32_t found = 0u;
            for (uint32_t i = 48u; i < 64u; ++i)
            {
                if (snap0.keys[i] != 0u)
                {
                    ++found;
                    EXPECT_EQ(snap0.keys[i], MakeHashGridBucketKey(3u, 1u));
                    Vec3  ind, out;
                    float samples, updates;
                    UnpackHashGridSlot(snap0.values[i], ind, out, samples, updates);
                    EXPECT_FLOAT_EQ(samples, 8.0f);
                    EXPECT_FLOAT_EQ(ind.x, 65504.0f);
                    EXPECT_FLOAT_EQ(ind.y, 65504.0f);
                    EXPECT_FLOAT_EQ(ind.z, 65504.0f);
                    EXPECT_FLOAT_EQ(out.x, 65504.0f);
                    EXPECT_FLOAT_EQ(out.y, 65504.0f);
                    EXPECT_NEAR(out.z, 12345.0f, 16.0f);
                }
            }
            EXPECT_EQ(found, 1u);
        }

        // Bucket 4: valid zero (key 1), majority directional (key 2 -> -16), minority directional (key 3 -> -16).
        {
            uint32_t foundZero = 0u;
            uint32_t foundDir  = 0u;
            uint32_t foundMin  = 0u;
            for (uint32_t i = 64u; i < 80u; ++i)
            {
                if (snap0.keys[i] == MakeHashGridBucketKey(4u, 1u))
                {
                    ++foundZero;
                    Vec3  ind, out;
                    float samples, updates;
                    UnpackHashGridSlot(snap0.values[i], ind, out, samples, updates);
                    EXPECT_FLOAT_EQ(samples, 16.0f);
                    EXPECT_FLOAT_EQ(ind.x, 0.0f);
                    EXPECT_FLOAT_EQ(ind.y, 0.0f);
                    EXPECT_FLOAT_EQ(ind.z, 0.0f);
                    EXPECT_FLOAT_EQ(out.x, 0.0f);
                    EXPECT_FLOAT_EQ(out.y, 0.0f);
                    EXPECT_FLOAT_EQ(out.z, 0.0f);
                }
                else if (snap0.keys[i] == MakeHashGridBucketKey(4u, 2u))
                {
                    ++foundDir;
                    Vec3  ind, out;
                    float samples, updates;
                    UnpackHashGridSlot(snap0.values[i], ind, out, samples, updates);
                    EXPECT_FLOAT_EQ(samples, -16.0f);
                    EXPECT_GT(updates, 0.0f);
                    EXPECT_NEAR(ind.x, 0.5f, 2e-3f);
                    EXPECT_NEAR(ind.y, 1.0f, 2e-3f);
                    EXPECT_NEAR(ind.z, 1.5f, 2e-3f);
                    EXPECT_NEAR(out.x, 2.0f, 4e-3f);
                    EXPECT_NEAR(out.y, 3.0f, 4e-3f);
                    EXPECT_NEAR(out.z, 4.0f, 4e-3f);
                }
                else if (snap0.keys[i] == MakeHashGridBucketKey(4u, 3u))
                {
                    ++foundMin;
                    Vec3  ind, out;
                    float samples, updates;
                    UnpackHashGridSlot(snap0.values[i], ind, out, samples, updates);
                    EXPECT_FLOAT_EQ(samples, -16.0f);
                    EXPECT_NEAR(ind.x, 0.25f, 2e-3f);
                    EXPECT_NEAR(ind.y, 0.5f, 2e-3f);
                    EXPECT_NEAR(ind.z, 0.75f, 2e-3f);
                    EXPECT_NEAR(out.x, 1.0f, 4e-3f);
                    EXPECT_NEAR(out.y, 1.5f, 4e-3f);
                    EXPECT_NEAR(out.z, 2.0f, 4e-3f);
                }
                else
                {
                    EXPECT_EQ(snap0.keys[i], 0u);
                }
            }
            EXPECT_EQ(foundZero, 1u);
            EXPECT_EQ(foundDir, 1u);
            EXPECT_EQ(foundMin, 1u);
        }

        // Bucket 5 multi-frame sequence: staging reuse -> epoch 2 change -> idle eviction -> slot reuse.
        HashGridParitySnapshot snap1{};
        ASSERT_TRUE(RunHashGridDepositAndResolveStep(*device, program, cacheBuf, updateBuf, workStageBuf, workGpuBuf, readBuf,
                                                     frame1Persist, false, 1u, 0u, 1u, 32u, snap1));
        ASSERT_LE(frame1Persist.size(), kHashGridParitySlots);
        ExpectClearedHashGridRecords(snap1);
        uint32_t hotKeys = 0u;
        for (uint32_t i = 96u; i < kHashGridParitySlots; ++i)
        {
            if (snap0.keys[i] != 0u)
            {
                ++hotKeys;
                Vec3 ind, out;
                float samples, updates;
                UnpackHashGridSlot(snap0.values[i], ind, out, samples, updates);
                EXPECT_EQ(ind, Vec3(0.5f));
                EXPECT_EQ(out, Vec3(2.0f));
                EXPECT_FLOAT_EQ(samples, 65504.0f);
                if (snap0.keys[i] == MakeHashGridBucketKey(6u, 2u))
                {
                    UnpackHashGridSlot(snap1.values[i], ind, out, samples, updates);
                    EXPECT_LT(samples, 0.0f);
                    EXPECT_EQ(ind, Vec3(0.5f));
                    EXPECT_EQ(out, Vec3(1.0f));
                }
            }
        }
        EXPECT_EQ(hotKeys, 3u);
        for (uint32_t i = 64u; i < 80u; ++i)
        {
            if (snap0.keys[i] == mixedKey)
            {
                Vec3  ind, out;
                float samples, updates;
                UnpackHashGridSlot(snap1.values[i], ind, out, samples, updates);
                EXPECT_LT(samples, 0.0f);
                EXPECT_LT(updates, 0.0f);
                EXPECT_EQ(out, Vec3(0.4375f, 0.625f, 0.8125f));
                EXPECT_GT(ind.x, 2.5f);
                EXPECT_EQ(snap1.keys[i], mixedKey);
            }
            if (snap0.keys[i] == MakeHashGridBucketKey(4u, 3u))
            {
                Vec3 ind, out;
                float samples, updates;
                UnpackHashGridSlot(snap1.values[i], ind, out, samples, updates);
                EXPECT_GT(samples, 0.0f);
                EXPECT_EQ(out, Vec3(0.0f));
                EXPECT_GT(ind.x, 0.25f);
                EXPECT_LT(ind.x, 1.0f);
            }
        }
        HashGridParitySnapshot followUp{};
        ASSERT_TRUE(RunHashGridDepositAndResolveStep(*device, program, cacheBuf, updateBuf, workStageBuf, workGpuBuf, readBuf,
                                                     mixedFollowUp, false, 1u, 0u, 1u, 33u, followUp));
        HashGridParitySnapshot snap2{};
        ASSERT_TRUE(RunHashGridDepositAndResolveStep(*device, program, cacheBuf, updateBuf, workStageBuf, workGpuBuf, readBuf,
                                                     frame2Epoch2, false, 1u, 1u, 2u, 0u, snap2));
        for (uint32_t i = 64u; i < 80u; ++i)
        {
            if (snap1.keys[i] == mixedKey)
            {
                ASSERT_EQ(followUp.keys[i], mixedKey);
                Vec3  ind, out;
                float samples, updates;
                UnpackHashGridSlot(followUp.values[i], ind, out, samples, updates);
                EXPECT_LT(updates, 0.0f);
                EXPECT_GT(ind.x, 6.0f);
                // Two prior observations decay by 1/65 at update two.
                // With one new observation their combined share is 2/67.
                EXPECT_NEAR(out.y, 0.625f * (2.0f / 67.0f), 2e-5f);
                EXPECT_EQ(snap2.tags[i], 0u);
                const Vec2 afterEpoch = glm::unpackHalf2x16(snap2.values[i].w);
                EXPECT_FLOAT_EQ(afterEpoch.x, 0.0f);
                EXPECT_GT(afterEpoch.y, 0.0f);
                EXPECT_EQ(snap2.values[i].z, 0u);
            }
        }
        uint32_t foundPersist = 0u;
        uint32_t foundIdle    = 0u;
        for (uint32_t i = 80u; i < 96u; ++i)
        {
            EXPECT_EQ(snap2.tags[i], 0u);
            EXPECT_EQ(snap2.records[i], 0u);
            if (snap2.keys[i] == kPersist)
            {
                ++foundPersist;
                EXPECT_EQ(snap2.meta[i], 2u << 8u);
                Vec3  ind, out;
                float samples, updates;
                UnpackHashGridSlot(snap2.values[i], ind, out, samples, updates);
                EXPECT_FLOAT_EQ(samples, 4.0f);
                EXPECT_FLOAT_EQ(updates, 1.0f);
                EXPECT_NEAR(ind.x, 0.25f, 2e-3f);
                EXPECT_NEAR(ind.y, 0.5f, 2e-3f);
                EXPECT_NEAR(ind.z, 0.75f, 2e-3f);
                EXPECT_NEAR(out.x, 1.5f, 4e-3f);
                EXPECT_NEAR(out.y, 2.5f, 4e-3f);
                EXPECT_NEAR(out.z, 3.5f, 4e-3f);
            }
            else if (snap2.keys[i] == kIdle)
            {
                ++foundIdle;
                EXPECT_EQ(snap2.meta[i] >> 8u, 1u);
                EXPECT_EQ(snap2.meta[i] & 0xffu, 3u);
                Vec3  ind, out;
                float samples, updates;
                UnpackHashGridSlot(snap2.values[i], ind, out, samples, updates);
                EXPECT_FLOAT_EQ(samples, 0.0f);
                EXPECT_FLOAT_EQ(ind.x, 0.0f);
                EXPECT_FLOAT_EQ(ind.y, 0.0f);
                EXPECT_FLOAT_EQ(ind.z, 0.0f);
                EXPECT_FLOAT_EQ(out.x, 0.0f);
                EXPECT_FLOAT_EQ(out.y, 0.0f);
                EXPECT_FLOAT_EQ(out.z, 0.0f);
            }
        }
        EXPECT_EQ(foundPersist, 1u);
        EXPECT_EQ(foundIdle, 1u);

        // Three more idle steps take kIdle from age three to eviction at six.
        HashGridParitySnapshot              snap3{};
        HeapVector<HashGridDepositWorkItem> emptyWork;
        ASSERT_TRUE(RunHashGridDepositAndResolveStep(*device, program, cacheBuf, updateBuf, workStageBuf, workGpuBuf, readBuf,
                                                     emptyWork, false, 3u, 0u, 2u, 1u, snap3));
        for (uint32_t i = 80u; i < 96u; ++i)
        {
            EXPECT_NE(snap3.keys[i], kIdle);
        }

        // Deposit a brand-new key into the evicted bucket and verify clean staging reuse.
        HashGridParitySnapshot snap4{};
        ASSERT_TRUE(RunHashGridDepositAndResolveStep(*device, program, cacheBuf, updateBuf, workStageBuf, workGpuBuf, readBuf,
                                                     frame4Reuse, false, 1u, 0u, 2u, 4u, snap4));
        uint32_t foundReuse = 0u;
        for (uint32_t i = 80u; i < 96u; ++i)
        {
            EXPECT_EQ(snap4.tags[i], 0u);
            EXPECT_EQ(snap4.records[i], 0u);
            if (snap4.keys[i] == kReuse)
            {
                ++foundReuse;
                EXPECT_EQ(snap4.meta[i], 2u << 8u);
                Vec3  ind, out;
                float samples, updates;
                UnpackHashGridSlot(snap4.values[i], ind, out, samples, updates);
                EXPECT_FLOAT_EQ(samples, 4.0f);
                EXPECT_FLOAT_EQ(updates, 1.0f);
                EXPECT_NEAR(ind.x, 2.0f, 4e-3f);
                EXPECT_NEAR(ind.y, 1.0f, 4e-3f);
                EXPECT_NEAR(ind.z, 0.5f, 4e-3f);
                EXPECT_NEAR(out.x, 3.0f, 4e-3f);
                EXPECT_NEAR(out.y, 2.0f, 4e-3f);
                EXPECT_NEAR(out.z, 1.0f, 4e-3f);
            }
        }
        EXPECT_EQ(foundReuse, 1u);
    }

    // Direct CAS vs native FP32 atomicAdd comparison on deterministic buckets (0, 1, 3, 4).
    if (hasNativeAtomic)
    {
        for (const uint32_t bucket : {0u, 1u, 3u, 4u})
        {
            const uint32_t base = bucket * 16u;
            for (uint32_t i = 0u; i < 16u; ++i)
            {
                const uint32_t key = casSnap0.keys[base + i];
                if (key == 0u)
                {
                    continue;
                }
                uint32_t atomicSlot = 16u;
                for (uint32_t j = 0u; j < 16u; ++j)
                {
                    if (atomicSnap0.keys[base + j] == key)
                    {
                        atomicSlot = j;
                        break;
                    }
                }
                ASSERT_LT(atomicSlot, 16u) << "key missing in atomic snapshot bucket=" << bucket;
                EXPECT_EQ(atomicSnap0.meta[base + atomicSlot], casSnap0.meta[base + i]);
                Vec3  casInd, casOut, atomInd, atomOut;
                float casSamples, casUpdates, atomSamples, atomUpdates;
                UnpackHashGridSlot(casSnap0.values[base + i], casInd, casOut, casSamples, casUpdates);
                UnpackHashGridSlot(atomicSnap0.values[base + atomicSlot], atomInd, atomOut, atomSamples, atomUpdates);
                EXPECT_FLOAT_EQ(atomSamples, casSamples);
                EXPECT_FLOAT_EQ(atomUpdates, casUpdates);
                for (int c = 0; c < 3; ++c)
                {
                    const float tol = std::max(2e-3f, 2e-3f * std::max(std::abs(casInd[c]), std::abs(casOut[c])));
                    EXPECT_NEAR(atomInd[c], casInd[c], tol);
                    EXPECT_NEAR(atomOut[c], casOut[c], tol);
                }
            }
        }
    }
}

bool ReadRadianceCacheAccessCounter(RenderDevice& device,
                                    RHIBuffer*    cacheBuf,
                                    RHIBuffer*    outBuf,
                                    RHIBuffer*    readBuf,
                                    uint32_t&     count)
{
    RadianceCacheSlotReadback slot{};
    const bool                ok = ReadRadianceCacheSlot(device, cacheBuf, outBuf, readBuf, ZEN_GI_CACHE_SLOTS - 1u, slot);
    if (ok)
    {
        count = slot.meta;
    }
    return ok;
}

bool ClearBufferFully(RenderDevice& device, RHIBuffer* buffer)
{
    RenderGraph& graph = *device.GetCurrentFrameRDG();
    bool         ok    = graph.Begin();
    if (ok)
    {
        graph.AddTransferPass("ClearProbeBuffer").ClearBuffer(buffer, 0u, buffer->GetRequiredSize()).NeverCull();
        ok = graph.End() && device.ExecuteRenderGraph(graph);
        if (ok)
        {
            device.WaitForIdle();
        }
    }
    return ok;
}

void InstallProbeProgramPair(RenderDevice*                                          device,
                             NameID                                                 name,
                             const char*                                            file,
                             const HashMap<uint32_t, RHIShaderSpecializationValue>& baseConstants)
{
    ShaderProgramManager&                           manager = device->GetShaderProgramManager();
    HashMap<uint32_t, RHIShaderSpecializationValue> primary = baseConstants;
    primary[11u]                                            = 1u;
    manager.StoreProgram(ZEN_NEW() ComputeFileSP(device, name, file, primary));
    HashMap<uint32_t, RHIShaderSpecializationValue> grouped = baseConstants;
    grouped[11u]                                            = 2u;
    manager.StoreProgram(ZEN_NEW() ComputeFileSP(device, GroupedRayProgram(name), file, grouped));
}

TEST_P(RayQueryIntegrationTest, RadianceCacheDisabledZeroAccessAndAllVariants)
{
    if (!SupportsHybridRayTracingPipeline(device->GetGPUInfo()) || !device->GetGPUInfo().rayQuery.IsUsable())
    {
        GTEST_SKIP() << "Hardware ray tracing pipeline unavailable on this device";
    }
    ASSERT_TRUE(SharedGPUDevicePool::EnsureRendererServer(device));
    if (device->GetShaderProgramManager().RequestShaderProgram("RadianceCacheReadbackSP") == nullptr)
    {
        device->GetShaderProgramManager().StoreProgram(
            ZEN_NEW() ComputeFileSP(device, "RadianceCacheReadbackSP", "Tests/radiance_cache_readback.comp.spv"));
    }
    RendererServer&          server = *device->GetRendererServer();
    ForwardBlendSceneFixture fixture(*device);
    ASSERT_TRUE(fixture.Init(1, false, 2, true, true));
    ASSERT_TRUE(fixture.scene->SetSceneBounds(sg::AABB(Vec3(-12.0f, -12.0f, -12.0f), Vec3(12.0f, 12.0f, 12.0f))));

    // Material 0 (instances 0 & 1): starts opaque and disabled for Binary mode, then switches
    // to Thin / Volume glass on instance 1 while opaque instances 2 & 3 remain the bounce pair.
    sg::MaterialData paneMat     = fixture.scene->GetMaterialsData()[0];
    paneMat.baseColorFactor      = Vec4(0.8f, 0.75f, 0.7f, 1.0f);
    paneMat.metallicFactor       = 0.0f;
    paneMat.roughnessFactor      = 0.85f;
    paneMat.materialProperties.y = 0.0f;
    paneMat.materialProperties.z = 1.0f;
    paneMat.materialProperties.w = 0.0f;
    paneMat.surfaceProperties.y  = static_cast<float>(sg::AlphaMode::Opaque);
    ASSERT_TRUE(fixture.scene->UpdateMaterial(0, paneMat));

    // Material 1 (instances 2 & 3): opaque glossy/diffuse receiver + opaque bounce wall behind camera.
    sg::MaterialData receiverMat     = fixture.scene->GetMaterialsData()[1];
    receiverMat.baseColorFactor      = Vec4(0.85f, 0.8f, 0.75f, 1.0f);
    receiverMat.metallicFactor       = 0.0f;
    receiverMat.roughnessFactor      = 0.35f;
    receiverMat.materialProperties.y = 0.0f;
    receiverMat.materialProperties.z = 1.0f;
    receiverMat.materialProperties.w = 0.0f;
    receiverMat.surfaceProperties.y  = static_cast<float>(sg::AlphaMode::Opaque);
    ASSERT_TRUE(fixture.scene->UpdateMaterial(1, receiverMat));

    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(0, false));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, false));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(2, true));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(3, true));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    ASSERT_EQ(fixture.scene->GetRayTransmissionMode(), RayTransmissionMode::Binary);

    SceneLight lamp{};
    lamp.type         = SceneLightType::ePoint;
    lamp.position     = Vec3(0.0f, 0.5f, -1.5f);
    lamp.color        = Vec3(1.0f, 0.95f, 0.9f);
    lamp.intensity    = 20.0f;
    lamp.range        = 30.0f;
    lamp.castsShadows = true;
    ASSERT_NE(fixture.scene->GetLights().Add(lamp), 0u);
    ASSERT_TRUE(fixture.scene->SetEnvironmentLighting(0.0f, 0.0f, false, false));
    ASSERT_TRUE(fixture.scene->Update());

    constexpr uint32_t side = 96u;
    rc::TextureFormat  format;
    format.width = format.height = side;
    format.depth                 = 1u;
    format.format                = DataFormat::eR8G8B8A8UNORM;
    RHITexture* color            = device->CreateTextureColorRT(format, {}, "CacheZeroAccessColor");
    format.format                = DataFormat::eD32SFloat;
    RHITexture* depth            = device->CreateTextureDepthStencilRT(format, {}, "CacheZeroAccessDepth");
    textures.push_back(color);
    textures.push_back(depth);
    ASSERT_NE(color, nullptr);
    ASSERT_NE(depth, nullptr);

    RHIFlags<RHIBufferUsageFlagBits> probeUsage;
    probeUsage.SetFlags(RHIBufferUsageFlagBits::eStorageBuffer, RHIBufferUsageFlagBits::eTransferSrcBuffer,
                        RHIBufferUsageFlagBits::eTransferDstBuffer);
    RHIBuffer* probeBuf = Buffer(RadianceCache::kCacheBytes, probeUsage, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* outBuf   = Buffer(sizeof(RadianceCacheSlotReadback), probeUsage, nullptr, RHIBufferAllocateType::eGPU);
    RHIBuffer* readBuf =
        Buffer(sizeof(RadianceCacheSlotReadback), RHIFlags<RHIBufferUsageFlagBits>(RHIBufferUsageFlagBits::eTransferDstBuffer),
               nullptr, RHIBufferAllocateType::eCPURead);
    ASSERT_NE(probeBuf, nullptr);
    ASSERT_NE(outBuf, nullptr);
    ASSERT_NE(readBuf, nullptr);

    DeferredLightingRenderer& lighting = *server.RequestDeferredLightingRenderer();
    struct RestoreProgramsAndState
    {
        RenderDevice*             device;
        RendererServer&           server;
        DeferredLightingRenderer& lighting;
        GIRuntimeSettings         previous;
        bool                      previousTAA;
        ~RestoreProgramsAndState()
        {
            if (HybridGIRenderer* hybrid = lighting.GetHybridGI())
            {
                RadianceCacheTestAccess::SetTestInactiveOverride(*hybrid, nullptr);
            }
            device->WaitForIdle();
            EXPECT_TRUE(BuildShaderPrograms(*device, UsesHybridHitStream(*device)));
            lighting.SetTemporalAAEnabled(previousTAA);
            server.SetRenderOption(RenderOption::eRayTracedGI);
            EXPECT_TRUE(server.ApplyGISettings(previous));
        }
    } restore{device, server, lighting, server.GetGISettings(), lighting.IsTemporalAAEnabled()};

    // Swap the five consumer shader programs to their instrumented probe builds.
    device->WaitForIdle();
    const HashMap<uint32_t, RHIShaderSpecializationValue> volumeConstants{};
    const HashMap<uint32_t, RHIShaderSpecializationValue> thinConstants{{9u, false}};
    const HashMap<uint32_t, RHIShaderSpecializationValue> binaryConstants{{8u, false}, {9u, false}};
    const HashMap<uint32_t, RHIShaderSpecializationValue> binaryNoCacheConstants{{8u, false}, {9u, false}, {12u, false}};
    struct ProbeStageSpec
    {
        const char* baseName;
        const char* spv;
    };
    const ProbeStageSpec probeStages[] = {{"PerPixelDiffuseShade", "Tests/per_pixel_diffuse_shade.probe.comp.spv"},
                                          {"PerPixelDiffuseShadeReSTIR", "Tests/per_pixel_restir.probe.comp.spv"},
                                          {"PerPixelSpecularShade", "Tests/per_pixel_specular_shade.probe.comp.spv"}};
    for (const ProbeStageSpec& stage : probeStages)
    {
        const std::string name(stage.baseName);
        InstallProbeProgramPair(device, NameID(name + "SP"), stage.spv, volumeConstants);
        InstallProbeProgramPair(device, NameID(name + "ThinSP"), stage.spv, thinConstants);
        InstallProbeProgramPair(device, NameID(name + "BinarySP"), stage.spv, binaryConstants);
    }
    InstallProbeProgramPair(device, "PerPixelSpecularFirstSP", "Tests/per_pixel_specular_queued.probe.comp.spv",
                            binaryConstants);
    InstallProbeProgramPair(device, "PerPixelSpecularFirstNoCacheSP", "Tests/per_pixel_specular_queued.probe.comp.spv",
                            binaryNoCacheConstants);
    InstallProbeProgramPair(device, "PerPixelSpecularLastSP", "Tests/per_pixel_specular_last.probe.comp.spv", binaryConstants);
    InstallProbeProgramPair(device, "PerPixelSpecularLastNoCacheSP", "Tests/per_pixel_specular_last.probe.comp.spv",
                            binaryNoCacheConstants);

    RDGMetricsOptions metrics;
    metrics.logging.enabled      = true;
    metrics.logging.sampleEvery  = 1;
    metrics.logging.minInterval  = std::chrono::milliseconds(0);
    metrics.maxNodeDetails       = kMaxPassListNodes;
    metrics.includeTransferNodes = true;
    device->GetRDGMetrics().Configure(metrics);

    server.SetRenderOption(RenderOption::eRayTracedGI);
    lighting.SetTemporalAAEnabled(false);

    RenderView view{color, depth, side, side};
    view.historyId = 501u;

    // 1. Positive control (cache ON): prove instrumented probe counter fires on real scene hits.
    GIRuntimeSettings settings = restore.previous;
    settings.optimal           = false;
    SetGITracing(settings.lighting, GITracing::RayTracingPipeline);
    SetGIShadows(settings.lighting, GIShadows::RayTraced);
    SetGIDenoiser(settings.lighting, GIDenoiser::Off);
    settings.lighting.perPixelSamples     = 1.0f;
    settings.lighting.diffuseCache        = true;
    settings.lighting.restirGI            = false;
    settings.lighting.specularOcclusion   = true;
    settings.lighting.environmentLighting = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    device->NextFrame();
    HybridGIRenderer* hybrid = lighting.GetHybridGI();
    ASSERT_NE(hybrid, nullptr);
    ASSERT_NE(RadianceCacheTestAccess::CommittedCache(*hybrid), nullptr);
    uint32_t enabledAccesses = 0u;
    ASSERT_TRUE(ReadRadianceCacheAccessCounter(*device, RadianceCacheTestAccess::CommittedCache(*hybrid), outBuf, readBuf,
                                               enabledAccesses));
    EXPECT_GT(enabledAccesses, 0u);
    EXPECT_LT(enabledAccesses, 10000000u);

    // 2. Disabled zero-access proof across ALL 5 consumer paths & Binary/Thin/Volume + missing specular records.
    RadianceCacheTestAccess::SetTestInactiveOverride(*hybrid, probeBuf);
    settings.lighting.diffuseCache = false;
    struct DisabledCase
    {
        const char* label;
        bool        restir;
        bool        reblur;
        bool        specular;
    };
    const DisabledCase binaryCases[] = {{"Binary_Diffuse_InlineSpecular", false, false, true},
                                        {"Binary_ReSTIR_InlineSpecular", true, false, true},
                                        {"Binary_ReSTIR_QueuedSpecular", true, true, true},
                                        {"Binary_Diffuse_NoSpecular", false, false, false}};
    for (const DisabledCase& testCase : binaryCases)
    {
#if !ZEN_ENABLE_REBLUR
        if (testCase.reblur)
        {
            continue;
        }
#endif
        if (testCase.reblur && !device->GetGPUInfo().supportStorageImageWithoutFormat)
        {
            continue;
        }
        SCOPED_TRACE(testCase.label);
        settings.lighting.restirGI          = testCase.restir;
        settings.lighting.restirHistory     = testCase.restir;
        settings.lighting.specularOcclusion = testCase.specular;
        SetGIDenoiser(settings.lighting, testCase.reblur ? GIDenoiser::Reblur : GIDenoiser::Off);
        ASSERT_TRUE(server.ApplyGISettings(settings));
        ASSERT_TRUE(ClearBufferFully(*device, probeBuf));
        ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
        EXPECT_FALSE(HasRecordedPassName(*device, "ResetDiffuseCache"));
        EXPECT_FALSE(HasRecordedPassName(*device, "DiffuseCacheUpdate"));
        EXPECT_FALSE(HasRecordedPassName(*device, "DiffuseCacheResolve"));
        if (testCase.reblur && testCase.specular)
        {
            EXPECT_TRUE(HasRecordedPassName(*device, "PerPixelSpecularLast"));
        }
        device->WaitForPreviousFrames();
        device->NextFrame();
        uint32_t disabledAccesses = UINT32_MAX;
        ASSERT_TRUE(ReadRadianceCacheAccessCounter(*device, probeBuf, outBuf, readBuf, disabledAccesses));
        EXPECT_EQ(disabledAccesses, 0u);
        const RadianceCacheStats stats = hybrid->GetRadianceCacheStats();
        EXPECT_FALSE(stats.active);
        EXPECT_EQ(stats.mode, RadianceCacheMode::eNone);
    }

    // Thin transmission mode (disabled -> zero access, then toggle enabled without specularHits).
    sg::MaterialData transMat         = fixture.scene->GetMaterialsData()[0];
    transMat.sheenColorTransmission.w = 0.5f;
    transMat.volumeIridescence.x      = 0.0f;
    transMat.materialProperties.w     = 1.0f;
    ASSERT_TRUE(fixture.scene->UpdateMaterial(0, transMat));
    ASSERT_TRUE(fixture.scene->SetInstanceEnabled(1, true));
    ASSERT_TRUE(fixture.scene->SetInstanceTransform(1, glm::translate(Mat4(1.0f), Vec3(0.0f, 0.0f, 2.0f))
                                                           * glm::scale(Mat4(1.0f), Vec3(0.5f, 0.5f, 1.0f))));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    ASSERT_EQ(fixture.scene->GetRayTransmissionMode(), RayTransmissionMode::Thin);

    SetGIDenoiser(settings.lighting, GIDenoiser::Off);
    settings.lighting.restirGI          = false;
    settings.lighting.restirHistory     = false;
    settings.lighting.specularOcclusion = true;
    settings.lighting.diffuseCache      = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_TRUE(ClearBufferFully(*device, probeBuf));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    device->NextFrame();
    uint32_t thinDisabledAccesses = UINT32_MAX;
    ASSERT_TRUE(ReadRadianceCacheAccessCounter(*device, probeBuf, outBuf, readBuf, thinDisabledAccesses));
    EXPECT_EQ(thinDisabledAccesses, 0u);

    // Volume transmission mode (disabled -> zero access with ReSTIR + inline specular).
    transMat.volumeIridescence.x = 0.2f;
    ASSERT_TRUE(fixture.scene->UpdateMaterial(0, transMat));
    ASSERT_TRUE(fixture.scene->CommitGeometryUpdates());
    ASSERT_EQ(fixture.scene->GetRayTransmissionMode(), RayTransmissionMode::Volume);

    settings.lighting.restirGI          = true;
    settings.lighting.restirHistory     = true;
    settings.lighting.specularOcclusion = true;
    settings.lighting.diffuseCache      = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_TRUE(ClearBufferFully(*device, probeBuf));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    device->WaitForPreviousFrames();
    device->NextFrame();
    uint32_t volumeDisabledAccesses = UINT32_MAX;
    ASSERT_TRUE(ReadRadianceCacheAccessCounter(*device, probeBuf, outBuf, readBuf, volumeDisabledAccesses));
    EXPECT_EQ(volumeDisabledAccesses, 0u);

    // Toggle back ON with missing specularHits (specularOcclusion = false) on Volume scene:
    // RecordUpdate must safely fall back to diffuseHits and positive probe counter must be > 0.
    RadianceCacheTestAccess::SetTestInactiveOverride(*hybrid, nullptr);
    settings.lighting.diffuseCache      = true;
    settings.lighting.specularOcclusion = false;
    ASSERT_TRUE(server.ApplyGISettings(settings));
    ASSERT_EQ(server.DispatchRenderWorkloads(view), RenderFrameResult::eSubmitted);
    EXPECT_TRUE(HasRecordedPassName(*device, "ResetDiffuseCache"));
    EXPECT_TRUE(HasRecordedPassName(*device, "DiffuseCacheUpdate"));
    EXPECT_TRUE(HasRecordedPassName(*device, "DiffuseCacheResolve"));
    device->WaitForPreviousFrames();
    device->NextFrame();
    ASSERT_NE(RadianceCacheTestAccess::CommittedCache(*hybrid), nullptr);
    uint32_t volumeEnabledAccesses = 0u;
    ASSERT_TRUE(ReadRadianceCacheAccessCounter(*device, RadianceCacheTestAccess::CommittedCache(*hybrid), outBuf, readBuf,
                                               volumeEnabledAccesses));
    EXPECT_GT(volumeEnabledAccesses, 0u);
    EXPECT_LT(volumeEnabledAccesses, 10000000u);
    EXPECT_TRUE(hybrid->GetRadianceCacheStats().active);
}
