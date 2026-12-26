TEST_P(RasterComputeGPUTest, CompactGBufferPreservesNormalsPositionsAndPlanarDerivatives)
{
    device->GetShaderProgramManager().StoreProgram(
        ZEN_NEW() ComputeFileSP(device, "GBufferCheckSP", "GI/Calibration/gbuffer_check.comp.spv"));

    struct Sample
    {
        Vec4 normal;
        Vec4 pixelDepth;
        Vec4 guideAndAniso;
    };

    const Mat4 view = glm::lookAt(Vec3(0.55f, -0.15f, 1.2f), Vec3(-0.4f, 0.2f, -0.7f), glm::normalize(Vec3(0.2f, 1.0f, 0.1f)));

    const glm::dmat4 inverseView  = glm::inverse(glm::dmat4(view));

    const Vec3 expectedDerivative = glm::normalize(Vec3(inverseView * glm::dvec4(0, 0, -1, 0)));

    // Finite perspective, infinite perspective, and orthographic, including roll and translation.
    for (uint32_t projectionType = 0; projectionType < 3; ++projectionType)
    {
        Mat4 projection = projectionType == 2 ? glm::ortho(-2.0f, 2.0f, -1.125f, 1.125f, 0.001f, 100.0f)
                                              : glm::perspective(glm::radians(70.0f), 1280.0f / 720.0f, 0.001f, 100.0f);

        if (projectionType == 1)
        {
            projection[2][2] = -1.0f;

            projection[3][2] = -0.001f;
        }

        projection[1][1]                 *= -1.0f;

        const GBufferUniformData gbuffer  = BuildGBufferUniformData(projection * view);

        for (const float distance : {0.01f, 1.0f, 10.0f})
        {
            SCOPED_TRACE(testing::Message() << "projection=" << projectionType << " distance=" << distance);

            HeapVector<Sample> samples;

            HeapVector<Vec3> expectedPositions;

            for (uint32_t index = 0; index < 64; ++index)
            {
                const float z      = 1.0f - 2.0f * (index + 0.5f) / 64.0f;

                const float radius = std::sqrt(1.0f - z * z);

                const float phi    = index * 2.39996323f;

                Vec3 normal(radius * std::cos(phi), radius * std::sin(phi), z);

                if (index < 6)
                {
                    normal            = Vec3(0);

                    normal[index / 2] = index % 2 == 0 ? 1.0f : -1.0f;
                }

                const Vec2 pixel(0.5f + 160.0f * (index % 8), 0.5f + 90.0f * (index / 8));

                const Vec2 ndc    = pixel / Vec2(1280, 720) * 2.0f - 1.0f;

                const float scale = projectionType == 2 ? 1.0f : distance;

                const Vec4 viewPosition(ndc.x * scale / projection[0][0], ndc.y * scale / projection[1][1], -distance, 1);

                const Vec4 clip = projection * viewPosition;

                float previousW = distance;
                if (index == 0)
                {
                    previousW = 1e-10f; // Sub-FP16 positive must sign-tag negative to match ReceiverPreviousW <= 0.
                }
                else if (index == 1)
                {
                    previousW = 5e-7f;
                }
                else if (index == 2)
                {
                    previousW = 0.0f;
                }
                else if (index == 3)
                {
                    previousW = -distance;
                }
                const float mappedFlag = (index & 1u) == 0u ? 1.0f : 0.0f;
                const float anisotropy = index % 4 == 0 ? 0.001f : float(index % 4) / 3.0f;
                const float angle      = 3.14159265f * (float(index) + 0.5f) / 64.0f;
                samples.push_back(
                    {Vec4(normal, 0), Vec4(pixel, clip.z / clip.w, 0), Vec4(previousW, mappedFlag, anisotropy, angle)});

                expectedPositions.push_back(Vec3(inverseView * glm::dvec4(viewPosition)));
            }

            const uint32_t outputBytes = 64 * 5 * sizeof(Vec4);

            RHIBuffer* input  = Buffer(static_cast<uint32_t>(samples.size() * sizeof(Sample)), RHIBufferAllocateType::eCPUWrite,
                                       samples.data());

            RHIBuffer* output = Buffer(outputBytes, RHIBufferAllocateType::eGPU);

            RHIBuffer* readback = Buffer(outputBytes, RHIBufferAllocateType::eCPURead);

            ASSERT_NE(input, nullptr);

            ASSERT_NE(output, nullptr);

            ASSERT_NE(readback, nullptr);

            RenderGraph graph(device->GetRDGContext(), "CompactGBufferPrecision");

            ASSERT_TRUE(graph.Begin());

            graph.GetResourceManager()->ImportHostWrittenBuffer(input);

            RDGComputePassDesc pass;

            pass.SetShaderProgramName("GBufferCheckSP");

            pass.SetQueuePreference(RDGQueuePreference::ePreferAsyncCompute);

            pass.BindValue("uGBufferData", gbuffer);

            pass.BindStorageBuffer("GBufferSamples", input);

            pass.BindStorageBuffer("GBufferResults", output, RDGContentGuarantee::eFullWrite);

            graph.AddComputePass(std::move(pass)).RecordPassCommands([](RDGPassCmdEncoder& encoder) {
                encoder.Dispatch(1, 1, 1);
            });

            graph.AddTransferPass("ReadGBufferPrecision").CopyBuffer(output, readback, {0, 0, outputBytes}).NeverCull();

            ASSERT_TRUE(graph.End());

            ASSERT_TRUE(device->ExecuteRenderGraph(graph)) << graph.GetResult().message;

            device->FlushRHIThread();

            device->WaitForIdle();

            const HeapVector<Vec4> results = ReadStaticBuffer<Vec4>(readback);

            ASSERT_EQ(results.size(), 64u * 5);

            for (uint32_t index = 0; index < 64; ++index)
            {
                SCOPED_TRACE(index);

                // Less than 0.006 degrees of normal error after actual shader UNORM quantization.
                EXPECT_LT(glm::length(Vec3(results[index * 5]) - Vec3(samples[index].normal)), 0.0001f);

                // The clearcoat tag leaves about 15 bits for the first octahedral coordinate.
                EXPECT_LT(results[index * 5].w, 0.0002f);

                // Forward D32 precision grows quadratically with distance at the 0.001 near plane.
                EXPECT_LT(glm::length(Vec3(results[index * 5 + 1]) - expectedPositions[index]),
                          0.0001f + distance * distance * 0.0001f);

                EXPECT_GT(glm::dot(Vec3(results[index * 5 + 2]), expectedDerivative), 0.9999f);

                // Receiver guide sign (NRD pos.w > 0) must agree strictly with ReceiverPreviousW > 0.
                const Vec4  guideResult = results[index * 5 + 3];
                const float inputW      = samples[index].guideAndAniso.x;
                const bool  expectValid = inputW > 1e-6f;
                EXPECT_EQ(guideResult.x > 0.0f, expectValid);
                EXPECT_EQ(guideResult.y > 0.0f, expectValid);
                if (expectValid)
                {
                    EXPECT_LE(std::abs(guideResult.y - inputW) / inputW, 0.0005f);
                }
                const bool mapped = samples[index].guideAndAniso.y > 0.5f;
                EXPECT_LT(guideResult.z, mapped ? 0.025f : 1e-6f);

                // Anisotropy and coat height/occlusion round-trips.
                const Vec4  anisoCoat   = results[index * 5 + 4];
                const float inputAniso  = samples[index].guideAndAniso.z;
                const float expectAniso = inputAniso < 0.5f / 127.0f ? 0.0f : inputAniso;
                EXPECT_NEAR(anisoCoat.x, expectAniso, 0.009f);
                EXPECT_GT(anisoCoat.y, 0.9995f);
                EXPECT_NEAR(anisoCoat.z, 0.015f, 0.002f);
                EXPECT_NEAR(anisoCoat.w, 0.75f, 1.0f / 255.0f);
            }
        }
    }
}
