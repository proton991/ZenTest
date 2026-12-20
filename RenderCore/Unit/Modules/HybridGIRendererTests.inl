TEST(HybridGIRenderer, SkyLightNeedsEnvironmentLightingAndALitEnvironment)
{
    VoxelGISettings  settings;
    SceneUniformData scene;
    settings.environmentLighting = true;
    scene.environment            = Vec4(1.0f, 0.0f, 1.0f, 1.0f);
    EXPECT_TRUE(HybridGIRenderer::HasSkyLight(settings, scene));
    // The skybox's visibility does not light anything.
    scene.environment.w = 0.0f;
    EXPECT_TRUE(HybridGIRenderer::HasSkyLight(settings, scene));
    scene.environment.z = 0.0f;
    EXPECT_FALSE(HybridGIRenderer::HasSkyLight(settings, scene));
    scene.environment = Vec4(0.0f, 0.0f, 1.0f, 1.0f);
    EXPECT_FALSE(HybridGIRenderer::HasSkyLight(settings, scene));
    scene.environment            = Vec4(1.0f, 0.0f, 1.0f, 1.0f);
    settings.environmentLighting = false;
    EXPECT_FALSE(HybridGIRenderer::HasSkyLight(settings, scene));
}
