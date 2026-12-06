# ==============================================================================
# Pillar 1B: RenderCore Unit (Mock-RHI, CPU-only, ZERO /bigobj) & GPU Suites
# ==============================================================================

# Shared Vulkan test infrastructure
add_library(ZenVulkanTestSupport INTERFACE)
target_link_libraries(ZenVulkanTestSupport INTERFACE volk vma spirv-reflect)

add_library(ZenVulkanTestMain STATIC GPU/VulkanTestMain.cpp)
target_link_libraries(ZenVulkanTestMain PUBLIC ZenCore gtest ZenVulkanTestSupport)

# ------------------------------------------------------------------------------
# 1. Modular CPU / Mock-RHI Suite (Label: unit, target < 5 s)
# ------------------------------------------------------------------------------
add_executable(RenderCoreUnitTest
    Unit/RenderCoreUnitFixture.cpp
    Unit/RDGResourceAndUploadTests.cpp
    Unit/RDGBarrierAndHazardTests.cpp
    Unit/RDGDependencyAndPoolTests.cpp
    Unit/RDGPlanAndPipelineTests.cpp
    Unit/RDGScheduleAndSubmissionTests.cpp
    Unit/RenderDeviceAndSceneUnitTests.cpp
    Unit/GIGraphUnitTests.cpp
    Unit/RDGMetricsTests.cpp
    Unit/RDGProfilingTests.cpp
    Unit/VoxelResourcePlanningTests.cpp
    Unit/VoxelGISettingsTests.cpp
)
target_include_directories(RenderCoreUnitTest PRIVATE
    "${ZEN_ENGINE_SOURCE_DIR}/ZenCore/Include"
    "${CMAKE_CURRENT_SOURCE_DIR}/Unit"
)
target_compile_definitions(RenderCoreUnitTest PRIVATE
    $<TARGET_PROPERTY:ZenCore,INTERFACE_COMPILE_DEFINITIONS>
)
target_link_libraries(RenderCoreUnitTest PRIVATE
    ZenRenderCoreTestSources
    ZenRHI::TestSupport
    spdlog::spdlog
    gli
    glm
    spirv-reflect
)
add_dependencies(RenderCoreUnitTest SpvShaders)
add_test(NAME RenderCoreUnitTest COMMAND RenderCoreUnitTest)
set_tests_properties(RenderCoreUnitTest PROPERTIES LABELS "unit" TIMEOUT 120)

add_executable(ResourceOwnershipTest Unit/ResourceOwnershipTests.cpp)
target_link_libraries(ResourceOwnershipTest PRIVATE ZenCore GTest::gtest_main)
add_test(NAME ResourceOwnershipTest COMMAND ResourceOwnershipTest)
set_tests_properties(ResourceOwnershipTest PROPERTIES LABELS "unit" TIMEOUT 60)

if(NOT ZEN_RHI_USE_INSTALLED)
    add_executable(EngineShaderReflectionTest Unit/EngineShaderReflectionTests.cpp)
    target_include_directories(EngineShaderReflectionTest PRIVATE "${ZEN_RHI_SOURCE_DIR}/src")
    target_link_libraries(EngineShaderReflectionTest PRIVATE ZenCore gtest_main ZenVulkanTestSupport)
    add_dependencies(EngineShaderReflectionTest SpvShaders)
    add_test(NAME EngineShaderReflectionTest COMMAND EngineShaderReflectionTest)
    set_tests_properties(EngineShaderReflectionTest PROPERTIES LABELS "unit" TIMEOUT 60)
endif()

# ------------------------------------------------------------------------------
# 2. Compact Shared-Device GPU Execution Suite (Label: gpu, target < 45 s)
# ------------------------------------------------------------------------------
set(GPU_READBACK_SHADERS)
foreach(SHADER scene_gbuffer_readback scene_indirect_readback)
    set(OUTPUT "${ZEN_ENGINE_SOURCE_DIR}/Data/SpvShaders/Tests/${SHADER}.comp.spv")
    add_custom_command(OUTPUT "${OUTPUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ZEN_ENGINE_SOURCE_DIR}/Data/SpvShaders/Tests"
        COMMAND ${GLSL_VALIDATOR} --target-env spirv1.3 -V
                "${CMAKE_CURRENT_SOURCE_DIR}/GPU/Shaders/${SHADER}.comp"
                -o "${OUTPUT}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/GPU/Shaders/${SHADER}.comp" VERBATIM)
    list(APPEND GPU_READBACK_SHADERS "${OUTPUT}")
endforeach()
add_custom_target(RenderCoreGPUTestShaders DEPENDS ${GPU_READBACK_SHADERS})

add_executable(RenderCoreGPUTest
    GPU/RenderCoreGPUFixture.cpp
    GPU/SceneGeometryAndTLASTests.cpp
    GPU/OpacityMicromapGPUTests.cpp
    GPU/GIContractGPUTests.cpp
    GPU/RasterAndCullingGPUTests.cpp
)
target_include_directories(RenderCoreGPUTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/GPU")
target_link_libraries(RenderCoreGPUTest PRIVATE ZenCore ZenVulkanTestMain)
add_dependencies(RenderCoreGPUTest SpvShaders RenderCoreGPUTestShaders)
add_test(NAME RenderCoreGPUTest COMMAND RenderCoreGPUTest)
set_tests_properties(RenderCoreGPUTest PROPERTIES LABELS "gpu;vulkan" TIMEOUT 180)

# Engine-boundary BC7/BC5/array GPU texture upload & sampling tests
set(ASSET_UPLOAD_SHADER_PATH "${CMAKE_CURRENT_BINARY_DIR}/asset-upload-shaders/")
set(ASSET_UPLOAD_SHADER_BINARIES)
foreach(SHADER scene_array_views.comp scene_spatial_views.comp scene_normal_sampling.comp)
    set(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/GPU/AssetUpload/Shaders/${SHADER}")
    set(OUTPUT "${ASSET_UPLOAD_SHADER_PATH}${SHADER}.spv")
    add_custom_command(OUTPUT "${OUTPUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ASSET_UPLOAD_SHADER_PATH}"
        COMMAND ${GLSL_VALIDATOR} --target-env spirv1.3 -V "${SOURCE}"
                "-I${ZEN_ENGINE_SOURCE_DIR}/ZenCore/Include"
                "-I${ZEN_ENGINE_SOURCE_DIR}/Data/Shaders"
                "-I${ZEN_RHI_INCLUDE_DIR}"
                -o "${OUTPUT}" --depfile "${OUTPUT}.d"
        DEPENDS "${SOURCE}"
                "${ZEN_ENGINE_SOURCE_DIR}/Data/Shaders/Common/material.glsl"
                "${ZEN_ENGINE_SOURCE_DIR}/Data/Shaders/Common/bindless_heap.glsl"
                "${ZEN_RHI_INCLUDE_DIR}/ZenRHI/Shader/Bindless.h"
        DEPFILE "${OUTPUT}.d" VERBATIM)
    list(APPEND ASSET_UPLOAD_SHADER_BINARIES "${OUTPUT}")
endforeach()
add_custom_target(AssetUploadGPUTestShaders DEPENDS ${ASSET_UPLOAD_SHADER_BINARIES})

add_executable(AssetUploadGPUTest GPU/AssetUpload/AssetUploadGPUTests.cpp)
target_include_directories(AssetUploadGPUTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/GPU/AssetUpload")
target_link_libraries(AssetUploadGPUTest PRIVATE ZenCore ZenVulkanTestMain ZenRHI::TestSupport)
target_compile_definitions(AssetUploadGPUTest PRIVATE RDG_REFLECTION_TEST_PATH="${ASSET_UPLOAD_SHADER_PATH}")
add_dependencies(AssetUploadGPUTest SpvShaders AssetUploadGPUTestShaders)
add_test(NAME AssetUploadGPUTest COMMAND AssetUploadGPUTest)
set_tests_properties(AssetUploadGPUTest PROPERTIES LABELS "gpu;vulkan" TIMEOUT 180)

if(NOT ZEN_RHI_USE_INSTALLED)
    add_executable(PresentationAndBindlessGPUTest
        "${ZEN_RHI_SOURCE_DIR}/tests/VulkanValidationProbe.cpp"
        GPU/Presentation/VulkanPresentationReviewTests.cpp
        GPU/Presentation/RHIWindowThreadingTests.cpp
        GPU/Presentation/VulkanPipelineIntegrationTests.cpp
        GPU/Presentation/BindlessSceneCapacityIntegrationTests.cpp
    )
    target_include_directories(PresentationAndBindlessGPUTest PRIVATE
        "${ZEN_RHI_SOURCE_DIR}/src"
        "${ZEN_RHI_SOURCE_DIR}/tests"
        "${ZEN_ENGINE_SOURCE_DIR}/ZenCore/Source"
        "${CMAKE_CURRENT_SOURCE_DIR}/GPU/Presentation"
    )
    target_link_libraries(PresentationAndBindlessGPUTest PRIVATE
        ZenCore
        ZenVulkanTestMain
        ZenRHI::TestSupport
        ZenWindowBackendInternal
    )
    target_compile_definitions(PresentationAndBindlessGPUTest PRIVATE
        ZENRHI_TEST_SHADER_DIR="${ZEN_ENGINE_SOURCE_DIR}/Data/SpvShaders/"
    )
    add_dependencies(PresentationAndBindlessGPUTest SpvShaders)
    add_test(NAME PresentationAndBindlessGPUTest COMMAND PresentationAndBindlessGPUTest)
    set_tests_properties(PresentationAndBindlessGPUTest PROPERTIES LABELS "gpu;vulkan" TIMEOUT 180)
endif()
