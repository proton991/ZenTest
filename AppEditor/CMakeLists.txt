# ==============================================================================
# Consolidated App, Platform, Editor, and UI Test Suites
# ==============================================================================

# --- Core CPU Unit Tests (Label: unit) ---
add_executable(AppCoreUnitTest
    Core/ConfigLoaderTests.cpp
    Core/InputControllerTests.cpp
    Core/CameraInputTests.cpp
    Core/CleanupRegressionTests.cpp
)
target_include_directories(AppCoreUnitTest PRIVATE "${ZEN_ENGINE_SOURCE_DIR}/ZenCore/Source")
target_link_libraries(AppCoreUnitTest PRIVATE ZenCore gtest_main)
add_test(NAME AppCoreUnitTest COMMAND AppCoreUnitTest)
set_tests_properties(AppCoreUnitTest PROPERTIES LABELS "unit" TIMEOUT 60)

add_executable(RuntimeLaunchTest
    Core/RuntimeLaunchTests.cpp
    Core/CameraPathTests.cpp
    "${ZEN_ENGINE_SOURCE_DIR}/ZenApp/CameraPath.cpp"
    "${ZEN_ENGINE_SOURCE_DIR}/ZenApp/LightPath.cpp"
    "${ZEN_ENGINE_SOURCE_DIR}/ZenApp/RuntimeJson.cpp"
)
target_include_directories(RuntimeLaunchTest PRIVATE "${ZEN_ENGINE_SOURCE_DIR}")
target_link_libraries(RuntimeLaunchTest PRIVATE ZenCore ZenRHI::TestSupport gtest_main simdjson)
add_test(NAME RuntimeLaunchTest COMMAND RuntimeLaunchTest)
set_tests_properties(RuntimeLaunchTest PROPERTIES LABELS "unit" TIMEOUT 30)

if(ZEN_BUILD_ASSET_TOOLS)
    add_executable(SceneAssemblyTest Core/SceneAssemblyTests.cpp)
    target_include_directories(SceneAssemblyTest PRIVATE "${ZEN_ENGINE_SOURCE_DIR}/ZenCore/Source")
    target_link_libraries(SceneAssemblyTest PRIVATE ZenCore ZenAsset::Processor gtest_main)
    add_test(NAME SceneAssemblyTest COMMAND SceneAssemblyTest)
    set_tests_properties(SceneAssemblyTest PROPERTIES LABELS "unit;asset" TIMEOUT 120)
    if(Python3_Interpreter_FOUND AND TARGET ZenAsset::Compiler)
        add_test(NAME WorldBuildTest COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/Core/WorldBuildTests.py" "$<TARGET_FILE:ZenAsset::Compiler>")
        set_tests_properties(WorldBuildTest PROPERTIES LABELS "unit;asset" TIMEOUT 60)
    endif()
endif()

add_executable(WindowPlatformTest Core/WindowPlatformTests.cpp)
target_include_directories(WindowPlatformTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/Core")
target_link_libraries(WindowPlatformTest PRIVATE ZenCore ZenWindowBackendInternal ZenVulkanTestMain)
add_test(NAME WindowPlatformTest COMMAND WindowPlatformTest)
set_tests_properties(WindowPlatformTest PROPERTIES LABELS "gpu;native" TIMEOUT 60)

if(TARGET ZenApp)
    add_test(NAME ZenAppStartupOptions
        COMMAND ${CMAKE_COMMAND} "-DZEN_APP=$<TARGET_FILE:ZenApp>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/Core/CheckStartupOptions.cmake")
    set_tests_properties(ZenAppStartupOptions PROPERTIES LABELS "unit" TIMEOUT 30)

    if(ZEN_BUILD_ASSET_TOOLS)
        add_executable(MakeRuntimeFixture Core/MakeRuntimeFixture.cpp)
        target_link_libraries(MakeRuntimeFixture PRIVATE ZenEngineAssetTools)
        target_compile_definitions(MakeRuntimeFixture PRIVATE
            ZEN_RUNTIME_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/Editor/Fixtures/inspection.gltf")
        add_test(NAME ZenAppCacheInputAliases
            COMMAND ${CMAKE_COMMAND} -DZEN_APP=$<TARGET_FILE:ZenApp> -DFIXTURE=$<TARGET_FILE:MakeRuntimeFixture>
                    -DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/cache-input-aliases
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/Core/CacheInputAliases.cmake)
        set_tests_properties(ZenAppCacheInputAliases PROPERTIES LABELS "gpu" TIMEOUT 45)
    endif()
endif()

# --- ZenUI Unit & Native Tests ---
if(TARGET ZenUI)
    add_executable(UIDrawPacketTest
        UI/UIDrawPacketTests.cpp
        UI/LightingBackendControlsTests.cpp
    )
    target_link_libraries(UIDrawPacketTest PRIVATE ZenImGui gtest_main)
    add_test(NAME UIDrawPacketTest COMMAND UIDrawPacketTest)
    set_tests_properties(UIDrawPacketTest PROPERTIES LABELS "unit" TIMEOUT 60)

    add_executable(UIRenderingTest UI/UIRenderingTests.cpp UI/UIShaderReflectionTests.cpp)
    target_link_libraries(UIRenderingTest PRIVATE ZenUI ZenImGui ZenVulkanTestMain)
    add_test(NAME UIRenderingContractTest COMMAND UIRenderingTest --gtest_filter=UIRenderingContract.*)
    set_tests_properties(UIRenderingContractTest PROPERTIES LABELS "unit" TIMEOUT 60)
    add_test(NAME UIRenderingNativeTest COMMAND UIRenderingTest --gtest_filter=*UIRenderingNative*)
    set_tests_properties(UIRenderingNativeTest PROPERTIES LABELS "gpu;vulkan" TIMEOUT 120)

    if(ZEN_WINDOW_BACKEND STREQUAL "SDL3")
        add_executable(UIPlatformTest UI/UIPlatformTests.cpp)
        target_link_libraries(UIPlatformTest PRIVATE ZenImGui ZenWindowBackendInternal gtest_main)
        if(WIN32)
            target_link_libraries(UIPlatformTest PRIVATE dwmapi)
        endif()
        add_test(NAME UIPlatformTest COMMAND UIPlatformTest)
        set_tests_properties(UIPlatformTest PROPERTIES LABELS "gpu;native" TIMEOUT 60)
    endif()
endif()

# --- ZenEditor Unit & Native Tests ---
if(TARGET zen_editor AND TARGET MakeRuntimeFixture)
    add_test(NAME EditorPipelineCache
        COMMAND ${CMAKE_COMMAND} "-DEDITOR=$<TARGET_FILE:zen_editor>" "-DFIXTURE=$<TARGET_FILE:MakeRuntimeFixture>"
                "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/editor-pipeline-cache"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/Editor/PipelineCache.cmake")
    set_tests_properties(EditorPipelineCache PROPERTIES LABELS "gpu;vulkan" TIMEOUT 120)
endif()

if(TARGET ZenEditorModel)
    add_executable(EditorModelTest
        Editor/EditorModelTests.cpp
        Editor/RenderGraphCaptureTests.cpp
        Editor/InspectorNavigationTests.cpp
        Editor/EnvironmentTests.cpp
        Editor/RenderingSettingsTests.cpp
    )
    target_include_directories(EditorModelTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/Editor")
    target_link_libraries(EditorModelTest PRIVATE ZenEditorModel gtest_main)
    target_compile_definitions(EditorModelTest PRIVATE ZEN_EDITOR_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/Editor/Fixtures/")
    add_test(NAME EditorModelTest COMMAND EditorModelTest)
    set_tests_properties(EditorModelTest PROPERTIES LABELS "unit" TIMEOUT 60)

    add_executable(EditorInputTest
        Editor/EditorInputTests.cpp
        Editor/RenderGraphViewTests.cpp
        Editor/LightMoveWidgetTests.cpp
        Editor/InspectorNavigationWidgetTests.cpp
        Editor/SceneLoadingDialogTests.cpp
    )
    target_link_libraries(EditorInputTest PRIVATE ZenEditorUI gtest_main)
    target_include_directories(EditorInputTest PRIVATE
        "${ZEN_ENGINE_SOURCE_DIR}/ZenEditor/ImGui/Source"
        "${CMAKE_CURRENT_SOURCE_DIR}/Editor"
    )
    target_compile_definitions(EditorInputTest PRIVATE ZEN_EDITOR_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/Editor/Fixtures/")
    add_test(NAME EditorInputTest COMMAND EditorInputTest)
    set_tests_properties(EditorInputTest PROPERTIES LABELS "unit" TIMEOUT 30)

    add_executable(AssetPreprocessorTest Editor/AssetPreprocessorTests.cpp)
    target_link_libraries(AssetPreprocessorTest PRIVATE ZenEditorServices ZenAsset::Reader gtest_main)
    add_test(NAME AssetPreprocessorTest COMMAND AssetPreprocessorTest)
    set_tests_properties(AssetPreprocessorTest PROPERTIES LABELS "unit" TIMEOUT 90)

    if(WIN32)
        add_executable(EditorWindowChromeTest Editor/EditorWindowChromeTests.cpp)
        target_link_libraries(EditorWindowChromeTest PRIVATE ZenEditorPlatform gtest_main ZenWindowBackendInternal)
        target_include_directories(EditorWindowChromeTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/Core")
        add_test(NAME EditorWindowChromeTest COMMAND EditorWindowChromeTest)
        set_tests_properties(EditorWindowChromeTest PROPERTIES LABELS "gpu;native" TIMEOUT 30)
    endif()

    if(APPLE)
        add_executable(EditorMenuBarTest Editor/EditorMenuBarTests.mm)
        target_link_libraries(EditorMenuBarTest PRIVATE ZenEditorPlatform ZenWindowBackendInternal gtest_main "-framework AppKit")
        add_test(NAME EditorMenuBarTest COMMAND EditorMenuBarTest)
        set_tests_properties(EditorMenuBarTest PROPERTIES LABELS "gpu;native" TIMEOUT 30)
        if(ZEN_WINDOW_BACKEND STREQUAL "SDL3")
            set_tests_properties(EditorMenuBarTest PROPERTIES ENVIRONMENT "SDL_VULKAN_LIBRARY=${Vulkan_LIBRARY}")
        endif()
    endif()

    add_executable(EditorRenderingTest Editor/EditorRenderingTests.cpp)
    target_include_directories(EditorRenderingTest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/Editor")
    target_link_libraries(EditorRenderingTest PRIVATE ZenVulkanTestSupport ZenEditorServices ZenAsset::Processor gtest_main)
    target_compile_definitions(EditorRenderingTest PRIVATE
        ZEN_EDITOR_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/Editor/Fixtures/"
        ZEN_EDITOR_SHARED_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/Editor/SharedFixtures/"
    )
    add_test(NAME EditorRenderingTest COMMAND EditorRenderingTest)
    set_tests_properties(EditorRenderingTest PROPERTIES LABELS "gpu;vulkan" TIMEOUT 300)

    add_executable(EditorPreviewTest Editor/EditorPreviewTests.cpp)
    target_include_directories(EditorPreviewTest PRIVATE
        "${ZEN_ENGINE_SOURCE_DIR}/ZenEditor/ImGui/Source"
        "${ZEN_ENGINE_SOURCE_DIR}/ZenEditor/App"
        "${CMAKE_CURRENT_SOURCE_DIR}/Editor"
    )
    target_link_libraries(EditorPreviewTest PRIVATE ZenEditorPreviewSources ZenEditorUI gtest_main)
    target_compile_definitions(EditorPreviewTest PRIVATE ZEN_EDITOR_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/Editor/Fixtures/")
    add_test(NAME EditorPreviewTest COMMAND EditorPreviewTest)
    set_tests_properties(EditorPreviewTest PROPERTIES LABELS "gpu;vulkan" TIMEOUT 120)
endif()
