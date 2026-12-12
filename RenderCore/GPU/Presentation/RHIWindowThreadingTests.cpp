#if defined(ZEN_WIN32)
#    include "ZenRHI/RHIThread.h"
#    include "Platform/NativeWindow.h"
#    include <Windows.h>
#    include "NativeWindowTestAccess.h"
#    include <gtest/gtest.h>

namespace
{
using namespace zen;

void RHIWindowTestFence() {}

struct RHIResizeObserver
{
    explicit RHIResizeObserver(RHIThread& worker) : thread(worker) {}

    void OnResize(uint32_t newWidth, uint32_t newHeight)
    {
        ++calls;

        duringWait |= waiting;

        width       = newWidth;

        height      = newHeight;

        // Application resize handlers can synchronously recreate their viewport.
        // This would re-enter the RHI wait if called from its sent window message.
        thread.Invoke(&RHIWindowTestFence);
    }

    RHIThread& thread;
    uint32_t   calls{0};
    uint32_t   width{0};
    uint32_t   height{0};
    bool       waiting{false};
    bool       duringWait{false};
};

uint32_t SendRHIResizeMessages(HWND window)
{
    uint32_t delivered = 0;

    for (const SIZE size : {SIZE{320, 200}, SIZE{340, 210}})
    {
        RECT outer{0, 0, size.cx, size.cy};

        AdjustWindowRectEx(&outer, DWORD(GetWindowLongPtrW(window, GWL_STYLE)), FALSE,
                           DWORD(GetWindowLongPtrW(window, GWL_EXSTYLE)));

        if (SetWindowPos(window, nullptr, 0, 0, outer.right - outer.left, outer.bottom - outer.top,
                         SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE))
        {
            ++delivered;
        }
    }

    return delivered;
}
} // namespace

TEST(RHIWindowThreadingTest, SentResizesDeferAndCoalesceCallbacksUntilWindowUpdate)
{
    platform::WindowConfig config;

    config.visible   = false;

    config.width     = 96;

    config.height    = 80;

    config.resizable = true;

    platform::NativeWindow window(config);

    window.Update();

    RHIThread thread;

    thread.Start(RHIExecutionMode::eThreaded);

    RHIResizeObserver observer(thread);

    window.SetOnResize(std::bind_front(&RHIResizeObserver::OnResize, &observer));

    observer.waiting         = true;

    const uint32_t delivered = thread.Invoke(&SendRHIResizeMessages, GetTestWindowHandle(window));

    observer.waiting         = false;

    EXPECT_EQ(delivered, 2u);

    EXPECT_EQ(observer.calls, 0u);

    EXPECT_EQ(window.GetExtent2D().width, 340u);

    EXPECT_EQ(window.GetExtent2D().height, 210u);

    window.Update();

    EXPECT_EQ(observer.calls, 1u);

    EXPECT_FALSE(observer.duringWait);

    EXPECT_EQ(observer.width, 340u);

    EXPECT_EQ(observer.height, 210u);

    window.Update();

    EXPECT_EQ(observer.calls, 1u);

    window.SetOnResize({});

    thread.Stop();
}
#endif

#include "ZenRHI/RHICommandListExecutor.h"
#include "Graphics/RenderCore/V2/RenderConfig.h"
#include "ZenRHI/TestSupport/ScopedVulkanCall.h"
#include <volk.h>
#include "Platform/NativeWindow.h"
#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

namespace
{
using namespace zen;

void DelayRHIThread()
{
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

struct RecreationSurfaceLoss
{
    static inline PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR capabilities{};
    static inline PFN_vkCreateSwapchainKHR                      create{};
    static inline uint32_t                                      failuresRemaining{};
    static inline bool                                          failCreation{};

    static VKAPI_ATTR VkResult VKAPI_CALL Capabilities(VkPhysicalDevice          device,
                                                       VkSurfaceKHR              surface,
                                                       VkSurfaceCapabilitiesKHR* output)
    {
        VkResult result = VK_ERROR_SURFACE_LOST_KHR;
        if (!failCreation && failuresRemaining != 0)
        {
            --failuresRemaining;
        }
        else
        {
            result = capabilities(device, surface, output);
        }
        return result;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL Create(VkDevice                        device,
                                                 const VkSwapchainCreateInfoKHR* info,
                                                 const VkAllocationCallbacks*    allocator,
                                                 VkSwapchainKHR*                 output)
    {
        VkResult result = VK_ERROR_SURFACE_LOST_KHR;
        if (failCreation && failuresRemaining != 0)
        {
            --failuresRemaining;
            *output = VK_NULL_HANDLE;
        }
        else
        {
            result = create(device, info, allocator, output);
        }
        return result;
    }
};

class RHIWindowSurfaceIntegrationTest : public testing::TestWithParam<RHIExecutionMode>
{
protected:
    static VKAPI_ATTR VkResult VKAPI_CALL CreateSwapchain(VkDevice                        device,
                                                          const VkSwapchainCreateInfoKHR* info,
                                                          const VkAllocationCallbacks*    allocator,
                                                          VkSwapchainKHR*                 output)
    {
        creationThread = std::this_thread::get_id();

        oldSwapchain   = info->oldSwapchain;

        ++creations;

        return originalCreate(device, info, allocator, output);
    }

    static VKAPI_ATTR VkResult VKAPI_CALL LoseSurface(VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t*)
    {
        return VK_ERROR_SURFACE_LOST_KHR;
    }

    static VKAPI_ATTR void VKAPI_CALL CountSurfaceDestruction(VkInstance                   instance,
                                                              VkSurfaceKHR                 surface,
                                                              const VkAllocationCallbacks* allocator)
    {
        ++surfaceDestructions;

        originalDestroySurface(instance, surface, allocator);
    }

    static inline PFN_vkDestroySurfaceKHR originalDestroySurface{};
    static inline std::atomic<uint32_t>   surfaceDestructions{0};

    void SetUp() override
    {
        platform::WindowConfig config;

        config.visible       = false;

        config.width         = 96;

        config.height        = 80;

        config.resizable     = true;

        window               = std::make_unique<platform::NativeWindow>(config);

        DynamicRHI* backend  = CreateRHI(rc::RenderConfig::GetInstance().rhiDevice);

        executor             = ZEN_NEW() RHICommandListExecutor(backend, GetParam());

        originalCreate       = vkCreateSwapchainKHR;

        originalAcquire      = vkAcquireNextImageKHR;

        creations            = 0;

        vkCreateSwapchainKHR = &CreateSwapchain;

        ownerThread          = std::this_thread::get_id();

        rhiThread            = executor->GetRuntime().thread.Invoke([] { return std::this_thread::get_id(); });
    }

    void TearDown() override
    {
        if (executor != nullptr)
        {
            executor->WaitDeviceIdle();

            if (viewport != nullptr)
            {
                executor->DestroyViewport(viewport);
            }

            vkCreateSwapchainKHR  = originalCreate;

            vkAcquireNextImageKHR = originalAcquire;

            executor->Destroy();

            ZEN_DELETE(executor);
        }

        window.reset();
    }

    void CreateViewport(uint32_t width = 96, uint32_t height = 80)
    {
        viewport = executor->CreateViewport(window->GetRHIWindowHandle(), width, height, false);

        // Publish the backbuffer initialization submission before snapshotting cached serials.
        executor->WaitDeviceIdle();
    }

    RHICommandListPtr RecordFrame()
    {
        RHICommandListPtr commands(RHICommandList::Create(executor->GetCommandContext(RHICommandContextType::eGraphics)));

        RHIRenderingLayout layout{};

        layout.SetRenderArea(0, 0, viewport->GetWidth(), viewport->GetHeight());

        layout.AddColorRenderTarget(viewport->GetSwapchainFormat(), viewport->GetColorBackBuffer(),
                                    RHIRenderTargetLoadOp::eClear, RHIRenderTargetStoreOp::eStore);

        commands->BeginRendering(&layout);

        commands->EndRendering();

        return commands;
    }

    static inline PFN_vkCreateSwapchainKHR  originalCreate{};
    static inline std::thread::id           creationThread;
    static inline VkSwapchainKHR            oldSwapchain{};
    static inline uint32_t                  creations{0};
    static inline PFN_vkAcquireNextImageKHR originalAcquire{};
    std::thread::id                         ownerThread;
    std::thread::id                         rhiThread;
    std::unique_ptr<platform::NativeWindow> window;
    RHICommandListExecutor*                 executor{nullptr};
    RHIViewport*                            viewport{nullptr};
};
} // namespace

TEST_P(RHIWindowSurfaceIntegrationTest, CreatesSurfaceOnWindowThreadAndSwapchainOnRHI)
{
    if (GetParam() == RHIExecutionMode::eThreaded)
    {
        EXPECT_NE(ownerThread, rhiThread);
    }

    CreateViewport();

    ASSERT_NE(viewport, nullptr);

    EXPECT_EQ(creations, 1u);

    EXPECT_EQ(creationThread, rhiThread);

    EXPECT_EQ(oldSwapchain, VK_NULL_HANDLE);

    viewport->Resize(112, 96);

    EXPECT_EQ(creations, 2u);

    EXPECT_EQ(creationThread, rhiThread);

    EXPECT_NE(oldSwapchain, VK_NULL_HANDLE);
}

// The owner destroys its native window as soon as DestroyViewport returns, so the surface
// must already be gone by then, even while the RHI thread is finishing earlier work.
TEST_P(RHIWindowSurfaceIntegrationTest, DestroyViewportReleasesTheSurfaceBeforeReturning)
{
    CreateViewport();

    ASSERT_NE(viewport, nullptr);

    originalDestroySurface = vkDestroySurfaceKHR;

    surfaceDestructions    = 0;

    test::ScopedVulkanCall<PFN_vkDestroySurfaceKHR> counted(vkDestroySurfaceKHR, &CountSurfaceDestruction);

    executor->GetRuntime().thread.Dispatch(&DelayRHIThread);

    executor->DestroyViewport(viewport);

    viewport = nullptr;

    EXPECT_EQ(surfaceDestructions.load(), 1u);
}

TEST_P(RHIWindowSurfaceIntegrationTest, SurfaceLossReturnsToWindowThreadBeforeRebuilding)
{
    CreateViewport();

    ASSERT_NE(viewport, nullptr);

    vkAcquireNextImageKHR = &LoseSurface;

    executor->GetRuntime().thread.Invoke(&RHIViewport::PrepareForPresent, viewport, nullptr);

    vkAcquireNextImageKHR = originalAcquire;

    ASSERT_TRUE(viewport->NeedsRecreation());

    executor->WaitDeviceIdle();

    viewport->Resize(96, 80);

    EXPECT_EQ(creations, 2u);

    EXPECT_EQ(creationThread, rhiThread);

    EXPECT_EQ(oldSwapchain, VK_NULL_HANDLE);

    EXPECT_FALSE(viewport->NeedsRecreation());

    EXPECT_FALSE(executor->AreSubmissionsBlocked());
}

TEST_P(RHIWindowSurfaceIntegrationTest, SurfaceLossDuringRecreationReplacesSurfaceAndRetries)
{
    CreateViewport();
    ASSERT_NE(viewport, nullptr);
    RecreationSurfaceLoss::capabilities = vkGetPhysicalDeviceSurfaceCapabilitiesKHR;
    RecreationSurfaceLoss::create       = vkCreateSwapchainKHR;
    for (bool failCreation : {false, true})
    {
        SCOPED_TRACE(failCreation);
        RecreationSurfaceLoss::failCreation      = failCreation;
        RecreationSurfaceLoss::failuresRemaining = 1;
        test::ScopedVulkanCall capabilities(vkGetPhysicalDeviceSurfaceCapabilitiesKHR, &RecreationSurfaceLoss::Capabilities);
        test::ScopedVulkanCall create(vkCreateSwapchainKHR, &RecreationSurfaceLoss::Create);
        viewport->Resize(96, 80);
        EXPECT_EQ(RecreationSurfaceLoss::failuresRemaining, 0u);
        EXPECT_EQ(oldSwapchain, VK_NULL_HANDLE);
        EXPECT_EQ(creationThread, rhiThread);
        ASSERT_NE(viewport->GetColorBackBuffer(), nullptr);
        EXPECT_FALSE(viewport->NeedsRecreation());
        EXPECT_FALSE(executor->AreSubmissionsBlocked());
        RHICommandListPtr    commands = RecordFrame();
        const RHIBatchResult result   = executor->SubmitFrame(*commands, viewport).Wait();
        EXPECT_EQ(result.submission, RHISubmissionResult::eSuccess);
        EXPECT_TRUE(result.presentation.presented);
    }
}

TEST_P(RHIWindowSurfaceIntegrationTest, RepeatedRecreationSurfaceLossRemainsPending)
{
    CreateViewport();
    ASSERT_NE(viewport, nullptr);
    RecreationSurfaceLoss::capabilities      = vkGetPhysicalDeviceSurfaceCapabilitiesKHR;
    RecreationSurfaceLoss::failCreation      = false;
    RecreationSurfaceLoss::failuresRemaining = 2;
    {
        test::ScopedVulkanCall capabilities(vkGetPhysicalDeviceSurfaceCapabilitiesKHR, &RecreationSurfaceLoss::Capabilities);
        viewport->Resize(96, 80);
    }
    EXPECT_EQ(RecreationSurfaceLoss::failuresRemaining, 0u);
    EXPECT_EQ(viewport->GetColorBackBuffer(), nullptr);
    EXPECT_TRUE(viewport->NeedsRecreation());
    EXPECT_FALSE(executor->AreSubmissionsBlocked());
    viewport->Resize(96, 80);
    EXPECT_NE(viewport->GetColorBackBuffer(), nullptr);
    EXPECT_FALSE(viewport->NeedsRecreation());
    EXPECT_FALSE(executor->AreSubmissionsBlocked());
}

TEST_P(RHIWindowSurfaceIntegrationTest, ZeroExtentDefersSwapchainUntilRestore)
{
    CreateViewport(0, 0);

    ASSERT_NE(viewport, nullptr);

    EXPECT_EQ(creations, 0u);

    viewport->Resize(96, 80);

    EXPECT_EQ(creations, 1u);

    EXPECT_EQ(creationThread, rhiThread);

    viewport->Resize(0, 0);

    EXPECT_EQ(creations, 1u);

    viewport->Resize(96, 80);

    EXPECT_EQ(creations, 2u);

    EXPECT_NE(oldSwapchain, VK_NULL_HANDLE);
}

INSTANTIATE_TEST_SUITE_P(ExecutionModes,
                         RHIWindowSurfaceIntegrationTest,
                         testing::Values(RHIExecutionMode::eInline, RHIExecutionMode::eThreaded));
