# ZenTest

ZenTest owns the unified verification, rendering-correctness playground, and cross-component test architecture for ZenEngine. Low-level library suites stay in their own repositories (`ZenFoundation/Tests`, `ZenAssetProcessor/Tests`, and `ZenRHI/Tests`).

## Architecture

| Pillar | Location | CTest Labels | Purpose |
|---|---|---|---|
| **RHI & Vulkan Contracts** | `ZenRHI/Tests/` | `unit`, `gpu`, `policy` | Core RHI thread/executor/timing, SPIR-V reflection, Vulkan lifetimes, VMA block aliasing, BC4/BC5/BC7/HDR/3D/cube transfers, public API checks. |
| **RenderCore Unit** | `ZenTest/RenderCore/Unit/` | `unit` | Modular Mock-RHI suites (zero `/bigobj`): RDG scheduling, hazards, pooling, uploads, ray-traced GI graph invariants, shader reflection, ownership. |
| **RenderCore GPU** | `ZenTest/RenderCore/GPU/` | `gpu`, `vulkan` | Shared-`VkDevice` Vulkan integration suites (`RenderCoreGPUTest`, `AssetUploadGPUTest`, `PresentationAndBindlessGPUTest`) with Vulkan validation & 0 VMA leaks. Set `ZENTEST_GPU_FULL_MATRIX=1` for the full 4-mode execution matrix. |
| **App, Editor & UI** | `ZenTest/AppEditor/` | `unit`, `gpu`, `native`, `vulkan` | Consolidated runtime, camera/light path, asset assembly, window/platform, UI, and editor suites. |
| **Visual & Perf Playgrounds** | `ZenTest/Playgrounds/` (`PG01`–`PG08`) + `ZenTest/Runner/` | `visual`, `perf` | 8 orthogonal procedural + specimen playgrounds evaluated with NVIDIA FLIP, Wang SSIM, UE5 local/global block error, chromatic/black-hole anomaly guards, exact projected glTF node masks, cached Mitsuba 3 CUDA ground-truth references, and `ZenApp --profile` GPU/VRAM budgets. |
| **Runner Self-Tests & Policy** | `ZenTest/SelfTests/` + `Tools/` | `unit`, `policy` | Regression tests for metrics, masks, perf log parsing, exception scanning, and line endings. |

## Quick Start

Initialize submodules (`git submodule update --init --recursive`) and configure from the ZenEngine root:

```sh
cmake --preset x64-windows-msvc-release
cmake --build --preset x64-windows-msvc-release
```

Run tiers via CTest or the unified Python orchestrator (`build/venv/Scripts/python.exe` with `Tools/requirements-gi-quality.txt` installed):

```sh
# Fast CPU unit + policy checks
ctest --test-dir build/x64-windows-msvc-release -L unit --output-on-failure

# Real Vulkan GPU suites (validation required)
ctest --test-dir build/x64-windows-msvc-release -L gpu --output-on-failure

# Visual playgrounds (PG01-PG07) and perf micro-benches (PG08)
build/venv/Scripts/python.exe ZenTest/Runner/zen_test.py list
build/venv/Scripts/python.exe ZenTest/Runner/zen_test.py build-references --playground all
build/venv/Scripts/python.exe ZenTest/Runner/zen_test.py run --tier visual --playground all
build/venv/Scripts/python.exe ZenTest/Runner/zen_test.py run --tier perf

# Full PR gate (policy + unit + gpu + visual)
build/venv/Scripts/python.exe ZenTest/Runner/zen_test.py run --tier pr
```

Visual and perf runs write machine-readable `report.json`, interactive `report.html`, and 5-panel diff contact sheets under `build/checks/zentest/`. Cached references live under `Cache/ZenTestReferences/v1/` and regenerate automatically when a scene or environment hash changes.

For a visual review, add `--image-error-percent 20` to `run --tier visual`. Each enabled Mitsuba image metric then allows up to 20% error, inclusive, or its original limit if that is more permissive. FLIP, relative energy error, SSIM loss and local/global bad-pixel fractions use a 0.20 allowance. The two 8-bit error limits use 51 levels out of 255. Invalid pixels, anomaly guards, temporal checks and physical tests keep their original limits. The HTML report marks additional passes with `PASS*`. JSON retains the original `thresholds` and `oracle_failed_checks`. Default runs and the PR tier use the original limits.

Run the four wall-flicker checks with `run --tier visual --playground PG06 --view-filter wall_flicker`. They hold the camera and then compare identical poses on opposite legs of a strafe. The NewSponza case uses the original Intel `NewSponza_Main_glTF_003.gltf` with imported point light 3 raised to 1. PG06 reads the source location from the editor cache or from `ZENTEST_SPONZA_GLTF`. Set `ZENTEST_SPONZA_PACKAGE` to an existing reference-profile cook of that source to reuse it.

Run `run --tier visual --playground PG06 --view-filter bistro_interior_turn` to check flashes on the first frame back from a 110° camera sweep. PG06 finds the original `BistroInterior.gltf` through the editor cache or `ZENTEST_BISTRO_INTERIOR_GLTF` and cooks it with the desktop profile. It compares matching 1920×1080 views with REBLUR enabled and TAA disabled. At most 0.1% of pixels may change by more than 20 display levels, and the mean brightness of each 16×16 patch must stay within 16 levels.

For the small temporal fixtures, use `run --tier visual --playground PG06 --view-filter reflection_motion,light_move_toggle,blocker_slide`. A double-sided emitter moves in front of a fixed mirror. Its direct image moves three times as fast as its reflection. The check measures the reflection before and after display reconstruction with TAA disabled and enabled. A subpixel pan and reversal test window bar spacing, contrast and masked leaf area. The replay holds for 64 frames and cuts away and back. The light check records the first response and recovery through frame +64 in `report.json`.

## Notes

- `SDL3WindowProbe` remains a separately configured manual Windows OS window diagnostic.
- Submodule checkouts start on a detached HEAD, so run `git switch main` before committing in `ZenTest`. Push in dependency order (`ZenFoundation` -> `ZenRHI` / `ZenAssetProcessor` -> `ZenTest` -> `ZenEngine`).
