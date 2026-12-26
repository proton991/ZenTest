"""Self-tests for ZenTest/Runner (metrics, FLIP, anomaly detection, mask rasterizer, KTX I/O, reports)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

RUNNER_DIR = Path(__file__).resolve().parents[1] / 'Runner'
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

from common import (  # noqa: E402
    linear_to_srgb,
    read_ktx_cubemap,
    reinhard_to_srgb_u8,
    srgb_to_linear,
    write_half_float_cube,
)
from masks import build_specimen_masks, dilate_mask, erode_mask  # noqa: E402
from metrics import (  # noqa: E402
    MITSUBA_REF_THRESHOLDS,
    apply_image_error_gate,
    compute_flip_maps,
    compute_masked_ssim,
    compute_ue5_local_global_error,
    detect_chromatic_and_black_anomalies,
    evaluate_region,
    evaluate_reprojected_motion_stability,
    evaluate_temporal_stability,
)
from reference import _generate_smooth_tangents, cleanup_drjit  # noqa: E402
from report import save_contact_sheet, write_visual_reports  # noqa: E402


class MitsubaMaterialExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import mitsuba as mi
        except ImportError as error:
            raise unittest.SkipTest('Mitsuba is unavailable') from error
        mi.set_variant('llvm_ad_rgb')
        # Retire JIT work before Python unloads the LLVM runtime on Windows.
        cls.addClassCleanup(cleanup_drjit)
        from mitsuba_gltf import register_gltf_plugins
        register_gltf_plugins()
        cls.mi = mi

    def test_spotlight_penumbra_and_distance(self) -> None:
        mi = self.mi
        emitter = mi.load_dict({
            'type': 'gltf_spot', 'axis': mi.ScalarVector3f(0, 0, 1), 'inner': 18.0, 'outer': 34.0,
            'point': {'type': 'point', 'intensity': 1.0},
        })
        for angle, expected in [(0, 1.0), (30, 0.091889), (40, 0.0)]:
            rad = np.deg2rad(angle)
            it = mi.Interaction3f()
            it.p = mi.Point3f(float(2 * np.sin(rad)), 0, float(2 * np.cos(rad)))
            ds, value = emitter.sample_direction(it, [0.5, 0.5], True)
            self.assertAlmostEqual(float(value[0][0]), expected / 4.0, places=5)
            self.assertAlmostEqual(float(emitter.eval_direction(it, ds, True)[0][0]), expected / 4.0, places=5)

    def test_occlusion_attenuates_environment_and_preserves_direct_light(self) -> None:
        mi = self.mi

        def render(occlusion: float, emitter: dict, *, terminal: bool = False) -> np.ndarray:
            surface = mi.load_dict({'type': 'rectangle', 'bsdf': {'type': 'diffuse', 'reflectance': 0.5}})
            surface.add_texture_attribute('gltf_occlusion', mi.load_dict({'type': 'uniform', 'value': occlusion}))
            scene = mi.load_dict({
                'type': 'scene', 'integrator': {'type': 'gltf_volpath', 'max_depth': 1 if terminal else 3,
                                                'terminal_delta_lights': terminal},
                'surface': surface, 'light': emitter,
                'sensor': {'type': 'perspective', 'fov': 20,
                           'to_world': mi.ScalarTransform4f().look_at([0, 0, 2], [0, 0, 0], [0, 1, 0]),
                           'film': {'type': 'hdrfilm', 'width': 4, 'height': 4}},
            })
            return np.asarray(mi.render(scene, spp=32, seed=1))

        sky = {'type': 'constant', 'radiance': 1.0}
        sun = {'type': 'directional', 'direction': [0, 0, -1], 'irradiance': 1.0}
        for emitter, expected in ((sky, 0.25), (sun, 1.0)):
            unoccluded = render(1.0, emitter)
            self.assertGreater(float(unoccluded.mean()), 0.1)
            np.testing.assert_allclose(render(0.25, emitter), expected * unoccluded, rtol=1e-5)
            # At the final receiver the sun still contributes, while the
            # environment needs another scattering segment.
            np.testing.assert_allclose(render(1.0, emitter, terminal=True),
                                       unoccluded if emitter is sun else 0.0, rtol=1e-5)

    def test_shadow_ray_resolves_thin_blocker_at_grazing_incidence(self) -> None:
        import drjit as dr

        mi = self.mi
        transform = mi.ScalarTransform4f()
        cosine = 0.1
        tilt = float(np.degrees(np.arccos(cosine)))
        receiver = {'type': 'rectangle', 'to_world': transform.rotate([0, 1, 0], tilt).scale(0.25),
                    'bsdf': {'type': 'diffuse', 'reflectance': 0.5}}
        sun = {'type': 'directional', 'direction': [0, 0, -1], 'irradiance': 1.0}
        point = {'type': 'point', 'position': [0, 0, 0.3], 'intensity': 0.3 ** 2}
        # Hit the origin from below the blocker. Both unit lights travel down
        # the Z axis. Moving the left edge across X=0 toggles full visibility.
        eye = mi.Point3f(0.2, 0, 1e-5)
        for light in (sun, point):
            for edge, expected in ((2e-5, 0.5 * cosine / np.pi), (-2e-5, 0.0)):
                geometry = {
                    'type': 'scene', 'integrator': {'type': 'gltf_volpath', 'max_depth': 2},
                    'surface': receiver, 'light': light,
                    'blocker': {'type': 'rectangle', 'bsdf': {'type': 'diffuse'},
                                'to_world': transform.translate([0.15 + edge, 0, 0.02]).scale([0.15, 0.1, 1])},
                }
                # Exercise both the initial shadow ray and the continuation
                # through a transparent sheet 1e-5 units in front of the edge.
                for sheet in (False, True):
                    if sheet:
                        geometry['layer'] = {'type': 'rectangle', 'bsdf': {'type': 'null'},
                                             'to_world': transform.translate([0, 0, 0.01999]).scale(0.1)}
                    with self.subTest(light=light['type'], edge=edge, sheet=sheet):
                        scene = mi.load_dict(geometry)
                        sampler = mi.load_dict({'type': 'independent', 'sample_count': 1})
                        sampler.seed(1, 1)
                        ray = mi.Ray3f(eye, dr.normalize(-eye))
                        value, _, _ = scene.integrator().sample(scene, sampler, ray)
                        self.assertAlmostEqual(float(value[0][0]), expected, places=6)

    def test_transmitted_ray_resolves_thin_dielectric_exit(self) -> None:
        import drjit as dr

        mi = self.mi
        transform = mi.ScalarTransform4f()
        glass = {'type': 'dielectric', 'int_ior': 1.5, 'ext_ior': 1.0}
        # A clear slab in air cancels the two refractive radiance factors.
        # Stepping over its exit instead leaves the entry factor 1/1.5².
        scene = mi.load_dict({
            'type': 'scene', 'integrator': {'type': 'gltf_volpath', 'max_depth': 3},
            'front': {'type': 'rectangle', 'bsdf': glass},
            'back': {'type': 'rectangle', 'bsdf': glass,
                     'to_world': transform.translate([0, 0, -1e-5]).rotate([0, 1, 0], 180)},
            'light': {'type': 'rectangle', 'emitter': {'type': 'area', 'radiance': 1.0},
                      'to_world': transform.translate([0, 0, -0.25])},
        })
        sampler = mi.load_dict({'type': 'independent', 'sample_count': 1})
        sampler.seed(1, 32)
        origin = mi.Point3f(0, 0, dr.full(mi.Float, 0.25, 32))
        ray = mi.Ray3f(origin, mi.Vector3f(0, 0, -1))
        value, _, _ = scene.integrator().sample(scene, sampler, ray)
        transmitted = np.asarray(value[0])
        self.assertTrue(np.any(transmitted > 0.0))
        np.testing.assert_allclose(transmitted[transmitted > 0.0], 1.0, rtol=1e-5)

    def test_thin_glass_transmits_only_the_authored_red_weight(self) -> None:
        import drjit as dr
        from common import MATERIAL_PLAYGROUND_DIR
        from reference import _mitsuba_bsdf, load_gltf_primitives

        mi = self.mi
        primitives, _, _ = load_gltf_primitives(MATERIAL_PLAYGROUND_DIR / 'material_playground.gltf')
        material = dict(next(p['material'] for p in primitives if p['node_name'] == 'pane_opaque_alpha_trans'))
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.sh_frame = mi.Frame3f(mi.Vector3f(0, 0, 1))
        si.wi = mi.Vector3f(0, 0, 1)
        si.uv = mi.Point2f(0.5, 0.5)
        material['transmission'] = 0.5
        for red in (0.0, 0.5, 1.0):
            material['trans_image'] = np.full((2, 2, 3), (red, 1.0, 1.0), dtype=np.float32)
            bsdf = mi.load_dict(_mitsuba_bsdf(mi, material))
            # An incoherent thin sheet transmits (1 - F)/(1 + F) at normal incidence.
            expected = 0.5 * red * (1.0 - 0.04) / (1.0 + 0.04)
            self.assertAlmostEqual(float(bsdf.eval_null_transmission(si, True)[0][0]), expected, places=5)

    def test_clearcoat_uses_red_strength_and_green_roughness(self) -> None:
        from common import MATERIAL_PLAYGROUND_DIR
        from reference import _mitsuba_bsdf, load_gltf_primitives

        mi = self.mi
        primitives, _, _ = load_gltf_primitives(MATERIAL_PLAYGROUND_DIR / 'material_playground.gltf')
        material = dict(next(p['material'] for p in primitives if p['node_name'] == 'sphere_clearcoat'))
        material.update(clearcoat=1.0, clearcoat_roughness=1.0, coat_normal_image=None)
        import drjit as dr
        si = dr.zeros(mi.SurfaceInteraction3f)
        si.sh_frame = mi.Frame3f(mi.Vector3f(0, 0, 1))
        si.wi = mi.Vector3f(0, 0, 1)
        si.uv = mi.Point2f(0.5, 0.5)
        ctx = mi.BSDFContext()

        def normal_response(red: float, green: float) -> float:
            texel = np.full((2, 2, 3), (red, green, 1.0), dtype=np.float32)
            material.update(coat_image=texel, coat_rough_image=texel)
            bsdf = mi.load_dict(_mitsuba_bsdf(mi, material))
            return float(bsdf.eval(ctx, si, mi.Vector3f(0, 0, 1), True)[0][0])

        base = normal_response(0.0, 0.5)
        for roughness in (0.25, 0.5):
            # At normal incidence a unit-Fresnel GGX layer reflects D(1)/4.
            expected = 0.96 * base + 0.04 / (4 * np.pi * roughness ** 4)
            self.assertAlmostEqual(normal_response(1.0, roughness), expected, places=4)


class RunnerSelfTests(unittest.TestCase):
    def test_srgb_roundtrip_and_reinhard(self) -> None:
        lin = np.array([[0.0, 0.002, 0.5], [1.0, 4.0, 16.0]], dtype=np.float32)
        srgb = linear_to_srgb(np.clip(lin, 0.0, 1.0))
        back = srgb_to_linear(srgb)
        np.testing.assert_allclose(back, np.clip(lin, 0.0, 1.0), atol=1e-5)
        tm = reinhard_to_srgb_u8(np.array([[[1.0, 1.0, 1.0]]], dtype=np.float32))
        # Reinhard(1.0) = 0.5 -> sRGB(0.5) ~= 0.7353 -> ~188
        self.assertIn(int(tm[0, 0, 0]), (187, 188, 189))

    def test_ktx_cubemap_roundtrip(self) -> None:
        faces = np.zeros((6, 16, 16, 4), dtype=np.float32)
        for i in range(6):
            faces[i, :, :, :3] = [0.25 * (i + 1), 0.5, 1.0]
            faces[i, :, :, 3] = 1.0
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'cube.ktx'
            write_half_float_cube(p, faces)
            loaded = read_ktx_cubemap(p)
            self.assertEqual(loaded.shape, (6, 16, 16, 4))
            np.testing.assert_allclose(loaded, faces, atol=1e-3)

    def test_anomaly_detector_catches_blue_sun_hole(self) -> None:
        h, w = 64, 64
        ref = np.full((h, w, 3), 185, dtype=np.uint8)
        cur = ref.copy()
        # Synthetic khr_anisotropy blue-hole regression (R=0, G=4, B=115 on bright silver sphere)
        cur[24:32, 24:32] = [0, 4, 115]
        # Synthetic black hole (0, 0, 0)
        cur[40:44, 40:44] = [0, 0, 0]

        anom = detect_chromatic_and_black_anomalies(ref, cur)
        self.assertEqual(int(np.count_nonzero(anom)), 64 + 16)

        flip_map, _ = compute_flip_maps(ref, cur)
        mask = np.ones((h, w), dtype=bool)
        res = evaluate_region(
            name='sphere_anisotropy',
            ref_srgb_u8=ref,
            cur_srgb_u8=cur,
            mask=mask,
            flip_map=flip_map,
            anomaly_map=anom,
            thresholds=MITSUBA_REF_THRESHOLDS,
        )
        self.assertFalse(res['passed'])
        self.assertEqual(res['anomaly_pixels'], 80)
        self.assertTrue(any('anomalies=' in f for f in res['failed_checks']))

    def test_identical_images_pass_cleanly(self) -> None:
        h, w = 64, 64
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.stack([(xx * 3) % 256, (yy * 3) % 256, np.full((h, w), 120)], axis=-1).astype(np.uint8)
        lin = srgb_to_linear(img.astype(np.float32) / 255.0)
        flip_map, _ = compute_flip_maps(img, img)
        anom = detect_chromatic_and_black_anomalies(img, img)
        mask = np.ones((h, w), dtype=bool)
        res = evaluate_region(
            name='clean',
            ref_srgb_u8=img,
            cur_srgb_u8=img,
            mask=mask,
            flip_map=flip_map,
            anomaly_map=anom,
            ref_linear=lin,
            cur_linear=lin,
            thresholds=MITSUBA_REF_THRESHOLDS,
        )
        self.assertTrue(res['passed'])
        self.assertAlmostEqual(res['flip_mean'], 0.0, places=4)
        self.assertAlmostEqual(res['ssim'], 1.0, places=4)
        self.assertEqual(res['anomaly_pixels'], 0)

    def test_nan_and_negative_linear_caught(self) -> None:
        h, w = 32, 32
        img = np.full((h, w, 3), 128, dtype=np.uint8)
        ref_lin = np.full((h, w, 3), 0.25, dtype=np.float32)
        cur_lin = ref_lin.copy()
        cur_lin[5, 5, 0] = np.nan
        cur_lin[6, 6, 1] = -0.2
        flip_map, _ = compute_flip_maps(img, img)
        anom = detect_chromatic_and_black_anomalies(img, img)
        res = evaluate_region(
            name='nan_guard',
            ref_srgb_u8=img,
            cur_srgb_u8=img,
            mask=np.ones((h, w), dtype=bool),
            flip_map=flip_map,
            anomaly_map=anom,
            ref_linear=ref_lin,
            cur_linear=cur_lin,
            thresholds=MITSUBA_REF_THRESHOLDS,
        )
        self.assertFalse(res['passed'])
        self.assertEqual(res['non_finite_pixels'], 1)
        self.assertEqual(res['negative_pixels'], 1)
        res['oracle'] = 'mitsuba'
        apply_image_error_gate({'checks': [res]}, 20)
        self.assertFalse(res['passed'])

    def test_image_allowance_is_inclusive_and_keeps_temporal_failures(self) -> None:
        img = np.full((32, 32, 3), 128, dtype=np.uint8)
        mask = np.ones(img.shape[:2], dtype=bool)
        checks = []
        # The two energy errors both print as 0.2000. Only the first is within the allowance.
        for value in (4.0, 3.9999):
            region = evaluate_region(
                name='wall', ref_srgb_u8=img, cur_srgb_u8=img, mask=mask,
                flip_map=np.full(mask.shape, 0.11), anomaly_map=~mask,
                ref_linear=np.full(img.shape, 5.0), cur_linear=np.full(img.shape, value),
            )
            checks.append(dict(region, oracle='mitsuba'))
        checks.append(dict(oracle='temporal', passed=False, failed_checks=['flicker']))
        playground = {'checks': checks, 'passed': False}
        apply_image_error_gate(playground, 20)
        self.assertEqual([c['passed'] for c in checks], [True, False, False])
        self.assertTrue(checks[0]['oracle_failed_checks'])
        self.assertFalse(playground['passed'])

    def test_mask_rasterization_depth_and_erosion(self) -> None:
        # Identity clip matrix maps NDC [-1..1]x[-1..1]x[0..1] directly to viewport
        pv = np.eye(4, dtype=np.float32)
        pv_bits = pv.T.view(np.uint32).ravel().tolist()
        prims = [
            {
                'node_name': 'back_quad',
                'positions': np.array([[-0.8, -0.8, 0.8], [0.8, -0.8, 0.8], [0.8, 0.8, 0.8], [-0.8, 0.8, 0.8]]),
                'faces': np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
            },
            {
                'node_name': 'front_quad',
                'positions': np.array([[-0.3, -0.3, 0.2], [0.3, -0.3, 0.2], [0.3, 0.3, 0.2], [-0.3, 0.3, 0.2]]),
                'faces': np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
            },
        ]
        masks = build_specimen_masks(prims, pv_bits, 100, 100, erode_px=2, min_pixels=64)
        self.assertIn('back_quad', masks)
        self.assertIn('front_quad', masks)
        # Center pixel must belong exclusively to front_quad
        self.assertTrue(bool(masks['front_quad'][50, 50]))
        self.assertFalse(bool(masks['back_quad'][50, 50]))
        # Eroded front_quad shrinks by 2px on each side (30x30 -> 26x26 = 676 px)
        self.assertGreater(int(np.count_nonzero(masks['front_quad'])), 500)
        self.assertLess(int(np.count_nonzero(masks['front_quad'])), 900)
        # Dilated mask expands cleanly beyond the eroded interior
        dilated = dilate_mask(masks['front_quad'], pixels=2)
        self.assertGreater(int(np.count_nonzero(dilated)), int(np.count_nonzero(masks['front_quad'])))

    def test_smooth_tangent_handedness_matches_gltf_downward_v(self) -> None:
        pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float64)
        nrm = np.tile([0.0, 0.0, 1.0], (4, 1))
        uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float64)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        tangents, bitangents = _generate_smooth_tangents(pos, nrm, uv, faces)
        np.testing.assert_allclose(tangents[0], [1.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(bitangents[0], [0.0, -1.0, 0.0], atol=1e-5)

    def test_temporal_and_report_outputs(self) -> None:
        frames_srgb = [np.full((32, 32, 3), 100, dtype=np.uint8) for _ in range(10)]
        frames_lin = [np.full((32, 32, 3), 0.2 if i < 3 else 0.8, dtype=np.float32) for i in range(10)]
        t_res = evaluate_temporal_stability(frames_srgb, frames_lin, change_index=3)
        self.assertTrue(t_res['finite'])
        self.assertEqual(t_res['settle_frames_after_change'], 0)
        self.assertAlmostEqual(t_res['max_step_max_8bit'], 0.0, places=4)
        self.assertAlmostEqual(t_res['max_jitter_max_8bit'], 0.0, places=4)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            sheet = save_contact_sheet(
                out / 'sheet.png',
                ref_srgb_u8=frames_srgb[0],
                cur_srgb_u8=frames_srgb[0],
                flip_magma_u8=frames_srgb[0],
                anomaly_map=np.zeros((32, 32), dtype=bool),
                title='test',
            )
            self.assertTrue(sheet.is_file())
            jpath, hpath = write_visual_reports(out, {'tier': 'visual', 'passed': True, 'elapsed_seconds': 1.2, 'playgrounds': []})
            self.assertTrue(jpath.is_file())
            self.assertTrue(hpath.is_file())

    def test_temporal_firefly_and_reprojected_motion_stability(self) -> None:
        # Localized 1-px static firefly barely moves step MAD/p99, but spikes step_max and jitter_max.
        static_frames = [np.full((32, 32, 3), 100, dtype=np.uint8) for _ in range(5)]
        static_frames[2][16, 16] = [140, 140, 140]
        firefly = evaluate_temporal_stability(static_frames)
        self.assertLess(firefly['max_step_mad_8bit'], 0.1)
        self.assertAlmostEqual(firefly['max_step_p99_8bit'], 0.0, places=4)
        self.assertAlmostEqual(firefly['max_step_max_8bit'], 40.0, places=3)
        self.assertAlmostEqual(firefly['max_jitter_max_8bit'], 40.0, places=3)

        # World-space quad translating across screen via camera projection matrices:
        # smooth surface gradient must have near-zero motion-compensated jitter, while alternating boil spikes it.
        h, w = 64, 64
        prims = [{
            'node_name': 'quad',
            'positions': np.array([[-0.6, -0.6, 0.5], [0.6, -0.6, 0.5], [0.6, 0.6, 0.5], [-0.6, 0.6, 0.5]], dtype=np.float64),
            'faces': np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
        }]
        shifts = [-0.12, -0.06, 0.0, 0.06, 0.12]
        pv_bits_list: list[list[int]] = []
        smooth_frames: list[np.ndarray] = []
        boil_frames: list[np.ndarray] = []
        yy, xx = np.mgrid[0:h, 0:w]
        ndc_x = ((xx.astype(np.float64) + 0.5) / w) * 2.0 - 1.0
        for idx, tx in enumerate(shifts):
            pv = np.eye(4, dtype=np.float32)
            pv[0, 3] = np.float32(tx)
            pv_bits_list.append(pv.T.view(np.uint32).ravel().tolist())
            world_x = ndc_x - tx
            # Smooth linear world-space shading + mild temporal drift (+2/frame) that 2nd-diff cancels
            val = np.clip(120.0 + 40.0 * world_x + 2.0 * idx, 0.0, 255.0).astype(np.uint8)
            frame = np.stack([val, val, val], axis=-1)
            smooth_frames.append(frame)
            boil = frame.copy()
            delta = 18 if (idx % 2 == 0) else -18
            boil = np.clip(boil.astype(np.int16) + delta, 0, 255).astype(np.uint8)
            boil_frames.append(boil)

        smooth_res = evaluate_reprojected_motion_stability(smooth_frames, pv_bits_list, prims, only_nodes={'quad'}, erode_px=2)
        boil_res = evaluate_reprojected_motion_stability(boil_frames, pv_bits_list, prims, only_nodes={'quad'}, erode_px=2)
        self.assertGreater(smooth_res['valid_pixels_min'], 400)
        self.assertLess(smooth_res['max_mc_jitter_mad_8bit'], 0.6)
        self.assertLess(smooth_res['max_mc_jitter_p99_8bit'], 1.5)
        self.assertGreater(boil_res['max_mc_jitter_mad_8bit'], 30.0)
        self.assertGreater(boil_res['max_mc_jitter_p99_8bit'], 30.0)

    def test_perf_log_parser_scores_only_complete_visible_frames(self) -> None:
        from perf import parse_rdg_profile_log

        sample_log = (
            'scene_frame=10 frame_cpu_ms=4.0 gi_active=1 gpu_allocated_bytes=104857600 gpu_peak_allocated_bytes=209715200\n'
            'scene_frame=11 frame_cpu_ms=5.0 gi_active=1 gpu_allocated_bytes=104857600 gpu_peak_allocated_bytes=209715200\n'
            'memory_frame=10 rdg_execution=2\n'
            'memory_frame=11 rdg_execution=3\n'
            '[RDG metrics] graph="EnvironmentPreprocess" stream=frame execution=1 sample(nodes=1,graphics=1) cpu_us(compile=2000.0,execute=500.0)\n'
            '  node=0 order=0 name="irradiance_cubemap_gen_mip_0_face_0" type=graphics gpu_status=available gpu_us=50000.0\n'
            '[RDG metrics] graph="frame_rdg" stream=frame execution=0 sample(nodes=1,graphics=0) cpu_us(compile=3000.0,execute=5000.0)\n'
            '  node=1 order=1 name="ScreenProbeGather" type=compute gpu_status=available gpu_us=9000.0\n'
            '[RDG metrics] graph="frame_rdg" stream=frame execution=2 sample(nodes=3,graphics=1,compute=1,transfer=1) cpu_us(compile=1000.0,execute=1500.0)\n'
            '  node=1 order=1 name="ScreenProbeGather" type=compute gpu_status=available gpu_us=900.0\n'
            '  node=2 order=2 name="SceneLighting" type=graphics gpu_status=available gpu_us=400.0\n'
            '  details_omitted(nodes=1,diagnostics=0)\n'
            '[RDG metrics] graph="frame_rdg" stream=frame execution=3 sample(nodes=3,graphics=1,compute=2,transfer=0) cpu_us(compile=1100.0,execute=1600.0)\n'
            '  node=1 order=1 name="ScreenProbeGather" type=compute gpu_status=available gpu_us=1100.0\n'
            '  node=2 order=2 name="SceneLighting" type=graphics gpu_status=available gpu_us=400.0\n'
            '  node=3 order=3 name="ScreenProbeGather" type=compute gpu_status=available gpu_us=100.0\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / 'sample.rdg.log'
            log_path.write_text(sample_log, encoding='utf-8')
            parsed = parse_rdg_profile_log(log_path)
            truncated = sample_log[:sample_log.index('  node=3')]
            for issue, invalid in {
                'dropped timestamp': sample_log.replace('available gpu_us=1100.0', 'dropped gpu_us=unavailable'),
                'missing node': truncated,
                'detail limit': truncated + '  details_omitted(nodes=1,diagnostics=0)\n',
                'duplicate node': sample_log.replace('node=3 order=3', 'node=1 order=1'),
            }.items():
                with self.subTest(issue=issue):
                    log_path.write_text(invalid, encoding='utf-8')
                    incomplete = parse_rdg_profile_log(log_path)
                    self.assertEqual(incomplete['gpu_sample_frames'], 1)
                    self.assertAlmostEqual(incomplete['gpu_pass_sum_ms'], 1.3)
                    self.assertEqual(incomplete['passes']['SceneLighting']['samples'], 1)
            duplicate = sample_log.replace('stream=frame execution=3', 'stream=frame execution=2')
            log_path.write_text(duplicate, encoding='utf-8')
            self.assertEqual(parse_rdg_profile_log(log_path)['gpu_sample_frames'], 0)
        self.assertEqual(parsed['rdg_pass_count'], 3)
        self.assertEqual(parsed['gpu_sample_frames'], 2)
        self.assertEqual(parsed['passes']['ScreenProbeGather']['samples'], 2)
        self.assertNotIn('irradiance_cubemap_gen_mip_0_face_0', parsed['passes'])
        self.assertAlmostEqual(parsed['gpu_pass_sum_ms'], 1.45, places=3)
        self.assertAlmostEqual(parsed['vram_peak_mb'], 200.0, places=2)

    def test_exception_scan_ignores_build_folders_and_catches_owned_throws(self) -> None:
        from unittest.mock import patch
        tools_dir = Path(__file__).resolve().parents[2] / 'Tools'
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        import check_no_exceptions

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            third_party = root / 'ZenTest/build/_deps/library-src'
            third_party.mkdir(parents=True)
            (third_party / 'throws.cpp').write_text('void f() { throw 1; }\n', encoding='utf-8')
            (third_party / 'not_utf8.h').write_bytes(b'// \xff\n')
            with patch.object(check_no_exceptions, 'ROOT', root):
                self.assertEqual(check_no_exceptions.main(), 0)
            (root / 'ZenTest/owned.cpp').write_text('void f() { throw 1; }\n', encoding='utf-8')
            with patch.object(check_no_exceptions, 'ROOT', root):
                self.assertEqual(check_no_exceptions.main(), 1)


if __name__ == '__main__':
    unittest.main()
