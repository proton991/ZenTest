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
from masks import build_specimen_masks, erode_mask  # noqa: E402
from metrics import (  # noqa: E402
    ENGINE_REF_THRESHOLDS,
    compute_flip_maps,
    compute_masked_ssim,
    compute_ue5_local_global_error,
    detect_chromatic_and_black_anomalies,
    evaluate_region,
    evaluate_temporal_stability,
)
from report import save_contact_sheet, write_visual_reports  # noqa: E402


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
            thresholds=ENGINE_REF_THRESHOLDS,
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
            thresholds=ENGINE_REF_THRESHOLDS,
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
            thresholds=ENGINE_REF_THRESHOLDS,
        )
        self.assertFalse(res['passed'])
        self.assertEqual(res['non_finite_pixels'], 1)
        self.assertEqual(res['negative_pixels'], 1)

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

    def test_temporal_and_report_outputs(self) -> None:
        frames_srgb = [np.full((32, 32, 3), 100, dtype=np.uint8) for _ in range(10)]
        frames_lin = [np.full((32, 32, 3), 0.2 if i < 3 else 0.8, dtype=np.float32) for i in range(10)]
        t_res = evaluate_temporal_stability(frames_srgb, frames_lin, change_index=3)
        self.assertTrue(t_res['finite'])
        self.assertEqual(t_res['settle_frames_after_change'], 0)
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

    def test_perf_log_parser_ignores_oneshot_environment_preprocess(self) -> None:
        from perf import parse_rdg_profile_log

        sample_log = (
            'scene_frame=10 frame_cpu_ms=4.0 gi_active=1 gpu_allocated_bytes=104857600 gpu_peak_allocated_bytes=209715200\n'
            'scene_frame=11 frame_cpu_ms=5.0 gi_active=1 gpu_allocated_bytes=104857600 gpu_peak_allocated_bytes=209715200\n'
            '[RDG metrics] graph="EnvironmentPreprocess" stream=frame execution=1 sample(nodes=205,graphics=103) cpu_us(compile=2000.0,execute=500.0)\n'
            '  node=0 order=0 name="irradiance_cubemap_gen_mip_0_face_0" type=graphics gpu_status=available gpu_us=50000.0\n'
            '[RDG metrics] graph="frame_rdg" stream=frame execution=2 sample(nodes=42,graphics=4) cpu_us(compile=1000.0,execute=1500.0)\n'
            '  node=1 order=1 name="ScreenProbeGather" type=compute gpu_status=available gpu_us=900.0\n'
            '  node=2 order=2 name="SceneLighting" type=graphics gpu_status=available gpu_us=400.0\n'
            '[RDG metrics] graph="frame_rdg" stream=frame execution=3 sample(nodes=42,graphics=4) cpu_us(compile=1100.0,execute=1600.0)\n'
            '  node=1 order=1 name="ScreenProbeGather" type=compute gpu_status=available gpu_us=1100.0\n'
            '  node=2 order=2 name="SceneLighting" type=graphics gpu_status=available gpu_us=500.0\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / 'sample.rdg.log'
            log_path.write_text(sample_log, encoding='utf-8')
            parsed = parse_rdg_profile_log(log_path)
        self.assertEqual(parsed['rdg_pass_count'], 42)
        self.assertNotIn('irradiance_cubemap_gen_mip_0_face_0', parsed['passes'])
        self.assertAlmostEqual(parsed['gpu_pass_sum_ms'], 1.45, places=3)
        self.assertAlmostEqual(parsed['vram_peak_mb'], 200.0, places=2)

    def test_exception_scan_ignores_build_folders_and_catches_owned_throws(self) -> None:
        from unittest.mock import patch
        tools_dir = Path(__file__).resolve().parents[2] / 'tools'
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
