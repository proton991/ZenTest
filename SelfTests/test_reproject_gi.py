"""Motion and visibility checks for the cropped ZenApp GI reader."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from reproject_gi import Frame, summarize, track  # noqa: E402


def write_frame(folder, i, vp, data, extent, origin=(0, 0)):
    h, w = data.shape[:2]
    metadata = dict(giCaptureRegion=[*origin, w, h], width=extent[0], height=extent[1], giCaptureComponents=28,
                    projectionViewBits=vp.T.view("<u4").ravel().tolist(), backend="hardware",
                    sceneFrames=i + 1, giSamplingFrame=i, historyResetReason="none",
                    temporalAAResolved=False, receiverGIFilter=True, samplingPhase=0)
    Path(folder, f"{i}.ppm.json").write_text(json.dumps(metadata))
    data.tofile(Path(folder, f"{i}.ppm.gi.f32"))


class GIReprojectionTests(unittest.TestCase):
    def test_mirror_moves_on_stationary_plane(self):
        # Odd render extent, nonzero crop origin. The last glossy row is shortened.
        with tempfile.TemporaryDirectory() as tmp:
            vp = np.eye(4, dtype="<f4")
            vp[3] = [0, 0, 1, 0]
            for i in range(2):
                d = np.zeros((8, 11, 28, 4), dtype="<f4")
                d[..., 0, 3] = d[..., 3, 3] = d[..., 8, 3] = d[..., 12, 2] = d[..., 13, 2] = d[..., 14, 2] = 1
                d[..., 13, 3].view("<u4")[:] = 11
                d[..., 3, 0] = np.arange(11) + i
                y, x = np.mgrid[1:9, 3:14]
                samples = (x % 2 == 1) & ((y % 2 == 1) | (y == 8))
                d[..., 21, 0][samples] = x[samples] + i
                d[..., 21, 1][samples] = y[samples]
                d[..., 21, 2:][samples] = d[..., 22, 2:][samples] = d[..., 24, 3][samples] = 1
                if i:
                    d[0, 1, 14, 2] = 2  # Previously hidden behind the plane.
                    d[0, 2, 22, 0] = 9  # Changed reflected instance.
                    d[1, 2, 8, 3] = 0  # Unlit output bypasses material lighting.
                write_frame(tmp, i, vp, d, (15, 9), (3, 1))

            def analyze(**settings):
                previous, current = Frame(Path(tmp, "0.ppm")), Frame(Path(tmp, "1.ppm"))
                previous.meta.update(settings)
                current.meta.update(settings)
                return summarize(track(previous, current))

            result = analyze()
            per_pixel = analyze(giMethod="per-pixel-diffuse", perPixelSpecularHistory=True)
        self.assertEqual(per_pixel["counts"]["glossy"], 0)
        self.assertEqual(per_pixel["counts"]["accepted"], result["counts"]["accepted"])
        self.assertEqual(result["counts"]["accepted"], 86)
        self.assertEqual(result["counts"]["reveal"], 1)
        self.assertEqual(result["counts"]["hit_change"], 1)
        mirror = result["paired_specular"]["mirror"]
        self.assertEqual(mirror["count"], 24)
        self.assertGreater(mirror["receiver_rms"], 0)
        self.assertEqual(mirror["reflected_rms"], 0)

    def test_planar_estimate_when_shader_falls_back_to_receiver(self):
        with tempfile.TemporaryDirectory() as tmp:
            # A lateral translation moves the plane by two pixels, the finite
            # virtual hit by one and the reflection at infinity by zero.
            for i in range(2):
                vp = np.eye(4, dtype="<f4")
                vp[3] = [0, 0, 1, 0]
                vp[0, 3] = (1 - i) / 2
                y, x = np.indices((4, 8))
                d = np.zeros((4, 8, 28, 4), dtype="<f4")
                d[..., 0, 3] = d[..., 3, 3] = d[..., 8, 3] = 1
                d[..., 11, 2] = d[..., 12, 2] = d[..., 13, 2] = d[..., 14, 2] = 1
                d[..., 13, 3].view("<u4")[:] = 11
                d[..., 13, 0] = (x + 0.5) / 4 - 1 - vp[0, 3]
                d[..., 13, 1] = (y + 0.5) / 2 - 1
                d[..., 14, 0] = 0.5 * i
                d[..., 3, 0] = x + i * (y < 2)
                d[1::2, 1::2, 21, 3] = 1
                d[1, 1::2, 21, 2] = np.linalg.norm(d[1, 1::2, 13, :3], axis=-1)
                write_frame(tmp, i, vp, d, (8, 4))
            stats = summarize(track(Frame(Path(tmp, "0.ppm")), Frame(Path(tmp, "1.ppm")), planar_roughness=0.1))
        for name, shift in (("hit", 1), ("miss", 2)):
            comparison = stats["planar_estimate"][name]
            self.assertEqual(comparison["count"], 3)
            self.assertAlmostEqual(comparison["average_shift_px"], shift)
            self.assertGreater(comparison["receiver_rms"], 0)
            self.assertAlmostEqual(comparison["reflected_rms"], 0, places=6)
