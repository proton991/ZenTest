"""Offline raw GI accumulation must preserve zero trials and the sample sequence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from accumulate_gi import accumulate  # noqa: E402


class AccumulateGITests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prefix = Path(tmp.name, "test.ppm")
        self.output = Path(tmp.name, "estimates")
        self.meta = dict(width=2, height=1, giMethod="per-pixel-diffuse", perPixelSamples=1, perPixelReSTIR=False,
                         projectionViewBits=np.eye(4, dtype="<f4").view("<u4").ravel().tolist(),
                         freezeDiffuseSampling=False, temporalAAResolved=False, giDenoiser=False,
                         restirHistory=False, reblur=False)

    def write(self, n, rgb, **changes):
        path = f"{self.prefix}.frame-{n}.ppm"
        meta = dict(self.meta, sceneFrames=n, giSamplingFrame=n + 3, sceneSeconds=n / 60)
        meta.update(changes)
        Path(path + ".json").write_text(json.dumps(meta))
        rgb.tofile(path + (".gi.f32" if "giCaptureRegion" in meta else ".rgb.f32"))

    def test_signed_half_difference_and_prefixes(self):
        for n, value in enumerate([0, 4, 1, 1], 5):
            self.write(n, np.full((1, 2, 3), value, dtype="<f4"))
        accumulate(self.prefix, self.output, 5, [2, 4])
        for n, mean, split in ((2, 2, 2), (4, 1.5, -0.5)):
            np.testing.assert_array_equal(np.load(self.output / f"mean-{n}.npy"), mean)
            np.testing.assert_array_equal(np.load(self.output / f"split-{n}.npy"), split)

    def test_only_radiance_channels_from_crop(self):
        payload = np.full((1, 1, 28, 4), np.nan, dtype="<f4")
        for n in (5, 6):
            for slot in (10, 2, 3):
                payload[..., slot, :3] = [slot, n, 0]
            self.write(n, payload, giCaptureRegion=[1, 0, 1, 1], giCaptureComponents=28)
        accumulate(self.prefix, self.output, 5, [2], components=True)
        np.testing.assert_array_equal(np.load(self.output / "mean-2.npy")[:, 0, 0],
                                      [[10, 5.5, 0], [2, 5.5, 0], [3, 5.5, 0]])

    def test_reject_invalid_sequence_before_publishing_manifest(self):
        rgb = np.ones((1, 2, 3), dtype="<f4")
        self.write(5, rgb, perPixelSamples=2)
        with self.assertRaisesRegex(ValueError, "one sample per frame"):
            accumulate(self.prefix, self.output / "two-samples", 5, [2])
        self.write(5, rgb, perPixelReSTIR=True)
        with self.assertRaisesRegex(ValueError, "independent rays"):
            accumulate(self.prefix, self.output / "reused", 5, [2])
        self.write(5, rgb, diffuseCache=True)
        with self.assertRaisesRegex(ValueError, "gi-diffuse-cache=false"):
            accumulate(self.prefix, self.output / "cached", 5, [2])
        self.write(5, rgb)
        for i, changes in enumerate([dict(giSamplingFrame=8), dict(projectionViewBits=[0] * 16),
                                     dict(giSpatialFilter=True), dict(reblur=True), {}]):
            with self.subTest(changes=changes):
                self.write(6, rgb if changes else rgb * np.nan, **changes)
                output = self.output / str(i)
                with self.assertRaises(ValueError):
                    accumulate(self.prefix, output, 5, [2])
                self.assertFalse((output / "manifest.json").exists())
