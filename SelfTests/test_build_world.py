"""Portable unit tests for Tools/build_world.py without requiring a real zenassetc binary."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "Tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_world  # noqa: E402

IDENTITY_TRANSFORM = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]


class TestBuildWorld(unittest.TestCase):
    def _write_basic_layout(self, root: Path, *, create_sources: bool = True) -> Path:
        art_dir = root / "art"
        art_dir.mkdir(parents=True, exist_ok=True)
        if create_sources:
            (art_dir / "dock.gltf").write_text("{}", encoding="utf-8")
            (art_dir / "crate.gltf").write_text("{}", encoding="utf-8")
        layout = {
            "models": [
                {"key": "dock", "source": "dock.gltf"},
                {"key": "crate", "source": "crate.gltf"},
            ],
            "instances": [
                {"key": "dock-01", "model": "dock", "transform": IDENTITY_TRANSFORM, "submitLights": True},
                {"key": "crate-01", "model": "crate", "transform": IDENTITY_TRANSFORM, "submitLights": False},
            ],
        }
        layout_path = art_dir / "harbor.layout.json"
        layout_path.write_text(json.dumps(layout), encoding="utf-8")
        return layout_path

    def test_manifest_only_matches_fixture_processing_and_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layout_path = self._write_basic_layout(root)
            manifest_path = root / "build" / "harbor.build.json"
            output_dir = root / "cooked" / "harbor"

            summary = build_world.build_world(
                layout_path=layout_path,
                manifest_path=manifest_path,
                name="HarborWard",
                output_dir=output_dir,
                compiler=None,
                manifest_only=True,
            )
            self.assertEqual(summary["mode"], "manifest_only")
            self.assertTrue(manifest_path.is_file())
            self.assertFalse(build_world.report_path_for_manifest(manifest_path).exists())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["version"], 2)
            self.assertEqual(manifest["name"], "HarborWard")
            self.assertEqual(manifest["assembly"], "HarborWard.zenscene")
            self.assertEqual(manifest["outputDirectory"], "../cooked/harbor")
            self.assertEqual([j["key"] for j in manifest["jobs"]], ["dock", "crate"])
            self.assertEqual(manifest["jobs"][0]["source"], "../art/dock.gltf")
            self.assertEqual(manifest["jobs"][0]["profile"], "desktop")
            self.assertEqual(
                manifest["jobs"][0]["processing"],
                {
                    "geometry": {"optimizeVertexFetch": True, "positionQuantizationBits": 0},
                    "textures": {"generateMipmaps": True, "compressBC7": False},
                },
            )
            self.assertEqual(
                manifest["jobs"][0]["compression"],
                {"transport": "zstd", "zstandardLevel": 3, "meshoptimizer": True},
            )
            self.assertEqual(manifest["instances"][1]["submitLights"], False)
            self.assertEqual(manifest["instances"][0]["transform"], IDENTITY_TRANSFORM)

    def test_malformed_layout_fails_without_truncating_existing_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "harbor.build.json"
            report_path = build_world.report_path_for_manifest(manifest_path)
            manifest_path.write_text('{"sentinel": "keep-manifest"}\n', encoding="utf-8")
            report_path.write_text('{"sentinel": "keep-report"}\n', encoding="utf-8")

            bad_cases = [
                '{"models": [{"key": "a", "source": "a.gltf", "extra": 1}], "instances": []}',
                '{"models": [{"key": "a", "source": "a.gltf"}], "models": [], "instances": []}',
                '{"models": [{"key": "a", "source": "../escape.gltf"}], "instances": []}',
                '{"models": [{"key": "bad key", "source": "a.gltf"}], "instances": []}',
                '{"models": [{"key": "a", "source": "a.gltf"}], "instances": [{"key": "i", "model": "missing", "transform": '
                + json.dumps(IDENTITY_TRANSFORM)
                + "}]}",
                '{"models": [{"key": "a", "source": "a.gltf"}], "instances": [{"key": "i", "model": "a", "transform": [1, 2]}]}',
            ]
            (root / "a.gltf").write_text("{}", encoding="utf-8")
            for idx, raw in enumerate(bad_cases):
                layout_path = root / f"bad_{idx}.json"
                layout_path.write_text(raw, encoding="utf-8")
                with self.assertRaises(build_world.WorldBuildError):
                    build_world.build_world(
                        layout_path=layout_path,
                        manifest_path=manifest_path,
                        name="HarborWard",
                        output_dir=root / "cooked",
                        compiler=None,
                        manifest_only=True,
                    )
                self.assertEqual(manifest_path.read_text(encoding="utf-8"), '{"sentinel": "keep-manifest"}\n')
                self.assertEqual(report_path.read_text(encoding="utf-8"), '{"sentinel": "keep-report"}\n')

    def test_manifest_cannot_overwrite_layout_or_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layout = self._write_basic_layout(root)
            for destination in (layout, layout.parent / "dock.gltf"):
                before = destination.read_bytes()
                with self.assertRaises(build_world.WorldBuildError):
                    build_world.build_world(layout_path=layout, manifest_path=destination, name="Town",
                                            output_dir=root / "out", compiler=None, manifest_only=True)
                self.assertEqual(destination.read_bytes(), before)

    def test_image_candidates_require_distinct_models_and_matching_storage(self) -> None:
        image = dict(type=13, checksum="abcdef0123456789", codec=2, encoding=1, stored_bytes=1024, decoded_bytes=4096)
        a = {"resources": [dict(image, id=1), dict(image, id=2)]}
        b = {"resources": [dict(image, id=3, encoding=2)]}
        inspected = [("a", "a.zenasset", a), ("b", "b.zenasset", b)]
        self.assertFalse(build_world.collect_duplicate_image_candidates(inspected))
        b["resources"][0]["encoding"] = 1
        candidates = build_world.collect_duplicate_image_candidates(inspected)
        self.assertEqual([entry["resource_id"] for entry in candidates[0]["occurrences"]], [1, 2, 3])
