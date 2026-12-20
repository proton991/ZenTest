"""End-to-end coverage of the world builder with the configured asset compiler."""
import hashlib
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Tools"))
import build_regions
import build_world


class WorldBuildTest(unittest.TestCase):
    def test_reuse_placement_only_and_rejected_rebuild(self):
        with tempfile.TemporaryDirectory(prefix="Zen world ") as temp:
            root = Path(temp)
            mesh = root / "waterfront.obj"
            mesh.write_text("mtllib facade.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl stone\nf 1 2 3\n", encoding="utf-8")
            material = root / "facade.mtl"
            material.write_text("newmtl stone\nKd 0.8 0.3 0.2\n", encoding="utf-8")
            transform = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.1, 0, 0, 1]
            layout = dict(models=[dict(key="house", source=mesh.name)],
                          instances=[dict(key="pier", model="house", transform=transform)])
            manifest = root / "build/port.build.json"
            source = root / "layout.json"
            report = build_world.report_path_for_manifest(manifest)
            opts = dict(layout_path=source, manifest_path=manifest, output_dir=root / "output",
                        name="Port", compiler=compiler, cell_size=2)

            def cook(**overrides):
                source.write_text(json.dumps(layout), encoding="utf-8")
                build_world.build_world(**opts, **overrides)
                return json.loads(report.read_bytes())

            first = cook()
            cells = root / "output/Port.cells.json"
            original = json.loads(cells.read_bytes())
            self.assertEqual(original["cells"][0]["coord"], [0, 0])
            self.assertEqual(original["assembly"]["identity"], first["assembly"]["identity"])
            model = first["jobs"][0]
            self.assertEqual(model["disposition"], "built")
            dependencies = {Path(d["path"]): int(d["content_hash"], 16) for d in model["dependencies"]}
            self.assertEqual(set(dependencies), {mesh.resolve(), material.resolve()})
            self.assertTrue(all(dependencies.values()))
            unchanged = cook()
            self.assertFalse(unchanged["assembly"]["published"])
            self.assertEqual(unchanged["jobs"][0]["disposition"], "reused")

            before = report.read_bytes()
            transform[12] = 4
            with self.assertRaisesRegex(build_world.WorldBuildError, "planning budget"):
                cook(planning_budget=1 << 20)
            self.assertEqual(report.read_bytes(), before)
            mesh.unlink()
            material.unlink()
            moved = cook(assembly_only=True)
            self.assertFalse(moved["source_freshness_checked"])
            updated = json.loads(cells.read_bytes())
            self.assertEqual(updated["cells"][0]["coord"], [2, 0])
            self.assertEqual(updated["cells"][0]["placements"], ["pier"])
            self.assertEqual(updated["assembly"]["identity"], moved["assembly"]["identity"])
            self.assertNotEqual(moved["assembly"]["identity"], first["assembly"]["identity"])
            self.assertEqual(moved["jobs"][0]["revision"], model["revision"])

    def test_regional_cook_reuse_and_atomic_failure(self):
        with tempfile.TemporaryDirectory(prefix="Zen regions ") as temp:
            root = Path(temp)
            material = root / "facade.mtl"
            material.write_text("newmtl stone\nKd 0.8 0.3 0.2\n", encoding="utf-8")
            west_mesh = root / "west.obj"
            west_mesh.write_text("mtllib facade.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl stone\nf 1 2 3\n", encoding="utf-8")
            east_mesh = root / "east.obj"
            east_mesh.write_text("mtllib facade.mtl\nv 0 0 0\nv 1 0 0\nv 0 2 0\nusemtl stone\nf 1 2 3\n", encoding="utf-8")
            lamp_mesh = root / "lamp.obj"
            lamp_mesh.write_text("mtllib facade.mtl\nv 0 0 0\nv 0.5 0 0\nv 0 0.5 0\nusemtl stone\nf 1 2 3\n", encoding="utf-8")

            def translate(x: float, z: float = 0.0) -> list[float]:
                return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, z, 1]

            source = root / "layout.json"
            output_dir = root / "output"
            work_dir = root / "work"
            opts = dict(
                layout_path=source,
                name="Harbor",
                output_dir=output_dir,
                work_dir=work_dir,
                compiler=compiler,
                cell_size=2,
                region_cells=2,
                max_models=10,
            )

            unused_layout = dict(
                models=[
                    dict(key="west", source=west_mesh.name),
                    dict(key="orphan", source=east_mesh.name),
                ],
                instances=[dict(key="west_01", model="west", transform=translate(0.5))],
            )
            source.write_text(json.dumps(unused_layout), encoding="utf-8")
            with self.assertRaisesRegex(build_world.WorldBuildError, "Unused models"):
                build_regions.build_regions(**opts)

            layout = dict(
                models=[
                    dict(key="west", source=west_mesh.name),
                    dict(key="east", source=east_mesh.name),
                    dict(key="lamp", source=lamp_mesh.name),
                ],
                instances=[
                    dict(key="west_01", model="west", transform=translate(0.5)),
                    dict(key="east_01", model="east", transform=translate(4.5)),
                    dict(key="lamp_west", model="lamp", transform=translate(1.0)),
                    dict(key="lamp_east", model="lamp", transform=translate(5.0)),
                ],
            )
            source.write_text(json.dumps(layout), encoding="utf-8")

            first = build_regions.build_regions(**opts)
            self.assertEqual(first["chunks"], 3)
            self.assertEqual(first["models"], 3)
            self.assertEqual(first["models_built"], 3)
            self.assertEqual(first["models_reused"], 0)
            self.assertEqual(first["snapshots_created"], 3)
            self.assertEqual(first["snapshots_reused"], 0)
            self.assertEqual(first["instances"], 4)

            index_path = output_dir / "Harbor.regions.json"
            original_index_bytes = index_path.read_bytes()
            original_index_text = original_index_bytes.decode("utf-8")
            self.assertNotIn(str(root), original_index_text)
            self.assertNotIn(str(work_dir), original_index_text)
            self.assertNotIn("transform", original_index_text)

            index = json.loads(original_index_bytes)
            self.assertEqual(index["schema"], 1)
            self.assertEqual(index["kind"], "world_regions_index")
            self.assertEqual(index["status"], "development_only")
            self.assertFalse(index["published_world"])
            self.assertNotIn("assembly", index)
            self.assertEqual(index["models"]["lamp"]["ownership"], {"bucket": "shared", "region": None})
            self.assertEqual(index["models"]["west"]["ownership"], {"bucket": "region", "region": [0, 0]})
            self.assertEqual(index["models"]["east"]["ownership"], {"bucket": "region", "region": [1, 0]})

            chunks_by_bucket = {(c["bucket"], tuple(c["region"]) if c["region"] is not None else None): c for c in index["chunks"]}
            shared_chunk = chunks_by_bucket[("shared", None)]
            west_chunk = chunks_by_bucket[("region", (0, 0))]
            east_chunk = chunks_by_bucket[("region", (1, 0))]
            self.assertEqual(shared_chunk["models"], ["lamp"])
            self.assertEqual(shared_chunk["placements"], ["lamp_east", "lamp_west"])
            shared_report = json.loads((work_dir / f"{shared_chunk['id']}.build.report.json").read_bytes())
            self.assertEqual(len(shared_report["jobs"]), 1)

            for chunk in index["chunks"]:
                snap_path = output_dir / chunk["assembly"]["path"]
                self.assertTrue(snap_path.is_file())
                self.assertNotEqual(snap_path.name, f"{chunk['id']}.zenscene")
                self.assertFalse(bool(snap_path.stat().st_mode & stat.S_IWRITE))
                self.assertEqual(hashlib.sha256(snap_path.read_bytes()).hexdigest(), chunk["assembly"]["sha256"])
                validated = build_world.run_zenassetc(compiler, ["validate", str(snap_path)])
                self.assertTrue(validated["valid"])

            repeat = build_regions.build_regions(**opts)
            self.assertEqual(repeat["models_built"], 0)
            self.assertEqual(repeat["models_reused"], 3)
            self.assertEqual(repeat["chunks_published"], 0)
            self.assertEqual(repeat["chunks_reused"], 3)
            self.assertEqual(repeat["snapshots_created"], 0)
            self.assertEqual(repeat["snapshots_reused"], 3)
            self.assertEqual(index_path.read_bytes(), original_index_bytes)

            # Change the first region (0, 0) validly and induce a build failure in the later region (1, 0).
            west_mesh.write_text("mtllib facade.mtl\nv 0 0 0\nv 1.5 0 0\nv 0 1 0\nusemtl stone\nf 1 2 3\n", encoding="utf-8")
            broken_gltf = root / "broken.gltf"
            broken_gltf.write_text("{not valid json", encoding="utf-8")
            layout["models"][1]["source"] = broken_gltf.name
            source.write_text(json.dumps(layout), encoding="utf-8")

            with self.assertRaises(build_world.WorldBuildError):
                build_regions.build_regions(**opts)

            # First region published a new immutable snapshot before the later region failed.
            west_snapshots = list(output_dir.glob(f"{west_chunk['id']}.*.zenscene"))
            self.assertEqual(len(west_snapshots), 2)

            # Original published index bytes and all original referenced snapshots remain intact and valid.
            self.assertEqual(index_path.read_bytes(), original_index_bytes)
            for chunk in index["chunks"]:
                snap_path = output_dir / chunk["assembly"]["path"]
                self.assertTrue(snap_path.is_file())
                self.assertEqual(hashlib.sha256(snap_path.read_bytes()).hexdigest(), chunk["assembly"]["sha256"])
                validated = build_world.run_zenassetc(compiler, ["validate", str(snap_path)])
                self.assertTrue(validated["valid"])
            self.assertEqual(east_chunk["models"], ["east"])


if __name__ == "__main__":
    compiler = Path(sys.argv.pop(1))
    unittest.main()
