"""Unit tests for Tools/world_cells.py and its Tools/build_world.py integration."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "Tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import world_cells  # noqa: E402

SAMPLE_IDENTITY = {
    "file_bytes": 4096,
    "header_hash": "0123456789abcdef",
}


def _translation(tx: float, ty: float, tz: float) -> list[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        tx, ty, tz, 1.0,
    ]


def _rot_y_scale_translate(
    angle_rad: float,
    sx: float,
    sy: float,
    sz: float,
    tx: float,
    ty: float,
    tz: float,
) -> list[float]:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    # Column-major T * R_y * S
    return [
        c * sx, 0.0, -s * sx, 0.0,
        0.0, sy, 0.0, 0.0,
        s * sz, 0.0, c * sz, 0.0,
        tx, ty, tz, 1.0,
    ]


def _model(key: str, bmin: list[float], bmax: list[float]) -> dict[str, object]:
    return {
        "key": key,
        "path": f"models/{key}.zenscene",
        "identity": SAMPLE_IDENTITY,
        "bounds": {"min": bmin, "max": bmax},
    }


def _instance(key: str, model: str, transform: list[float], submit_lights: bool = True) -> dict[str, object]:
    return {
        "key": key,
        "model": model,
        "transform": transform,
        "submit_lights": submit_lights,
    }


class TestWorldCells(unittest.TestCase):
    def test_overhangs_rotation_and_negative_scale_bounds(self) -> None:
        # Box from [0, 0, 0] to [10, 4, 2], rotated 90 deg around Y and mirrored in X (-2, 1, 1),
        # placed at (5, 1, 5) inside cell (0, 0) of size 10.
        # Local corners span x in [0, 10], y in [0, 4], z in [0, 2].
        # After S(-2, 1, 1): x in [-20, 0], y in [0, 4], z in [0, 2].
        # After R_y(pi/2) (x' = z, z' = -x): x' in [0, 2], y' in [0, 4], z' in [0, 20].
        # After T(5, 1, 5): x in [5, 7], y in [1, 5], z in [5, 25] -> overhangs cell (0, 0) max Z=10.
        matrix = _rot_y_scale_translate(math.pi / 2.0, -2.0, 1.0, 1.0, 5.0, 1.0, 5.0)
        assembly_info = {
            "models": [_model("pier", [0.0, 0.0, 0.0], [10.0, 4.0, 2.0])],
            "instances": [_instance("pier_01", "pier", matrix)],
        }

        index = world_cells.build_world_cells(
            assembly_info=assembly_info,
            assembly_path="HarborWard.zenscene",
            assembly_identity=SAMPLE_IDENTITY,
            cell_size=10.0,
            grid_origin=(0.0, 0.0),
        )

        self.assertEqual(index["schema"], 1)
        self.assertEqual(index["status"], "development_only")
        self.assertFalse(index["published_world"])
        self.assertEqual(index["assembly"]["path"], "HarborWard.zenscene")
        self.assertEqual(index["assembly"]["identity"], SAMPLE_IDENTITY)
        self.assertEqual(len(index["cells"]), 1)

        cell = index["cells"][0]
        self.assertEqual(cell["id"], "cell_0_0")
        self.assertEqual(cell["coord"], [0, 0])
        self.assertEqual(cell["nominal_rect"], {"min": [0.0, 0.0], "max": [10.0, 10.0]})
        self.assertEqual(cell["placements"], ["pier_01"])
        self.assertEqual(cell["models"], ["pier"])
        self.assertNotIn("transform", cell)

        cmin = cell["content_bounds"]["min"]
        cmax = cell["content_bounds"]["max"]
        for actual, expected in zip(cmin, [5.0, 1.0, 5.0]):
            self.assertAlmostEqual(actual, expected, places=5)
        for actual, expected in zip(cmax, [7.0, 5.0, 25.0]):
            self.assertAlmostEqual(actual, expected, places=5)
        # Overhang extends beyond nominal cell max Z=10.
        self.assertGreater(cmax[2], cell["nominal_rect"]["max"][1])

    def test_negative_cells_exact_boundaries_and_single_ownership(self) -> None:
        assembly_info = {
            "models": [_model("box", [-1.0, 0.0, -1.0], [1.0, 2.0, 1.0])],
            "instances": [
                _instance("at_origin", "box", _translation(0.0, 0.0, 0.0)),
                _instance("just_neg", "box", _translation(-0.001, 0.0, -0.001)),
                _instance("at_neg_edge", "box", _translation(-10.0, 0.0, -20.0)),
                _instance("at_pos_edge", "box", _translation(10.0, 0.0, 10.0)),
            ],
        }

        index = world_cells.build_world_cells(
            assembly_info=assembly_info,
            assembly_path="Grid.zenscene",
            assembly_identity=SAMPLE_IDENTITY,
            cell_size=10.0,
            grid_origin=(0.0, 0.0),
        )

        by_id = {cell["id"]: cell for cell in index["cells"]}
        self.assertEqual(set(by_id.keys()), {"cell_-1_-2", "cell_-1_-1", "cell_0_0", "cell_1_1"})
        self.assertEqual(by_id["cell_0_0"]["placements"], ["at_origin"])
        self.assertEqual(by_id["cell_-1_-1"]["placements"], ["just_neg"])
        self.assertEqual(by_id["cell_-1_-2"]["placements"], ["at_neg_edge"])
        self.assertEqual(by_id["cell_1_1"]["placements"], ["at_pos_edge"])

        # Verify single ownership across all cells.
        all_owned = [key for cell in index["cells"] for key in cell["placements"]]
        self.assertEqual(len(all_owned), 4)
        self.assertEqual(len(set(all_owned)), 4)

    def test_persistence_and_2x2_group_coverage_including_negatives(self) -> None:
        assembly_info = {
            "models": [
                _model("block", [-5.0, 0.0, -5.0], [5.0, 10.0, 5.0]),
                _model("horizon", [-500.0, -10.0, -500.0], [500.0, 200.0, 500.0]),
            ],
            "instances": [
                _instance("inst_horizon", "horizon", _translation(0.0, 0.0, 0.0)),
                _instance("p_neg2_neg2", "block", _translation(-240.0, 0.0, -240.0)),
                _instance("p_neg1_neg1", "block", _translation(-120.0, 0.0, -120.0)),
                _instance("p_0_0", "block", _translation(0.0, 0.0, 0.0)),
                _instance("p_1_0", "block", _translation(120.0, 0.0, 0.0)),
            ],
        }

        index = world_cells.build_world_cells(
            assembly_info=assembly_info,
            assembly_path="HarborWard.zenscene",
            assembly_identity=SAMPLE_IDENTITY,
            cell_size=120.0,
            grid_origin=(0.0, 0.0),
            persistent_keys=["inst_horizon"],
        )

        # Persistent placement is separated and excluded from cells and groups.
        self.assertEqual(index["persistent"]["placements"], ["inst_horizon"])
        self.assertEqual(index["persistent"]["models"], ["horizon"])
        self.assertEqual(
            index["persistent"]["bounds"],
            {"min": [-500.0, -10.0, -500.0], "max": [500.0, 200.0, 500.0]},
        )
        for cell in index["cells"]:
            self.assertNotIn("inst_horizon", cell["placements"])

        # Cells (-2, -2) and (-1, -1) both map to group (-1, -1) via floor division.
        # Cells (0, 0) and (1, 0) both map to group (0, 0).
        groups_by_id = {group["id"]: group for group in index["groups"]}
        self.assertEqual(set(groups_by_id.keys()), {"group_-1_-1", "group_0_0"})

        neg_group = groups_by_id["group_-1_-1"]
        self.assertEqual(neg_group["coord"], [-1, -1])
        self.assertEqual(neg_group["cell_span"], {"min": [-2, -2], "max": [-1, -1]})
        self.assertEqual(neg_group["children"], ["cell_-2_-2", "cell_-1_-1"])
        self.assertIsNone(neg_group["proxy"])
        self.assertEqual(
            neg_group["content_bounds"],
            {"min": [-245.0, 0.0, -245.0], "max": [-115.0, 10.0, -115.0]},
        )

        pos_group = groups_by_id["group_0_0"]
        self.assertEqual(pos_group["coord"], [0, 0])
        self.assertEqual(pos_group["cell_span"], {"min": [0, 0], "max": [1, 1]})
        self.assertEqual(pos_group["children"], ["cell_0_0", "cell_1_0"])
        self.assertIsNone(pos_group["proxy"])
        self.assertEqual(
            pos_group["content_bounds"],
            {"min": [-5.0, 0.0, -5.0], "max": [125.0, 10.0, 5.0]},
        )

        # Overall bounds include both static and persistent placements.
        self.assertEqual(
            index["overall_bounds"],
            {"min": [-500.0, -10.0, -500.0], "max": [500.0, 200.0, 500.0]},
        )

    def test_malformed_inputs_are_rejected(self) -> None:
        model = _model("box", [0, 0, 0], [1, 1, 1])
        instance = _instance("p1", "box", _translation(1, 0, 0))
        info = {"models": [model], "instances": [instance]}
        args = dict(assembly_info=info, assembly_path="World.zenscene",
                    assembly_identity=SAMPLE_IDENTITY, cell_size=10)
        cases = [dict(cell_size=x) for x in (0, -10, math.nan, math.inf, True, 1.e-320)]
        cases += [dict(grid_origin=(1.e30, 0)), dict(assembly_path="C:/tmp/World.zenscene"),
                  dict(persistent_keys=["missing"])]
        for bad in [dict(info, models=[dict(model, bounds=None)]),
                    dict(info, models=[_model("box", [2, 0, 0], [1, 1, 1])]),
                    dict(info, models=[model, model]), dict(info, instances=[instance, instance]),
                    dict(info, instances=[dict(instance, model="missing")])]:
            cases.append(dict(assembly_info=bad))
        for override in cases:
            with self.subTest(override=override), self.assertRaises(world_cells.WorldBuildError):
                world_cells.build_world_cells(**{**args, **override})


if __name__ == "__main__":
    unittest.main()
