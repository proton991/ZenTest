"""PG02_CornellMultiBounce: Closed Cornell Box testing multi-bounce diffuse GI, color bleed, and tight creases.

Zero environment skylight; lit solely by an emissive ceiling area panel + warm overhead point light.
Two camera views (960x540):
  1. `wide_box`: Classic Cornell view verifying red/green wall color bleed onto white boxes & ceiling bounce.
  2. `tight_crease`: Close-up of a recessed back-left alcove shelf testing WorldRadianceCache packing,
     ProbeHitAngleWeight leak prevention, and spacing=16 adaptive corner probes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    cook_gltf,
    load_capture_pair,
    make_base_setup,
    read_json,
    write_half_float_cube,
    write_json,
)
from metrics import MITSUBA_REF_THRESHOLDS, MetricThresholds
from playground_base import ViewSpec, build_views_references, evaluate_view
from Playgrounds.generators.gltf_util import GltfBuilder, box_mesh, make_light_entry, quad_mesh, rot_y_quat, to_normalized
from reference import load_gltf_primitives

import numpy as np

PLAYGROUND_ID = 'PG02_CornellMultiBounce'
DESCRIPTION = 'Closed Cornell Box: multi-bounce diffuse GI, red/green color bleed, WorldRadianceCache, tight creases'
TIER = 'visual'

PG02_THRESHOLDS = MetricThresholds(
    max_flip_mean=0.075,
    max_flip_p99=0.25,
    max_energy_rel_err=0.14,
    min_ssim=0.90,
    max_local_block_err=0.20,
    max_global_err=0.05,
    ue5_channel_tol_8bit=18.0,
    max_anomaly_fraction=0.001,
    max_anomaly_pixels=5,
    max_srgb_rmse=12.0,
    max_p995_8bit=38.0,
)


def scene_dir(scene_cache: Path = DEFAULT_SCENE_CACHE) -> Path:
    return Path(scene_cache) / PLAYGROUND_ID


def generate(scene_cache: Path = DEFAULT_SCENE_CACHE, force: bool = False) -> dict[str, Any]:
    out = scene_dir(scene_cache)
    out.mkdir(parents=True, exist_ok=True)
    gltf_path = out / 'cornell_box.gltf'
    pkg_path = out / 'cornell_box.zenasset'
    manifest_path = out / 'pg_manifest.json'

    b = GltfBuilder('PG02_CornellMultiBounce')
    m_white = b.add_material('matte_white', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.80, 0.80, 0.80, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
    })
    m_red = b.add_material('matte_red', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.78, 0.09, 0.07, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
    })
    m_green = b.add_material('matte_green', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.10, 0.72, 0.14, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
    })
    m_light = b.add_material('ceiling_emitter', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.1, 0.1, 0.1, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.9},
        'emissiveFactor': [1.0, 0.92, 0.78],
        'extensions': {'KHR_materials_emissive_strength': {'emissiveStrength': 8.0}},
    })

    # Room bounds: x in [-1.5, 1.5], y in [0.0, 3.0], z in [-1.5, 1.5]
    b.add_mesh_node('floor', quad_mesh([-1.5, 0, 1.5], [1.5, 0, 1.5], [1.5, 0, -1.5], [-1.5, 0, -1.5]), m_white)
    b.add_mesh_node('ceiling', quad_mesh([-1.5, 3, -1.5], [1.5, 3, -1.5], [1.5, 3, 1.5], [-1.5, 3, 1.5]), m_white)
    b.add_mesh_node('back_wall', quad_mesh([-1.5, 0, -1.5], [1.5, 0, -1.5], [1.5, 3, -1.5], [-1.5, 3, -1.5]), m_white)
    b.add_mesh_node('front_wall', quad_mesh([1.5, 0, 1.5], [-1.5, 0, 1.5], [-1.5, 3, 1.5], [1.5, 3, 1.5]), m_white)
    b.add_mesh_node('left_red_wall', quad_mesh([-1.5, 0, 1.5], [-1.5, 0, -1.5], [-1.5, 3, -1.5], [-1.5, 3, 1.5]), m_red)
    b.add_mesh_node('right_green_wall', quad_mesh([1.5, 0, -1.5], [1.5, 0, 1.5], [1.5, 3, 1.5], [1.5, 3, -1.5]), m_green)

    # Emissive ceiling luminaire
    b.add_mesh_node('ceiling_panel', quad_mesh([-0.45, 2.98, -0.45], [0.45, 2.98, -0.45], [0.45, 2.98, 0.45], [-0.45, 2.98, 0.45]), m_light)

    # Classic tall & short rotated matte boxes
    b.add_mesh_node('tall_box', box_mesh([-0.42, 0.0, -0.42], [0.42, 1.68, 0.42]), m_white,
                    translation=[-0.48, 0.0, -0.35], rotation=rot_y_quat(18.0))
    b.add_mesh_node('short_box', box_mesh([-0.40, 0.0, -0.40], [0.40, 0.85, 0.40]), m_white,
                    translation=[0.52, 0.0, 0.25], rotation=rot_y_quat(-18.0))

    # Recessed back-right tight shelf crease (exercises adaptive probes + bounce without light leaks)
    b.add_mesh_node('crease_shelf', box_mesh([0.72, 0.72, -1.50], [1.50, 0.80, -0.95]), m_white)
    b.add_mesh_node('crease_divider', box_mesh([0.72, 0.00, -1.50], [0.80, 0.80, -0.95]), m_white)

    b.save(out, 'cornell_box')
    cook_gltf(gltf_path, pkg_path, profile='reference', force=force)
    _, _, norm = load_gltf_primitives(gltf_path)

    black_ktx = out / 'black_env.ktx'
    black_faces = np.zeros((6, 16, 16, 4), dtype=np.float32)
    black_faces[..., 3] = 1.0
    write_half_float_cube(black_ktx, black_faces)

    lights = [
        make_light_entry(
            1,
            light_type=1,
            position=to_normalized([0.0, 2.75, 0.0], norm),
            direction=[0.0, -1.0, 0.0],
            color=[1.0, 0.93, 0.82],
            intensity=0.22,
        ),
    ]

    view_defs = [
        {
            'view_id': 'wide_box',
            'eye': [0.0, 1.48, 1.42],
            'target': [0.0, 1.38, -1.50],
            'fov': 58.0,
            'specimens': ['tall_box', 'short_box', 'left_red_wall', 'right_green_wall', 'back_wall', 'floor', 'ceiling'],
        },
        {
            'view_id': 'tight_crease',
            'eye': [0.10, 0.95, 0.45],
            'target': [1.10, 0.48, -1.30],
            'fov': 48.0,
            'specimens': ['crease_shelf', 'crease_divider', 'right_green_wall', 'back_wall', 'floor'],
        },
    ]

    views = []
    for vd in view_defs:
        setup = make_base_setup(
            gltf_path=gltf_path,
            package_path=pkg_path,
            norm_center=norm['center'],
            norm_scale=norm['scale'],
            env_path=black_ktx,
            eye=to_normalized(vd['eye'], norm),
            target=to_normalized(vd['target'], norm),
            lights=lights,
            width=960,
            height=540,
            fov_degrees=vd['fov'],
            env_intensity=0.0,
            env_lighting=False,
            env_skybox=False,
        )
        setup_path = out / f'{vd["view_id"]}__closed.zenrender'
        write_json(setup_path, setup)
        views.append({
            'view_id': vd['view_id'],
            'env_id': 'closed',
            'setup_path': str(setup_path),
            'gltf_path': str(gltf_path),
            'specimens': vd['specimens'],
        })

    manifest = {'playground_id': PLAYGROUND_ID, 'gltf': str(gltf_path), 'package': str(pkg_path), 'views': views}
    write_json(manifest_path, manifest)
    return manifest


def get_views(scene_cache: Path = DEFAULT_SCENE_CACHE, ref_spp: int = 64) -> list[ViewSpec]:
    m_path = scene_dir(scene_cache) / 'pg_manifest.json'
    if not m_path.is_file():
        generate(scene_cache)
    m = read_json(m_path)
    return [
        ViewSpec(
            view_id=v['view_id'],
            env_id=v['env_id'],
            setup_path=Path(v['setup_path']),
            gltf_path=Path(v['gltf_path']),
            width=960,
            height=540,
            frames=64,
            oracle='golden',
            oracle_spp=64,
            tier_a_mitsuba=True,
            tier_a_spp=256,
            specimens=v['specimens'],
            thresholds=PG02_THRESHOLDS,
            tier_a_thresholds=MITSUBA_REF_THRESHOLDS,
            evaluate_whole_frame=True,
        )
        for v in m['views']
    ]


def build_references(
    *,
    scene_cache: Path = DEFAULT_SCENE_CACHE,
    cache_root: Path,
    exe: Path = DEFAULT_ZENAPP,
    force: bool = False,
    mitsuba_spp: int = 256,
    engine_spp: int = 64,
    oracle_mode: str = 'both',
) -> list[dict[str, Any]]:
    return build_views_references(
        PLAYGROUND_ID,
        get_views(scene_cache, ref_spp=engine_spp),
        cache_root=cache_root,
        exe=exe,
        force=force,
        mitsuba_spp=mitsuba_spp,
        oracle_mode=oracle_mode,
    )


def run_verify(
    *,
    run_dir: Path,
    scene_cache: Path = DEFAULT_SCENE_CACHE,
    cache_root: Path,
    exe: Path = DEFAULT_ZENAPP,
    rebuild_reference: bool = False,
    save_all_sheets: bool = False,
    oracle_mode: str = 'both',
    view_filter: str | None = None,
) -> dict[str, Any]:
    views = get_views(scene_cache)
    if view_filter:
        views = [v for v in views if view_filter in f'{v.view_id}__{v.env_id}']

    prim_cache: dict[Path, list[dict[str, Any]]] = {}
    all_checks: list[dict[str, Any]] = []
    provs: dict[str, Any] = {}
    for v in views:
        checks, prov = evaluate_view(
            playground_id=PLAYGROUND_ID,
            view=v,
            run_dir=run_dir,
            cache_root=cache_root,
            exe=exe,
            rebuild_reference=rebuild_reference,
            save_all_sheets=save_all_sheets,
            oracle_mode=oracle_mode,
            primitives_cache=prim_cache,
        )
        all_checks.extend(checks)
        provs[f'{v.view_id}__{v.env_id}'] = prov

        # Physical multi-bounce invariants on wide_box
        if v.view_id == 'wide_box':
            by_name: dict[str, dict[str, Any]] = {}
            for c in checks:
                by_name.setdefault(c['name'], c)
            # Ceiling receives ONLY indirect bounce (ceiling emitter is coplanar and point light is below)
            ceil_rgb = by_name.get('ceiling', {}).get('cur_mean_linear_rgb')
            if ceil_rgb is not None:
                ceil_luma = float(np.mean(ceil_rgb))
                ok = ceil_luma > 0.015
                all_checks.append({
                    'name': 'physical_ceiling_bounce',
                    'view': v.view_id,
                    'env': v.env_id,
                    'oracle': 'physical',
                    'passed': ok,
                    'failed_checks': [] if ok else [f'ceiling_bounce_too_dark={ceil_luma:.4f}'],
                    'summary': f'ceiling_mean_linear={ceil_luma:.4f}',
                    'anomaly_pixels': 0,
                })
            # Tall box (near red wall) should be warmer than short box (near green wall)
            tall_rgb = by_name.get('tall_box', {}).get('cur_mean_linear_rgb')
            short_rgb = by_name.get('short_box', {}).get('cur_mean_linear_rgb')
            if tall_rgb is not None and short_rgb is not None:
                tall_rg = tall_rgb[0] - tall_rgb[1]
                short_gr = short_rgb[1] - short_rgb[0]
                ok = (tall_rg > 0.005) and (short_gr > 0.002)
                all_checks.append({
                    'name': 'physical_color_bleed',
                    'view': v.view_id,
                    'env': v.env_id,
                    'oracle': 'physical',
                    'passed': ok,
                    'failed_checks': [] if ok else [f'bleed_weak(tall_R-G={tall_rg:.4f},short_G-R={short_gr:.4f})'],
                    'summary': f'tall(R-G)={tall_rg:+.4f}, short(G-R)={short_gr:+.4f}',
                    'anomaly_pixels': 0,
                })

    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': all(c['passed'] for c in all_checks),
        'checks': all_checks,
        'provenance': provs,
    }
