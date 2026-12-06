"""PG05_HDRSunAndShadows: Open courtyard strip with thin railings/flagpoles, arch, alpha foliage & resting decals.

Exercises:
  - ScreenProbeSources coarse/fine sun visibility under compact HDR sun (kloofendal).
  - Thin 2-6 px vertical railings & flagpoles (sub-probe occluders without light leaks or fireflies).
  - Alpha-masked foliage cutout cards (Mip-vs-RT visibility agreement).
  - Resting coplanar AlphaMode::Blend decals on floor & wall (mirrors NewSponza_Main dirt_decal!).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    KLOOFENDAL_HDR,
    cook_gltf,
    make_base_setup,
    read_json,
    write_half_float_cube,
    write_json,
)
from metrics import MITSUBA_REF_THRESHOLDS, MetricThresholds
from playground_base import ViewSpec, build_views_references, evaluate_view
from Playgrounds.generators.gltf_util import (
    GltfBuilder,
    box_mesh,
    cylinder_mesh,
    make_decal_texture,
    make_foliage_cutout_texture,
    make_light_entry,
    quad_mesh,
    to_normalized,
)
from reference import load_gltf_primitives

PLAYGROUND_ID = 'PG05_HDRSunAndShadows'
DESCRIPTION = 'HDR sun courtyard: thin 2-6px railings/flagpoles, arch, alpha-mask foliage, resting floor/wall decals'
TIER = 'visual'

PG05_THRESHOLDS = MetricThresholds(
    max_flip_mean=0.075,
    max_flip_p99=0.25,
    max_energy_rel_err=0.12,
    min_ssim=0.90,
    max_local_block_err=0.22,
    max_global_err=0.05,
    ue5_channel_tol_8bit=18.0,
    max_anomaly_fraction=0.001,
    max_anomaly_pixels=5,
    max_srgb_rmse=12.0,
    max_p995_8bit=42.0,
)


def scene_dir(scene_cache: Path = DEFAULT_SCENE_CACHE) -> Path:
    return Path(scene_cache) / PLAYGROUND_ID


def generate(scene_cache: Path = DEFAULT_SCENE_CACHE, force: bool = False) -> dict[str, Any]:
    out = scene_dir(scene_cache)
    out.mkdir(parents=True, exist_ok=True)
    gltf_path = out / 'hdr_sun_courtyard.gltf'
    pkg_path = out / 'hdr_sun_courtyard.zenasset'
    manifest_path = out / 'pg_manifest.json'

    b = GltfBuilder('PG05_HDRSunAndShadows')
    t_leaf = b.add_texture('foliage', make_foliage_cutout_texture(128))
    t_decal = b.add_texture('decal', make_decal_texture(64))

    m_stone = b.add_material('courtyard_stone', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.72, 0.69, 0.63, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.85},
    })
    m_plaster = b.add_material('courtyard_plaster', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.82, 0.78, 0.72, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.90},
    })
    m_iron = b.add_material('dark_iron_railing', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.18, 0.19, 0.21, 1.0], 'metallicFactor': 0.85, 'roughnessFactor': 0.35},
    })
    m_foliage = b.add_material('alpha_foliage', {
        'alphaMode': 'MASK',
        'alphaCutoff': 0.5,
        'doubleSided': True,
        'pbrMetallicRoughness': {
            'baseColorFactor': [1.0, 1.0, 1.0, 1.0],
            'baseColorTexture': {'index': t_leaf},
            'metallicFactor': 0.0,
            'roughnessFactor': 0.75,
        },
    })
    m_decal = b.add_material('resting_dirt_decal', {
        'alphaMode': 'BLEND',
        'pbrMetallicRoughness': {
            'baseColorFactor': [1.0, 1.0, 1.0, 0.40],
            'baseColorTexture': {'index': t_decal},
            'metallicFactor': 0.0,
            'roughnessFactor': 0.92,
        },
    })

    # Courtyard floor & back wall
    b.add_mesh_node('courtyard_floor', quad_mesh([-5.0, 0, 4.0], [5.0, 0, 4.0], [5.0, 0, -4.0], [-5.0, 0, -4.0]), m_stone)
    b.add_mesh_node('courtyard_back_wall', quad_mesh([-5.0, 0, -3.5], [5.0, 0, -3.5], [5.0, 3.6, -3.5], [-5.0, 3.6, -3.5]), m_plaster)

    # Overhanging arch (2 pillars + lintel) casting a crisp shadowed walkway
    b.add_mesh_node('arch_pillar_left', box_mesh([-2.4, 0.0, -1.6], [-1.8, 2.8, -0.9]), m_stone)
    b.add_mesh_node('arch_pillar_right', box_mesh([1.8, 0.0, -1.6], [2.4, 2.8, -0.9]), m_stone)
    b.add_mesh_node('arch_lintel', box_mesh([-2.6, 2.5, -1.75], [2.6, 3.3, -0.75]), m_stone)

    # Thin vertical railings (2-6 px at 960x540) + 2 tall flagpoles
    for i in range(9):
        rx = -1.6 + i * 0.40
        b.add_mesh_node(f'railing_post_{i}', box_mesh([rx - 0.018, 0.0, -0.35], [rx + 0.018, 1.05, -0.31]), m_iron)
    b.add_mesh_node('railing_top_bar', box_mesh([-1.75, 1.03, -0.36], [1.75, 1.08, -0.30]), m_iron)
    b.add_mesh_node('flagpole_left', cylinder_mesh([-3.2, 0.0, -0.6], radius=0.028, height=3.8, segments=12), m_iron)
    b.add_mesh_node('flagpole_right', cylinder_mesh([3.2, 0.0, -0.6], radius=0.028, height=3.8, segments=12), m_iron)

    # Alpha-masked foliage cards mounted along the arch and wall
    for i, fx in enumerate((-1.1, 0.0, 1.1)):
        b.add_mesh_node(
            f'foliage_card_{i}',
            quad_mesh([fx - 0.45, 1.65, -0.72], [fx + 0.45, 1.65, -0.72], [fx + 0.45, 2.55, -0.72], [fx - 0.45, 2.55, -0.72]),
            m_foliage,
        )

    # Resting coplanar floor and wall decals (2mm offset, testing decal decoupling without darkening)
    b.add_mesh_node('floor_decal_a', quad_mesh([-1.4, 0.002, 1.6], [-0.2, 0.002, 1.6], [-0.2, 0.002, 0.4], [-1.4, 0.002, 0.4]), m_decal)
    b.add_mesh_node('floor_decal_b', quad_mesh([0.2, 0.002, 1.6], [1.4, 0.002, 1.6], [1.4, 0.002, 0.4], [0.2, 0.002, 0.4]), m_decal)
    b.add_mesh_node('wall_decal', quad_mesh([-0.8, 0.5, -3.498], [0.8, 0.5, -3.498], [0.8, 1.9, -3.498], [-0.8, 1.9, -3.498]), m_decal)

    b.save(out, 'hdr_sun_courtyard')
    cook_gltf(gltf_path, pkg_path, profile='reference', force=force)
    _, _, norm = load_gltf_primitives(gltf_path)

    # Compact HDR sun KTX fallback if kloofendal isn't downloaded
    sun_ktx = out / 'compact_hdr_sun.ktx'
    faces = np.zeros((6, 64, 64, 4), dtype=np.float32)
    faces[..., :3] = [0.25, 0.32, 0.45]
    faces[3, :, :, :3] = [0.30, 0.45, 0.72]
    faces[3, 10:14, 24:28, :3] = [18000.0, 16000.0, 13000.0]
    faces[2, :, :, :3] = [0.10, 0.09, 0.08]
    faces[..., 3] = 1.0
    write_half_float_cube(sun_ktx, faces)

    env_path = KLOOFENDAL_HDR.resolve() if KLOOFENDAL_HDR.is_file() else sun_ktx
    lights = [
        make_light_entry(
            1,
            light_type=0,
            position=to_normalized([3.0, 5.0, 3.0], norm),
            direction=[-0.45, -0.68, -0.58],
            color=[1.0, 0.94, 0.84],
            intensity=3.6,
        ),
    ]

    view_defs = [
        ('arch_railings', [0.4, 1.55, 3.45], [0.0, 1.35, -1.6], 48.0,
         ['courtyard_floor', 'courtyard_back_wall', 'arch_pillar_left', 'arch_pillar_right', 'arch_lintel', 'foliage_card_1']),
        ('decal_floor', [0.0, 1.35, 2.75], [0.0, 0.25, -0.4], 48.0,
         ['courtyard_floor', 'floor_decal_a', 'floor_decal_b', 'courtyard_back_wall', 'wall_decal']),
    ]

    views = []
    for vid, eye, tgt, fov, specimens in view_defs:
        setup = make_base_setup(
            gltf_path=gltf_path,
            package_path=pkg_path,
            norm_center=norm['center'],
            norm_scale=norm['scale'],
            env_path=env_path,
            eye=to_normalized(eye, norm),
            target=to_normalized(tgt, norm),
            lights=lights,
            width=960,
            height=540,
            fov_degrees=fov,
        )
        sp = out / f'{vid}__kloofendal_sun.zenrender'
        write_json(sp, setup)
        views.append({
            'view_id': vid,
            'env_id': 'kloofendal_sun',
            'setup_path': str(sp),
            'gltf_path': str(gltf_path),
            'specimens': specimens,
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
            frames=32,
            oracle='golden',
            oracle_spp=32,
            tier_a_mitsuba=True,
            tier_a_spp=256,
            specimens=v['specimens'],
            thresholds=PG05_THRESHOLDS,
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

    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': all(c['passed'] for c in all_checks),
        'checks': all_checks,
        'provenance': provs,
    }
