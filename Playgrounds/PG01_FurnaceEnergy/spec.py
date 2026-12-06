"""PG01_FurnaceEnergy: White-furnace & colored-sky energy conservation test.

Places 8 spheres (diffuse albedo 0.50/0.85/1.00, conductor roughness 0.04/0.25/0.60,
clearcoat, anisotropy) in empty space with zero analytic lights under:
  1. Uniform L0 = 1.0 white furnace cubemap (analytic contract: diffuse linear RGB = rho * L0,
     and no surface may gain energy above L0 + epsilon).
  2. Smooth colored gradient sky cubemap (verifies SH/cosine normalization and Fresnel tinting).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    cook_gltf,
    make_base_setup,
    read_json,
    write_half_float_cube,
    write_json,
)
from masks import build_specimen_masks
from metrics import ENGINE_REF_THRESHOLDS, MITSUBA_REF_THRESHOLDS, MetricThresholds
from playground_base import ViewSpec, build_views_references, evaluate_view
from Playgrounds.generators.gltf_util import GltfBuilder, sphere_mesh, to_normalized
from reference import load_gltf_primitives

PLAYGROUND_ID = 'PG01_FurnaceEnergy'
DESCRIPTION = 'White-furnace analytic energy conservation (L = rho * L0) + colored gradient sky'
TIER = 'visual'

DIFFUSE_SPHERES = {
    'furnace_diffuse_050': 0.50,
    'furnace_diffuse_085': 0.85,
    'furnace_diffuse_100': 1.00,
}

ALL_SPHERES = [
    'furnace_diffuse_050',
    'furnace_diffuse_085',
    'furnace_diffuse_100',
    'furnace_metal_r004',
    'furnace_metal_r025',
    'furnace_metal_r060',
    'furnace_clearcoat',
    'furnace_anisotropy',
]

PG01_THRESHOLDS = MetricThresholds(
    max_flip_mean=0.055,
    max_flip_p99=0.18,
    max_energy_rel_err=0.08,
    min_ssim=0.94,
    max_local_block_err=0.14,
    max_global_err=0.03,
    ue5_channel_tol_8bit=14.0,
    max_anomaly_fraction=0.001,
    max_anomaly_pixels=5,
    max_srgb_rmse=8.0,
    max_p995_8bit=26.0,
)


def scene_dir(scene_cache: Path = DEFAULT_SCENE_CACHE) -> Path:
    return Path(scene_cache) / PLAYGROUND_ID


def generate(scene_cache: Path = DEFAULT_SCENE_CACHE, force: bool = False) -> dict[str, Any]:
    out = scene_dir(scene_cache)
    out.mkdir(parents=True, exist_ok=True)
    gltf_path = out / 'furnace_energy.gltf'
    pkg_path = out / 'furnace_energy.zenasset'
    manifest_path = out / 'pg_manifest.json'

    b = GltfBuilder('PG01_FurnaceEnergy')
    specs = [
        ('furnace_diffuse_050', {'pbrMetallicRoughness': {'baseColorFactor': [0.50, 0.50, 0.50, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0}}),
        ('furnace_diffuse_085', {'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0}}),
        ('furnace_diffuse_100', {'pbrMetallicRoughness': {'baseColorFactor': [1.00, 1.00, 1.00, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0}}),
        ('furnace_metal_r004', {'pbrMetallicRoughness': {'baseColorFactor': [0.96, 0.96, 0.96, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 0.04}}),
        ('furnace_metal_r025', {'pbrMetallicRoughness': {'baseColorFactor': [0.96, 0.96, 0.96, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 0.25}}),
        ('furnace_metal_r060', {'pbrMetallicRoughness': {'baseColorFactor': [0.96, 0.96, 0.96, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 0.60}}),
        ('furnace_clearcoat', {
            'pbrMetallicRoughness': {'baseColorFactor': [0.80, 0.80, 0.80, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.70},
            'extensions': {'KHR_materials_clearcoat': {'clearcoatFactor': 1.0, 'clearcoatRoughnessFactor': 0.05}},
        }),
        ('furnace_anisotropy', {
            'pbrMetallicRoughness': {'baseColorFactor': [0.92, 0.92, 0.94, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 0.30},
            'extensions': {'KHR_materials_anisotropy': {'anisotropyStrength': 0.85, 'anisotropyRotation': 0.785398}},
        }),
    ]
    # 2 rows of 4 spheres, spaced generously apart so mutual occlusion is tiny (< 2%)
    coords = [
        (-1.65, 0.55, 0.0), (-0.55, 0.55, 0.0), (0.55, 0.55, 0.0), (1.65, 0.55, 0.0),
        (-1.65, -0.55, 0.0), (-0.55, -0.55, 0.0), (0.55, -0.55, 0.0), (1.65, -0.55, 0.0),
    ]
    for (name, mat_spec), pos in zip(specs, coords):
        mid = b.add_material(name, mat_spec)
        b.add_mesh_node(name, sphere_mesh(pos, 0.32, rings=18, sectors=32), mid)
    b.save(out, 'furnace_energy')

    cook_gltf(gltf_path, pkg_path, profile='reference', force=force)
    _, _, norm = load_gltf_primitives(gltf_path)

    # 1. Exact uniform white furnace cubemap (L0 = 1.0 everywhere)
    white_ktx = out / 'furnace_white.ktx'
    white_faces = np.ones((6, 32, 32, 4), dtype=np.float32)
    write_half_float_cube(white_ktx, white_faces)

    # 2. Smooth colored gradient sky (remember KTX face 3 is world +Y sky, face 2 is world -Y ground)
    grad_ktx = out / 'furnace_gradient.ktx'
    grad_faces = np.ones((6, 32, 32, 4), dtype=np.float32)
    grad_faces[..., :3] = [0.75, 0.65, 0.55]  # horizon
    grad_faces[3, :, :, :3] = [0.55, 0.85, 1.35]  # world +Y sky
    grad_faces[2, :, :, :3] = [0.35, 0.25, 0.18]  # world -Y ground
    write_half_float_cube(grad_ktx, grad_faces)

    eye = to_normalized([0.0, 0.0, 3.65], norm)
    target = to_normalized([0.0, 0.0, 0.0], norm)
    views = []
    for env_id, env_path in [('white_furnace', white_ktx), ('gradient_sky', grad_ktx)]:
        setup = make_base_setup(
            gltf_path=gltf_path,
            package_path=pkg_path,
            norm_center=norm['center'],
            norm_scale=norm['scale'],
            env_path=env_path,
            eye=eye,
            target=target,
            lights=[],
            width=640,
            height=360,
            fov_degrees=38.0,
            env_intensity=1.0,
            env_lighting=True,
            env_skybox=True,
        )
        setup_path = out / f'furnace__{env_id}.zenrender'
        write_json(setup_path, setup)
        views.append({
            'view_id': 'furnace',
            'env_id': env_id,
            'setup_path': str(setup_path),
            'gltf_path': str(gltf_path),
        })

    manifest = {'playground_id': PLAYGROUND_ID, 'gltf': str(gltf_path), 'package': str(pkg_path), 'views': views}
    write_json(manifest_path, manifest)
    return manifest


# Mitsuba `principled` uses single-scatter GGX (no Kulla-Conty multiscatter compensation on rough metals r >= 0.50).
# Exclude furnace_metal_r060 from Tier-A Mitsuba energy gate; the analytic furnace oracle validates it instead.
TIER_A_EXCLUDED_SPHERES = {'furnace_metal_r060'}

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
            width=640,
            height=360,
            frames=32,
            oracle='golden',
            oracle_spp=32,
            tier_a_mitsuba=True,
            tier_a_spp=256,
            specimens=ALL_SPHERES,
            tier_a_exclude_specimens=TIER_A_EXCLUDED_SPHERES,
            thresholds=PG01_THRESHOLDS,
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

        # Analytic white-furnace energy conservation contract (L = rho * L0, L0 = 1.0)
        if v.env_id == 'white_furnace':
            seen_analytic: set[str] = set()
            for c in checks:
                sp = c.get('name', '')
                cur_mean = c.get('cur_mean_linear_rgb')
                if sp in seen_analytic or cur_mean is None:
                    continue
                if sp in DIFFUSE_SPHERES:
                    seen_analytic.add(sp)
                    expected = DIFFUSE_SPHERES[sp]
                    # Account for ~1-4% mutual sphere occlusion & dielectric F0=0.04 Fresnel split
                    mean_luma = float(np.mean(cur_mean))
                    rel_err = abs(mean_luma - expected) / max(expected, 0.05)
                    max_ch = float(np.max(cur_mean))
                    failed = []
                    if max_ch > 1.08:
                        failed.append(f'energy_gain={max_ch:.4f}>1.08')
                    if rel_err > 0.14:
                        failed.append(f'analytic_furnace_err={rel_err:.4f} (meas={mean_luma:.3f}, exp={expected:.2f})')
                    all_checks.append({
                        'name': f'analytic_{sp}',
                        'view': v.view_id,
                        'env': v.env_id,
                        'oracle': 'analytic',
                        'passed': len(failed) == 0,
                        'failed_checks': failed,
                        'energy_rel_err': rel_err,
                        'summary': f'meas={mean_luma:.4f} expected~{expected:.2f} (max_ch={max_ch:.4f})',
                        'anomaly_pixels': 0,
                    })
                elif sp.startswith('furnace_metal'):
                    seen_analytic.add(sp)
                    max_ch = float(np.max(cur_mean))
                    min_ch = float(np.min(cur_mean))
                    failed = []
                    if max_ch > 1.08:
                        failed.append(f'conductor_energy_gain={max_ch:.4f}>1.08')
                    if min_ch < 0.60:
                        failed.append(f'conductor_energy_loss={min_ch:.4f}<0.60')
                    all_checks.append({
                        'name': f'analytic_{sp}',
                        'view': v.view_id,
                        'env': v.env_id,
                        'oracle': 'analytic',
                        'passed': len(failed) == 0,
                        'failed_checks': failed,
                        'summary': f'linear_rgb={[round(x, 3) for x in cur_mean]}',
                        'anomaly_pixels': 0,
                    })

    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': all(c['passed'] for c in all_checks),
        'checks': all_checks,
        'provenance': provs,
    }
