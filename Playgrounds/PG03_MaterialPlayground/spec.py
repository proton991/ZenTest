"""PG03_MaterialPlayground: Per-specimen verification across 42 glTF PBR+extension materials x 2 environments.

Uses ZenTest/Playgrounds/PG03_MaterialPlayground/Assets/material_playground.gltf and adds 6 close-up specimen-group
views rendered under BOTH:
  1. Soft studio sky (`Assets/playground_env.ktx`, all 4 scene lights on)
  2. Compact HDR sun (`Data/Textures/Environments/kloofendal_48d_partly_cloudy_puresky_1k.hdr`)
so both soft skylight and compact HDR-sun paths (ScreenProbeSources, non-base PrefilteredLobe
anisotropy/clearcoat/sheen/retroreflection, signed-difference sky subtraction) are verified
for every individual specimen node.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    KLOOFENDAL_HDR,
    MATERIAL_PLAYGROUND_DIR,
    ZEN_ENGINE_ROOT,
    cook_gltf,
    read_json,
    write_json,
)
from metrics import ENGINE_REF_THRESHOLDS, MITSUBA_REF_THRESHOLDS, MetricThresholds
from playground_base import ViewSpec, build_views_references, evaluate_view
from Playgrounds.generators.gltf_util import to_normalized

PLAYGROUND_ID = 'PG03_MaterialPlayground'
DESCRIPTION = '42-material glTF PBR + KHR_materials_* per-specimen showcase x dual environments (studio + HDR sun)'
TIER = 'visual'

# 6 tightly-framed specimen-group close-ups covering every ball, card, glass bay, shell, and lantern
CAMERA_GROUPS: list[dict[str, Any]] = [
    {
        'view_id': 'metals_specular',
        'eye': [-2.55, 1.42, 2.75],
        'target': [-2.55, 0.28, 1.10],
        'fov': 42.0,
        'specimens': [
            'sphere_metal_polished',
            'sphere_metal_rough',
            'sphere_khr_specular',
            'card_spec_gloss',
        ],
    },
    {
        'view_id': 'anisotropy_clearcoat',
        'eye': [0.22, 0.72, 1.72],
        'target': [0.22, 0.24, 1.05],
        'fov': 52.0,
        'specimens': [
            'sphere_clearcoat',
            'sphere_sheen',
            'sphere_anisotropy',
        ],
    },
    {
        'view_id': 'dielectric_spheres',
        'eye': [-2.70, 0.72, 3.45],
        'target': [-2.70, 0.25, 1.80],
        'fov': 40.0,
        'specimens': [
            'sphere_iridescence',
            'sphere_dispersion',
            'sphere_high_ior_2',
            'sphere_ior_1_5',
        ],
    },
    {
        'view_id': 'cards_and_emission',
        'eye': [-0.25, 0.78, 3.48],
        'target': [-0.25, 0.28, 1.72],
        'fov': 44.0,
        'specimens': [
            'card_uv_xform_vcol',
            'card_retroreflection',
            'card_unlit',
            'card_emissive_hdr',
            'card_material_variant',
        ],
    },
    {
        'view_id': 'transmission_bays',
        'eye': [0.0, 1.55, 3.65],
        'target': [0.0, 1.48, -1.50],
        'fov': 46.0,
        'specimens': [
            'pane_opaque_control',
            'pane_thin_clear',
            'pane_thin_tinted',
            'pane_thin_rough',
            'slab_closed_clear',
            'slab_closed_beer',
            'card_alpha_mask',
            'card_blend_50',
            'card_blend_35_freestanding',
            'pane_diffuse_trans',
            'slab_volume_scatter',
            'slab_non_unit_scale',
            'red_bounce_wall',
            'white_bleed_receiver',
        ],
    },
    {
        'view_id': 'shells_and_lantern',
        'eye': [3.15, 1.15, 3.65],
        'target': [3.35, 0.65, 0.80],
        'fov': 46.0,
        'specimens': [
            'nested_shell_outer',
            'nested_shell_inner',
            'lantern_cap_bot',
            'lantern_cap_top',
            'lantern_receiver_wall',
            'nearby_control_emissive',
        ],
    },
]

# Calibrated thresholds for screen-probes vs converged full-res pixel-gather oracle:
# screen-probes at spacing=16 uses stochastic probe interpolation on diffuse/rough surfaces and
# mirror/glossy reflections, while localized artifacts (e.g. khr_anisotropy blue/black sun hole)
# trigger anomaly_pixels >> 5 and flip_p99 >> 0.25 immediately.
PG03_SPECIMEN_THRESHOLDS = MetricThresholds(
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
    max_p995_8bit=30.0,
)

PG03_SPECULAR_REFRACTIVE_THRESHOLDS = MetricThresholds(
    max_flip_mean=0.075,
    max_flip_p99=0.24,
    max_energy_rel_err=0.10,
    min_ssim=0.91,
    max_local_block_err=0.22,
    max_global_err=0.05,
    ue5_channel_tol_8bit=18.0,
    max_anomaly_fraction=0.001,
    max_anomaly_pixels=5,
    max_srgb_rmse=12.0,
    max_p995_8bit=40.0,
)

SPECULAR_REFRACTIVE_NODES = {
    'sphere_metal_polished',
    'sphere_dispersion',
    'sphere_high_ior_2',
    'sphere_ior_1_5',
    'nested_shell_outer',
    'nested_shell_inner',
    'pane_thin_clear',
    'pane_thin_tinted',
    'pane_thin_rough',
    'slab_closed_clear',
    'slab_closed_beer',
    'slab_non_unit_scale',
    'card_blend_50',
    'card_blend_35_freestanding',
    'card_alpha_mask',
}


def scene_dir(scene_cache: Path = DEFAULT_SCENE_CACHE) -> Path:
    return Path(scene_cache) / PLAYGROUND_ID


def generate(scene_cache: Path = DEFAULT_SCENE_CACHE, force: bool = False) -> dict[str, Any]:
    """Ensure MaterialPlayground is cooked and write the 6 x 2 per-specimen .zenrender setups."""
    gltf_path = MATERIAL_PLAYGROUND_DIR / 'material_playground.gltf'
    if not gltf_path.is_file():
        raise FileNotFoundError(f'Expected MaterialPlayground glTF at {gltf_path}')
    out_dir = scene_dir(scene_cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    package_path = out_dir / 'material_playground.zenasset'
    cook_gltf(gltf_path, package_path, profile='reference', force=force)

    overview_path = MATERIAL_PLAYGROUND_DIR / 'playground_overview.zenrender'
    base_setup = read_json(overview_path)
    base_setup['packagePath'] = str(package_path.resolve())
    base_setup['sourcePath'] = str(gltf_path.resolve())
    base_setup['rendering']['scenePath'] = str(gltf_path.resolve())

    manifest = read_json(MATERIAL_PLAYGROUND_DIR / 'manifest.json')
    norm = manifest['normalization']

    environments: list[tuple[str, Path]] = [
        ('studio_ktx', (MATERIAL_PLAYGROUND_DIR / 'playground_env.ktx').resolve()),
    ]
    if KLOOFENDAL_HDR.is_file():
        environments.append(('kloofendal_sun', KLOOFENDAL_HDR.resolve()))

    generated_views: list[dict[str, Any]] = []

    for env_id, env_path in environments:
        for grp in CAMERA_GROUPS:
            setup = copy.deepcopy(base_setup)
            setup['defaultEnvironment'] = str(env_path)
            setup['rendering']['environment'].update(
                texturePath=str(env_path),
                intensity=1.0,
                rotationDegrees=0.0,
                lighting=True,
                skybox=True,
            )
            setup['camera'].update(
                eye=to_normalized(grp['eye'], norm),
                target=to_normalized(grp['target'], norm),
                aspect=960.0 / 540.0,
                verticalFovDegrees=float(grp['fov']),
            )
            setup['run'].update(
                windowWidth=960,
                windowHeight=540,
                renderWidth=960,
                renderHeight=540,
                fullscreen=False,
                followWindow=False,
                vsync=False,
            )
            setup_file = out_dir / f'{grp["view_id"]}__{env_id}.zenrender'
            write_json(setup_file, setup)
            generated_views.append({
                'view_id': grp['view_id'],
                'env_id': env_id,
                'setup_path': str(setup_file),
                'gltf_path': str(gltf_path.resolve()),
                'specimens': list(grp['specimens']),
            })

    pg_manifest = {
        'playground_id': PLAYGROUND_ID,
        'gltf': str(gltf_path.resolve()),
        'package': str(package_path.resolve()),
        'views': generated_views,
    }
    write_json(out_dir / 'pg_manifest.json', pg_manifest)
    return pg_manifest


# Specimens using glTF extensions whose BRDF/media models are not natively represented by Mitsuba 3 `principled`.
# They remain strictly verified by Tier-B `golden` and visible in whole-frame contact sheets.
TIER_A_EXCLUDED_SPECIMENS = {
    'sphere_sheen',          # KHR_materials_sheen (Charlie NDF vs Disney sheen)
    'sphere_iridescence',    # KHR_materials_iridescence (thin-film spectral interference)
    'sphere_dispersion',     # KHR_materials_dispersion (spectral Abbe dispersion)
    'card_retroreflection',  # KHR_materials_retroreflection (micro-corner-cube BRDF)
    'card_spec_gloss',       # KHR_materials_pbrSpecularGlossiness (RGB dielectric F0)
    'card_unlit',            # KHR_materials_unlit (display-referred inverse-Reinhard bypass)
    'slab_volume_scatter',   # KHR_materials_volume_scatter (multiscatter volume approximation)
}


def get_views(scene_cache: Path = DEFAULT_SCENE_CACHE, ref_spp: int = 64) -> list[ViewSpec]:
    m_path = scene_dir(scene_cache) / 'pg_manifest.json'
    if not m_path.is_file():
        generate(scene_cache)
    pg_manifest = read_json(m_path)
    specs: list[ViewSpec] = []
    for entry in pg_manifest['views']:
        sp_thresholds = {
            n: PG03_SPECULAR_REFRACTIVE_THRESHOLDS
            for n in entry['specimens']
            if n in SPECULAR_REFRACTIVE_NODES
        }
        specs.append(ViewSpec(
            view_id=entry['view_id'],
            env_id=entry['env_id'],
            setup_path=Path(entry['setup_path']),
            gltf_path=Path(entry['gltf_path']),
            width=960,
            height=540,
            frames=32,
            oracle='golden',
            oracle_spp=32,
            tier_a_mitsuba=True,
            tier_a_spp=256,
            specimens=entry['specimens'],
            tier_a_exclude_specimens=TIER_A_EXCLUDED_SPECIMENS,
            thresholds=PG03_SPECIMEN_THRESHOLDS,
            specimen_thresholds=sp_thresholds,
            tier_a_thresholds=MITSUBA_REF_THRESHOLDS,
            evaluate_whole_frame=True,
        ))
    return specs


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

    passed = all(c['passed'] for c in all_checks)
    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': passed,
        'checks': all_checks,
        'provenance': provs,
    }
