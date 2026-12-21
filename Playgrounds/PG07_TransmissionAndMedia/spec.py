"""PG07_TransmissionAndMedia: Optical bench testing Opaque+Decal vs Volume transmission parity.

Tests two reference scenes and an isolated cache path:
  1. `opaque_plus_decal`: Opaque bay + resting coplanar AlphaMode::Blend decal (exercises Opt #5A
     decal decoupling — must stay on lean Binary/fast opaque path without darkening beneath the decal).
  2. `volume_optical_bench`: Thin tinted glass, thick Beer-Lambert slab, dispersive glass, nested
     refractive shells, and resting decal (verifies volumetric refraction, Beer-Lambert absorption,
     and split-vs-unified shading parity).
  3. `cache_transmission`: A hidden emitter lights a diffuse wall through a tinted pane.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    build_provenance,
    cook_gltf,
    make_base_setup,
    read_json,
    run_zenapp,
    write_half_float_cube,
    write_json,
)
from metrics import MITSUBA_REF_THRESHOLDS
from playground_base import ViewSpec, build_views_references, evaluate_view
from Playgrounds.Generators.gltf_util import (
    GltfBuilder,
    box_mesh,
    make_decal_texture,
    make_light_entry,
    quad_mesh,
    sphere_mesh,
    to_normalized,
)
from reference import load_gltf_primitives

PLAYGROUND_ID = 'PG07_TransmissionAndMedia'
DESCRIPTION = 'Optical bench: Opaque+Decal fast-path vs Volume (thin/Beer-Lambert/dispersive/nested shells) parity'
TIER = 'visual'


def scene_dir(scene_cache: Path = DEFAULT_SCENE_CACHE) -> Path:
    return Path(scene_cache) / PLAYGROUND_ID


def _build_stage(b: GltfBuilder, t_decal: int) -> None:
    m_floor = b.add_material('bench_floor', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.55, 0.55, 0.55, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.90},
    })
    m_wall = b.add_material('receiver_wall', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.95},
    })
    m_opaque = b.add_material('opaque_control_block', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.28, 0.30, 0.34, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.75},
    })
    m_decal = b.add_material('resting_bench_decal', {
        'alphaMode': 'BLEND',
        'pbrMetallicRoughness': {
            'baseColorFactor': [1.0, 1.0, 1.0, 0.35],
            'baseColorTexture': {'index': t_decal},
            'metallicFactor': 0.0,
            'roughnessFactor': 0.92,
        },
    })
    b.add_mesh_node('bench_floor', quad_mesh([-3.2, 0, 2.5], [3.2, 0, 2.5], [3.2, 0, -2.5], [-3.2, 0, -2.5]), m_floor)
    b.add_mesh_node('receiver_wall', quad_mesh([-3.2, 0, -2.0], [3.2, 0, -2.0], [3.2, 2.4, -2.0], [-3.2, 2.4, -2.0]), m_wall)
    b.add_mesh_node('opaque_control', box_mesh([-2.5, 0.15, -0.9], [-1.7, 1.35, -0.5]), m_opaque)
    b.add_mesh_node('resting_decal', quad_mesh([-2.4, 0.3, -1.998], [-1.6, 0.3, -1.998], [-1.6, 1.3, -1.998], [-2.4, 1.3, -1.998]), m_decal)


def generate(scene_cache: Path = DEFAULT_SCENE_CACHE, force: bool = False) -> dict[str, Any]:
    out = scene_dir(scene_cache)
    out.mkdir(parents=True, exist_ok=True)

    sky_ktx = out / 'optical_sky.ktx'
    faces = np.zeros((6, 32, 32, 4), dtype=np.float32)
    faces[..., :3] = [0.16, 0.18, 0.22]
    faces[3, :, :, :3] = [0.30, 0.36, 0.46]
    faces[2, :, :, :3] = [0.08, 0.08, 0.08]
    faces[..., 3] = 1.0
    write_half_float_cube(sky_ktx, faces)

    views: list[dict[str, Any]] = []

    # Variant 1: Opaque + Resting Decal ONLY (no transmissive glass -> exercises Opt #5A decal decoupling)
    b1 = GltfBuilder('PG07_OpaqueDecal')
    t1 = b1.add_texture('decal', make_decal_texture(64))
    _build_stage(b1, t1)
    m_pedestal = b1.add_material('matte_pedestal', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.75, 0.40, 0.22, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.80},
    })
    b1.add_mesh_node('opaque_pedestal', box_mesh([0.2, 0.0, -0.9], [1.4, 1.1, -0.2]), m_pedestal)
    gltf1 = b1.save(out, 'opaque_plus_decal')
    pkg1 = out / 'opaque_plus_decal.zenasset'
    cook_gltf(gltf1, pkg1, profile='reference', force=force)
    _, _, norm1 = load_gltf_primitives(gltf1)

    lights1 = [
        make_light_entry(1, light_type=0, position=to_normalized([0, 2.5, 4.0], norm1),
                         direction=[0.0, -0.22, -0.975], color=[1.0, 0.98, 0.94], intensity=3.2),
    ]
    setup1 = make_base_setup(
        gltf_path=gltf1, package_path=pkg1, norm_center=norm1['center'], norm_scale=norm1['scale'],
        env_path=sky_ktx, eye=to_normalized([0.0, 1.05, 2.55], norm1), target=to_normalized([0.0, 0.78, -1.4], norm1),
        lights=lights1, width=960, height=540, fov_degrees=48.0,
    )
    sp1 = out / 'opaque_plus_decal__studio.zenrender'
    write_json(sp1, setup1)
    views.append({
        'view_id': 'opaque_plus_decal',
        'env_id': 'studio',
        'setup_path': str(sp1),
        'gltf_path': str(gltf1),
        'specimens': ['opaque_control', 'opaque_pedestal', 'receiver_wall', 'bench_floor'],
    })

    # Variant 2: Full Volume Optical Bench (thin tinted + thick Beer-Lambert + dispersive + nested shells + decal)
    b2 = GltfBuilder('PG07_VolumeBench')
    t2 = b2.add_texture('decal', make_decal_texture(64))
    _build_stage(b2, t2)
    m_thin_cyan = b2.add_material('thin_tinted_pane', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.25, 0.85, 0.95, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.03},
        'doubleSided': True,
        'extensions': {'KHR_materials_transmission': {'transmissionFactor': 1.0}, 'KHR_materials_ior': {'ior': 1.5}},
    })
    m_beer = b2.add_material('beer_lambert_slab', {
        'pbrMetallicRoughness': {'baseColorFactor': [1.0, 1.0, 1.0, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.02},
        'extensions': {
            'KHR_materials_transmission': {'transmissionFactor': 1.0},
            'KHR_materials_ior': {'ior': 1.5},
            'KHR_materials_volume': {
                'thicknessFactor': 0.35, 'attenuationDistance': 0.30, 'attenuationColor': [0.22, 0.86, 0.42],
            },
        },
    })
    m_disp = b2.add_material('dispersive_sphere', {
        'pbrMetallicRoughness': {'baseColorFactor': [1.0, 1.0, 1.0, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.02},
        'extensions': {
            'KHR_materials_transmission': {'transmissionFactor': 1.0},
            'KHR_materials_ior': {'ior': 1.55},
            'KHR_materials_volume': {'thicknessFactor': 0.40},
            'KHR_materials_dispersion': {'dispersion': 4.0},
        },
    })
    m_shell_outer = b2.add_material('shell_outer', {
        'pbrMetallicRoughness': {'baseColorFactor': [1.0, 1.0, 1.0, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.02},
        'extensions': {
            'KHR_materials_transmission': {'transmissionFactor': 1.0},
            'KHR_materials_ior': {'ior': 1.5},
            'KHR_materials_volume': {'thicknessFactor': 0.08},
        },
    })
    m_shell_inner = b2.add_material('shell_inner', {
        'pbrMetallicRoughness': {'baseColorFactor': [1.0, 1.0, 1.0, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.02},
        'extensions': {
            'KHR_materials_transmission': {'transmissionFactor': 1.0},
            'KHR_materials_ior': {'ior': 1.5},
            'KHR_materials_volume': {
                'thicknessFactor': 0.06, 'attenuationDistance': 0.35, 'attenuationColor': [1.0, 0.52, 0.16],
            },
        },
    })

    b2.add_mesh_node('thin_tinted_pane', quad_mesh([-1.35, 0.20, -0.70], [-0.45, 0.20, -0.70], [-0.45, 1.35, -0.70], [-1.35, 1.35, -0.70]), m_thin_cyan)
    b2.add_mesh_node('beer_lambert_slab', box_mesh([-0.15, 0.20, -0.90], [0.65, 1.35, -0.55]), m_beer)
    b2.add_mesh_node('dispersive_sphere', sphere_mesh([1.15, 0.55, -0.55], 0.34), m_disp)
    b2.add_mesh_node('nested_outer', box_mesh([1.75, 0.20, -1.00], [2.55, 1.10, -0.20]), m_shell_outer)
    b2.add_mesh_node('nested_inner', box_mesh([1.95, 0.40, -0.80], [2.35, 0.90, -0.40]), m_shell_inner)

    gltf2 = b2.save(out, 'volume_optical_bench')
    pkg2 = out / 'volume_optical_bench.zenasset'
    cook_gltf(gltf2, pkg2, profile='reference', force=force)
    _, _, norm2 = load_gltf_primitives(gltf2)

    lights2 = [
        make_light_entry(1, light_type=0, position=to_normalized([0, 2.5, 4.0], norm2),
                         direction=[0.0, -0.22, -0.975], color=[1.0, 0.98, 0.94], intensity=3.2),
        make_light_entry(2, light_type=1, position=to_normalized([2.15, 0.65, -0.60], norm2),
                         direction=[0.0, -1.0, 0.0], color=[0.85, 0.95, 1.0], intensity=0.05),
    ]
    setup2 = make_base_setup(
        gltf_path=gltf2, package_path=pkg2, norm_center=norm2['center'], norm_scale=norm2['scale'],
        env_path=sky_ktx, eye=to_normalized([0.0, 1.05, 2.55], norm2), target=to_normalized([0.0, 0.78, -1.4], norm2),
        lights=lights2, width=960, height=540, fov_degrees=48.0,
    )
    sp2 = out / 'volume_optical_bench__studio.zenrender'
    write_json(sp2, setup2)
    views.append({
        'view_id': 'volume_optical_bench',
        'env_id': 'studio',
        'setup_path': str(sp2),
        'gltf_path': str(gltf2),
        'specimens': ['opaque_control', 'thin_tinted_pane', 'beer_lambert_slab', 'dispersive_sphere', 'nested_outer', 'receiver_wall'],
    })

    manifest = {'playground_id': PLAYGROUND_ID, 'views': views}
    write_json(out / 'pg_manifest.json', manifest)
    return manifest


# Mitsuba `dielectric` is non-dispersive RGB; exclude KHR_materials_dispersion sphere from strict Mitsuba gate.
MITSUBA_EXCLUDED_SPECIMENS = {'dispersive_sphere'}


def get_views(scene_cache: Path = DEFAULT_SCENE_CACHE) -> list[ViewSpec]:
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
            mitsuba_spp=1024,
            specimens=v['specimens'],
            exclude_specimens=MITSUBA_EXCLUDED_SPECIMENS,
            thresholds=MITSUBA_REF_THRESHOLDS,
            evaluate_whole_frame=True,
        )
        for v in m['views']
    ]


def build_references(
    *,
    scene_cache: Path = DEFAULT_SCENE_CACHE,
    cache_root: Path,
    force: bool = False,
    mitsuba_spp: int = 1024,
) -> list[dict[str, Any]]:
    return build_views_references(
        PLAYGROUND_ID,
        get_views(scene_cache),
        cache_root=cache_root,
        force=force,
        mitsuba_spp=mitsuba_spp,
    )


def _cache_transmission(out: Path, sky: Path, exe: Path) -> tuple[dict, dict]:
    # Looking at the black receiver, all primary diffuse rays leave toward
    # +Z. Only a second segment from the white wall can reach the emitter
    # at negative Z. A neutral bounce must reproduce the filter's RGB ratios.
    b = GltfBuilder('CacheTransmission')

    def panel(name, z, left, right, height, rgb, **properties):
        material = b.add_material(name, dict(doubleSided=True, pbrMetallicRoughness=dict(
            baseColorFactor=[*rgb, 1.], metallicFactor=0., roughnessFactor=1.), **properties))
        b.add_mesh_node(name, quad_mesh([left, -height, z], [right, -height, z],
                                       [right, height, z], [left, height, z]), material)

    panel('receiver', 0., -.55, .55, .55, [0., 0., 0.])
    panel('wall', 1., -2., 2., 2., [1., 1., 1.])
    panel('filter', -.05, -2., 2., 2., [1., .5, .25],
          extensions={'KHR_materials_transmission': {'transmissionFactor': 1.}})
    panel('emitter', -.1, 1., 1.7, .4, [0., 0., 0.], emissiveFactor=[1., 1., 1.])
    gltf = b.save(out, 'filtered')
    package = cook_gltf(gltf, out / 'filtered.zenasset')
    _, _, norm = load_gltf_primitives(gltf)
    setup = make_base_setup(gltf_path=gltf, package_path=package, norm_center=norm['center'], norm_scale=norm['scale'],
                            env_path=sky, env_lighting=False, env_skybox=False, lights=[], width=320, height=180,
                            eye=to_normalized([0., 0., .5], norm), target=to_normalized([0., 0., 0.], norm))
    path = write_json(out / 'filtered.zenrender', setup)
    prefix = out / 'light'
    cmd = run_zenapp([f'--setup={path}', '--fixed-step', '--windowed', '--width=320', '--height=180', '--no-ui',
                      '--vsync=0', '--async-compute=0', '--backend=hardware', '--gi-diffuse-cache=true',
                      '--gi-restir=false', '--warmup-frames=32', '--frames=1', f'--capture={prefix}',
                      '--capture-frames=1', '--capture-gi=96,58,128,64'], out / 'zenapp.log', exe=exe)
    meta = read_json(f'{prefix}.frame-1.ppm.json')
    raw = np.fromfile(f'{prefix}.frame-1.ppm.gi.f32', dtype='<f4').reshape(64, 128, 28, 4)
    rgb = raw[:, :, 20, :3].mean(axis=(0, 1), dtype=np.float64)
    failed = []
    if not np.isfinite(rgb).all() or rgb[0] <= 0:
        failed.append('missing_transmitted_bounce')
    elif not np.allclose(rgb / rgb[0], [1., .5, .25], rtol=.02):
        failed.append('incorrect_transmission_tint')
    check = dict(name='cache_transmission', view='cache_transmission', env='black', oracle='physical',
                 passed=not failed, failed_checks=failed, summary=f'Filtered bounce RGB {rgb}')
    return check, build_provenance(exe, path, [cmd], meta)


def run_verify(
    *,
    run_dir: Path,
    scene_cache: Path = DEFAULT_SCENE_CACHE,
    cache_root: Path,
    exe: Path = DEFAULT_ZENAPP,
    rebuild_reference: bool = False,
    save_all_sheets: bool = False,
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
            primitives_cache=prim_cache,
        )
        all_checks.extend(checks)
        provs[f'{v.view_id}__{v.env_id}'] = prov

    if not view_filter or view_filter in 'cache_transmission':
        check, provs['cache_transmission'] = _cache_transmission(
            run_dir / PLAYGROUND_ID / 'cache_transmission', scene_dir(scene_cache) / 'optical_sky.ktx', exe)
        all_checks.append(check)

    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': all(c['passed'] for c in all_checks),
        'checks': all_checks,
        'provenance': provs,
    }
