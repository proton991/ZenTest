"""PG04_SpecularReflections: Roughness handoff ladder (0.04..0.85), mirror edges & normal-mapped floor.

Explicitly exercises:
  - Mirror threshold (roughness 0.08) and ZEN_GLOSSY_ROUGHNESS_LIMIT (0.40) handoff seams.
  - High-contrast checkerboard reflection on curved + flat mirrors.
  - Heavily normal-mapped rough-glossy stone floor (roughness=0.32) & matte dielectric fallback (0.65).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    KLOOFENDAL_HDR,
    STUDIO_HDR,
    build_provenance,
    cook_gltf,
    make_base_setup,
    read_json,
    write_half_float_cube,
    write_json,
)
from metrics import MITSUBA_REF_THRESHOLDS
from playground_base import ViewSpec, build_views_references, capture_view_zenapp, evaluate_view
from Playgrounds.Generators.gltf_util import (
    GltfBuilder,
    box_mesh,
    data_uri_png,
    make_checker_texture,
    make_cobble_normal_texture,
    make_light_entry,
    quad_mesh,
    sphere_mesh,
    to_normalized,
)
from reference import load_gltf_primitives

PLAYGROUND_ID = 'PG04_SpecularReflections'
DESCRIPTION = 'Roughness ladder (0.04..0.85 across 0.08/0.40 handoffs), mirror checkerboard, normal-mapped rough-glossy floor'
TIER = 'visual'

ROUGHNESS_STEPS = [0.04, 0.08, 0.15, 0.25, 0.35, 0.40, 0.45, 0.60, 0.85]


def scene_dir(scene_cache: Path = DEFAULT_SCENE_CACHE) -> Path:
    return Path(scene_cache) / PLAYGROUND_ID


def generate(scene_cache: Path = DEFAULT_SCENE_CACHE, force: bool = False) -> dict[str, Any]:
    out = scene_dir(scene_cache)
    out.mkdir(parents=True, exist_ok=True)
    gltf_path = out / 'specular_reflections.gltf'
    pkg_path = out / 'specular_reflections.zenasset'
    manifest_path = out / 'pg_manifest.json'

    b = GltfBuilder('PG04_SpecularReflections')
    t_chk = b.add_texture('checker', make_checker_texture(128, cells=8))
    t_cobble = b.add_texture('cobble_normal', make_cobble_normal_texture(128, freq=5.0, strength=0.70))

    m_floor_rough_glossy = b.add_material('normal_mapped_glossy_stone', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.35, 0.37, 0.40, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.32},
        'normalTexture': {'index': t_cobble, 'scale': 1.0},
    })
    m_floor_matte = b.add_material('matte_dielectric_pad', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.45, 0.44, 0.42, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.68},
        'normalTexture': {'index': t_cobble, 'scale': 0.7},
    })
    m_checker = b.add_material('checker_backdrop', {
        'pbrMetallicRoughness': {
            'baseColorFactor': [1.0, 1.0, 1.0, 1.0],
            'baseColorTexture': {'index': t_chk},
            'metallicFactor': 0.0,
            'roughnessFactor': 0.85,
        },
        'doubleSided': True,
    })
    m_em_cyan = b.add_material('emissive_bar_cyan', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.1, 0.1, 0.1, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.5},
        'emissiveFactor': [0.15, 0.85, 1.0],
        'extensions': {'KHR_materials_emissive_strength': {'emissiveStrength': 4.5}},
    })
    m_em_warm = b.add_material('emissive_bar_warm', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.1, 0.1, 0.1, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.5},
        'emissiveFactor': [1.0, 0.55, 0.15],
        'extensions': {'KHR_materials_emissive_strength': {'emissiveStrength': 4.5}},
    })
    m_trim = b.add_material('thin_chrome_trim', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.95, 0.95, 0.97, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 0.04},
    })

    # Large normal-mapped rough-glossy stone floor + matte dielectric strip
    b.add_mesh_node('glossy_stone_floor',
                    quad_mesh([-4.5, 0, 4.5], [4.5, 0, 4.5], [4.5, 0, -2.5], [-4.5, 0, -2.5], tiles=(4.0, 3.0)),
                    m_floor_rough_glossy)
    b.add_mesh_node('matte_stone_pad',
                    quad_mesh([-2.2, 0.005, 2.2], [2.2, 0.005, 2.2], [2.2, 0.005, 0.6], [-2.2, 0.005, 0.6], tiles=(2.0, 1.0)),
                    m_floor_matte)

    # 9 metallic roughness tiles along z = -1.2 + matching spheres in front
    ladder_nodes: list[str] = []
    for idx, r in enumerate(ROUGHNESS_STEPS):
        x = -3.2 + idx * 0.80
        tag = f'{int(round(r * 100)):02d}'
        mat = b.add_material(f'metal_r{tag}', {
            'pbrMetallicRoughness': {'baseColorFactor': [0.88, 0.88, 0.90, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': r},
        })
        tile_name = f'tile_r{tag}'
        b.add_mesh_node(tile_name, box_mesh([x - 0.34, 0.15, -1.25], [x + 0.34, 1.65, -1.15]), mat)
        ladder_nodes.append(tile_name)
        if idx in (0, 3, 5, 7):
            sp_name = f'sphere_r{tag}'
            b.add_mesh_node(sp_name, sphere_mesh([x, 0.34, -0.35], 0.28), mat)
            ladder_nodes.append(sp_name)

    # Thin metallic trim rail right above the normal-mapped floor
    b.add_mesh_node('chrome_trim_bar', box_mesh([-3.4, 0.04, 0.15], [3.4, 0.09, 0.20]), m_trim)

    # High-contrast reflection targets behind camera (at z = +3.2) and overhead so mirrors reflect rich edges!
    b.add_mesh_node('checker_wall_behind',
                    quad_mesh([4.0, 0.0, 3.2], [-4.0, 0.0, 3.2], [-4.0, 3.2, 3.2], [4.0, 3.2, 3.2], tiles=(2.0, 1.0)),
                    m_checker)
    b.add_mesh_node('emissive_cyan_strip', box_mesh([-3.2, 1.9, 2.9], [0.0, 2.25, 3.05]), m_em_cyan)
    b.add_mesh_node('emissive_warm_strip', box_mesh([0.2, 1.9, 2.9], [3.2, 2.25, 3.05]), m_em_warm)

    b.save(out, 'specular_reflections')
    cook_gltf(gltf_path, pkg_path, profile='reference', force=force)
    _, _, norm = load_gltf_primitives(gltf_path)

    # Fallback studio cubemap if external HDR isn't downloaded
    studio_ktx = out / 'specular_studio.ktx'
    faces = np.zeros((6, 64, 64, 4), dtype=np.float32)
    faces[..., :3] = [0.18, 0.20, 0.24]
    faces[3, :, :, :3] = [0.32, 0.38, 0.48]
    faces[3, 18:30, 20:32, :3] = [6.0, 5.5, 4.8]
    faces[2, :, :, :3] = [0.08, 0.08, 0.09]
    faces[..., 3] = 1.0
    write_half_float_cube(studio_ktx, faces)

    env_studio = STUDIO_HDR.resolve() if STUDIO_HDR.is_file() else studio_ktx
    env_sun = KLOOFENDAL_HDR.resolve() if KLOOFENDAL_HDR.is_file() else studio_ktx

    lights = [
        make_light_entry(
            1,
            light_type=0,
            position=to_normalized([2.0, 4.0, 3.0], norm),
            direction=[-0.35, -0.75, -0.55],
            color=[1.0, 0.97, 0.92],
            intensity=2.2,
        ),
    ]

    views = []
    view_specs = [
        ('roughness_ladder', 'studio', env_studio, [0.0, 1.05, 2.35], [0.0, 0.82, -1.20], 46.0, ladder_nodes),
        ('normal_mapped_floor', 'kloofendal_sun', env_sun, [-2.6, 0.65, 2.55], [0.4, 0.25, -0.80], 44.0,
         ['glossy_stone_floor', 'matte_stone_pad', 'chrome_trim_bar', 'tile_r04', 'tile_r40']),
    ]
    for vid, eid, epath, eye, tgt, fov, specimens in view_specs:
        setup = make_base_setup(
            gltf_path=gltf_path,
            package_path=pkg_path,
            norm_center=norm['center'],
            norm_scale=norm['scale'],
            env_path=epath,
            eye=to_normalized(eye, norm),
            target=to_normalized(tgt, norm),
            lights=lights,
            width=960,
            height=540,
            fov_degrees=fov,
        )
        sp = out / f'{vid}__{eid}.zenrender'
        write_json(sp, setup)
        views.append({
            'view_id': vid,
            'env_id': eid,
            'setup_path': str(sp),
            'gltf_path': str(gltf_path),
            'specimens': specimens,
        })

    manifest = {'playground_id': PLAYGROUND_ID, 'gltf': str(gltf_path), 'package': str(pkg_path), 'views': views}
    write_json(manifest_path, manifest)
    return manifest


# Rough conductors (r >= 0.60) lose 20-65% energy in Mitsuba's single-scatter GGX `principled` BSDF;
# exclude them from strict Mitsuba energy gating while keeping r=0.04..0.45 strictly gated.
MITSUBA_EXCLUDED_ROUGH_METALS = {'tile_r60', 'tile_r85', 'sphere_r60'}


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
            exclude_specimens=MITSUBA_EXCLUDED_ROUGH_METALS,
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


def _horizon_view(out: Path) -> ViewSpec:
    """Split a uniform metal plane at the glossy lattice without changing the material."""
    out.mkdir(parents=True, exist_ok=True)
    width, height = 640, 360
    b = GltfBuilder('horizon')
    # A 60 degree tilt puts the reflected axis below the triangle plane.
    normal = np.full((4, 4, 4), [0.5 + np.sqrt(3) / 4, 0.5, 0.75, 1.0], dtype=np.float32)
    material = b.add_material('metal', {
        'pbrMetallicRoughness': {'metallicFactor': 1.0, 'roughnessFactor': 0.3},
        'normalTexture': {'index': b.add_texture('tilt', data_uri_png(normal))},
    })
    # At z=2 the frustum spans two world units vertically. The separate node
    # in the even center column has no sample on the odd-column receiver grid.
    dx = 2.0 / height
    for name, left, right in [('left', -1, 0), ('strip', 0, dx), ('right', dx, 1)]:
        b.add_mesh_node(name, quad_mesh([left, -1, 0], [right, -1, 0], [right, 1, 0], [left, 1, 0]), material)
    gltf = b.save(out, 'horizon')
    package = cook_gltf(gltf, out / 'horizon.zenasset')
    _, _, norm = load_gltf_primitives(gltf)
    sky = write_half_float_cube(out / 'white.ktx', np.ones((6, 32, 32, 4), dtype=np.float32))
    setup = make_base_setup(
        gltf_path=gltf, package_path=package, norm_center=norm['center'], norm_scale=norm['scale'],
        env_path=sky, eye=to_normalized([0, 0, 2], norm), target=to_normalized([0, 0, 0], norm),
        lights=[], width=width, height=height, fov_degrees=float(np.degrees(2 * np.arctan(0.5))),
    )
    path = out / 'horizon.zenrender'
    write_json(path, setup)
    return ViewSpec(view_id='horizon', env_id='white', setup_path=path, gltf_path=gltf,
                    width=width, height=height, frames=16)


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

    if not view_filter or view_filter in 'horizon__white':
        view = _horizon_view(scene_dir(scene_cache) / 'horizon')
        for backend in ('hardware', 'compute'):
            out = run_dir / PLAYGROUND_ID / 'horizon' / backend
            _, linear, meta, cmd = capture_view_zenapp(view, out, exe=exe, backend=backend)
            if linear is None:
                raise RuntimeError('Horizon continuity requires linear RGB')
            x, y = view.width // 2, view.height // 2
            left, strip, right = linear[y - 16:y + 16, x - 1:x + 2].mean(axis=(0, 2))
            covered = float((left + right) * 0.5)
            # Coverage alone cannot restore the full white sky or extinguish the lobe.
            passed = bool(0 < covered < 0.2 and 0 < strip < 0.2 and abs(strip - covered) < 0.02)
            all_checks.append(dict(name=f'horizon_{backend}', view='horizon', env='white', oracle='analytic',
                                   passed=passed, failed_checks=[] if passed else ['horizon_continuity'],
                                   summary=f'Linear reflection, covered {covered:.4f}, uncovered {strip:.4f}'))
            provs[f'horizon_{backend}'] = build_provenance(exe, view.setup_path, [cmd], meta)

    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': all(c['passed'] for c in all_checks),
        'checks': all_checks,
        'provenance': provs,
    }
