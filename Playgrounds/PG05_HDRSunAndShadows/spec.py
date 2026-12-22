"""PG05_HDRSunAndShadows: Open courtyard strip with thin railings/flagpoles, arch, alpha foliage & resting decals.

Exercises:
  - ScreenProbeSources coarse/fine sun visibility under compact HDR sun (kloofendal).
  - Thin 2-6 px vertical railings & flagpoles (sub-probe occluders without light leaks or fireflies).
  - Alpha-masked foliage cutout cards (Mip-vs-RT visibility agreement).
  - Resting coplanar AlphaMode::Blend decals on floor & wall (mirrors NewSponza_Main dirt_decal!).
"""
from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    KLOOFENDAL_HDR,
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
    cylinder_mesh,
    data_uri_png,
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


def _capture_probe(out: Path, path: Path, exe: Path, region: tuple[int, int, int, int],
                   warmup: int = 2, frames: range = range(1, 2)) -> tuple[np.ndarray, dict]:
    prefix = out / 'sun'
    x, y, width, height = region
    cmd = run_zenapp([f'--setup={path}', '--fixed-step', '--windowed', '--width=320', '--height=180', '--no-ui',
                      '--vsync=0', '--async-compute=0', '--backend=hardware', '--gi-denoiser=reblur',
                      f'--warmup-frames={warmup}', f'--frames={frames[-1]}', f'--capture={prefix}',
                      '--capture-frames=' + ','.join(map(str, frames)), f'--capture-gi={x},{y},{width},{height}'],
                     out / 'zenapp.log', exe=exe)
    meta = read_json(f'{prefix}.frame-{frames[0]}.ppm.json')
    if not meta['reblur'] or meta['giCaptureRegion'] != list(region):
        raise RuntimeError(f'Unexpected PG05 capture configuration for {path}')
    raw = np.stack([np.fromfile(f'{prefix}.frame-{i}.ppm.gi.f32', dtype='<f4').reshape(height, width, 28, 4)
                    for i in frames])
    return raw, build_provenance(exe, path, [cmd], meta)


def _shadow_terminator(out: Path, sky: Path, exe: Path, *, coated: bool = False) -> tuple[dict, dict]:
    # A coarse curved panel represented by one chord. The red sun grazes the
    # interpolated surface near x=-0.5, but the normal map faces it everywhere.
    # Green front lighting distinguishes masking from a missing/dark receiver.
    b = GltfBuilder('ShadowTerminator')
    tilt = b.add_texture('tilt', data_uri_png(np.full((4, 4, 4), [.8, .5, .9, 1.])))
    paint = dict(metallicFactor=0., roughnessFactor=1.)
    material = dict(pbrMetallicRoughness=paint, normalTexture=dict(index=tilt))
    if coated:
        material['extensions'] = {'KHR_materials_clearcoat': dict(clearcoatFactor=1., clearcoatRoughnessFactor=.2)}
    mapped = b.add_material('mapped', material)
    plain = b.add_material('plain', dict(pbrMetallicRoughness=paint))
    panel = quad_mesh([-1.6, 0, 0], [1.6, 0, 0], [1.6, .9, 0], [-1.6, .9, 0])
    positions, normals = panel[:2]
    normals[:, 0] = positions[:, 0] * .2
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    b.add_mesh_node('panel', panel, mapped)
    b.add_mesh_node('flat', quad_mesh([-1.6, -.42, 0], [1.6, -.42, 0], [1.6, 0, 0], [-1.6, 0, 0]), plain)
    b.add_mesh_node('blocker', box_mesh([1.35, .2, 0], [1.4, .5, .3]), plain)
    # Two chords of z = -.05x - .125x². The left triangle faces away from
    # the sun even where the smooth surface is lit. A second strip tests
    # the same curved receiver with a separate shadow caster.
    for i, (x0, z0, x1, z1) in enumerate([(-1.6, -.24, 0, 0), (0, 0, 1.6, -.4)]):
        chord = quad_mesh([x0, -1, z0], [x1, -1, z1], [x1, -.42, z1], [x0, -.42, z0])
        positions, normals = chord[:2]
        normals[:, 0] = .05 + .25 * positions[:, 0]
        normals[:, 2] = 1.
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        b.add_mesh_node(f'chord_{i}', chord, mapped)
    b.add_mesh_node('strip', box_mesh([1.35, -.74, -.2], [1.4, -.6, .35]), plain)
    gltf = b.save(out, 'terminator')
    package = cook_gltf(gltf, out / 'terminator.zenasset')
    _, _, norm = load_gltf_primitives(gltf)
    lights = [
        make_light_entry(1, light_type=0, position=[0, 0, 0], direction=[-1, 0, -.1], color=[1, 0, 0], intensity=np.pi),
        make_light_entry(2, light_type=0, position=[0, 0, 0], direction=[0, 0, -1], color=[0, 1, 0], intensity=np.pi),
    ]
    # At z=0 each pixel is one centimetre, with (x,y)=(0,0) at (160,90).
    setup = make_base_setup(gltf_path=gltf, package_path=package, norm_center=norm['center'], norm_scale=norm['scale'],
                            env_path=sky, env_lighting=False, env_skybox=False, lights=lights, width=320, height=180,
                            eye=to_normalized([0, 0, 2], norm), target=to_normalized([0, 0, 0], norm),
                            fov_degrees=np.degrees(2 * np.arctan(.45)))
    # The forward clearcoat path supplies final HDR in the cropped capture.
    # With no sky, emission or indirect light it contains only the two suns.
    if coated:
        setup['rendering']['gi']['cone']['indirectIntensity'] = 0.
    path = write_json(out / 'terminator.zenrender', setup)
    raw, provenance = _capture_probe(out, path, exe, (64, 16, 192, 144))
    direct = raw[0, :, :, 10 if coated else 1, :2]
    sun = direct[4:16, :, 0].mean(axis=0)
    flat = direct[88:104, :, 0].mean()
    blocked = direct[32:48, :, 0].max()
    curve = direct[122:128, 64:128, 0].mean(axis=0)
    jump = np.abs(np.diff(curve)).max()
    failed = []
    if not np.isfinite(direct).all() or direct[:, :, 1].min() < .3:
        failed.append('missing_front_light')
    if not .09 < flat < .11 or blocked > .001:
        failed.append('incorrect_cast_shadow_or_flat_response')
    if sun[:32].max() > .001 or not .09 < sun[96] < .2 or sun[-16:].mean() < .25:
        failed.append('incorrect_grazing_response')
    if np.abs(np.diff(sun)).max() > .03:
        failed.append('discontinuous_terminator')
    if curve.min() < .05 or jump > .03:
        failed.append('facet_self_shadow')
    if direct[136:140, 64:128, 0].max() > .001:
        failed.append('curved_receiver_shadow_leak')
    name = 'shadow_terminator_clearcoat' if coated else 'shadow_terminator'
    check = dict(name=name, view=name, env='directional', oracle='physical',
                 passed=not failed, failed_checks=failed,
                 summary=f'Grazing red {sun[0]:.4f}/{sun[96]:.4f}/{sun[-1]:.4f}, flat {flat:.4f}, '
                         f'blocked {blocked:.4f}, max curved step {jump:.4f}')
    return check, provenance


def _mirror_emitters(out: Path, exe: Path, *, subpixel: bool = False) -> tuple[dict, dict]:
    # The mirror sees the +X cube face at N.V ~= 0.12, centered at (-1/8, -1/8).
    b = GltfBuilder('MirrorEmitters')
    mirror = b.add_material('mirror', dict(pbrMetallicRoughness=dict(metallicFactor=1., roughnessFactor=.01)))
    b.add_mesh_node('plane', quad_mesh([-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]), mirror)
    gltf = b.save(out, 'mirror')
    package = cook_gltf(gltf, out / 'mirror.zenasset')
    _, _, norm = load_gltf_primitives(gltf)
    peak = 10.
    size, fov = (512, 80.) if subpixel else (256, 12.)
    faces = np.zeros((6, size, size, 4), dtype=np.float32)
    faces[..., 3] = 1.
    if subpixel:
        faces[0, 223:225, 223:225, :3] = peak
    else:
        # Both patches occupy one importance tile but project about 78 pixels apart.
        for x in (104, 116):
            faces[0, 110:114, x:x + 4, :3] = peak
    sky = write_half_float_cube(out / 'emitters.ktx', faces)
    setup = make_base_setup(gltf_path=gltf, package_path=package, norm_center=norm['center'], norm_scale=norm['scale'],
                            env_path=sky, lights=[], width=320, height=180, fov_degrees=fov,
                            eye=to_normalized([-1, .125, .125], norm), target=to_normalized([0, 0, 0], norm))
    path = write_json(out / 'mirror.zenrender', setup)
    region = (144, 74, 32, 32) if subpixel else (92, 58, 136, 64)
    raw, provenance = _capture_probe(out, path, exe, region)
    spec = raw[0, :, :, 3, :3]
    failed = []
    if not np.isfinite(spec).all() or spec.max() > 1.02 * peak:
        failed.append('mirror_exceeds_source_radiance')
    if subpixel:
        # Planar reflection preserves solid angle. Use the cubemap Jacobian
        # at the emitter and the camera's central pixel solid angle.
        source_area = 4 * (2. / size) ** 2 / (1. + 2 * .125 ** 2) ** 1.5
        pixel_area = (2 * np.tan(np.deg2rad(fov / 2)) / 180) ** 2
        ratio = spec.mean(axis=-1).sum() * pixel_area / (peak * source_area)
        if abs(ratio - 1.) > .05:
            failed.append('subpixel_mirror_energy')
        summary = f'Reflected to incident energy ratio {ratio:.4f}'
    else:
        left, gap, right = (spec[28:36, x - 4:x + 4].mean() for x in (29, 68, 107))
        if min(left, right) < .95 * peak or gap > .01 * peak:
            failed.append('unresolved_mirror_emitters')
        summary = f'Mirror peaks {left:.3f}/{right:.3f}, gap {gap:.3f}, maximum {spec.max():.3f}'
    name = 'mirror_emitters_subpixel' if subpixel else 'mirror_emitters'
    check = dict(name=name, view=name, env='compact_hdr', oracle='physical',
                 passed=not failed, failed_checks=failed, summary=summary)
    return check, provenance


def _reflected_sun(out: Path, sky: Path, exe: Path) -> tuple[dict, dict]:
    # The center ray reflects off the paint into the front of the rail.
    # The sun is aligned with that two-reflection path. With a black sky
    # the captured indirect specular channel isolates the glint.
    b = GltfBuilder('ReflectedSun')
    paint = b.add_material('paint', dict(pbrMetallicRoughness=dict(metallicFactor=0., roughnessFactor=.22)))
    chrome = b.add_material('chrome', dict(pbrMetallicRoughness=dict(metallicFactor=1., roughnessFactor=.04)))
    b.add_mesh_node('paint', quad_mesh([-4, 0, 4], [4, 0, 4], [4, 0, -4], [-4, 0, -4]), paint)
    b.add_mesh_node('rail', cylinder_mesh([0, 0, -1.8], radius=.3, height=3., segments=32), chrome)
    gltf = b.save(out, 'glint')
    package = cook_gltf(gltf, out / 'glint.zenasset')
    _, _, norm = load_gltf_primitives(gltf)
    sun = make_light_entry(1, light_type=0, position=[0, 0, 0], direction=[0, -1, -1], color=[1, 1, 1], intensity=4.)
    setup = make_base_setup(gltf_path=gltf, package_path=package, norm_center=norm['center'], norm_scale=norm['scale'],
                            env_path=sky, env_lighting=False, env_skybox=False, lights=[sun], width=320, height=180,
                            eye=to_normalized([0, 2.5, 2.5], norm), target=to_normalized([0, 0, 0], norm), fov_degrees=48.)
    path = write_json(out / 'glint.zenrender', setup)
    raw, provenance = _capture_probe(out, path, exe, (144, 74, 32, 32), warmup=64, frames=range(1, 97, 4))
    spec = raw[:, :, :, 3, 0]
    signal = spec[:, 12:20, 12:20].mean(axis=(1, 2))
    failed = []
    if not np.isfinite(spec).all() or signal.mean() < .01:
        failed.append('missing_reflected_sun')
    if signal.std() > .1 * signal.mean():
        failed.append('unstable_reflected_sun')
    check = dict(name='reflected_sun', view='reflected_sun', env='directional', oracle='temporal',
                 passed=not failed, failed_checks=failed,
                 summary=f'Reflected sun mean {signal.mean():.5f}, temporal deviation {signal.std():.5f}')
    return check, provenance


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

    sky = scene_dir(scene_cache) / 'compact_hdr_sun.ktx'
    for name, probe in [('shadow_terminator', partial(_shadow_terminator, sky=sky)),
                        ('shadow_terminator_clearcoat', partial(_shadow_terminator, sky=sky, coated=True)),
                        ('mirror_emitters', _mirror_emitters),
                        ('mirror_emitters_subpixel', partial(_mirror_emitters, subpixel=True)),
                        ('reflected_sun', partial(_reflected_sun, sky=sky))]:
        if not view_filter or view_filter in name:
            check, provs[name] = probe(run_dir / PLAYGROUND_ID / name, exe=exe)
            all_checks.append(check)

    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': all(c['passed'] for c in all_checks),
        'checks': all_checks,
        'provenance': provs,
    }
