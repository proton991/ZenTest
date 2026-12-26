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
import math
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    KLOOFENDAL_HDR,
    MATERIAL_PLAYGROUND_DIR,
    build_provenance,
    cook_gltf,
    load_capture_pair,
    read_json,
    run_zenapp,
    write_json,
)
from masks import build_specimen_masks
from metrics import (
    LUMA_WEIGHTS,
    MITSUBA_REF_THRESHOLDS,
    evaluate_reprojected_motion_stability,
    evaluate_temporal_stability,
)
from playground_base import ViewSpec, build_views_references, evaluate_view
from Playgrounds.Generators.gltf_util import to_normalized
from reference import load_gltf_primitives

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


def scene_dir(scene_cache: Path = DEFAULT_SCENE_CACHE) -> Path:
    return Path(scene_cache) / PLAYGROUND_ID


def _yaw_rotate(vec: np.ndarray, degrees: float) -> np.ndarray:
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([c * vec[0] + s * vec[2], vec[1], -s * vec[0] + c * vec[2]], dtype=np.float64)


def _write_temporal_setup(
    base_setup: dict[str, Any],
    env_path: Path,
    eye: list[float],
    target: list[float],
    out_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    fov: float = 50.0,
) -> None:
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
        eye=eye,
        target=target,
        aspect=float(width) / float(height),
        verticalFovDegrees=float(fov),
    )
    setup['run'].update(
        windowWidth=width,
        windowHeight=height,
        renderWidth=width,
        renderHeight=height,
        fullscreen=False,
        followWindow=False,
        vsync=False,
    )
    write_json(out_path, setup)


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
    # The legacy overview predates per-pixel history and REBLUR. Score the
    # shipping preset for every view. Raw probes override it explicitly.
    base_setup['rendering']['gi']['optimal'] = True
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

    # Temporal stability regression setups (640x360, fast, no Mitsuba reference needed):
    # 1. Moving-camera orbit around sphere_metal_rough (r=0.45): catches rough-metal parallax boiling/streaking.
    # 2. Static close-up on sphere_iridescence under compact HDR sun: catches secondary-bounce caustic fireflies.
    temporal_views: list[dict[str, Any]] = []
    studio_env = (MATERIAL_PLAYGROUND_DIR / 'playground_env.ktx').resolve()
    rough_ball_center = np.asarray(to_normalized([-3.0, 0.25, 1.1], norm), dtype=np.float64)
    orbit_base_eye = np.array([-0.24556154, -0.09033449, 0.0009821653], dtype=np.float64)
    orbit_offset = orbit_base_eye - rough_ball_center
    orbit_keys = []
    for f in range(1, 16):
        orbit_keys.append({'frame': f, 'eye': orbit_base_eye.tolist(), 'target': rough_ball_center.tolist()})
    for f in range(16, 46):
        ang = -15.0 + (f - 16) * (30.0 / 29.0)
        eye_f = (rough_ball_center + _yaw_rotate(orbit_offset, ang)).tolist()
        orbit_keys.append({'frame': f, 'eye': eye_f, 'target': rough_ball_center.tolist()})
    orbit_cam_path = out_dir / 'rough_metal_orbit_cam.json'
    write_json(orbit_cam_path, {'keys': orbit_keys})
    orbit_setup_path = out_dir / 'rough_metal_orbit__studio_ktx.zenrender'
    _write_temporal_setup(base_setup, studio_env, orbit_base_eye.tolist(), rough_ball_center.tolist(), orbit_setup_path)
    temporal_views.append({
        'view_id': 'rough_metal_orbit',
        'env_id': 'studio_ktx',
        'mode': 'orbit',
        'setup_path': str(orbit_setup_path),
        'camera_path': str(orbit_cam_path),
        'gltf_path': str(gltf_path.resolve()),
        'specimen': 'sphere_metal_rough',
        'width': 640,
        'height': 360,
        'frames': 45,
        'capture_frames': list(range(24, 37)),
    })
    # Compare the same pane from exactly the same angle on the outward and return passes.
    pane = np.array(manifest['lantern']['center_world']) + [0.0, 0.0, 0.135]
    target = np.asarray(to_normalized(pane.tolist(), norm))
    offset = np.array([0.14, 0.06, 1.0])
    offset *= 0.7525 * norm['scale'] / np.linalg.norm(offset)
    keys = []
    for frame in [1, *range(28, 56)]:
        yaw = -8 if frame < 28 else 8 - abs(frame - 44)
        keys.append({'frame': frame, 'eye': (target + _yaw_rotate(offset, yaw)).tolist(), 'target': target.tolist()})
    pane_path = out_dir / 'lantern_return_cam.json'
    pane_setup = out_dir / 'lantern_return__studio_ktx.zenrender'
    write_json(pane_path, {'keys': keys})
    _write_temporal_setup(base_setup, studio_env, keys[0]['eye'], target.tolist(), pane_setup, fov=48.0)
    temporal_views.append({
        'view_id': 'lantern_return', 'env_id': 'studio_ktx', 'mode': 'return',
        'setup_path': str(pane_setup), 'camera_path': str(pane_path), 'gltf_path': str(gltf_path.resolve()),
        'specimen': 'lantern_glass_pos_z', 'width': 640, 'height': 360, 'frames': 55, 'capture_frames': [33, 55],
    })
    # Point-light highlights on the metal base, including the portion viewed through the pane.
    eye = np.array([0.31785938, -0.029778838, -0.002945125])
    target = np.array([0.57893133, -0.77620274, 0.79988045])
    right = np.cross(target - eye, [0.0, 1.0, 0.0])
    strafe = (0.0096 / np.linalg.norm(right)) * right
    base_path = out_dir / 'lantern_base_return_cam.json'
    keys = [
        {'frame': frame, 'eye': (eye + travel * strafe).tolist(), 'target': (target + travel * strafe).tolist()}
        for frame, travel in [(1, 0), (12, 0), (28, 1), (44, 0)]
    ]
    write_json(base_path, {'keys': keys})
    base_view_setup = out_dir / 'lantern_base_return__studio_ktx.zenrender'
    _write_temporal_setup(base_setup, studio_env, eye.tolist(), target.tolist(), base_view_setup,
                          width=1920, height=1080, fov=60.0)
    temporal_views.append({
        'view_id': 'lantern_base_return', 'env_id': 'studio_ktx', 'mode': 'return',
        'setup_path': str(base_view_setup), 'camera_path': str(base_path), 'gltf_path': str(gltf_path.resolve()),
        'specimens': ['lantern_cap_bot', 'lantern_glass_neg_z'],
        'width': 1920, 'height': 1080, 'warmup_frames': 96, 'frames': 44, 'capture_frames': [12, 44],
    })
    if KLOOFENDAL_HDR.is_file():
        # Return to the identical view after strafing across the sunlit dielectric and metal spheres.
        eye = np.array([-0.36608744, -0.044582814, 0.026491553])
        target = np.array([0.62133217, -0.53270197, 0.26435333])
        offset = np.array([0.006, 0.0, 0.024])
        floor_path = out_dir / 'floor_and_mirror_return_cam.json'
        keys = [
            {'frame': frame, 'eye': (eye + offset * travel).tolist(), 'target': (target + offset * travel).tolist()}
            for frame, travel in [(1, 0), (24, 0), (72, 1), (120, 0), (144, 0)]
        ]
        write_json(floor_path, {'keys': keys})
        floor_setup = out_dir / 'floor_and_mirror_return__kloofendal_sun.zenrender'
        _write_temporal_setup(base_setup, KLOOFENDAL_HDR.resolve(), eye.tolist(), target.tolist(), floor_setup,
                              width=960, height=540, fov=60.0)
        temporal_views.append({
            'view_id': 'floor_and_mirror_return', 'env_id': 'kloofendal_sun', 'mode': 'return',
            'setup_path': str(floor_setup), 'camera_path': str(floor_path), 'gltf_path': str(gltf_path.resolve()),
            'specimens': ['neutral_floor', 'sphere_metal_polished'],
            'width': 960, 'height': 540, 'warmup_frames': 128, 'frames': 144, 'capture_frames': [12, 144],
        })
        # The polished sphere shows both the indirectly lit floor and the distant sky.
        eye = np.array([-.29609078, -.09571859, .028805017])
        target = np.array([-.13279936, -.22614275, 1.1361268])
        travel = (target - eye) * (.0036 / np.linalg.norm(target - eye))
        mirror_path = out_dir / 'polished_dolly_cam.json'
        mirror_setup = out_dir / 'polished_dolly__kloofendal_sun.zenrender'
        write_json(mirror_path, {'keys': [
            dict(frame=f, eye=(eye + t * travel).tolist(), target=(target + t * travel).tolist())
            for f, t in [(1, 0), (16, 0), (36, 1), (56, 0), (76, -1), (96, 0)]
        ]})
        _write_temporal_setup(base_setup, KLOOFENDAL_HDR.resolve(), eye.tolist(), target.tolist(), mirror_setup,
                              width=1920, height=1080, fov=70.)
        for suffix, rate in [('', 1), ('_half', .5), ('_quarter', .25)]:
            temporal_views.append({
                'view_id': f'polished_dolly{suffix}', 'env_id': 'kloofendal_sun', 'mode': 'mirror_dolly',
                'setup_path': str(mirror_setup), 'camera_path': str(mirror_path), 'gltf_path': str(gltf_path.resolve()),
                'specimen': 'sphere_metal_polished', 'width': 1920, 'height': 1080, 'per_pixel_samples': rate,
                'warmup_frames': 64, 'frames': 96, 'capture_frames': [1, 2, 3, 4, 8, 12, 16, 26, 46, 56, 66, 86, 96],
            })
        metal_setup = out_dir / 'polished_volume__kloofendal_sun.zenrender'
        _write_temporal_setup(base_setup, KLOOFENDAL_HDR.resolve(), [-.25867033, -.07613641, .03772247],
                              [-1.1499987, -.52738357, .5590148], metal_setup,
                              width=1920, height=1080, fov=70.)
        temporal_views.append({
            'view_id': 'polished_volume', 'env_id': 'kloofendal_sun', 'mode': 'volume_color',
            'setup_path': str(metal_setup), 'gltf_path': str(gltf_path.resolve()),
            'specimen': 'sphere_metal_polished', 'width': 1920, 'height': 1080,
            'warmup_frames': 96, 'frames': 1, 'capture_frames': [1],
        })
        # A horizontal look changes the sample grid without changing the view ray at a world point.
        eye = np.array([-.26369584, -.090919316, .112361565])
        direction = np.array([-1.2458816, -.62720996, .24480018]) - eye
        look_path = out_dir / 'iridescence_look_cam.json'
        look_setup = out_dir / 'iridescence_look__kloofendal_sun.zenrender'
        write_json(look_path, {'keys': [
            {'frame': f, 'eye': eye.tolist(), 'target': (eye + _yaw_rotate(direction, yaw)).tolist()}
            for f, yaw in [(1, 0.), (10, 0.), (22, 3.84), (34, 0.)]
        ]})
        _write_temporal_setup(base_setup, KLOOFENDAL_HDR.resolve(), eye.tolist(), (eye + direction).tolist(),
                              look_setup, width=960, height=540, fov=70.)
        temporal_views.append({
            'view_id': 'iridescence_look', 'env_id': 'kloofendal_sun', 'mode': 'orbit',
            'setup_path': str(look_setup), 'camera_path': str(look_path), 'gltf_path': str(gltf_path.resolve()),
            'specimen': 'sphere_iridescence', 'width': 960, 'height': 540, 'warmup_frames': 96,
            'frames': 34, 'capture_frames': [10, 11, 12, 21, 22, 23, 32, 33, 34],
        })
        # A single glint on the base behind the near glass pane can be invisible to a whole-pane percentile.
        eye = np.array([.34424382, -.04683888, .022341013])
        target = np.array([-.14549625, -.8552052, .63596535])
        right = np.cross(target - eye, [0., 1., 0.])
        shift = .006 * right / np.linalg.norm(right)
        panel_path = out_dir / 'lantern_panel_cam.json'
        panel_setup = out_dir / 'lantern_panel__kloofendal_sun.zenrender'
        keys = []
        for f, travel, yaw in [(1, 0, 0), (128, 0, 0), (138, 0, 2.8), (148, 0, 0),
                               (158, 1, 0), (168, 0, 0), (184, 0, 0)]:
            origin = eye + travel * shift
            look = origin + _yaw_rotate(target - eye, yaw) if yaw else target + travel * shift
            keys.append({'frame': f, 'eye': origin.tolist(), 'target': look.tolist()})
        write_json(panel_path, {'keys': keys})
        _write_temporal_setup(base_setup, KLOOFENDAL_HDR.resolve(), eye.tolist(), target.tolist(),
                              panel_setup, width=1920, height=1080, fov=70.)
        temporal_views.append({
            'view_id': 'lantern_panel', 'env_id': 'kloofendal_sun', 'mode': 'panel_flicker',
            'setup_path': str(panel_setup), 'camera_path': str(panel_path), 'gltf_path': str(gltf_path.resolve()),
            'specimen': 'lantern_cap_bot', 'width': 1920, 'height': 1080, 'warmup_frames': 96, 'frames': 184,
            'capture_frames': [8, 16, 32, 48, 64, 80, 96, 112, 120, 128, 148, 168, 184],
        })
        glint_setup = out_dir / 'lantern_panel_glints__kloofendal_sun.zenrender'
        eye = np.array([.34092027, -.07284778, .044486135])
        target = np.array([.85123384, -1.0458051, .2950262])
        right = np.cross(target - eye, [0., 1., 0.])
        shift = .006 * right / np.linalg.norm(right)
        glint_path = out_dir / 'lantern_panel_glints_cam.json'
        write_json(glint_path, {'keys': [
            {'frame': f, 'eye': (eye + travel * shift).tolist(), 'target': (target + travel * shift).tolist()}
            for f, travel in [(1, 0), (160, 0), (170, 1), (180, 0)]
        ]})
        _write_temporal_setup(base_setup, KLOOFENDAL_HDR.resolve(), eye.tolist(), target.tolist(), glint_setup,
                              width=1920, height=1080, fov=70.)
        temporal_views.append({
            'view_id': 'lantern_panel_glints', 'env_id': 'kloofendal_sun', 'mode': 'panel_glints',
            'setup_path': str(glint_setup), 'camera_path': str(glint_path), 'gltf_path': str(gltf_path.resolve()),
            'specimen': 'lantern_cap_bot', 'width': 1920, 'height': 1080, 'warmup_frames': 96, 'frames': 180,
            'capture_frames': [8, 16, 32, 48, 64, 80, 96, 112, 120, 128, 144, 160, 180],
        })
        # Isolate the smooth shadow terminator from punctual lighting and cast shadows.
        sheen_setup = out_dir / 'sheen_terminator__kloofendal_sun.zenrender'
        sky_only = copy.deepcopy(base_setup)
        sky_only['rendering']['lights'] = []
        _write_temporal_setup(sky_only, KLOOFENDAL_HDR.resolve(),
                              [0.01612903, -0.09434645, 0.02248387], [0.01612903, -0.10080645, 0.06048387],
                              sheen_setup, width=1920, height=1080, fov=70.)
        temporal_views.append({
            'view_id': 'sheen_terminator', 'env_id': 'kloofendal_sun', 'mode': 'terminator',
            'setup_path': str(sheen_setup), 'gltf_path': str(gltf_path.resolve()), 'specimen': 'sphere_sheen',
            'width': 1920, 'height': 1080, 'warmup_frames': 96, 'frames': 1, 'capture_frames': [1],
        })
        # The polished sphere sees both the rough sphere and the floor. Hold
        # long enough to catch a bright cache update and its subsequent decay.
        metal_hold = out_dir / 'metal_hold__kloofendal_sun.zenrender'
        editor = copy.deepcopy(base_setup)
        editor['camera'].update(nearPlane=0.00112687, farPlane=112.687)
        # The editor imports just the lantern. The overview adds three lights
        # and changes the intensity and range of the same point light.
        lantern = editor['rendering']['lights'][1]
        imported = read_json(gltf_path)['extensions']['KHR_lights_punctual']['lights'][0]
        lantern['light'].update(intensity=imported['intensity'] * norm['scale'] ** 2,
                                range=imported['range'] * norm['scale'])
        editor['rendering']['lights'] = [lantern]
        _write_temporal_setup(editor, KLOOFENDAL_HDR.resolve(),
                              [-0.2557196144, -0.1098057196, 0.0096236936],
                              [-0.2784154096, -0.0962130901, 0.0858062621],
                              metal_hold, width=1920, height=1080, fov=70.)
        temporal_views.append({
            'view_id': 'metal_hold', 'env_id': 'kloofendal_sun', 'mode': 'metal_hold',
            'setup_path': str(metal_hold), 'gltf_path': str(gltf_path.resolve()),
            'specimens': ['sphere_metal_polished', 'sphere_metal_rough', 'sphere_iridescence'],
            'width': 1920, 'height': 1080, 'frames': 192,
            'capture_frames': [97, 104, *range(112, 121), *range(128, 193, 8)],
        })
        # Each strafe reveals part of the floor behind the polished sphere.
        # Hold the endpoint so the exact same pixels can be compared after recovery.
        eye = np.array([-.3399679, -.08545074, .055676907])
        target = np.array([.70404977, -.50761294, .015153268])
        right = np.cross(target - eye, [0., 1., 0.])
        right /= np.linalg.norm(right)
        strafe_path = out_dir / 'metal_strafe_cam.json'
        strafe_setup = out_dir / 'metal_strafe__kloofendal_sun.zenrender'
        write_json(strafe_path, {'keys': [
            dict(frame=f, eye=(eye + d * right).tolist(), target=(target + d * right).tolist())
            for f, d in [(1, 0.), (48, 0.), (51, -.0069), (67, -.0069), (70, 0.),
                         (96, 0.), (104, .008), (120, .008)]
        ]})
        _write_temporal_setup(editor, KLOOFENDAL_HDR.resolve(), eye.tolist(), target.tolist(), strafe_setup,
                              width=1920, height=1080, fov=70.)
        temporal_views.append({
            'view_id': 'metal_strafe', 'env_id': 'kloofendal_sun', 'mode': 'metal_strafe',
            'setup_path': str(strafe_setup), 'camera_path': str(strafe_path), 'gltf_path': str(gltf_path.resolve()),
            'specimens': ['neutral_floor', 'sphere_metal_polished'], 'width': 1920, 'height': 1080, 'frames': 120,
            'capture_frames': [48, 51, 67, 104, 120],
        })
        sun_setup_path = out_dir / 'iridescence_static_sun__kloofendal_sun.zenrender'
        _write_temporal_setup(
            base_setup,
            KLOOFENDAL_HDR.resolve(),
            [-0.2535724, -0.11110525, 0.080391526],
            [-0.98871994, 0.09506975, 0.9091774],
            sun_setup_path,
        )
        temporal_views.append({
            'view_id': 'iridescence_static_sun',
            'env_id': 'kloofendal_sun',
            'mode': 'static',
            'setup_path': str(sun_setup_path),
            'gltf_path': str(gltf_path.resolve()),
            'specimen': 'sphere_iridescence',
            'width': 640,
            'height': 360,
            'frames': 55,
            'capture_frames': list(range(36, 56)),
        })

    pg_manifest = {
        'playground_id': PLAYGROUND_ID,
        'gltf': str(gltf_path.resolve()),
        'package': str(package_path.resolve()),
        'views': generated_views,
        'temporal_views': temporal_views,
    }
    write_json(out_dir / 'pg_manifest.json', pg_manifest)
    return pg_manifest


# Specimens using glTF extensions whose BRDF/media models are not natively represented by Mitsuba 3 `principled`.
# They remain visible in whole-frame contact sheets.
MITSUBA_EXCLUDED_SPECIMENS = {
    'sphere_sheen',          # KHR_materials_sheen (Charlie NDF vs Disney sheen)
    'sphere_iridescence',    # KHR_materials_iridescence (thin-film spectral interference)
    'sphere_dispersion',     # KHR_materials_dispersion (spectral Abbe dispersion)
    'card_retroreflection',  # KHR_materials_retroreflection (micro-corner-cube BRDF)
    'card_spec_gloss',       # KHR_materials_pbrSpecularGlossiness (RGB dielectric F0)
    'card_unlit',            # KHR_materials_unlit (display-referred inverse-Reinhard bypass)
    'slab_volume_scatter',   # KHR_materials_volume_scatter (multiscatter volume approximation)
}


def get_views(scene_cache: Path = DEFAULT_SCENE_CACHE) -> list[ViewSpec]:
    m_path = scene_dir(scene_cache) / 'pg_manifest.json'
    if not m_path.is_file():
        generate(scene_cache)
    pg_manifest = read_json(m_path)
    return [
        ViewSpec(
            view_id=entry['view_id'],
            env_id=entry['env_id'],
            setup_path=Path(entry['setup_path']),
            gltf_path=Path(entry['gltf_path']),
            width=960,
            height=540,
            frames=32,
            mitsuba_spp=1024,
            specimens=entry['specimens'],
            exclude_specimens=MITSUBA_EXCLUDED_SPECIMENS,
            thresholds=MITSUBA_REF_THRESHOLDS,
            evaluate_whole_frame=True,
        )
        for entry in pg_manifest['views']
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


def _block_spans(luminance: np.ndarray) -> np.ndarray:
    frames, height, width = luminance.shape
    patches = luminance.reshape(frames, height // 8, 8, width // 8, 8).mean(axis=(2, 4))
    return np.ptp(patches, axis=0)


def _run_temporal_view(
    *,
    entry: dict[str, Any],
    run_dir: Path,
    exe: Path,
    prim_cache: dict[Path, list[dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    view_id = entry['view_id']
    env_id = entry['env_id']
    specimens = entry['specimens'] if 'specimens' in entry else [entry['specimen']]
    specimen = specimens[0]
    w, h = int(entry['width']), int(entry['height'])
    cap_frames = [int(f) for f in entry['capture_frames']]
    setup_path = Path(entry['setup_path'])
    gltf_path = Path(entry['gltf_path'])

    cdir = run_dir / PLAYGROUND_ID / f'{view_id}__{env_id}'
    cdir.mkdir(parents=True, exist_ok=True)
    prefix = cdir / 'frame'
    args = [
        f'--setup={setup_path}',
        '--fixed-step', '--windowed', f'--width={w}', f'--height={h}',
        '--backend=hardware', '--gi-method=per-pixel-diffuse', '--no-ui',
        '--vsync=0', '--async-compute=0', f'--warmup-frames={entry.get("warmup_frames", 0)}', '--capture-linear-rgb',
        f'--frames={int(entry["frames"])}', f'--capture={prefix}',
        '--capture-frames=' + ','.join(map(str, cap_frames)),
    ]
    if entry.get('camera_path'):
        args.insert(1, f'--camera-path={entry["camera_path"]}')
    if entry['mode'] in ('terminator', 'metal_strafe'):
        args.extend(['--gi-denoiser=reblur', '--taa=0'])
    if entry['mode'] == 'mirror_dolly':
        args.extend([f'--gi-per-pixel-samples={entry["per_pixel_samples"]}', '--gi-denoiser=reblur',
                     '--gi-diffuse-cache=true', '--gi-reflections=true'])
    cmd = run_zenapp(args, cdir / 'zenapp.log', exe=exe)

    loaded = {f: load_capture_pair(Path(f'{prefix}.frame-{f}.ppm')) for f in cap_frames}
    finite_ok = all(lin is not None and bool(np.all(np.isfinite(lin))) for _, lin, _ in loaded.values())
    last_meta = loaded[cap_frames[-1]][2]
    if gltf_path not in prim_cache:
        prims, _, _ = load_gltf_primitives(gltf_path)
        prim_cache[gltf_path] = prims
    prims = prim_cache[gltf_path]

    srgb_seq = [loaded[f][0] for f in cap_frames]
    lin_seq = [loaded[f][1] for f in cap_frames]
    failed: list[str] = []
    if not finite_ok:
        failed.append('non_finite_pixels')

    if entry['mode'] == 'terminator':
        # The sun crosses multiple triangle boundaries inside this smooth, untextured patch.
        # Also require a lit-to-shadow gradient so losing the sun cannot pass.
        patch = srgb_seq[0][364:558, 686:946].astype(np.float32) @ LUMA_WEIGHTS
        step = max(float(np.abs(np.diff(patch, axis=axis)).max()) for axis in (0, 1))
        contrast = float(patch[:40, :40].mean() - patch[-40:, -40:].mean())
        if step > 3.0:
            failed.append(f'terminator_step={step:.2f}>3.0')
        if contrast < 15.0:
            failed.append(f'missing_sun_gradient={contrast:.2f}<15.0')
        summary = f'{specimen} max adjacent step {step:.2f}/255, lit-to-shadow contrast {contrast:.2f}/255'
    elif entry['mode'] == 'volume_color':
        # Interior of slab_volume_scatter's reflected silhouette at this fixed 1080p camera.
        # Check both its dark tail and its chroma so a partially black slab also fails.
        patch = np.asarray(srgb_seq[0][711:719, 844:851], dtype=np.float32)
        red, green, blue = np.median(patch, axis=(0, 1))
        dark_red = float(np.percentile(patch[..., 0], 10))
        if dark_red < 32. or red - blue < 12. or green <= blue:
            failed.append('missing_warm_volume_reflection')
        summary = f'reflected slab median RGB ({red:.0f}, {green:.0f}, {blue:.0f}), red p10={dark_red:.1f}/255'
    elif entry['mode'] == 'metal_strafe':
        poses = {f: tuple(meta['projectionViewBits']) for f, (_, _, meta) in loaded.items()}
        if len({poses[48], poses[51], poses[104]}) != 3:
            failed.append('missing_camera_strafe')
        if any(not meta['reblur'] or not meta['specularGI'] or meta['perPixelSamples'] != 1
               or meta['temporalAAResolved'] for _, _, meta in loaded.values()):
            failed.append('metal_strafe_gi_settings_mismatch')
        # At each pose check individual flashes on the newly visible floor
        # and coherent lag in the reflected shadow along the lower rim.
        regions = [
            ('left', 51, 67, np.s_[285:297, 914:952], np.s_[520:632, 880:976]),
            ('right', 104, 120, np.s_[420:454, 1225:1260], np.s_[520:632, 1168:1264]),
        ]
        summaries = []
        for side, moving, held, floor, rim in regions:
            if poses[moving] != poses[held]:
                failed.append(f'{side}_camera_pose_mismatch')
            delta = loaded[moving][0][floor].astype(np.float32) - loaded[held][0][floor]
            step = float(np.abs(delta @ LUMA_WEIGHTS).max())
            pair = np.stack([loaded[f][0][rim].astype(np.float32) @ LUMA_WEIGHTS for f in (moving, held)])
            peak = float(_block_spans(pair).max())
            if step > 12.:
                failed.append(f'{side}_reveal_step={step:.2f}>12.0')
            if peak > 8.:
                failed.append(f'{side}_rim_block={peak:.2f}>8.0')
            summaries.append(f'{side} floor pixel {step:.2f}/255, rim block {peak:.2f}/255')
        summary = ', '.join(summaries)
    elif entry['mode'] == 'metal_hold':
        pose = last_meta['projectionViewBits']
        if any(meta['projectionViewBits'] != pose for _, _, meta in loaded.values()):
            failed.append('camera_pose_mismatch')
        if not (last_meta.get('reblur') and last_meta.get('specularGI')
                and last_meta.get('radianceCacheBackend') == 'hash-grid'):
            failed.append('metal_gi_settings_mismatch')
        masks = build_specimen_masks(prims, pose, w, h, only_nodes=specimens, erode_px=5)
        luminance = np.stack([im.astype(np.float32) @ LUMA_WEIGHTS for im in srgb_seq])
        spans = _block_spans(luminance)
        # The consecutive burst also catches a brief glint in the reflection
        # of the rough sphere that an 8x8 average can hide.
        adjacent = np.flatnonzero(np.diff(cap_frames) == 1)
        steps = np.maximum.reduce([np.abs(luminance[i + 1] - luminance[i]) for i in adjacent])
        summaries = []
        for name in specimens:
            mask = masks.get(name)
            blocks = mask.reshape(h // 8, 8, w // 8, 8).all(axis=(1, 3)) if mask is not None else None
            if blocks is None or not blocks.any():
                failed.append(f'missing_interior_blocks={name}')
                continue
            peak = float(spans[blocks].max())
            step = float(steps[mask].max())
            if peak > 8.:
                failed.append(f'{name}_block_span={peak:.2f}>8.0')
            if step > 12.:
                failed.append(f'{name}_step_max={step:.2f}>12.0')
            summaries.append(f'{name} block span {peak:.2f}/255, pixel step {step:.2f}/255')
        summary = ', '.join(summaries)
    elif entry['mode'] == 'mirror_dolly':
        if any(meta.get('perPixelSamples') != entry['per_pixel_samples'] or not meta.get('reblur')
               or not meta.get('diffuseCache') or not meta.get('specularGI') for _, _, meta in loaded.values()):
            failed.append('mirror_gi_settings_mismatch')
        # Compare block averages on the flat reflected floor during the hold.
        # The block size and visibility limit match the lantern panel check.
        floor = np.stack([loaded[f][0][642:778, 676:1156].astype(np.float32) @ LUMA_WEIGHTS
                          for f in cap_frames if f <= 16])
        held = float(_block_spans(floor).max())
        if held > 8.:
            failed.append(f'reflected_floor_block={held:.2f}>8.0')
        # The cloud reflection is deterministic. Compare opposite directions
        # at identical poses, including moving frames away from the start.
        cloud = {f: im[180:364, 800:1112].astype(np.float32) @ LUMA_WEIGHTS for f, (im, _, _) in loaded.items()}
        poses = {f: meta['projectionViewBits'] for f, (_, _, meta) in loaded.items()}
        # The moving pairs repeat the same checkerboard phase. Include all four
        # held phases so interpolated sky cannot alternate with traced sky.
        pairs = [(1, 16), (2, 16), (3, 16), (4, 16), (16, 56), (16, 96), (26, 46), (66, 86)]
        if len({tuple(poses[f]) for f in (16, 26, 66)}) != 3 or any(poses[a] != poses[b] for a, b in pairs):
            failed.append('camera_pose_mismatch')
        if np.array_equal(cloud[26], cloud[66]):
            failed.append('missing_reflection_motion')
        returned = max(float(np.abs(cloud[a] - cloud[b]).max()) for a, b in pairs)
        if returned > 1.:
            failed.append(f'mirror_sky_return={returned:.2f}>1.0')
        summary = f'{specimen}: held floor block span {held:.2f}/255, matched-pose sky difference {returned:.2f}/255'
    elif entry['mode'] == 'panel_glints':
        # Inside the marked reflection of the frame and glass. An isolated flash can
        # disappear in the 8x8 mean used for the moving panel check.
        if any(frame[2]['projectionViewBits'] != last_meta['projectionViewBits'] for frame in loaded.values()):
            failed.append('camera_pose_mismatch')
        samples = np.stack([im[382:467, 930:1051].astype(np.float32) @ LUMA_WEIGHTS for im in srgb_seq[:-1]])
        peak = float(np.max(np.abs(samples - np.median(samples, axis=0))))
        if peak > 3.0:
            failed.append(f'panel_pixel_excursion={peak:.2f}>3.0')
        # The upper edge of the reflected frame sees the lantern pane after a second glossy bounce.
        before, after = [im[312:340, 875:945].astype(np.float32) @ LUMA_WEIGHTS for im in srgb_seq[-2:]]
        returned = float(np.max(np.abs(after - before)))
        if returned > 8.0:
            failed.append(f'reflected_edge_return={returned:.2f}>8.0')
        summary = f'{specimen}: fixed-camera pixel excursion {peak:.2f}/255, reflected edge after strafe {returned:.2f}/255'
    elif entry['mode'] == 'panel_flicker':
        pose = last_meta['projectionViewBits']
        if any(loaded[f][2]['projectionViewBits'] != pose for f in cap_frames):
            failed.append('camera_pose_mismatch')
        panes = {p['node_name'] for p in prims if p['material']['name'] == 'lantern_glass_pane'}
        mask = build_specimen_masks(prims, pose, w, h, only_nodes=[specimen], skip_nodes=panes, erode_px=7)[specimen]
        lum = [im.astype(np.float32) @ LUMA_WEIGHTS for im in srgb_seq]
        # Compare local brightness at the same pose. Preserve real edges by measuring differences
        # before spatial averaging. The final three captures return from a pan and a strafe.
        hold = lum[:-3]

        def peak_patch(delta):
            return float(np.where(mask, delta, 0.).reshape(h // 8, 8, w // 8, 8).mean(axis=(1, 3)).max())

        held = peak_patch(np.max(hold, axis=0) - np.min(hold, axis=0))
        returned = max(peak_patch(np.abs(frame - hold[-1])) for frame in lum[-3:])
        if max(held, returned) > 8.:
            failed.append('visible_panel_patch_flicker')
        summary = f'{specimen}: worst 8x8 patch, held span {held:.2f}/255, after camera return {returned:.2f}/255'
    elif entry['mode'] == 'orbit':
        pvs = [loaded[f][2]['projectionViewBits'] for f in cap_frames]
        motion = evaluate_reprojected_motion_stability(
            srgb_seq, pvs, prims, only_nodes={specimen}, erode_px=2
        )
        if motion['valid_pixels_min'] < 500:
            failed.append(f'insufficient_reprojected_pixels={motion["valid_pixels_min"]}<500')
        if motion['max_mc_step_mad_8bit'] > 2.2:
            failed.append(f'mc_step_mad={motion["max_mc_step_mad_8bit"]:.2f}>2.2')
        if motion['max_mc_jitter_mad_8bit'] > 1.2:
            failed.append(f'mc_jitter_mad={motion["max_mc_jitter_mad_8bit"]:.2f}>1.2')
        if motion['max_mc_jitter_p99_8bit'] > 4.5:
            failed.append(f'mc_jitter_p99={motion["max_mc_jitter_p99_8bit"]:.2f}>4.5')
        summary = (
            f'{specimen}: mc_d1_mad={motion["max_mc_step_mad_8bit"]:.2f}/255, '
            f'mc_d2_mad={motion["max_mc_jitter_mad_8bit"]:.2f}/255, '
            f'mc_d2_p99={motion["max_mc_jitter_p99_8bit"]:.2f}/255 '
            f'(min_px={motion["valid_pixels_min"]})'
        )
    elif entry['mode'] == 'return':
        pose = last_meta['projectionViewBits']
        if loaded[cap_frames[0]][2]['projectionViewBits'] != pose:
            failed.append('camera_pose_mismatch')
        masks = build_specimen_masks(prims, pose, w, h, only_nodes=specimens)
        summaries = []
        for name in specimens:
            mask = masks.get(name)
            if mask is None:
                failed.append(f'missing_specimen_mask={name}')
                continue
            delta = evaluate_temporal_stability(srgb_seq, roi_mask=mask)['max_step_p99_8bit']
            if delta > 12.0:
                failed.append(f'{name}_same_pose_p99={delta:.2f}>12.0')
            summaries.append(f'{name} p99={delta:.2f}/255')
        summary = ', '.join(summaries)
    else:
        masks = build_specimen_masks(
            prims, last_meta['projectionViewBits'], w, h, erode_px=2, min_pixels=64, only_nodes=[specimen]
        )
        roi_mask = masks.get(specimen)
        if roi_mask is None or int(np.count_nonzero(roi_mask)) < 500:
            failed.append(f'missing_specimen_mask={specimen}')
            stab = evaluate_temporal_stability(srgb_seq, lin_seq)
        else:
            stab = evaluate_temporal_stability(srgb_seq, lin_seq, roi_mask=roi_mask)
            if stab['max_step_mad_8bit'] > 0.6:
                failed.append(f'step_mad={stab["max_step_mad_8bit"]:.2f}>0.6')
            if stab['max_step_p99_8bit'] > 2.5:
                failed.append(f'step_p99={stab["max_step_p99_8bit"]:.2f}>2.5')
            if stab['max_step_max_8bit'] > 12.0:
                failed.append(f'step_max={stab["max_step_max_8bit"]:.1f}>12.0')
            if stab['max_jitter_p99_8bit'] > 1.5:
                failed.append(f'jitter_p99={stab["max_jitter_p99_8bit"]:.2f}>1.5')
            if stab['max_jitter_max_8bit'] > 8.0:
                failed.append(f'jitter_max={stab["max_jitter_max_8bit"]:.1f}>8.0')
        summary = (
            f'{specimen}: d1_mad={stab["max_step_mad_8bit"]:.2f}/255, '
            f'd1_p99={stab["max_step_p99_8bit"]:.2f}/255, '
            f'd1_max={stab["max_step_max_8bit"]:.1f}/255, '
            f'd2_max={stab["max_jitter_max_8bit"]:.1f}/255 '
            f'(px={stab["roi_pixels"]})'
        )

    color_check = entry['mode'] in ('volume_color', 'terminator')
    check = {
        'name': f'{view_id}_color' if color_check else f'{view_id}_stability',
        'view': view_id,
        'env': env_id,
        'oracle': 'material_color' if color_check else 'temporal',
        'passed': len(failed) == 0,
        'failed_checks': failed,
        'summary': summary,
        'anomaly_pixels': 0,
    }
    prov = build_provenance(exe, setup_path, [cmd], last_meta)
    return check, prov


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
    m_path = scene_dir(scene_cache) / 'pg_manifest.json'
    pg_manifest = read_json(m_path) if m_path.is_file() else {}
    temporal_views = pg_manifest.get('temporal_views', [])
    required_views = {'lantern_base_return'}
    if KLOOFENDAL_HDR.is_file():
        required_views.update({'floor_and_mirror_return', 'iridescence_look', 'polished_volume', 'polished_dolly',
                               'polished_dolly_half', 'polished_dolly_quarter', 'lantern_panel', 'lantern_panel_glints',
                               'sheen_terminator', 'metal_hold', 'metal_strafe'})
    missing_glint_path = any(v['view_id'] == 'lantern_panel_glints' and not v.get('camera_path') for v in temporal_views)
    if missing_glint_path or not required_views.issubset(v['view_id'] for v in temporal_views):
        generate(scene_cache)
        pg_manifest = read_json(m_path)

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

    for tv in pg_manifest.get('temporal_views', []):
        key = f'{tv["view_id"]}__{tv["env_id"]}'
        if view_filter and view_filter not in key:
            continue
        check, prov = _run_temporal_view(entry=tv, run_dir=run_dir, exe=exe, prim_cache=prim_cache)
        all_checks.append(check)
        provs[key] = prov

    passed = all(c['passed'] for c in all_checks)
    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': passed,
        'checks': all_checks,
        'provenance': provs,
    }
