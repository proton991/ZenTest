"""PG06_DynamicTemporal: Deterministic multi-frame temporal stability, cut, moving-light & sliding-blocker replays.

Runs fixed-step ZenApp replays:
  1. `camera_orbit_cut`: Orbit + hard cut back to start pose -> checks matched-pose consistency,
     disocclusion recovery without NaN/black flash, and held temporal shimmer.
  2. `light_move_toggle`: Check response and settling after a light switch, then
     check brightness continuity during small, sustained position changes.
  3. `blocker_slide`: Sliding opaque door moves across a lit wall -> checks dynamic TLAS update
     and indirect shadow settling without trailing ghosting.
  4. The material wall and the original NewSponza brick wall beside light 3 have separate
     stationary and moving-camera flicker checks.
  5. `reflection_motion`: a moving card and its reflection on a fixed plane, followed
     by a subpixel pan across window bars and masked foliage and a camera cut.
  6. `remote_light_edge`: an out-of-range point light moves beside stationary emissive bars.
  7. `bistro_interior_turn`: full-view flashes on return from a rapid 110° sweep.
  8. `bistro_exterior_strafe`: reflection trails on window panes during rapid lateral motion.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    build_provenance,
    cook_gltf,
    file_sha256,
    load_capture_pair,
    make_base_setup,
    read_json,
    run_zenapp,
    write_half_float_cube,
    write_json,
)
from masks import erode_mask
from metrics import (
    LUMA_WEIGHTS,
    MITSUBA_REF_THRESHOLDS,
    evaluate_reprojected_motion_stability,
    evaluate_temporal_stability,
)
from playground_base import _load_or_rasterize_node_ids, evaluate_capture_against_oracle
from Playgrounds.Generators.gltf_util import GltfBuilder, box_mesh, make_light_entry, quad_mesh, to_normalized
from reference import get_or_build_reference, load_gltf_primitives
from Playgrounds.PG06_DynamicTemporal.wall_flicker import POSES, run_bistro_strafe, run_bistro_turn, run_wall_flicker
from Playgrounds.PG06_DynamicTemporal.reflection_motion import generate_motion, run_motion, run_remote_light
from Playgrounds.PG06_DynamicTemporal.radiance_cache_1080p import ALL_SUITES, run_all_radiance_cache_1080p

PLAYGROUND_ID = 'PG06_DynamicTemporal'
DESCRIPTION = 'Temporal replays of camera cuts, lights, blockers, moving reflections and thin silhouettes'
TIER = 'visual'


def scene_dir(scene_cache: Path = DEFAULT_SCENE_CACHE) -> Path:
    return Path(scene_cache) / PLAYGROUND_ID


def _orbit_eye(eye, target, degrees: float) -> list[float]:
    ang = math.radians(degrees)
    off = np.asarray(eye, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    c, s = math.cos(ang), math.sin(ang)
    rot = np.array([c * off[0] + s * off[2], off[1], -s * off[0] + c * off[2]])
    return (np.asarray(target, dtype=np.float64) + rot).tolist()


def generate(scene_cache: Path = DEFAULT_SCENE_CACHE, force: bool = False) -> dict[str, Any]:
    out = scene_dir(scene_cache)
    out.mkdir(parents=True, exist_ok=True)
    gltf_path = out / 'dynamic_temporal.gltf'
    pkg_path = out / 'dynamic_temporal.zenasset'

    b = GltfBuilder('PG06_DynamicTemporal')
    m_wall = b.add_material('matte_plaster', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.78, 0.78, 0.78, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.92},
    })
    m_red = b.add_material('accent_red', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.80, 0.14, 0.10, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.88},
    })
    m_gloss = b.add_material('glossy_pillar', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.86, 0.88, 1.0], 'metallicFactor': 0.9, 'roughnessFactor': 0.16},
    })
    m_door = b.add_material('sliding_door', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.22, 0.25, 0.30, 1.0], 'metallicFactor': 0.1, 'roughnessFactor': 0.75},
    })

    # Open-front stage room with matte back wall, red bounce side wall, glossy pillar, and sliding door
    b.add_mesh_node('floor', quad_mesh([-2.5, 0, 2.5], [2.5, 0, 2.5], [2.5, 0, -2.5], [-2.5, 0, -2.5]), m_wall)
    b.add_mesh_node('back_wall', quad_mesh([-2.5, 0, -2.0], [2.5, 0, -2.0], [2.5, 2.6, -2.0], [-2.5, 2.6, -2.0]), m_wall)
    b.add_mesh_node('left_red_wall', quad_mesh([-2.5, 0, 2.0], [-2.5, 0, -2.0], [-2.5, 2.6, -2.0], [-2.5, 2.6, 2.0]), m_red)
    b.add_mesh_node('ceiling', quad_mesh([-2.5, 2.6, -2.0], [2.5, 2.6, -2.0], [2.5, 2.6, 2.0], [-2.5, 2.6, 2.0]), m_wall)
    b.add_mesh_node('glossy_column', box_mesh([0.75, 0.0, -1.2], [1.25, 2.2, -0.7]), m_gloss)
    door_idx = b.add_mesh_node(
        'sliding_blocker',
        box_mesh([-0.55, -0.95, -0.06], [0.55, 0.95, 0.06]),
        m_door,
        translation=[-1.6, 0.95, -0.6],
    )

    b.save(out, 'dynamic_temporal')
    cook_gltf(gltf_path, pkg_path, profile='reference', force=force)
    _, _, norm = load_gltf_primitives(gltf_path)

    sky_ktx = out / 'soft_sky.ktx'
    faces = np.zeros((6, 32, 32, 4), dtype=np.float32)
    faces[..., :3] = [0.12, 0.14, 0.18]
    faces[3, :, :, :3] = [0.24, 0.30, 0.42]
    faces[2, :, :, :3] = [0.06, 0.06, 0.06]
    faces[..., 3] = 1.0
    write_half_float_cube(sky_ktx, faces)

    base_eye = to_normalized([0.0, 1.25, 2.35], norm)
    base_tgt = to_normalized([0.0, 1.05, -1.60], norm)
    lights = [
        make_light_entry(
            1,
            light_type=1,
            position=to_normalized([-0.6, 1.85, 0.4], norm),
            direction=[0.0, -1.0, 0.0],
            color=[1.0, 0.90, 0.72],
            intensity=0.20,
        ),
    ]
    setup = make_base_setup(
        gltf_path=gltf_path,
        package_path=pkg_path,
        norm_center=norm['center'],
        norm_scale=norm['scale'],
        env_path=sky_ktx,
        eye=base_eye,
        target=base_tgt,
        lights=lights,
        width=640,
        height=360,
        fov_degrees=52.0,
    )
    setup_path = out / 'temporal_base.zenrender'
    write_json(setup_path, setup)

    # 1. Camera orbit + hard cut back to start pose (frames 1..60)
    cam_keys = []
    for f in range(1, 21):
        cam_keys.append({'frame': f, 'eye': base_eye, 'target': base_tgt})
    for f in range(21, 37):
        ang = (f - 20) * 1.5
        cam_keys.append({'frame': f, 'eye': _orbit_eye(base_eye, base_tgt, ang), 'target': base_tgt})
    # Hard cut back to exact start pose at frame 37, then hold through frame 60
    for f in range(37, 61):
        cam_keys.append({'frame': f, 'eye': base_eye, 'target': base_tgt})
    cam_path = out / 'camera_orbit_cut.json'
    write_json(cam_path, {'keys': cam_keys})

    # 2. Preserve the full 64-frame hold, then move the lamp 0.05 mm
    # per frame. The light revision changes on every step of the motion.
    light_path = out / 'light_move_toggle.json'
    held = dict(frame=28, position=to_normalized([0.9, 1.65, 0.3], norm),
                color=[0.45, 0.85, 1.0], intensity=0.28, enabled=True)
    write_json(light_path, {
        'target': 'light',
        'lightId': 1,
        'keys': [
            {'frame': 1, 'position': to_normalized([-0.8, 1.85, 0.4], norm), 'color': [1.0, 0.90, 0.72], 'intensity': 0.22, 'enabled': True},
            {'frame': 16, 'position': to_normalized([-0.8, 1.85, 0.4], norm), 'color': [1.0, 0.90, 0.72], 'intensity': 0.0, 'enabled': False},
            held,
            *(dict(held, frame=92 + i, position=to_normalized([0.9 + i * .00005, 1.65, 0.3], norm))
              for i in range(1, 33)),
        ],
    })

    # 3. Sliding opaque door blocker (frames 1..56)
    door_keys = []
    for f in range(1, 17):
        door_keys.append({'frame': f, 'position': to_normalized([-1.6, 0.95, -0.6], norm)})
    for f in range(17, 29):
        t = (f - 16) / 12.0
        door_keys.append({'frame': f, 'position': to_normalized([-1.6 + 1.6 * t, 0.95, -0.6], norm)})
    for f in range(29, 57):
        door_keys.append({'frame': f, 'position': to_normalized([0.0, 0.95, -0.6], norm)})
    blocker_path = out / 'blocker_slide.json'
    write_json(blocker_path, {'target': 'instance', 'index': door_idx, 'keys': door_keys})

    manifest = {
        'playground_id': PLAYGROUND_ID,
        'gltf': str(gltf_path),
        'package': str(pkg_path),
        'setup_path': str(setup_path),
        'reflection_motion': generate_motion(out, sky_ktx, force),
        'replays': {
            'camera_orbit_cut': str(cam_path),
            'light_move_toggle': str(light_path),
            'blocker_slide': str(blocker_path),
        },
    }
    write_json(out / 'pg_manifest.json', manifest)
    return manifest


PG06_SETTLED_SPECIMENS = {'floor', 'back_wall', 'left_red_wall', 'ceiling', 'glossy_column', 'sliding_blocker'}


def build_references(
    *,
    scene_cache: Path = DEFAULT_SCENE_CACHE,
    cache_root: Path,
    force: bool = False,
    mitsuba_spp: int = 1024,
) -> list[dict[str, Any]]:
    m_path = scene_dir(scene_cache) / 'pg_manifest.json'
    if not m_path.is_file():
        generate(scene_cache)
    m = read_json(m_path)
    setup = read_json(Path(m['setup_path']))
    _, _, meta = get_or_build_reference(
        cache_root=cache_root,
        playground_id=PLAYGROUND_ID,
        view_id='camera_orbit_cut',
        env_id='soft_sky',
        gltf_path=Path(m['gltf']),
        setup=setup,
        width=640,
        height=360,
        spp=int(mitsuba_spp),
        force=force,
    )
    return [{'view': 'camera_orbit_cut', 'env': 'soft_sky', 'oracle': 'mitsuba', 'spp': int(mitsuba_spp), 'meta': meta}]


def _light_response(luma, min_range, failed):
    # Settling alone can miss a delayed first response. The first image after
    # each switch should be closer to the new held level than the previous one.
    recovery = {}
    for toggle, end, direction in ((16, 27, -1), (28, 92, 1)):
        before = luma[toggle - 1]
        step = np.mean([luma[f] for f in range(end - 3, end + 1)]) - before
        if direction * step < min_range:
            failed.append(f'insufficient_light_step_at_{toggle}')
        else:
            response = {str(t): float((luma[toggle + t] - before) / step)
                        for t in (0, 1, 4, 8, 16, 32, 64) if toggle + t <= end}
            recovery[str(toggle)] = response
            if response['0'] < .5:
                failed.append(f'delayed_light_response_at_{toggle}={response["0"]:.2%}')
    return recovery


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
    if not m_path.is_file():
        generate(scene_cache)
    m = read_json(m_path)
    setup_path = Path(m['setup_path'])

    checks: list[dict[str, Any]] = []
    provs: dict[str, Any] = {}
    pg_out = run_dir / PLAYGROUND_ID
    pg_out.mkdir(parents=True, exist_ok=True)

    # 1. Camera orbit + hard cut
    if not view_filter or 'camera_orbit_cut' in view_filter:
        cdir = pg_out / 'camera_orbit_cut'
        cdir.mkdir(exist_ok=True)
        prefix = cdir / 'frame'
        orbit_frames = list(range(24, 35))
        capture_frames = [18, 19, 20, *orbit_frames, 38, 41, 52, 56, 57, 58, 59, 60]
        cmd = run_zenapp(
            [
                f'--setup={setup_path}',
                f'--camera-path={m["replays"]["camera_orbit_cut"]}',
                '--fixed-step', '--windowed', '--width=640', '--height=360',
                '--backend=hardware', '--gi-method=per-pixel-diffuse', '--no-ui',
                '--vsync=0', '--async-compute=0', '--warmup-frames=0', '--capture-linear-rgb',
                '--frames=60', f'--capture={prefix}',
                '--capture-frames=' + ','.join(map(str, capture_frames)),
            ],
            cdir / 'zenapp.log',
            exe=exe,
        )
        loaded = {f: load_capture_pair(Path(f'{prefix}.frame-{f}.ppm')) for f in capture_frames}
        meta_20, meta_60 = loaded[20][2], loaded[60][2]
        assert meta_20['projectionViewBits'] == meta_60['projectionViewBits'], 'Cut did not return to matching pose'

        # Build settled-pose specimen masks up front so held-frame firefly checks and Mitsuba oracle share them.
        specimen_masks: dict[str, np.ndarray] = {}
        pv_bits = meta_60.get('projectionViewBits')
        if pv_bits:
            id_buf, node_names = _load_or_rasterize_node_ids(
                cache_root=cache_root,
                playground_id=PLAYGROUND_ID,
                view_id='camera_orbit_cut',
                env_id='soft_sky',
                gltf_path=Path(m['gltf']),
                pv_bits=pv_bits,
                width=640,
                height=360,
                skip_nodes=set(),
            )
            for nid, nname in enumerate(node_names):
                raw = id_buf == nid
                if int(np.count_nonzero(raw)) >= 64:
                    eroded = erode_mask(raw, pixels=2)
                    if int(np.count_nonzero(eroded)) >= 64:
                        specimen_masks[nname] = eroded
        interior_mask = np.zeros((360, 640), dtype=bool)
        for smask in specimen_masks.values():
            interior_mask |= smask
        if not np.any(interior_mask):
            interior_mask = None

        # Check all frames finite, matched-pose RMS (frame 20 vs settled frame 60), and held shimmer + fireflies (56..60)
        finite_ok = all(lin is not None and bool(np.all(np.isfinite(lin))) for _, lin, _ in loaded.values())
        luma_20 = loaded[20][0].astype(np.float32) @ LUMA_WEIGHTS
        luma_60 = loaded[60][0].astype(np.float32) @ LUMA_WEIGHTS
        matched_rms = float(np.sqrt(np.mean((luma_20 - luma_60) ** 2)))
        held_srgb = [loaded[f][0] for f in (56, 57, 58, 59, 60)]
        held_lin = [loaded[f][1] for f in (56, 57, 58, 59, 60)]
        stab = evaluate_temporal_stability(held_srgb, held_lin)
        held_interior = evaluate_temporal_stability(held_srgb, held_lin, roi_mask=interior_mask)

        failed = []
        if not finite_ok:
            failed.append('non_finite_pixels')
        if matched_rms > 6.0:
            failed.append(f'matched_pose_rms={matched_rms:.2f}>6.0')
        if stab['max_step_mad_8bit'] > 2.5:
            failed.append(f'held_shimmer_mad={stab["max_step_mad_8bit"]:.2f}>2.5')
        if held_interior['max_step_max_8bit'] > 12.0:
            failed.append(f'held_firefly_max={held_interior["max_step_max_8bit"]:.1f}>12.0')
        if held_interior['max_jitter_max_8bit'] > 8.0:
            failed.append(f'held_jitter_max={held_interior["max_jitter_max_8bit"]:.1f}>8.0')
        checks.append({
            'name': 'camera_orbit_cut_stability',
            'view': 'camera_orbit_cut',
            'env': 'soft_sky',
            'oracle': 'temporal',
            'passed': len(failed) == 0,
            'failed_checks': failed,
            'summary': (
                f'matched_rms={matched_rms:.2f}/255, held_mad={stab["max_step_mad_8bit"]:.2f}/255, '
                f'held_max={held_interior["max_step_max_8bit"]:.1f}/255, '
                f'held_d2_max={held_interior["max_jitter_max_8bit"]:.1f}/255'
            ),
            'anomaly_pixels': 0,
        })

        # Motion-compensated temporal stability during active camera orbit (frames 24..34)
        prims, _, _ = load_gltf_primitives(Path(m['gltf']))
        orbit_srgb = [loaded[f][0] for f in orbit_frames]
        orbit_pvs = [loaded[f][2]['projectionViewBits'] for f in orbit_frames]
        motion = evaluate_reprojected_motion_stability(orbit_srgb, orbit_pvs, prims, erode_px=2)
        motion_failed = []
        if not finite_ok:
            motion_failed.append('non_finite_pixels')
        if motion['valid_pixels_min'] < 1000:
            motion_failed.append(f'insufficient_reprojected_pixels={motion["valid_pixels_min"]}<1000')
        if motion['max_mc_jitter_mad_8bit'] > 1.2:
            motion_failed.append(f'mc_jitter_mad={motion["max_mc_jitter_mad_8bit"]:.2f}>1.2')
        if motion['max_mc_jitter_p99_8bit'] > 4.5:
            motion_failed.append(f'mc_jitter_p99={motion["max_mc_jitter_p99_8bit"]:.2f}>4.5')
        checks.append({
            'name': 'camera_orbit_motion_stability',
            'view': 'camera_orbit_cut',
            'env': 'soft_sky',
            'oracle': 'temporal',
            'passed': len(motion_failed) == 0,
            'failed_checks': motion_failed,
            'summary': (
                f'mc_d1_mad={motion["max_mc_step_mad_8bit"]:.2f}/255, '
                f'mc_d2_mad={motion["max_mc_jitter_mad_8bit"]:.2f}/255, '
                f'mc_d2_p99={motion["max_mc_jitter_p99_8bit"]:.2f}/255 '
                f'(min_px={motion["valid_pixels_min"]})'
            ),
            'anomaly_pixels': 0,
        })
        provs['camera_orbit_cut'] = build_provenance(exe, setup_path, [cmd], meta_60)

        # Mitsuba 3 CUDA physical ground-truth check on settled post-cut frame 60 (exact base pose)
        setup = read_json(setup_path)
        ref_srgb, ref_lin, _ = get_or_build_reference(
            cache_root=cache_root,
            playground_id=PLAYGROUND_ID,
            view_id='camera_orbit_cut',
            env_id='soft_sky',
            gltf_path=Path(m['gltf']),
            setup=setup,
            width=640,
            height=360,
            spp=1024,
            force=rebuild_reference,
        )
        checks.extend(evaluate_capture_against_oracle(
            playground_id=PLAYGROUND_ID,
            view_id='camera_orbit_cut',
            env_id='soft_sky',
            oracle='mitsuba',
            cur_srgb=loaded[60][0],
            cur_linear=loaded[60][1],
            ref_srgb=ref_srgb,
            ref_linear=ref_lin,
            run_dir=run_dir,
            default_thresholds=MITSUBA_REF_THRESHOLDS,
            evaluate_whole_frame=True,
            specimen_masks=specimen_masks,
            allowed_specimens=PG06_SETTLED_SPECIMENS,
            save_all_sheets=save_all_sheets,
        ))

    # 2. Light move & toggle + 3. Sliding blocker
    replay_cases = [
        ('light_move_toggle', 124, [*range(14, 57), 60, *range(89, 97), 100, 108, 116, 124], 28 - 14, 0.02, 24),
        ('blocker_slide', 56, list(range(14, 57)), 28 - 14, 0.015, 24),
    ]
    for rname, total_frames, cap_frames, change_idx, min_dyn_range, max_settle in replay_cases:
        if view_filter and rname not in view_filter:
            continue
        cdir = pg_out / rname
        cdir.mkdir(exist_ok=True)
        prefix = cdir / 'frame'
        cmd = run_zenapp(
            [
                f'--setup={setup_path}',
                f'--scene-path={m["replays"][rname]}',
                '--fixed-step', '--windowed', '--width=640', '--height=360',
                '--backend=hardware', '--gi-method=per-pixel-diffuse', '--no-ui', '--validation=required',
                '--vsync=0', '--async-compute=0', '--warmup-frames=0', '--capture-linear-rgb',
                f'--frames={total_frames}', f'--capture={prefix}',
                '--capture-frames=' + ','.join(map(str, cap_frames)),
            ],
            cdir / 'zenapp.log',
            exe=exe,
        )
        srgb_seq, lin_seq, last_meta = [], [], None
        # Center back-wall ROI away from viewport border
        roi = np.zeros((360, 640), dtype=bool)
        roi[90:270, 180:460] = True
        luma = {}
        for f in cap_frames:
            srgb, lin, meta = load_capture_pair(Path(f'{prefix}.frame-{f}.ppm'))
            if lin is None or not np.isfinite(lin).all():
                raise ValueError(f'Invalid linear capture in {rname} frame {f}')
            if rname == 'light_move_toggle' and f > 92 and meta.get('scenePathKeyFrame') != f:
                raise ValueError(f'Missing continuous light motion in frame {f}')
            # Keep the original continuous 14..56 settling window unchanged.
            if f <= 56:
                srgb_seq.append(srgb)
                lin_seq.append(lin)
            else:
                luma[f] = lin[roi].mean(axis=0, dtype=np.float64) @ LUMA_WEIGHTS
            last_meta = meta
        stab = evaluate_temporal_stability(srgb_seq, lin_seq, roi_mask=roi, change_index=change_idx)
        dyn_max = max(stab.get('dynamic_range_rgb', [0.0]))
        settle = stab.get('settle_frames_after_change', 999)
        failed = []
        if not stab.get('finite', False):
            failed.append('non_finite_pixels')
        if dyn_max < min_dyn_range:
            failed.append(f'no_response(dyn_range={dyn_max:.4f}<{min_dyn_range})')
        if settle > max_settle:
            failed.append(f'slow_settling={settle}>{max_settle}')
        recovery = {}
        if rname == 'light_move_toggle':
            luma.update(zip(cap_frames[:len(lin_seq)], np.asarray(stab['roi_linear_means']) @ LUMA_WEIGHTS, strict=True))
            recovery = _light_response(luma, min_dyn_range, failed)
            held = np.mean([luma[f] for f in range(89, 93)])
            change = max(abs(value - held) for f, value in luma.items() if f > 92)
            recovery['motion_peak_linear_delta'] = float(change)
            # Submillimeter steps must stay below the smallest detectable
            # switch response required in this same region.
            if change >= min_dyn_range:
                failed.append(f'light_motion_luma_step={change:.4f}>={min_dyn_range}')
        checks.append({
            'name': f'{rname}_response',
            'view': rname,
            'env': 'soft_sky',
            'oracle': 'temporal',
            'passed': len(failed) == 0,
            'failed_checks': failed,
            **({'light_response': recovery} if recovery else {}),
            'summary': f'dyn_range={dyn_max:.4f}, settle={settle}f, conv+16={stab.get("convergence_at_plus_16", 0.0):.2f}',
            'anomaly_pixels': 0,
        })
        provs[rname] = build_provenance(exe, setup_path, [cmd], last_meta)
        provs[rname]['scenePathSHA256'] = file_sha256(m['replays'][rname])

    if not view_filter or view_filter == 'reflection_motion' or (view_filter in 'reflection_motion'):
        motion_checks, provs['reflection_motion'] = run_motion(
            pg_out / 'reflection_motion', m['reflection_motion'], exe)
        checks.extend(motion_checks)

    if view_filter and 'reflection_motion_1080p' in view_filter:
        if 'setup_1080p' not in m['reflection_motion']:
            m = generate(scene_cache)
        motion_1080p_checks, provs['reflection_motion_1080p'] = run_motion(
            pg_out / 'reflection_motion_1080p', m['reflection_motion'], exe, scale=5)
        checks.extend(motion_1080p_checks)

    if view_filter and view_filter.startswith('radiance_cache_1080p'):
        _, separator, selection = view_filter.partition(':')
        suites = tuple(selection.split(',')) if separator else ALL_SUITES
        if not set(suites).issubset(ALL_SUITES):
            raise ValueError(f'Unknown radiance cache suite in {selection}')
        rc_checks, provs['radiance_cache_1080p'] = run_all_radiance_cache_1080p(
            run_dir=pg_out / 'radiance_cache_1080p', scene_cache=scene_cache, cache_root=cache_root, exe=exe, suites=suites)
        checks.extend(rc_checks)

    if not view_filter or 'remote_light_edge' in view_filter:
        native = view_filter == 'remote_light_edge_1080p'
        view = 'remote_light_edge_1080p' if native else 'remote_light_edge'
        check, provs[view] = run_remote_light(pg_out / view, m['reflection_motion'], exe, scale=5 if native else 1)
        checks.append(check)

    for view, run_bistro in [('bistro_interior_turn', run_bistro_turn), ('bistro_exterior_strafe', run_bistro_strafe)]:
        if not view_filter or view_filter in view or view in view_filter:
            check, provs[view] = run_bistro(pg_out / view, scene_dir(scene_cache), exe)
            checks.append(check)

    for view in POSES:
        if not view_filter or view_filter in view or view in view_filter:
            wall_checks, provs[view] = run_wall_flicker(view, pg_out / view, scene_cache, exe)
            checks.extend(wall_checks)

    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': all(c['passed'] for c in checks),
        'checks': checks,
        'provenance': provs,
    }
