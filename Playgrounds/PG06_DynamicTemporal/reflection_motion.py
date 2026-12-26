"""Analytic image-space witnesses for temporal GI and final reconstruction."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from common import (
    build_provenance, cook_gltf, file_sha256, load_capture_pair, make_base_setup,
    read_json, run_zenapp, srgb_to_linear, write_json,
)
from Playgrounds.Generators.gltf_util import GltfBuilder, make_foliage_cutout_texture, make_light_entry, quad_mesh, to_normalized
from reference import load_gltf_primitives


# With a 216 px focal length one world unit at the mirror is one pixel.
# A double-sided emitter halfway between eye and mirror moves 2 px per unit
# directly and 2/3 px per unit in the reflection. The bands do not overlap.
WIDTH, HEIGHT = 384, 216
BAR_CENTERS = np.arange(28, 109, 16)


def _card_x(frame):
    # Hold, slide, then reverse at half speed with the camera locked.
    return float(np.interp(frame, [16, 24, 40], [18, 66, 18]))


def _pan(frame, scale=1):
    # Each step sweeps three eighths of a pixel on the window plane regardless of resolution.
    return float(np.interp(frame, [48, 56, 64, 128, 129, 130], [0, 3.0 / scale, 0, 0, 150, 0]))


def _rect(x, y, w, h):
    left, right = x - w / 2, x + w / 2
    bottom, top = y - h / 2, y + h / 2
    return quad_mesh([left, bottom, 0], [right, bottom, 0], [right, top, 0], [left, top, 0])


def generate_motion(out: Path, sky: Path, force: bool):
    builder = GltfBuilder('reflection_motion')
    mirror = builder.add_material('mirror', {
        'pbrMetallicRoughness': {'metallicFactor': 1, 'roughnessFactor': .04},
    })
    black = {'baseColorFactor': [0, 0, 0, 1], 'metallicFactor': 1}
    red = builder.add_material('emitter', {
        'doubleSided': True, 'emissiveFactor': [1, 0, 0],
        'pbrMetallicRoughness': black,
    })
    bar = builder.add_material('mullion', {'emissiveFactor': [0, 1, 0], 'pbrMetallicRoughness': black})
    leaves = builder.add_material('leaves', {
        'emissiveFactor': [0, 1, 0], 'alphaMode': 'MASK', 'alphaCutoff': .5,
        'pbrMetallicRoughness': {
            **black, 'baseColorTexture': {'index': builder.add_texture('leaves', make_foliage_cutout_texture())},
        },
    })
    builder.add_mesh_node('mirror', _rect(56, 0, 256, 208), mirror)
    card = builder.add_mesh_node('card', _rect(0, 0, 24, 18), red, translation=[_card_x(1), 30, 108])
    for i, x in enumerate(BAR_CENTERS):
        builder.add_mesh_node(f'bar_{i}', _rect(x - WIDTH / 2, 52, 2, 80), bar)
    builder.add_mesh_node('leaves', _rect(-124, -48, 88, 88), leaves)
    gltf = builder.save(out, 'reflection_motion')
    pkg = cook_gltf(gltf, gltf.with_suffix('.zenasset'), force=force)
    _, materials, norm = load_gltf_primitives(gltf)
    # The source mask provides an independent area target at every sampling phase.
    leaf_area = 88**2 * float(np.mean(materials[leaves]['base_image'][..., 3] >= .5))
    camera = [
        dict(frame=f, eye=to_normalized([_pan(f, 1), 0, 216], norm), target=to_normalized([_pan(f, 1), 0, 0], norm))
        for f in (1, 48, 56, 64, 128, 129, 130)
    ]
    camera_1080p = [
        dict(frame=f, eye=to_normalized([_pan(f, 5), 0, 216], norm), target=to_normalized([_pan(f, 5), 0, 0], norm))
        for f in (1, 48, 56, 64, 128, 129, 130)
    ]
    keys = [dict(frame=f, position=to_normalized([_card_x(f), 30, 108], norm)) for f in (1, *range(17, 41))]
    setup = make_base_setup(
        gltf_path=gltf, package_path=pkg, norm_center=norm['center'], norm_scale=norm['scale'],
        env_path=sky, env_lighting=False, env_skybox=False, lights=[],
        eye=camera[0]['eye'], target=camera[0]['target'], width=WIDTH, height=HEIGHT,
        fov_degrees=math.degrees(2 * math.atan(.5)),
    )
    setup_1080p = make_base_setup(
        gltf_path=gltf, package_path=pkg, norm_center=norm['center'], norm_scale=norm['scale'],
        env_path=sky, env_lighting=False, env_skybox=False, lights=[],
        eye=camera_1080p[0]['eye'], target=camera_1080p[0]['target'], width=WIDTH * 5, height=HEIGHT * 5,
        fov_degrees=math.degrees(2 * math.atan(.5)),
    )
    return dict(
        setup=str(write_json(out / 'reflection_motion.zenrender', setup)),
        camera=str(write_json(out / 'reflection_camera.json', {'keys': camera})),
        setup_1080p=str(write_json(out / 'reflection_motion_1080p.zenrender', setup_1080p)),
        camera_1080p=str(write_json(out / 'reflection_camera_1080p.json', {'keys': camera_1080p})),
        scene=str(write_json(out / 'reflection_card.json', dict(target='instance', index=card, keys=keys))),
        origin=to_normalized([0, 0, 0], norm),
        leaf_area=leaf_area,
    )


def _edge(profile, center, width, image_width=WIDTH):
    x = np.arange(image_width) + .5
    area = profile.sum()
    distance = np.abs(x - center)
    return dict(
        drift_px=float(abs(x @ profile / max(area, 1e-6) - center)),
        energy_error=float(abs(area / width - 1)),
        trail_px=float(np.max(distance[profile > .1], initial=width / 2) - width / 2),
    )


def _load_frame(prefix, f, taa, keyframe, width=WIDTH, height=HEIGHT):
    rgb, linear, meta = load_capture_pair(Path(f'{prefix}.frame-{f}.ppm'))
    expected = dict(width=width, height=height, framebufferWidth=width, framebufferHeight=height,
                    giWidth=width, giHeight=height, perPixelSamples=1,
                    fullscreen=False, backend='hardware', giMethod='per-pixel-diffuse', tierFallback='',
                    reblur=True, temporalAAResolved=taa, sceneFrames=f, giSamplingFrame=f - 1,
                    scenePathKeyFrame=keyframe)
    for key, value in expected.items():
        if meta[key] != value:
            raise ValueError(f'Unexpected {key}={meta[key]} in {prefix} frame {f}, expected {value}')
    return rgb, linear, meta


def _measure(prefix, frames, taa, scenario, scale=1):
    width, height = WIDTH * scale, HEIGHT * scale
    view_name = 'reflection_motion' if scale == 1 else f'reflection_motion_{height}p'
    check_name = f'moving_reflection_taa_{int(taa)}' if scale == 1 else f'moving_reflection_{height}p_taa_{int(taa)}'
    samples = {}
    for f in frames:
        rgb, linear, meta = _load_frame(prefix, f, taa, 1 if f <= 16 else min(f, 40), width=width, height=height)
        if linear is None or not np.isfinite(linear).all():
            raise ValueError(f'Missing or nonfinite linear capture in {prefix} frame {f}')
        projection = np.asarray(meta['projectionViewBits'], dtype=np.uint32).view(np.float32).reshape(4, 4)
        clip = np.array([*scenario['origin'], 1]) @ projection
        pan = _pan(f, scale)
        if not np.isclose(clip[0] / clip[3] * width / 2, -pan * scale, atol=.005 * scale):
            raise ValueError(f'Camera departed from replay in {prefix} frame {f}')
        # Compare the post-GI scene-linear signal with the displayed one. The
        # unit red emitter maps to .5 after Reinhard, as do the green silhouettes.
        delta = _card_x(f) - pan
        reflected_x = width / 2 + delta * (2 / 3) * scale
        hdr = _edge(linear[85 * scale:91 * scale, :, 0].mean(axis=0), reflected_x, 16 * scale, width)
        display = 2 * srgb_to_linear(rgb / 255.)
        red = display[..., 0]
        reflected = _edge(red[85 * scale:91 * scale].mean(axis=0), reflected_x, 16 * scale, width)
        row = {
            'reset': meta['historyResetReason'],
            **{f'hdr_reflection_{k}': v for k, v in hdr.items()},
            **{f'reflection_{k}': v for k, v in reflected.items()},
        }
        samples[f] = row
        if f == 129:
            # The cut moves both the real and virtual emitters out of their old footprints.
            row['cut_leak'] = float(red[26 * scale:100 * scale, 180 * scale:260 * scale].max())
            continue
        direct = _edge(red[36 * scale:60 * scale].mean(axis=0), width / 2 + delta * 2 * scale, 48 * scale, width)
        green = display[..., 1]
        profile = green[24 * scale:88 * scale].mean(axis=0)
        half_win = 8 * scale
        bars = np.stack([profile[x * scale - half_win:x * scale + half_win] for x in BAR_CENTERS])
        offsets = np.arange(2 * half_win) - (half_win - 0.5)
        row.update({
            **{f'direct_{k}': v for k, v in direct.items()},
            'leaf_area_error': float(abs(green[108 * scale:, :128 * scale].sum() / (scenario['leaf_area'] * scale * scale) - 1)),
            'bar_width_error_px': float(np.max(abs(bars.sum(axis=1) - 2 * scale))),
            'bar_contrast_loss': float(1 - bars.max(axis=1).min()),
            'bar_position_error_px': float(np.max(abs(
                bars @ offsets / np.maximum(bars.sum(axis=1), 1e-6) + pan * scale))),
        })
    # One 2x2 glossy sample cell of edge uncertainty. Reject a lagging reflection
    # even if integration preserves energy. Test direct reveals separately.
    limits = dict(hdr_reflection_drift_px=1, hdr_reflection_energy_error=.0625, hdr_reflection_trail_px=1,
                  reflection_drift_px=2, reflection_energy_error=.125, reflection_trail_px=2,
                  direct_drift_px=1, direct_energy_error=.05, direct_trail_px=1,
                  leaf_area_error=.05, bar_width_error_px=.5, bar_contrast_loss=.25,
                  bar_position_error_px=.5, cut_leak=.01)
    failed = []
    peaks = {}
    for key, limit in limits.items():
        worst, frame = max((row[key], f) for f, row in samples.items() if key in row)
        peaks[key] = worst
        if worst > limit:
            failed.append(f'{key}={worst:.3f} > {limit} at frame {frame}')
    return dict(name=check_name, view=view_name, env='black',
                oracle='analytic', passed=not failed, failed_checks=failed, samples=samples,
                summary=f'reflection drift {peaks["reflection_drift_px"]:.2f}px, '
                        f'bar width error {peaks["bar_width_error_px"]:.2f}px, '
                        f'leaf area error {peaks["leaf_area_error"]:.1%}'), meta


def _capture(prefix, setup, frames, taa, exe, *options, width=WIDTH, height=HEIGHT):
    args = [
        f'--setup={setup}', *options,
        '--fixed-step', '--windowed', f'--width={width}', f'--height={height}', '--validation=required',
        '--backend=hardware', '--gi-method=per-pixel-diffuse', '--no-ui', '--vsync=0', '--async-compute=0',
        '--warmup-frames=0', f'--taa={int(taa)}', f'--frames={frames[-1]}',
        f'--capture={prefix}', '--capture-frames=' + ','.join(map(str, frames)),
    ]
    return run_zenapp(args, prefix.with_suffix('.log'), exe=exe)


def run_motion(out, scenario, exe, scale=1):
    frames = [*range(16, 41), *range(48, 66), 68, 72, 80, 96, 128, 129, 130]
    checks, commands = [], []
    width, height = WIDTH * scale, HEIGHT * scale
    setup = Path(scenario['setup'] if scale == 1 else scenario['setup_1080p'])
    camera = scenario['camera'] if scale == 1 else scenario['camera_1080p']
    for taa in (False, True):
        prefix = out / f'taa_{int(taa)}'
        commands.append(_capture(prefix, setup, frames, taa, exe, f'--camera-path={camera}',
                                 f'--scene-path={scenario["scene"]}', '--capture-linear-rgb',
                                 width=width, height=height))
        check, meta = _measure(prefix, frames, taa, scenario, scale=scale)
        checks.append(check)
    provenance = build_provenance(exe, setup, commands, meta)
    provenance['cameraPathSHA256'] = file_sha256(camera)
    provenance['scenePathSHA256'] = file_sha256(scenario['scene'])
    return checks, provenance


def run_remote_light(out, scenario, exe, scale=1):
    # The normalized mesh ends at x=.5. Move the point light out of reach
    # of every surface, leaving the camera, geometry and emitters untouched.
    width, height = WIDTH * scale, HEIGHT * scale
    suffix = '' if scale == 1 else f'_{height}p'
    setup = read_json(scenario['setup' + suffix])
    keys = [dict(frame=f, position=[.75, max(f - 32, 0) * .01, 0]) for f in (1, *range(33, 49))]
    setup['rendering']['lights'] = [make_light_entry(
        1, light_type=1, position=keys[0]['position'], direction=[0, -1, 0],
        color=[1, 1, 1], intensity=.01, light_range=.025,
    )]
    view = write_json(out / 'remote.zenrender', setup)
    path = write_json(out / 'light.json', dict(lightId=1, keys=keys))
    prefix = out / 'taa'
    frames = range(16, 49)
    cmd = _capture(prefix, view, frames, True, exe, f'--light-path={path}', width=width, height=height)

    # Compare two full jitter periods after startup. Each pair of columns
    # straddles a stationary emissive edge, with no flat background dilution.
    columns = BAR_CENTERS[:, None] * scale + np.array([-scale - 1, -scale, scale - 1, scale])
    profiles = []
    resets = []
    for f in frames:
        rgb, _, meta = _load_frame(prefix, f, True, 1 if f <= 32 else f, width=width, height=height)
        if f == frames[0]:
            projection = meta['projectionViewBits']
        elif meta['projectionViewBits'] != projection:
            raise ValueError(f'Unexpected camera motion in {prefix} frame {f}')
        if f > 32 and meta['diffuseCache'] and meta['radianceCacheResetReason'] != 'none':
            resets.append(f)
        profiles.append(rgb[24 * scale:88 * scale, :, 1].mean(axis=0)[columns])
    bars = np.stack(profiles)
    held, moving = np.sqrt(np.mean(np.diff(bars, axis=0).reshape(2, -1)**2, axis=1))
    contrast = float((bars[..., 1:3].mean(axis=-1) - bars[..., ::3].mean(axis=-1)).min())
    failed = []
    if contrast < 64:
        failed.append(f'missing stationary edges, contrast={contrast:.2f} < 64')
    if moving > 2 or moving > held + 1:
        failed.append(f'edge step RMS={moving:.2f} > min(2, held {held:.2f} + 1)')
    if resets:
        failed.append(f'out-of-range light reset the radiance cache on frames {resets}')
    check = dict(name='stationary_edge_taa' + suffix, view='remote_light_edge' + suffix, env='black', oracle='temporal',
                 passed=not failed, failed_checks=failed, min_contrast_8bit=contrast,
                 held_rms_8bit=float(held), remote_light_rms_8bit=float(moving),
                 summary=f'edge step RMS {held:.2f} held, {moving:.2f} with remote light')
    provenance = build_provenance(exe, view, [cmd], meta)
    provenance['lightPathSHA256'] = file_sha256(path)
    return check, provenance
