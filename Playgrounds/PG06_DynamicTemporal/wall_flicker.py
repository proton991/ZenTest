"""Matched-camera temporal regressions on the material wall and NewSponza's lit brickwork."""

import os
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from common import (
    KLOOFENDAL_HDR, MATERIAL_PLAYGROUND_DIR, ZEN_ENGINE_ROOT, build_provenance, cook_gltf,
    file_sha256, load_capture_pair, make_base_setup, read_json, run_zenapp, write_json,
)
from masks import build_specimen_masks
from metrics import LUMA_WEIGHTS
from Playgrounds.generators.gltf_util import make_light_entry
from reference import _node_matrix, load_gltf_primitives


POSES = {
    'material_wall_flicker': ([.1555588, .11034477, .044813752], [.13748832, -.22697219, -1.0302336]),
    'sponza_wall_flicker': ([.38325104, -.19922775, -.102027416], [.836939, -.052182242, -1.3282051]),
}
PANELS = ['white_receiver_wall', 'pane_diffuse_trans', 'slab_closed_clear', 'slab_closed_beer', 'slab_non_unit_scale']
STATIC_PAIRS = [(f, f + 1) for f in (*range(1, 12), *range(61, 73))]
MOVING_PAIRS = [(f, 72 - f) for f in range(13, 36)]


def _sponza_setup(cache, eye, target):
    # The large Intel NewSponza asset is installed separately. The editor records its original source here.
    location = ZEN_ENGINE_ROOT / 'Cache/SceneAssets/NewSponza_Main_glTF_003/source.json'
    source = os.environ.get('ZENTEST_SPONZA_GLTF') or (read_json(location)['source'] if location.is_file() else '')
    if not source or not Path(source).is_file():
        raise FileNotFoundError('Install NewSponza_Main_glTF_003 or set ZENTEST_SPONZA_GLTF to its original glTF.')
    source = Path(source).resolve()
    scene = read_json(source)
    center = np.array([1.8778648, 8.813047, 2.4809227])
    scale = .027588582
    definitions = scene['extensions']['KHR_lights_punctual']['lights']
    lights = []
    # The published scene places its punctual lights on root nodes.
    for index in scene['scenes'][scene.get('scene', 0)]['nodes']:
        node = scene['nodes'][index]
        attachment = node.get('extensions', {}).get('KHR_lights_punctual')
        if attachment is None:
            continue
        definition = definitions[attachment['light']]
        transform = _node_matrix(node)
        point = definition['type'] == 'point'
        intensity = definition.get('intensity') or 1.0
        entry = make_light_entry(
            len(lights) + 1, light_type=int(point), position=((transform[:3, 3] - center) * scale).tolist(),
            direction=[0., 0., -1.] if point else (-transform[:3, 2]).tolist(), color=definition['color'],
            intensity=intensity * (scale ** 2 if point else 1.0), inner_deg=0., outer_deg=45.,
        )
        entry['origin'] = 0
        lights.append(entry)
    if len(lights) != 24 or lights[2]['light']['type'] != 1:
        raise ValueError('Expected the original NewSponza scene with 24 lights and point light 3.')
    lights[2]['light']['intensity'] = 1.0
    prepared = os.environ.get('ZENTEST_SPONZA_PACKAGE')
    package = Path(prepared).resolve() if prepared else cook_gltf(source, cache / 'sponza_wall.zenasset')
    if not package.is_file():
        raise FileNotFoundError(package)
    setup = make_base_setup(gltf_path=source, package_path=package, norm_center=center.tolist(), norm_scale=scale,
                            env_path=KLOOFENDAL_HDR, eye=eye, target=target, lights=lights, fov_degrees=60.)
    lens = scene['cameras'][0]['perspective']
    setup['camera'].update(sceneScale=float(np.linalg.norm(np.subtract(target, eye))),
                           nearPlane=lens['znear'] * scale, farPlane=lens['zfar'] * scale)
    return setup


def _measure(view, setup, prefix):
    frames = sorted({f for pair in STATIC_PAIRS + MOVING_PAIRS for f in pair})
    luminance, poses = {}, {}
    for f in frames:
        rgb, _, meta = load_capture_pair(Path(f'{prefix}.frame-{f}.ppm'))
        if rgb.shape != (540, 960, 3) or meta['backend'] != 'hardware':
            raise ValueError(f'Unexpected wall-flicker capture at frame {f}')
        luminance[f] = rgb @ np.asarray(LUMA_WEIGHTS, dtype=np.float32)
        poses[f] = tuple(meta['projectionViewBits'])
    if len({poses[f] for f, _ in MOVING_PAIRS}) != len(MOVING_PAIRS):
        raise ValueError('Camera did not visit every distinct moving pose.')
    material = view == 'material_wall_flicker'
    primitives = load_gltf_primitives(Path(setup['sourcePath']))[0] if material else None

    @lru_cache(maxsize=1)
    def regions(pose):
        if material:
            masks = build_specimen_masks(primitives, list(pose), 960, 540, only_nodes=PANELS, erode_px=3)
            if set(masks) != set(PANELS):
                raise ValueError('Material wall or one of its panels is outside the capture.')
            return masks
        # Interior of the illuminated brick wall, clear of the lantern and door trim for the entire strafe.
        mask = np.zeros((540, 960), dtype=bool)
        mask[146:329, 115:422] = True
        return {'lit_brick': mask}

    checks = []
    for mode, pairs in [('static', STATIC_PAIRS), ('moving', MOVING_PAIRS)]:
        stats = {}
        for a, b in pairs:
            if poses[a] != poses[b]:
                raise ValueError(f'{view} frames {a} and {b} have different camera projections.')
            diff = np.abs(luminance[a] - luminance[b])
            for name, mask in regions(poses[a]).items():
                patches = np.where(mask, diff, 0).reshape(90, 6, 160, 6).mean(axis=(1, 3))
                peak = float(patches.max())
                sampled = diff[mask]
                hot = np.count_nonzero(sampled >= 8.) / sampled.size
                entry = stats.setdefault(name, {'peak_patch_8bit': 0., 'p99_8bit': 0., 'hot_fraction': 0.})
                if peak >= entry['peak_patch_8bit']:
                    entry.update(peak_patch_8bit=peak, worst_pair=[a, b])
                entry['hot_fraction'] = max(entry['hot_fraction'], hot)
                entry['p99_8bit'] = max(entry['p99_8bit'], float(np.percentile(sampled, 99)))
        # Coherent patches on smooth panels are visible individually. On the moving brick wall,
        # measure the affected surface area so an isolated specular mortar edge cannot dominate.
        metric = 'p99_8bit' if not material and mode == 'moving' else 'peak_patch_8bit'
        limit = (2. if material else 1.) if mode == 'static' else (3. if material else 2.)
        failed = [name for name, v in stats.items() if v[metric] > limit or v['hot_fraction'] > .001]
        checks.append(dict(name=f'{view}_{mode}', view=view, env='kloofendal_sun', oracle='temporal',
                           passed=not failed, failed_checks=failed, regions=stats,
                           summary=f'{len(pairs)} matched pairs, {metric} '
                                   f'{max(v[metric] for v in stats.values()):.2f}/255 (limit {limit:g})'))
    return checks, meta


def _native_wall_pixels(prefix, frame):
    rgb, _, meta = load_capture_pair(Path(f'{prefix}.frame-{frame}.ppm'))
    if (rgb.shape != (1080, 1920, 3) or (meta['framebufferWidth'], meta['framebufferHeight']) != (1920, 1080)
            or meta['backend'] != 'hardware'):
        raise ValueError(f'Unexpected bright-wall capture at frame {frame}')
    # Interior brick and mortar, excluding the lantern, door and arch throughout the strafe.
    luma = rgb[130:572, 269:845] @ np.asarray(LUMA_WEIGHTS, dtype=np.float32)
    median = Image.fromarray(np.rint(luma).astype(np.uint8)).filter(ImageFilter.MedianFilter(9))
    return luma, luma - np.asarray(median, dtype=np.float32), meta


def _bright_sponza_wall(directory, setup, camera_path, exe):
    """Single-pixel glints survive the patch averages in the matched-camera checks."""
    directory.mkdir(exist_ok=True)
    setup = deepcopy(setup)
    next(entry['light'] for entry in setup['rendering']['lights'] if entry['id'] == 3)['intensity'] = 100.
    setup['run'].update(windowWidth=1920, windowHeight=1080, renderWidth=1920, renderHeight=1080)
    setup_path = directory / 'wall.zenrender'
    write_json(setup_path, setup)
    prefix = directory / 'color'
    common = [f'--setup={setup_path}', '--warmup-frames=96', '--fixed-step', '--windowed', '--vsync=0',
              '--no-ui', '--async-compute=0', '--backend=hardware']
    held = run_zenapp([*common, '--frames=105', f'--capture={prefix}', '--capture-frames=1-4,102-105'],
                      directory / 'zenapp.log', exe=exe)
    pose = previous = None
    contrast = drift = 0.
    hot = 0
    for frame in (1, 2, 3, 4, 102, 103, 104, 105):
        luma, excess, meta = _native_wall_pixels(prefix, frame)
        if pose is not None and meta['projectionViewBits'] != pose:
            raise ValueError(f'Stationary camera moved at frame {frame}')
        pose = meta['projectionViewBits']
        contrast = max(contrast, float(excess.max()))
        hot = max(hot, int(np.count_nonzero(excess > 40.)))
        if previous is not None:
            drift = max(drift, float(np.abs(luma - previous).max()))
        previous = luma
    # Committed renderer at this pose peaks below 29 levels of local contrast. Check long-term
    # changes as well as adjacent frames so a stationary persistent dot cannot escape either test.
    failed = [name for name, value, limit in [('local_contrast', contrast, 40.), ('held_drift', drift, 8.)] if value > limit]
    check = dict(name='sponza_bright_wall_pixels', view='sponza_wall_flicker', env='kloofendal_sun',
                 oracle='temporal', passed=not failed, failed_checks=failed, peak_local_contrast_8bit=contrast,
                 peak_temporal_delta_8bit=drift, max_hot_pixels=hot,
                 summary=f'Light 3 at 100, local contrast {contrast:.1f}/255, held drift {drift:.1f}/255')
    prefix = directory / 'moving'
    moving = run_zenapp([*common, f'--camera-path={camera_path}', '--frames=59', f'--capture={prefix}',
                         '--capture-frames=13-35,37-59'], directory / 'moving.log', exe=exe)
    poses = set()
    peak_delta = peak_changed_contrast = 0.
    for a, b in MOVING_PAIRS:
        forward, excess_a, first = _native_wall_pixels(prefix, a)
        reverse, excess_b, last = _native_wall_pixels(prefix, b)
        projection = tuple(first['projectionViewBits'])
        if projection != tuple(last['projectionViewBits']) or projection in poses:
            raise ValueError(f'Expected a distinct matched camera pose at frames {a} and {b}')
        poses.add(projection)
        delta = np.abs(forward - reverse)
        peak_delta = max(peak_delta, float(delta.max()))
        # Apply the held-view dot contrast to pixels that also changed at the same camera pose.
        # A persistent bright mortar edge can have legitimate contrast in both observations.
        changed_contrast = np.maximum(excess_a, excess_b)[delta > 8.]
        peak_changed_contrast = max(peak_changed_contrast, float(changed_contrast.max(initial=0.)))
    failed = ['moving_bright_dots'] if peak_changed_contrast > 40. else []
    moving_check = dict(name='sponza_bright_wall_moving_pixels', view='sponza_wall_flicker', env='kloofendal_sun',
                        oracle='temporal', passed=not failed, failed_checks=failed, peak_temporal_delta_8bit=peak_delta,
                        peak_changed_contrast_8bit=peak_changed_contrast,
                        summary=f'Light 3 at 100, {len(poses)} matched poses, changing-dot contrast '
                                f'{peak_changed_contrast:.1f}/255, peak change {peak_delta:.1f}/255')
    return [check, moving_check], build_provenance(exe, setup_path, [held, moving], meta)


def _lantern_floor_shadow(directory, setup, exe):
    """The entrance lantern crossbar casts a continuous, roughly three-pixel shadow at 4K."""
    directory.mkdir(exist_ok=True)
    setup = deepcopy(setup)
    keys = [
        dict(frame=1, eye=[-.0131709306, -.17, -.1170244191], target=[.1468252064, -.155, -.1181362489]),
        dict(frame=7, eye=[-.0003659949, -.17, -.1174090403], target=[.1596339864, -.155, -.1173317008]),
    ]
    setup['camera'].update(eye=keys[0]['eye'], target=keys[0]['target'], sceneScale=1.3156621, verticalFovDegrees=70.)
    for entry in setup['rendering']['lights']:
        entry['light']['intensity'] = 3. if entry['id'] in (2, 3) else .1
    setup['run'].update(windowWidth=3840, windowHeight=2160, renderWidth=3840, renderHeight=2160)
    setup_path, path = directory / 'floor.zenrender', directory / 'camera.json'
    write_json(setup_path, setup)
    write_json(path, {'keys': keys})
    prefix = directory / 'color'
    command = run_zenapp([f'--setup={setup_path}', f'--camera-path={path}', '--frames=6', '--warmup-frames=32',
                          '--fixed-step', '--windowed', '--vsync=0', '--no-ui', '--async-compute=0', '--backend=hardware',
                          f'--capture={prefix}', '--capture-frames=4-6'], directory / 'zenapp.log', exe=exe)
    # Endpoints on the floor inside the crossbar's geometric shadow from light 3.
    # Reproject them at each pose, independently of the renderer's shadow image.
    line = np.linspace([.37404532, -.26108875, -.12269519, 1.], [.38005391, -.26108876, -.06452383, 1.], 241)
    coverage = []
    poses = set()
    for frame in (4, 5, 6):
        ppm = Path(f'{prefix}.frame-{frame}.ppm')
        meta = read_json(ppm.with_suffix('.ppm.json'))
        if (meta['width'], meta['height'], meta['framebufferWidth'], meta['framebufferHeight']) != (3840, 2160) * 2:
            raise ValueError('Lantern floor shadow requires a native 4K capture.')
        poses.add(tuple(meta['projectionViewBits']))
        matrix = np.asarray(meta['projectionViewBits'], dtype=np.uint32).view(np.float32).reshape(4, 4)
        clip = line @ matrix
        x, y = ((clip[:, :2] / clip[:, 3:] * .5 + .5) * [3840, 2160]).astype(int).T
        with Image.open(ppm) as image:
            gray = np.asarray(image.convert('L'))
        center = np.minimum.reduce([gray[y + offset, x] for offset in (-1, 0, 1)])
        shoulders = np.minimum(gray[y - 5, x], gray[y + 5, x])
        lit = shoulders > 140  # Ignore crossings of other lantern bars.
        if np.count_nonzero(lit) < 200:
            raise ValueError(f'Insufficient lit floor beside the crossbar at frame {frame}.')
        coverage.append(float(np.mean(center[lit] < .65 * shoulders[lit])))
    if len(poses) != 3:
        raise ValueError('Lantern floor check requires three distinct moving poses.')
    failed = ['interrupted_crossbar_shadow'] if min(coverage) < .99 else []
    check = dict(name='sponza_lantern_floor_shadow', view='sponza_wall_flicker', env='kloofendal_sun',
                 oracle='temporal', passed=not failed, failed_checks=failed, coverage_by_frame=coverage,
                 summary=f'4K moving camera, minimum crossbar shadow coverage {min(coverage):.1%}')
    provenance = build_provenance(exe, setup_path, [command], meta)
    provenance['cameraPathSHA256'] = file_sha256(path)
    return check, provenance


def run_wall_flicker(view, directory, scene_cache, exe):
    directory.mkdir(parents=True, exist_ok=True)
    eye, target = POSES[view]
    if view == 'sponza_wall_flicker':
        setup = _sponza_setup(scene_cache / 'PG06_DynamicTemporal', eye, target)
    else:
        setup = read_json(MATERIAL_PLAYGROUND_DIR / 'playground_overview.zenrender')
        source = MATERIAL_PLAYGROUND_DIR / 'material_playground.gltf'
        package = cook_gltf(source, scene_cache / 'PG03_MaterialPlayground/material_playground.zenasset')
        setup.update(sourcePath=str(source), packagePath=str(package), configurationDirectory=str(ZEN_ENGINE_ROOT / 'Data'))
        setup['rendering']['scenePath'] = str(source)
    setup['defaultEnvironment'] = str(KLOOFENDAL_HDR)
    setup['rendering']['environment']['texturePath'] = str(KLOOFENDAL_HDR)
    setup['rendering']['gi']['optimal'] = True
    setup['run'].update(windowWidth=960, windowHeight=540, renderWidth=960, renderHeight=540, fullscreen=False, followWindow=False)
    setup['camera'].update(eye=eye, target=target, verticalFovDegrees=60., aspect=16 / 9)
    setup_path, camera_path = directory / 'wall.zenrender', directory / 'camera.json'
    keys = []
    for f in range(1, 74):
        offset = np.array([.00032, 0., .00008]) * max(0, min(24, f - 12, 60 - f))
        keys.append(dict(frame=f, eye=(eye + offset).tolist(), target=(target + offset).tolist()))
    write_json(setup_path, setup)
    write_json(camera_path, {'keys': keys})
    prefix = directory / 'color'
    command = run_zenapp([f'--setup={setup_path}', f'--camera-path={camera_path}', '--frames=73', '--warmup-frames=96',
                          '--fixed-step', '--windowed', '--vsync=0', '--no-ui', '--async-compute=0', '--backend=hardware',
                          f'--capture={prefix}', '--capture-frames=1-35,37-59,61-73'], directory / 'zenapp.log', exe=exe)
    checks, meta = _measure(view, setup, prefix)
    provenance = build_provenance(exe, setup_path, [command], meta)
    provenance['cameraPathSHA256'] = file_sha256(camera_path)
    if view == 'sponza_wall_flicker':
        bright_checks, provenance['brightWall'] = _bright_sponza_wall(directory / 'bright', setup, camera_path, exe)
        checks.extend(bright_checks)
        floor, provenance['lanternFloor'] = _lantern_floor_shadow(directory / 'floor', setup, exe)
        checks.append(floor)
    return checks, provenance
