"""Matched-camera temporal regressions on the material wall, NewSponza and Bistro."""

import math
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
from Playgrounds.Generators.gltf_util import make_light_entry
from reference import _node_matrix, load_gltf_primitives


POSES = {
    'material_wall_flicker': ([.1555588, .11034477, .044813752], [.13748832, -.22697219, -1.0302336]),
    'sponza_wall_flicker': ([.38325104, -.19922775, -.102027416], [.836939, -.052182242, -1.3282051]),
}
PANELS = ['white_receiver_wall', 'pane_diffuse_trans', 'slab_closed_clear', 'slab_closed_beer', 'slab_non_unit_scale']
STATIC_PAIRS = [(f, f + 1) for f in (*range(1, 12), *range(61, 73))]
MOVING_PAIRS = [(f, 72 - f) for f in range(13, 36)]


def _external_scene(name, variable):
    location = ZEN_ENGINE_ROOT / 'Cache/SceneAssets' / name / 'source.json'
    source = os.environ.get(variable) or (read_json(location)['source'] if location.is_file() else '')
    if not source or not Path(source).is_file():
        raise FileNotFoundError(f'Install {name} or set {variable} to its original glTF.')
    return Path(source).resolve()


def _root_lights(scene, center, scale):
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
    return lights


def _sponza_setup(cache, eye, target):
    source = _external_scene('NewSponza_Main_glTF_003', 'ZENTEST_SPONZA_GLTF')
    scene = read_json(source)
    center = np.array([1.8778648, 8.813047, 2.4809227])
    scale = .027588582
    lights = _root_lights(scene, center, scale)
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
    # Rec. 709 coefficients have four decimal places. Subtract in those exact
    # units so a two-code RGB step stays exactly two at any starting brightness.
    luma_scale = 10_000
    weights = np.rint(LUMA_WEIGHTS * luma_scale).astype(np.int32)
    for f in frames:
        rgb, _, meta = load_capture_pair(Path(f'{prefix}.frame-{f}.ppm'))
        if rgb.shape != (540, 960, 3) or meta['backend'] != 'hardware':
            raise ValueError(f'Unexpected wall-flicker capture at frame {f}')
        luminance[f] = rgb @ weights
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

    # Adjacent frames can look steady while light on the same bricks drifts
    # over the history window. Reuse the holds bracketing the camera strafe.
    modes = [('static', STATIC_PAIRS), ('moving', MOVING_PAIRS)]
    if not material:
        modes.append(('drift', [(1, 12), (61, 73), (12, 73)]))
    checks = []
    for mode, pairs in modes:
        # Coherent patches on smooth panels are visible individually. For
        # longer brick-wall comparisons, measure the affected surface area.
        metric = 'p99_8bit' if not material and mode != 'static' else 'peak_patch_8bit'
        limit = (2. if material else 1.) if mode == 'static' else (3. if material else 2.)
        stats = {}
        for a, b in pairs:
            if poses[a] != poses[b]:
                raise ValueError(f'{view} frames {a} and {b} have different camera projections.')
            diff = np.abs(luminance[a] - luminance[b]) / luma_scale
            for name, mask in regions(poses[a]).items():
                patches = np.where(mask, diff, 0).reshape(90, 6, 160, 6).mean(axis=(1, 3))
                peak = float(patches.max())
                sampled = diff[mask]
                hot = np.count_nonzero(sampled >= 8.) / sampled.size
                entry = stats.setdefault(name, {'peak_patch_8bit': 0., 'p99_8bit': 0., 'hot_fraction': 0.})
                p99 = float(np.percentile(sampled, 99))
                if (p99 if metric == 'p99_8bit' else peak) >= entry[metric]:
                    entry['worst_pair'] = [a, b]
                entry['peak_patch_8bit'] = max(entry['peak_patch_8bit'], peak)
                entry['hot_fraction'] = max(entry['hot_fraction'], hot)
                entry['p99_8bit'] = max(entry['p99_8bit'], p99)
        failed = [name for name, v in stats.items() if v[metric] > limit or v['hot_fraction'] > .001]
        checks.append(dict(name=f'{view}_{mode}', view=view, env='kloofendal_sun', oracle='temporal',
                           passed=not failed, failed_checks=failed, regions=stats,
                           summary=f'{len(pairs)} matched pairs, {metric} '
                                   f'{max(v[metric] for v in stats.values()):.2f}/255 (limit {limit:g})'))
    return checks, meta


def _native_pixels(prefix, frame):
    rgb, _, meta = load_capture_pair(Path(f'{prefix}.frame-{frame}.ppm'))
    if (rgb.shape != (1080, 1920, 3) or (meta['framebufferWidth'], meta['framebufferHeight']) != (1920, 1080)
            or meta['backend'] != 'hardware'):
        raise ValueError(f'Unexpected native capture at frame {frame}')
    return rgb, meta


def run_bistro_strafe(directory, cache, exe):
    """Compare moving and settled reflections at identical views of the exterior windows."""
    directory.mkdir(exist_ok=True)
    source = _external_scene('BistroExterior', 'ZENTEST_BISTRO_EXTERIOR_GLTF')
    prepared = os.environ.get('ZENTEST_BISTRO_EXTERIOR_PACKAGE')
    package = Path(prepared).resolve() if prepared else cook_gltf(
        source, cache / 'bistro_exterior.zenasset', profile='desktop')
    if not package.is_file():
        raise FileNotFoundError(package)
    # Normalization and directional light from the original desktop import.
    center = [24.421856, 17.985239423341127, 4.272239303453155]
    scale = .005422450199724208
    sun = make_light_entry(1, light_type=0, position=[0., 0., 0.], direction=[0., -.8763663174, -.4816451783],
                           color=[.734, .5827655, .376542], intensity=4.5, inner_deg=0., outer_deg=45.)
    sun['origin'] = 0
    eye = np.array([-.16087355, -.082496464, -.08427512])
    target = np.array([-.047901094, -.09220026, -.009979005])
    setup = make_base_setup(gltf_path=source, package_path=package, norm_center=center, norm_scale=scale,
                            env_path=KLOOFENDAL_HDR, eye=eye.tolist(), target=target.tolist(), lights=[sun],
                            width=1920, height=1080, fov_degrees=70.)
    setup['processingProfile'] = 'desktop'
    setup['rendering']['gi']['optimal'] = True
    span = float(np.linalg.norm(target - eye))
    setup['camera'].update(sceneScale=span, nearPlane=.05 * scale, farPlane=1000 * scale)
    setup_path = write_json(directory / 'exterior.zenrender', setup)

    # Ten 60 Hz steps of Shift+A/D, holding each endpoint for 32 frames.
    right = np.cross(target - eye, [0., 1., 0.])
    offset = right / np.linalg.norm(right) * (.75 * span * 10 / 60)
    stops = [(1, 0), (96, 0), (106, -1), (138, -1), (148, 0), (158, 1), (190, 1), (200, 0), (232, 0)]
    path = write_json(directory / 'camera.json', {'keys': [
        dict(frame=f, eye=(eye + d * offset).tolist(), target=(target + d * offset).tolist()) for f, d in stops
    ]})
    prefix = directory / 'color'
    frames = [f for f, _ in stops[1:]]
    command = run_zenapp([f'--setup={setup_path}', f'--camera-path={path}', f'--frames={frames[-1]}',
                          '--warmup-frames=0', '--fixed-step', '--windowed', '--width=1920', '--height=1080',
                          '--vsync=0', '--no-ui', '--async-compute=0', '--backend=hardware', '--gi-preset=optimal',
                          '--taa=0', f'--capture={prefix}', '--capture-frames=' + ','.join(map(str, frames))],
                         directory / 'zenapp.log', exe=exe)
    poses, windows = {}, {}
    for f in frames:
        rgb, meta = _native_pixels(prefix, f)
        if ((meta['giWidth'], meta['giHeight']) != (1920, 1080) or not meta['reblur']
                or not meta['specularGI'] or meta['perPixelSamples'] != 1
                or meta['temporalAAResolved'] or meta['historyResetReason'] != 'none'):
            raise ValueError(f'Expected continuous 1080p one-sample REBLUR reflections without TAA at frame {f}.')
        poses[f] = tuple(meta['projectionViewBits'])
        # Both panes and their frames. Signed 8x8 means isolate coherent trails from grain.
        y = rgb[344:560, 488:1136].astype(np.float32) @ LUMA_WEIGHTS
        windows[f] = y.reshape(y.shape[0] // 8, 8, -1, 8).mean(axis=(1, 3))
    if len({poses[96], poses[106], poses[158]}) != 3 or poses[96] != poses[232]:
        raise ValueError('Bistro strafe did not visit both sides and return to center.')
    shifts = {}
    for moving, held in [(106, 138), (148, 96), (158, 190), (200, 232)]:
        if poses[moving] != poses[held]:
            raise ValueError(f'Bistro strafe pose mismatch at frames {moving} and {held}.')
        shifts[str(moving)] = float(np.abs(windows[moving] - windows[held]).max())
    peak = max(shifts.values())
    failed = ['window_trail'] if peak > 8. else []
    check = dict(name='bistro_exterior_strafe', view='bistro_exterior_strafe', env='kloofendal_sun',
                 oracle='temporal', passed=not failed, failed_checks=failed, patch_shift_8bit=shifts,
                 summary=f'Four matched window views, peak 8x8 shift {peak:.2f}/255 (limit 8)')
    provenance = build_provenance(exe, setup_path, [command], meta)
    provenance['cameraPathSHA256'] = file_sha256(path)
    return check, provenance


def run_bistro_turn(directory, cache, exe):
    """Measure newly revealed lighting on the first return frame, before history settles."""
    directory.mkdir(exist_ok=True)
    source = _external_scene('BistroInterior', 'ZENTEST_BISTRO_INTERIOR_GLTF')
    center = np.array([5.75026985, 3.86893737, -4.23562188])
    scale = .05151347005668151
    lights = _root_lights(read_json(source), center, scale)
    if len(lights) != 4 or any(entry['light']['type'] != 1 for entry in lights):
        raise ValueError('Expected the original Bistro Interior with four ceiling lights.')
    package = cook_gltf(source, cache / 'bistro_interior.zenasset', profile='desktop')
    eye = [-.14751625, -.12834539, .03743434]
    target = [1.0841439, -.17648153, -.4815554]
    setup = make_base_setup(gltf_path=source, package_path=package, norm_center=center.tolist(), norm_scale=scale,
                            env_path=KLOOFENDAL_HDR, eye=eye, target=target, lights=lights,
                            width=1920, height=1080, fov_degrees=70.)
    setup['processingProfile'] = 'desktop'
    setup['rendering']['gi']['optimal'] = True
    setup_path, path, prefix = directory / 'interior.zenrender', directory / 'camera.json', directory / 'color'
    write_json(setup_path, setup)
    keys = []
    x, y, z = np.subtract(target, eye)
    for frame, yaw in [(1, 0), (6, 0), (14, -55), (24, -55), (40, 55), (50, 55), (58, 0)]:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        keys.append(dict(frame=frame, eye=eye, target=np.add(eye, [c * x + s * z, y, c * z - s * x]).tolist()))
    write_json(path, {'keys': keys})
    command = run_zenapp([f'--setup={setup_path}', f'--camera-path={path}', '--frames=58', '--warmup-frames=128',
                          '--fixed-step', '--windowed', '--vsync=0', '--no-ui', '--async-compute=0', '--backend=hardware',
                          '--gi-denoiser=reblur', '--taa=0', f'--capture={prefix}', '--capture-frames=6,24,50,58'],
                         directory / 'zenapp.log', exe=exe)
    before, first = _native_pixels(prefix, 6)
    _, left = _native_pixels(prefix, 24)
    _, right = _native_pixels(prefix, 50)
    after, last = _native_pixels(prefix, 58)
    poses = {tuple(m['projectionViewBits']) for m in (first, left, right)}
    if len(poses) != 3 or first['projectionViewBits'] != last['projectionViewBits']:
        raise ValueError('Bistro sweep did not turn both ways and return to the held pose.')
    if not all(m['reblur'] and m['perPixelSamples'] == 1 and not m['temporalAAResolved']
               and m['historyResetReason'] == 'none' for m in (first, left, right, last)):
        raise ValueError('Bistro sweep requires continuous one-sample REBLUR history with TAA off.')
    delta = (after.astype(np.float32) - before) @ np.asarray(LUMA_WEIGHTS, dtype=np.float32)
    # Count isolated flashes over the whole image and coherent shifts in 16x16 patches.
    # Signed patch means cancel uncorrelated grain. Include the partial bottom row.
    fraction = float(np.mean(np.abs(delta) > 20))
    rows = np.add.reduceat(delta, np.arange(0, 1080, 16), axis=0)
    rows[:-1] /= 16
    rows[-1] /= 8
    peak = float(np.abs(rows.reshape(len(rows), -1, 16).mean(axis=2)).max())
    failed = [name for name, value, limit in [('flash_fraction', fraction, .001), ('patch_shift', peak, 16.)]
              if value > limit]
    check = dict(name='bistro_interior_turn', view='bistro_interior_turn', env='kloofendal_sun',
                 oracle='temporal', passed=not failed, failed_checks=failed,
                 flash_fraction=fraction, patch_shift_8bit=peak,
                 summary=f'110° return, {fraction:.3%} above 20/255 (limit 0.1%), patch {peak:.1f}/255 (limit 16)')
    provenance = build_provenance(exe, setup_path, [command], last)
    provenance['cameraPathSHA256'] = file_sha256(path)
    return check, provenance


def _native_wall_pixels(prefix, frame):
    rgb, meta = _native_pixels(prefix, frame)
    # Interior brick and mortar, excluding the lantern, door and arch throughout the strafe.
    luma = rgb[130:572, 269:845] @ np.asarray(LUMA_WEIGHTS, dtype=np.float32)
    median = Image.fromarray(np.rint(luma).astype(np.uint8)).filter(ImageFilter.MedianFilter(9))
    return luma, luma - np.asarray(median, dtype=np.float32), meta


def _strafe_path(eye, target, step, start, end, frames):
    keys = []
    for frame in range(1, frames + 1):
        offset = np.asarray(step) * max(0, min(frame - start, end - frame))
        keys.append(dict(frame=frame, eye=(eye + offset).tolist(), target=(target + offset).tolist()))
    return {'keys': keys}


def _interior_history(directory, setup, exe):
    """Sparse reflection support on the pillars and one-sided bounce history beside the arch."""
    directory.mkdir(exist_ok=True)
    setup = deepcopy(setup)
    eye, target = [.245, -.215, -.075], [-.3, -.135, -.065]
    setup['camera'].update(eye=eye, target=target, verticalFovDegrees=70.)
    setup['rendering']['gi']['cone'].update(reblur=True, reblurHistoryFrames=32)
    setup['run'].update(windowWidth=1920, windowHeight=1080, renderWidth=1920, renderHeight=1080)
    setup_path, path, prefix = directory / 'hall.zenrender', directory / 'camera.json', directory / 'color'
    write_json(setup_path, setup)
    write_json(path, _strafe_path(eye, target, [0., 0., .00028], 150, 198, 198))
    command = run_zenapp([f'--setup={setup_path}', f'--camera-path={path}', '--frames=198', '--warmup-frames=128',
                          '--fixed-step', '--windowed', '--vsync=0', '--no-ui', '--async-compute=0', '--backend=hardware',
                          f'--capture={prefix}', '--capture-frames=127-150,174,198'], directory / 'zenapp.log', exe=exe)
    weights = np.asarray(LUMA_WEIGHTS, dtype=np.float32)
    pose = previous = None
    drift = 0.
    for frame in range(127, 151):
        rgb, meta = _native_pixels(prefix, frame)
        if previous is not None and meta['projectionViewBits'] != pose:
            raise ValueError(f'Interior camera moved during the hold at frame {frame}')
        pose = meta['projectionViewBits']
        # Two small receivers intermittently lost their reflection after a window of missed probes.
        luma = np.stack([rgb[556:588, 1045:1077], rgb[476:508, 1084:1116]]) @ weights
        if previous is not None:
            drift = max(drift, float(np.abs(luma - previous).max()))
        previous = luma
    arch = rgb[252:288, 780:828] @ weights
    _, midpoint = _native_pixels(prefix, 174)
    returned, meta = _native_pixels(prefix, 198)
    if midpoint['projectionViewBits'] == pose or meta['projectionViewBits'] != pose:
        raise ValueError('Interior strafe did not leave and return to the held camera pose.')
    change = float(np.abs(arch - returned[252:288, 780:828] @ weights).max())
    # Use the bright-wall drift limit. The moving check catches dark silhouette pixels
    # jumping by more than half the display range when the camera returns.
    failed = [name for name, value, limit in [('held_drift', drift, 8.), ('arch_flash', change, 255. / 2)] if value > limit]
    check = dict(name='sponza_interior_history', view='sponza_wall_flicker', env='kloofendal_sun',
                 oracle='temporal', passed=not failed, failed_checks=failed, held_drift_8bit=drift,
                 arch_flash_8bit=change, summary=f'Held drift {drift:.1f}/255, arch on return {change:.1f}/255')
    provenance = build_provenance(exe, setup_path, [command], meta)
    provenance['cameraPathSHA256'] = file_sha256(path)
    return check, provenance


def _lantern_motion(directory, setup, exe, motion):
    """Revisit identical views of thin receivers under the lantern from opposite directions."""
    directory.mkdir(exist_ok=True)
    setup = deepcopy(setup)
    history_frames = 32
    approach = range(167, 172)
    if motion == 'turn':
        eye = [.217, -.177, -.116]
        keys = []
        for frame in range(1, 199):
            step = max(0, min(frame - 150, 198 - frame)) - 12
            yaw, pitch = math.radians(8 + 1.25 * step), math.radians(8 + 2 * step)
            direction = [math.cos(yaw) * math.cos(pitch), math.sin(pitch), math.sin(yaw) * math.cos(pitch)]
            keys.append(dict(frame=frame, eye=eye, target=[x + d for x, d in zip(eye, direction)]))
        # The first frame back can pass while the metal rim stays dark for an entire history window.
        keys.append(dict(keys[-1], frame=198 + history_frames))
        camera_path = {'keys': keys}
        # Compare the held rough reflection with the first observation on return, then
        # check a near-perpendicular door edge and a silhouette with bright probe history.
        regions = {'doorway': (approach, np.s_[856:1040, 760:975], 255. / 3),
                   'bevel': (approach, np.s_[1024:1072, 320:380], 64.),
                   # Subpixel motion crosses a second surface at the ceiling trim and window frame.
                   # At normal GI intensity these contacts flashed by 35–38 levels on the return.
                   'window_contact': ((150,), np.s_[9:22, 1143:1156], 32.),
                   'trim_contact': ((152,), np.s_[231:244, 761:774], 32.),
                   'rough_reflection': ((150,), np.s_[223:239, 1165:1181], 64.),
                   'door_edge': ((156,), np.s_[606:622, 1043:1059], 64.),
                   'silhouette': ((159,), np.s_[500:516, 1000:1016], 64.),
                   # A weak current observation inherited bright or dark history on just one visit.
                   'partial_history': ((165,), np.s_[601:614, 872:884], 64.),
                   'direct_cone': ((150,), np.s_[756:770, 1684:1696], 64.),
                   'bright_history': ((167,), np.s_[653:669, 836:852], 64.),
                   'weak_directional_support': ((162,), np.s_[574:589, 943:961], 64.),
                   'dark_history': ((162,), np.s_[589:599, 954:964], 64.)}
    elif motion == 'walk':
        camera_path = _strafe_path([.245, -.185, -.1304], [.38, -.156, -.1094], [0., 0., .0012], 150, 198, 198)
        # The grille changes probe coverage during translation. A single supported tap
        # can disappear on the return, which a patch average would miss.
        regions = {'grille': (approach, np.s_[555:617, 875:942], 64.),
                   'grazing_reflection': ((150,), np.s_[561:577, 1050:1062], 64.),
                   'diffuse_bounce': ((169,), np.s_[536:572, 840:872], 64.),
                   'cold_probe': ((156,), np.s_[311:323, 1909:1920], 64.),
                   'lantern_rim': ((150,), np.s_[579:591, 1041:1053], 64.),
                   'grazing_history': ((153,), np.s_[582:598, 1019:1035], 64.)}
    else:
        raise ValueError(f'Unknown lantern motion {motion}')
    start = camera_path['keys'][0]
    setup['camera'].update(eye=start['eye'], target=start['target'], verticalFovDegrees=70.)
    setup['rendering']['gi']['cone'].update(reblur=True, reblurHistoryFrames=history_frames)
    setup_path, path, prefix = directory / f'{motion}.zenrender', directory / 'camera.json', directory / 'color'
    write_json(setup_path, setup)
    write_json(path, camera_path)
    frames = sorted({f for pairs, _, _ in regions.values() for f in pairs})
    captures = sorted([*frames, 174, *(348 - f for f in frames)])
    if motion == 'turn':
        captures.append(camera_path['keys'][-1]['frame'])
    frame_list = ','.join(map(str, captures))
    command = run_zenapp([f'--setup={setup_path}', f'--camera-path={path}', f'--frames={captures[-1]}', '--warmup-frames=128',
                          '--fixed-step', '--windowed', '--vsync=0', '--no-ui', '--async-compute=0', '--backend=hardware',
                          f'--capture={prefix}', f'--capture-frames={frame_list}'], directory / 'zenapp.log', exe=exe)
    _, apex = _native_pixels(prefix, 174)
    poses = {tuple(apex['projectionViewBits'])}
    peaks = dict.fromkeys(regions, 0.)
    weights = np.asarray(LUMA_WEIGHTS, dtype=np.float32)
    for frame in frames:
        outbound, first = _native_pixels(prefix, frame)
        inbound, last = _native_pixels(prefix, 348 - frame)
        pose = tuple(first['projectionViewBits'])
        if pose != tuple(last['projectionViewBits']) or pose in poses:
            raise ValueError(f'Invalid matched {motion} at frame {frame}')
        poses.add(pose)
        if motion == 'turn' and frame == 150:
            held, meta = _native_pixels(prefix, captures[-1])
            if tuple(meta['projectionViewBits']) != pose:
                raise ValueError('Lantern rim recovery requires the original camera pose.')
            rim = np.s_[167:180, 1163:1176]
            peaks['rim_recovery'] = float(np.abs(outbound[rim] @ weights - held[rim] @ weights).max())
        for name, (pairs, patch, _) in regions.items():
            if frame not in pairs:
                continue
            delta = outbound[patch] @ weights - inbound[patch] @ weights
            peaks[name] = max(peaks[name], float(np.abs(delta).max()))
    failed = [f'{name}_flash' for name, (_, _, limit) in regions.items() if peaks[name] > limit]
    if motion == 'turn' and peaks['rim_recovery'] > 32.:
        failed.append('rim_recovery')
    summary = ', '.join(f'{name} {peak:.1f}/255' for name, peak in peaks.items())
    check = dict(name=f'sponza_lantern_{motion}', view='sponza_wall_flicker', env='kloofendal_sun',
                 oracle='temporal', passed=not failed, failed_checks=failed, peak_delta_8bit=max(peaks.values()),
                 region_peaks_8bit=peaks, summary=f'Lantern {motion}, peak change over {len(frames)} pairs, {summary}')
    provenance = build_provenance(exe, setup_path, [command], apex)
    provenance['cameraPathSHA256'] = file_sha256(path)
    return check, provenance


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
    provenance = build_provenance(exe, setup_path, [held, moving], meta)
    checks = [check, moving_check]
    for motion in ('turn', 'walk'):
        result, provenance[motion] = _lantern_motion(directory / motion, setup, exe, motion)
        checks.append(result)
    return checks, provenance


def _lantern_bounce(directory, setup, exe):
    """Slow shimmer on indirectly lit surfaces around the entrance lantern."""
    directory.mkdir(exist_ok=True)
    setup = deepcopy(setup)
    setup['camera'].update(eye=[.265, -.146, -.072], target=[.379, -.242, -.097], verticalFovDegrees=70.)
    rendering = setup['rendering']
    # Match the editor's candela control in the normalized scene.
    lamp = next(entry['light'] for entry in rendering['lights'] if entry['id'] == 3)
    lamp['intensity'] = 150. * rendering['normalizationScale'] ** 2
    setup['run'].update(windowWidth=1920, windowHeight=1080, renderWidth=1920, renderHeight=1080)
    path, prefix = directory / 'lantern.zenrender', directory / 'color'
    write_json(path, setup)
    # Adjacent frames alone miss drift over the denoiser's history window.
    frames = (1, 2, 31, 32, 71, 72, 120, 121, 129, 130)
    command = run_zenapp([f'--setup={path}', f'--frames={frames[-1]}', '--warmup-frames=96', '--fixed-step',
                          '--windowed', '--vsync=0', '--no-ui', '--async-compute=0', '--backend=hardware',
                          f'--capture={prefix}', '--capture-frames=' + ','.join(map(str, frames))],
                         directory / 'zenapp.log', exe=exe)
    regions = {'left_wall': np.s_[270:450, 426:672], 'right_wall': np.s_[350:490, 1320:1420],
               'floor': np.s_[400:512, 780:880]}
    weights = np.asarray(LUMA_WEIGHTS, dtype=np.float32)
    samples = {name: [] for name in regions}
    pose = None
    for frame in frames:
        rgb, meta = _native_pixels(prefix, frame)
        if pose is not None and pose != meta['projectionViewBits']:
            raise ValueError(f'Lantern camera moved at frame {frame}')
        pose = meta['projectionViewBits']
        for name, patch in regions.items():
            samples[name].append(rgb[patch] @ weights)
    drift = {name: float(np.percentile(np.ptp(values, axis=0), 99)) for name, values in samples.items()}
    failed = [name for name, value in drift.items() if value > 8.]
    # The floor above the crossbar receives almost no direct light. Dropping
    # rare bright paths can suppress the drift by turning this patch black.
    floor = float(np.mean(samples['floor']))
    if floor < 15.:
        failed.append('lost_floor_bounce')
    check = dict(name='sponza_lantern_bounce', view='sponza_wall_flicker', env='kloofendal_sun',
                 oracle='temporal', passed=not failed, failed_checks=failed, p99_range_8bit=drift,
                 floor_mean_8bit=floor, summary=f'150 cd, worst p99 range {max(drift.values()):.1f}/255, '
                                               f'shadowed floor mean {floor:.1f}/255')
    return check, build_provenance(exe, path, [command], meta)


def _sponza_floor_return(directory, setup, exe):
    """A dominant lamp must not leave bright patches on newly exposed floor tiles."""
    directory.mkdir(exist_ok=True)
    setup = deepcopy(setup)
    eye = np.array([.2826811, -.21805711, -.13176888])
    target = np.array([-.4934978, -.37158924, -.9418961])
    delta = target - eye
    setup['camera'].update(eye=eye.tolist(), target=target.tolist(), sceneScale=float(np.linalg.norm(delta)),
                           verticalFovDegrees=70., aspect=16 / 9)
    setup['run'].update(windowWidth=1920, windowHeight=1080, renderWidth=1920, renderHeight=1080)
    rendering = setup['rendering']
    lamp = next(entry['light'] for entry in rendering['lights'] if entry['id'] == 3)
    lamp['intensity'] = 63. * rendering['normalizationScale'] ** 2

    # Sweep both ways at 15 degrees per frame, then cut away and back.
    # End with independent holds at the two poses just before each return.
    keys = []
    for frame in range(1, 361):
        if frame <= 240:
            steps = max(0, min(12, frame - 96, 144 - frame)) - max(0, min(12, frame - 168, 216 - frame))
        elif frame <= 296:
            steps = 12 if frame <= 264 else 0
        else:
            steps = 1 if frame <= 328 else -1
        angle = np.pi * steps / 12
        c, s = np.cos(angle), np.sin(angle)
        x, y, z = delta
        look = eye + [c * x + s * z, y, -s * x + c * z] if steps else target
        keys.append(dict(frame=frame, eye=eye.tolist(), target=look.tolist()))
    setup_path, path, prefix = directory / 'return.zenrender', directory / 'camera.json', directory / 'color'
    write_json(setup_path, setup)
    write_json(path, {'keys': keys})
    pairs = [(143, 328), (215, 360), (265, 96), (266, 96)]
    frames = sorted({264, *(f for pair in pairs for f in pair)})
    command = run_zenapp([f'--setup={setup_path}', f'--camera-path={path}', '--frames=360', '--warmup-frames=0',
                          '--fixed-step', '--windowed', '--width=1920', '--height=1080', '--vsync=0', '--no-ui',
                          '--async-compute=0', '--backend=hardware', '--gi-preset=optimal', f'--capture={prefix}',
                          '--capture-frames=' + ','.join(map(str, frames))], directory / 'zenapp.log', exe=exe)
    luminance, poses = {}, {}
    for frame in frames:
        rgb, meta = _native_pixels(prefix, frame)
        if ((meta['giWidth'], meta['giHeight']) != (1920, 1080) or meta['perPixelSamples'] != 1
                or not meta['reblur'] or not meta['perPixelReSTIR'] or meta['temporalAAResolved']):
            raise ValueError('Unexpected Sponza floor return sampling configuration.')
        poses[frame] = tuple(meta['projectionViewBits'])
        luminance[frame] = rgb[600:] @ np.asarray(LUMA_WEIGHTS, dtype=np.float32)
    if len(set(poses.values())) != 4 or any(poses[a] != poses[b] for a, b in pairs):
        raise ValueError('Sponza floor return needs distinct turns and matching held poses.')

    # Measure coherent brightening over the ground, allowing isolated one-sample noise.
    peaks = {}
    for frame, held in pairs:
        diff = luminance[frame] - luminance[held]
        peaks[frame] = float(diff.reshape(24, 20, 96, 20).mean(axis=(1, 3)).max())
    peak = max(peaks.values())
    failed = ['floor_flash'] if peak > 8. else []
    check = dict(name='sponza_floor_return', view='sponza_wall_flicker', env='kloofendal_sun', oracle='temporal',
                 passed=not failed, failed_checks=failed, peak_patch_8bit=peak, frame_peaks_8bit=peaks,
                 summary=f'63 cd, peak 20x20 floor brightening {peak:.2f}/255 (limit 8)')
    provenance = build_provenance(exe, setup_path, [command], meta)
    provenance['cameraPathSHA256'] = file_sha256(path)
    return check, provenance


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
    write_json(setup_path, setup)
    write_json(camera_path, _strafe_path(eye, target, [.00032, 0., .00008], 12, 60, 73))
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
        bounce, provenance['lanternBounce'] = _lantern_bounce(directory / 'bounce', setup, exe)
        checks.append(bounce)
        ground, provenance['floorReturn'] = _sponza_floor_return(directory / 'return', setup, exe)
        checks.append(ground)
        floor, provenance['lanternFloor'] = _lantern_floor_shadow(directory / 'floor', setup, exe)
        checks.append(floor)
        interior, provenance['interiorHistory'] = _interior_history(directory / 'interior', setup, exe)
        checks.append(interior)
    return checks, provenance
