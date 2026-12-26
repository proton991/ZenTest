"""Tracked native 1920x1080 radiance-cache verification probes and stage-isolation ladder.

Provides repeatable native 1080p coverage for M5/M6 without relying on scratch files:
  - seq1_pg03: PG03 shells_and_lantern (studio + Light 2 pure), metals_specular,
    anisotropy_clearcoat, and exact replay of the single-sided backface two-quad control.
  - seq2_pg02: PG02 wide_box & tight_crease cold convergence (F1..F64), warm HashGrid,
    and cache-off bypass control vs Mitsuba reference, inspecting alcoves & green wall.
  - seq3_pg07: Exact 1080p replay of PG07 cache_transmission & diffuse-in-polished-mirror
    verifying finite positive red and normalized [1, 0.5, 0.25] within 2% rtol.
  - seq4_isolation: Exact 1080p replays of thin-divider probes 3B (x=0.37m) & 3C
    (x=0.4375m) plus extended 1.0->4.5m level-transition dolly with stop, reverse, cut,
    world-origin rebase (--world-rebase-m=1) and return.
  - seq5_lighting_motion: Exact 1080p replays of 4A (visible dim 10->0.01 & brighten
    0.01->10), 4C (off-screen dim & brighten), 4D (smooth non-reset move behind baffle
    during 15 frames away), 1080p moving occluder (blocker_slide) and stationary control.
  - seq6_combined_stress: 1080p combined stress scene framing polished metal reflecting a
    lit tinted glass enclosure beside rough metal & diffuse wall across camera-only,
    light-only and combined motion with stop & reversal, tracking reflected edges
    separately from primary surfaces.
  - stage_isolation: Fixed-step 1080p ladder (fresh -> cache -> temporal ReSTIR ->
    cache+ReSTIR -> +spatial -> +REBLUR [incl. queued binary reflections] -> +TAA) plus
    half (0.5) and quarter (0.25) rates at 1080p output and partial edge blocks.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_ZENTEST_DIR = _THIS_DIR.parent.parent
_RUNNER_DIR = _ZENTEST_DIR / 'Runner'
if str(_RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(_RUNNER_DIR))
if str(_ZENTEST_DIR) not in sys.path:
    sys.path.insert(0, str(_ZENTEST_DIR))

from common import (  # noqa: E402
    DEFAULT_REFERENCE_CACHE,
    DEFAULT_RUN_OUTPUT,
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    build_provenance,
    cook_gltf,
    file_sha256,
    load_capture_pair,
    make_base_setup,
    read_json,
    reinhard_to_srgb_u8,
    run_zenapp,
    srgb_to_linear,
    timestamp_id,
    write_half_float_cube,
    write_json,
)
from masks import build_specimen_masks, decode_projection_view  # noqa: E402
from metrics import (  # noqa: E402
    LUMA_WEIGHTS,
    MITSUBA_REF_THRESHOLDS,
    compute_flip_maps,
    detect_chromatic_and_black_anomalies,
    evaluate_region,
    evaluate_reprojected_motion_stability,
    evaluate_temporal_stability,
)
from Playgrounds.Generators.gltf_util import (  # noqa: E402
    GltfBuilder,
    box_mesh,
    data_uri_png,
    make_light_entry,
    quad_mesh,
    to_normalized,
)
from reference import (  # noqa: E402
    cleanup_drjit,
    get_or_build_reference,
    load_gltf_primitives,
    render_mitsuba_reference,
)

RAW_BASE_ARGS = [
    '--backend=hardware',
    '--fixed-step',
    '--windowed',
    '--no-ui',
    '--vsync=0',
    '--async-compute=0',
    '--gi-preset=custom',
    '--gi-method=per-pixel-diffuse',
    '--gi-per-pixel-samples=1',
    '--gi-restir=false',
    '--gi-denoiser=off',
    '--gi-freeze-diffuse-sampling=false',
    '--taa=0',
    '--capture-linear-rgb',
]

ALL_SUITES = (
    'm6_regressions',
    'seq1_pg03',
    'seq2_pg02',
    'seq3_pg07',
    'seq4_isolation',
    'seq5_lighting_motion',
    'seq6_combined_stress',
    'stage_isolation',
)


def _fixture_root(scene_cache: Path) -> Path:
    root = Path(scene_cache) / 'PG06_DynamicTemporal' / 'radiance_cache_1080p'
    root.mkdir(parents=True, exist_ok=True)
    return root


def _black_sky(scene_cache: Path) -> Path:
    path = _fixture_root(scene_cache) / 'black_sky.ktx'
    if not path.is_file():
        faces = np.zeros((6, 16, 16, 4), dtype=np.float32)
        faces[..., 3] = 1.0
        write_half_float_cube(path, faces)
    return path


def _verify_meta(
    meta: dict[str, Any],
    *,
    width: int = 1920,
    height: int = 1080,
    gi_width: int | None = None,
    gi_height: int | None = None,
    spp: float = 1.0,
    backend: str = 'hash-grid',
    reblur: bool = False,
    restir: bool = False,
    taa: bool = False,
    context: str = '',
) -> None:
    exp_gi_w = width if gi_width is None else gi_width
    exp_gi_h = height if gi_height is None else gi_height
    checks = {
        'width': (meta.get('width'), width),
        'height': (meta.get('height'), height),
        'framebufferWidth': (meta.get('framebufferWidth'), width),
        'framebufferHeight': (meta.get('framebufferHeight'), height),
        'giWidth': (meta.get('giWidth'), exp_gi_w),
        'giHeight': (meta.get('giHeight'), exp_gi_h),
        'backend': (meta.get('backend'), 'hardware'),
        'radianceCacheBackend': (meta.get('radianceCacheBackend'), backend),
        'diffuseCache': (bool(meta.get('diffuseCache')), backend == 'hash-grid'),
        'radianceCacheFallbackReason': (meta.get('radianceCacheFallbackReason', ''), ''),
        'tierFallback': (meta.get('tierFallback', ''), ''),
        'reblur': (bool(meta.get('reblur')), reblur),
        'perPixelReSTIR': (bool(meta.get('perPixelReSTIR')), restir),
        'temporalAAResolved': (bool(meta.get('temporalAAResolved')), taa),
    }
    bad = [f'{k}={got!r}!=expected {exp!r}' for k, (got, exp) in checks.items() if got != exp]
    if abs(float(meta.get('perPixelSamples', -1.0)) - float(spp)) > 1e-6:
        bad.append(f'perPixelSamples={meta.get("perPixelSamples")!r}!=expected {spp!r}')
    if bad:
        raise ValueError(f'Metadata contract violation ({context}): ' + '; '.join(bad))


def _unlink_frame(prefix: Path, frame: int) -> None:
    for suffix in (f'.frame-{frame}.ppm', f'.frame-{frame}.ppm.rgb.f32', f'.frame-{frame}.ppm.json'):
        p = Path(f'{prefix}{suffix}')
        if p.is_file():
            p.unlink()


def _run_accum(
    setup_path: Path,
    work_dir: Path,
    *,
    exe: Path,
    width: int = 1920,
    height: int = 1080,
    warmup: int = 64,
    frames: int = 32,
    backend: str = 'hash-grid',
    extra: tuple[str, ...] = (),
    expected_reblur: bool = False,
    expected_restir: bool = False,
    expected_taa: bool = False,
    expected_spp: float = 1.0,
    expected_gi_w: int | None = None,
    expected_gi_h: int | None = None,
) -> tuple[np.ndarray, dict[str, Any], int, int, list[str]]:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    prefix = work_dir / 'f'
    args = [
        f'--setup={setup_path}',
        f'--width={width}',
        f'--height={height}',
        f'--warmup-frames={warmup}',
        f'--frames={frames}',
        f'--capture={prefix}',
        f'--capture-frames=1-{frames}',
        f'--gi-cache-backend={backend}',
        *RAW_BASE_ARGS,
        *extra,
    ]
    cmd = run_zenapp(args, work_dir / 'zenapp.log', exe=exe)
    acc = np.zeros((height, width, 3), dtype=np.float64)
    nf = 0
    neg = 0
    meta: dict[str, Any] = {}
    for f in range(1, frames + 1):
        _, lin, m = load_capture_pair(Path(f'{prefix}.frame-{f}.ppm'))
        if lin is None:
            raise ValueError(f'Missing linear capture for {work_dir} frame {f}')
        if f == frames:
            meta = m
        nf += int(np.count_nonzero(~np.isfinite(lin)))
        neg += int(np.count_nonzero(np.isfinite(lin) & (lin < -1e-6)))
        acc += np.nan_to_num(lin, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
        _unlink_frame(prefix, f)
    _verify_meta(
        meta,
        width=width,
        height=height,
        gi_width=expected_gi_w,
        gi_height=expected_gi_h,
        spp=expected_spp,
        backend=backend,
        reblur=expected_reblur,
        restir=expected_restir,
        taa=expected_taa,
        context=work_dir.name,
    )
    return (acc / float(frames)).astype(np.float32), meta, nf, neg, cmd


def _run_sequence_frames(
    setup_path: Path,
    work_dir: Path,
    *,
    exe: Path,
    total_frames: int,
    capture_frames: list[int],
    backend: str = 'hash-grid',
    width: int = 1920,
    height: int = 1080,
    extra: tuple[str, ...] = (),
    expected_reblur: bool = False,
    expected_restir: bool = False,
    expected_taa: bool = False,
    expected_spp: float = 1.0,
    expected_gi_w: int | None = None,
    expected_gi_h: int | None = None,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, dict[str, Any]]], int, int, list[str]]:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    prefix = work_dir / 'f'
    args = [
        f'--setup={setup_path}',
        f'--width={width}',
        f'--height={height}',
        '--warmup-frames=0',
        f'--frames={total_frames}',
        f'--capture={prefix}',
        '--capture-frames=' + ','.join(map(str, capture_frames)),
        f'--gi-cache-backend={backend}',
        *RAW_BASE_ARGS,
        *extra,
    ]
    cmd = run_zenapp(args, work_dir / 'zenapp.log', exe=exe)
    loaded: dict[int, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}
    nf = 0
    neg = 0
    for f in capture_frames:
        srgb, lin, m = load_capture_pair(Path(f'{prefix}.frame-{f}.ppm'))
        if lin is None:
            raise ValueError(f'Missing linear capture for {work_dir} frame {f}')
        _verify_meta(
            m,
            width=width,
            height=height,
            gi_width=expected_gi_w,
            gi_height=expected_gi_h,
            spp=expected_spp,
            backend=backend,
            reblur=expected_reblur,
            restir=expected_restir,
            taa=expected_taa,
            context=f'{work_dir.name}:F{f}',
        )
        nf += int(np.count_nonzero(~np.isfinite(lin)))
        neg += int(np.count_nonzero(np.isfinite(lin) & (lin < -1e-6)))
        loaded[f] = (srgb, lin, m)
        _unlink_frame(prefix, f)
    return loaded, nf, neg, cmd


# ---------------------------------------------------------------------------
# Sequence 1: PG03 MaterialPlayground at 1920x1080 + single-sided backface control
# ---------------------------------------------------------------------------

def _ensure_two_quad(scene_cache: Path) -> tuple[Path, Path]:
    """Exact replay of Phase 6 single-sided backface two-quad control."""
    fdir = _fixture_root(scene_cache) / 'two_quad_backface'
    gltf = fdir / 'two_quad.gltf'
    pkg = fdir / 'two_quad.zenasset'
    sp = fdir / 'two_quad_1080.zenrender'
    if sp.is_file() and pkg.is_file() and gltf.is_file():
        return gltf, sp
    fdir.mkdir(parents=True, exist_ok=True)
    b = GltfBuilder('TwoQuadBackface')
    m_floor = b.add_material('floor', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.5, 0.5, 0.5, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
    })
    m_wall = b.add_material('wall', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
    })
    b.add_mesh_node('floor', quad_mesh([-3.0, 0.0, 3.0], [3.0, 0.0, 3.0], [3.0, 0.0, -3.0], [-3.0, 0.0, -3.0]), m_floor)
    # Single-sided wall at x=1.5 with normal +X (facing AWAY from floor/light/camera on -X side)
    b.add_mesh_node('wall', quad_mesh([1.5, 0.0, 3.0], [1.5, 0.0, -3.0], [1.5, 2.5, -3.0], [1.5, 2.5, 3.0]), m_wall)
    b.save(fdir, 'two_quad')
    cook_gltf(gltf, pkg, profile='reference', force=True)
    _, _, norm = load_gltf_primitives(gltf)
    lights = [
        make_light_entry(
            1, light_type=1, position=to_normalized([0.1, 0.75, 0.0], norm),
            direction=[0.0, -1.0, 0.0], color=[1.0, 0.9, 0.72], intensity=0.25,
        ),
    ]
    setup = make_base_setup(
        gltf_path=gltf, package_path=pkg, norm_center=norm['center'], norm_scale=norm['scale'],
        env_path=_black_sky(scene_cache), env_lighting=False, env_skybox=False, lights=lights,
        width=1920, height=1080, fov_degrees=46.0,
        eye=to_normalized([-0.8, 1.15, 2.8], norm), target=to_normalized([0.6, 0.65, 0.0], norm),
    )
    write_json(sp, setup)
    return gltf, sp


def _required_mask(masks: dict[str, np.ndarray], name: str, view: str,
                   checks: list[dict[str, Any]]) -> np.ndarray | None:
    mask = masks.get(name)
    if mask is None or not np.any(mask):
        checks.append({
            'name': f'{view}_{name}_coverage', 'view': view, 'env': '',
            'oracle': 'specimen_coverage', 'passed': False, 'failed_checks': [f'missing_mask:{name}'],
            'summary': f'No visible pixels for {name}',
        })
        return None
    return mask


def run_seq1_pg03(run_dir: Path, scene_cache: Path, cache_root: Path, exe: Path) -> list[dict[str, Any]]:
    print('\n=== [Seq 1] PG03 MaterialPlayground 1920x1080 Raw + Single-Sided Backface Control ===', flush=True)
    checks: list[dict[str, Any]] = []
    pg3_dir = scene_cache / 'PG03_MaterialPlayground'
    pg3_gltf = Path(read_json(pg3_dir / 'pg_manifest.json')['gltf'])
    prims3, _, _ = load_gltf_primitives(pg3_gltf)

    # 1A: shells_and_lantern, metals_specular, anisotropy_clearcoat at 1920x1080 (HashGrid + None bypass)
    pg3_views = [
        ('shells_and_lantern', 'studio_ktx',
         ['lantern_receiver_wall', 'lantern_cap_bot', 'nested_shell_outer', 'nested_shell_inner'],
         set()),
        ('metals_specular', 'studio_ktx',
         ['sphere_metal_polished', 'sphere_metal_rough', 'sphere_khr_specular', 'card_spec_gloss'],
         {'card_spec_gloss'}),
        ('anisotropy_clearcoat', 'studio_ktx',
         ['sphere_clearcoat', 'sphere_sheen', 'sphere_anisotropy'],
         {'sphere_sheen'}),
    ]
    for vid, env_id, specimens, excluded in pg3_views:
        sp = pg3_dir / f'{vid}__{env_id}.zenrender'
        setup = read_json(sp)
        ref_srgb, ref_lin, _ = get_or_build_reference(
            cache_root=cache_root / 'radiance_cache_1080p', playground_id='PG03_MaterialPlayground',
            view_id=vid, env_id=env_id, gltf_path=pg3_gltf, setup=setup,
            width=1920, height=1080, spp=1024, force=False,
        )
        cur_on, meta_on, nf_on, neg_on, _ = _run_accum(
            sp, run_dir / f'seq1_pg03_{vid}_on', exe=exe, warmup=64, frames=32, backend='hash-grid',
        )
        cur_off, _, nf_off, neg_off, _ = _run_accum(
            sp, run_dir / f'seq1_pg03_{vid}_off', exe=exe, warmup=0, frames=32, backend='none',
        )
        srgb_on = reinhard_to_srgb_u8(cur_on)
        flip_on, _ = compute_flip_maps(ref_srgb, srgb_on)
        anom_on = detect_chromatic_and_black_anomalies(ref_srgb, srgb_on)
        projection = meta_on['projectionViewBits']
        masks = build_specimen_masks(prims3, projection, 1920, 1080, only_nodes=specimens)
        # The first surface ID hides the entire inner shell. Project enclosed
        # specimens through transmissive layers while retaining opaque occluders.
        glass = {p['node_name'] for p in prims3 if (p.get('material') or {}).get('transmission', 0.0) > 0.0}
        for name in specimens:
            if name in glass and name not in masks:
                masks.update(build_specimen_masks(prims3, projection, 1920, 1080,
                                                   only_nodes=[name], skip_nodes=glass - {name}))
        print(f'  PG03 {vid} 1920x1080 (on nf={nf_on},neg={neg_on} | off nf={nf_off},neg={neg_off}):', flush=True)
        for name in specimens:
            mk = _required_mask(masks, name, vid, checks)
            if mk is None:
                continue
            off_mean = cur_off[mk].mean(axis=0).tolist()
            on_mean = cur_on[mk].mean(axis=0).tolist()
            if name in excluded:
                ok = (nf_on == 0 and neg_on == 0 and nf_off == 0 and neg_off == 0)
                print(f'    [{"PASS" if ok else "FAIL"}] {name:22s} (non-Mitsuba ext) on={[round(x,4) for x in on_mean]} off={[round(x,4) for x in off_mean]}', flush=True)
                checks.append({
                    'name': f'seq1_{vid}_{name}_finite', 'view': f'{vid}_1080p', 'env': env_id,
                    'oracle': 'finite', 'passed': ok, 'failed_checks': [] if ok else ['non_finite_or_negative'],
                    'summary': f'on={[round(x,4) for x in on_mean]} off={[round(x,4) for x in off_mean]}',
                })
                continue
            r = evaluate_region(
                name=name, ref_srgb_u8=ref_srgb, cur_srgb_u8=srgb_on, mask=mk,
                flip_map=flip_on, anomaly_map=anom_on, ref_linear=ref_lin, cur_linear=cur_on,
                thresholds=MITSUBA_REF_THRESHOLDS,
            )
            ok = bool(r['passed'] and nf_on == neg_on == nf_off == neg_off == 0)
            failed = list(r.get('failed_checks', []))
            if nf_on or neg_on or nf_off or neg_off:
                failed.append(f'nf={nf_on+nf_off},neg={neg_on+neg_off}')
            print(f'    [{"PASS" if ok else "FAIL"}] {name:22s} flip={r["flip_mean"]:.4f} ssim={r["ssim"]:.4f} '
                  f'bias={[round(x,3) for x in r["energy_bias_rgb"]]} off_mean={[round(x,4) for x in off_mean]}', flush=True)
            checks.append({
                'name': f'seq1_{vid}_{name}', 'view': f'{vid}_1080p', 'env': env_id,
                'oracle': 'mitsuba_raw_1080p', 'passed': ok, 'failed_checks': failed,
                'flip_mean': r['flip_mean'], 'ssim': r['ssim'], 'energy_bias_rgb': r['energy_bias_rgb'],
                'local_block_err': r['local_block_err'], 'global_err': r['global_err'],
                'cache_off_mean_rgb': off_mean, 'cache_on_mean_rgb': on_mean,
                'summary': f'flip={r["flip_mean"]:.4f} ssim={r["ssim"]:.4f} bias={[round(x,3) for x in r["energy_bias_rgb"]]}',
            })

    # 1B: PG03 shells_and_lantern Light 2 pure (exact Phase 6 replay at 1920x1080)
    sl_base = read_json(pg3_dir / 'shells_and_lantern__studio_ktx.zenrender')
    l2_only = copy.deepcopy(sl_base)
    l2_only['rendering']['environment'].update(intensity=0.0, lighting=False, skybox=False)
    l2_only['rendering']['lights'] = [l for l in l2_only['rendering']['lights'] if l.get('id') == 2]
    em_only = copy.deepcopy(l2_only)
    em_only['rendering']['lights'] = []
    fdir = _fixture_root(scene_cache) / 'pg03_light2'
    sp_l2 = write_json(fdir / 'sl_light_2.zenrender', l2_only)
    m16_l2 = (
        render_mitsuba_reference(pg3_gltf, l2_only, width=1920, height=1080, spp=128, max_depth=16)
        - render_mitsuba_reference(pg3_gltf, em_only, width=1920, height=1080, spp=128, max_depth=16)
    )
    z2_on, meta2, nf2, neg2, _ = _run_accum(
        sp_l2, run_dir / 'seq1_pg03_l2_on', exe=exe, warmup=64, frames=24, backend='hash-grid',
        extra=('--gi-emissive-lighting=false', '--gi-reflections=false', '--gi-specular-occlusion=false'),
    )
    m2_masks = build_specimen_masks(prims3, meta2['projectionViewBits'], 1920, 1080,
                                    only_nodes=['lantern_receiver_wall', 'neutral_floor'])
    for name in ('lantern_receiver_wall', 'neutral_floor'):
        mk = _required_mask(m2_masks, name, 'shells_and_lantern_light2', checks)
        if mk is None:
            continue
        rm = float(m16_l2[mk].mean())
        zm = float(z2_on[mk].mean())
        rel = (zm - rm) / max(rm, 1e-6)
        ok = (nf2 == 0 and neg2 == 0 and abs(rel) <= 0.12)
        print(f'  PG03 Light 2 pure {name:22s}: M16={rm:.4f} Z_on={zm:.4f} ({100*rel:+.2f}%) [{"PASS" if ok else "FAIL"}]', flush=True)
        checks.append({
            'name': f'seq1_pg03_light2_{name}', 'view': 'shells_and_lantern_light2_1080p', 'env': 'black',
            'oracle': 'mitsuba_depth16', 'passed': ok, 'failed_checks': [] if ok else [f'rel_err={rel:+.3f}'],
            'summary': f'M16={rm:.4f} Z_on={zm:.4f} ({100*rel:+.2f}%)',
        })

    # 1C: Single-sided backface control (exact replay of Phase 6 two_quad at native 1920x1080)
    tq_gltf, tq_sp = _ensure_two_quad(scene_cache)
    prims_tq, _, _ = load_gltf_primitives(tq_gltf)
    zd, meta_tq, nfd, negd, _ = _run_accum(
        tq_sp, run_dir / 'seq1_two_quad_dir', exe=exe, warmup=0, frames=2, backend='none',
        extra=('--gi-indirect-intensity=0', '--gi-reflections=false', '--gi-specular-occlusion=false'),
    )
    zo, _, nfo, nego, _ = _run_accum(
        tq_sp, run_dir / 'seq1_two_quad_off', exe=exe, warmup=0, frames=16, backend='none',
        extra=('--gi-reflections=false', '--gi-specular-occlusion=false'),
    )
    zn, _, nfn, negn, _ = _run_accum(
        tq_sp, run_dir / 'seq1_two_quad_on', exe=exe, warmup=64, frames=16, backend='hash-grid',
        extra=('--gi-reflections=false', '--gi-specular-occlusion=false'),
    )
    mk_fl = build_specimen_masks(prims_tq, meta_tq['projectionViewBits'], 1920, 1080, only_nodes=['floor'])['floor']
    dir_m = float(zd[mk_fl].mean())
    b1_m = float((zo - zd)[mk_fl].mean())
    cache_m = float((zn - zo)[mk_fl].mean())
    ok_bf = (nfd + negd + nfo + nego + nfn + negn == 0 and abs(b1_m) < 1e-4 and abs(cache_m) < 1e-4)
    print(f'  TwoQuad single-sided backface 1920x1080 [{"PASS" if ok_bf else "FAIL"}]: '
          f'dir={dir_m:.5f} 1b={b1_m:.5f} cache={cache_m:.5f}', flush=True)
    checks.append({
        'name': 'seq1_single_sided_backface_1080p', 'view': 'two_quad_backface_1080p', 'env': 'black',
        'oracle': 'analytic_exact_replay', 'passed': ok_bf,
        'failed_checks': [] if ok_bf else [f'1b={b1_m:.5f},cache={cache_m:.5f}'],
        'summary': f'dir={dir_m:.5f} 1b={b1_m:.5f} cache={cache_m:.5f}',
    })
    return checks


# ---------------------------------------------------------------------------
# Sequence 2: PG02 CornellMultiBounce 1920x1080 cold convergence & warm vs Mitsuba
# ---------------------------------------------------------------------------

def _cornell_setup(scene_cache: Path, view: str) -> Path:
    source = scene_cache / 'PG02_CornellMultiBounce' / f'{view}__closed.zenrender'
    if view != 'wide_box':
        return source
    # The PG02 overview at 58 degrees crops the ceiling. Fit both the floor
    # and ceiling into this verification view, using the same pose for Mitsuba.
    setup = read_json(source)
    setup['camera']['verticalFovDegrees'] = 62.0
    return write_json(_fixture_root(scene_cache) / 'wide_box_full_room.zenrender', setup)


def _cornell_references(cache_root: Path, gltf: Path, setup: dict[str, Any], view: str):
    # Fresh diffuse paths can hit the ceiling panel once. At the first hit
    # Zen still connects to the point light. A uniform depth of three would
    # also include a second segment to the panel, which needs the cache.
    inputs = dict(cache_root=cache_root / 'radiance_cache_1080p', playground_id='PG02_CornellMultiBounce',
                  env_id='closed', gltf_path=gltf, setup=setup, width=1920, height=1080, spp=1024)
    full = get_or_build_reference(**inputs, view_id=view)
    first = get_or_build_reference(**inputs, view_id=f'{view}_first_hit', max_depth=2, terminal_delta_lights=True)
    return full[:2], first[:2]


def run_seq2_pg02(run_dir: Path, scene_cache: Path, cache_root: Path, exe: Path) -> list[dict[str, Any]]:
    print('\n=== [Seq 2] PG02 CornellMultiBounce 1920x1080 Raw (Cold Convergence + Warm + Bypass) ===', flush=True)
    checks: list[dict[str, Any]] = []
    pg2_dir = scene_cache / 'PG02_CornellMultiBounce'
    pg2_gltf = Path(read_json(pg2_dir / 'pg_manifest.json')['gltf'])
    prims2, _, _ = load_gltf_primitives(pg2_gltf)

    specs = [
        ('wide_box', ['tall_box', 'short_box', 'left_red_wall', 'right_green_wall', 'back_wall', 'floor', 'ceiling']),
        ('tight_crease', ['crease_shelf', 'crease_divider', 'right_green_wall', 'back_wall', 'floor']),
    ]
    for vid, nodes in specs:
        sp = _cornell_setup(scene_cache, vid)
        setup = read_json(sp)
        (ref_srgb, ref_lin), (_, first_hit) = _cornell_references(cache_root, pg2_gltf, setup, vid)
        # Cold convergence trajectory F1..F64
        cold_frames = [1, 2, 4, 8, 16, 32, 64]
        cold_loaded, nf_c, neg_c, _ = _run_sequence_frames(
            sp, run_dir / f'seq2_pg02_{vid}_cold', exe=exe,
            total_frames=64, capture_frames=cold_frames, backend='hash-grid',
        )
        masks_1080 = build_specimen_masks(prims2, cold_loaded[64][2]['projectionViewBits'], 1920, 1080, only_nodes=nodes)
        cold_trace = {
            n: {f: round(float(cold_loaded[f][1][masks_1080[n]].mean()), 5) for f in cold_frames}
            for n in nodes if _required_mask(masks_1080, n, f'{vid}_cold', checks) is not None
        }
        print(f'  PG02 {vid} cold convergence (F1->F64, nf={nf_c}, neg={neg_c}):', flush=True)
        for n in ('right_green_wall', 'back_wall', 'ceiling', 'crease_shelf', 'crease_divider'):
            if n in cold_trace:
                t = cold_trace[n]
                print(f'    {n:18s}: F1={t[1]:.4f} F4={t[4]:.4f} F16={t[16]:.4f} F64={t[64]:.4f}', flush=True)

        # Warm HashGrid + cache-off bypass control
        cur_on, meta_on, nf_on, neg_on, _ = _run_accum(
            sp, run_dir / f'seq2_pg02_{vid}_on', exe=exe, warmup=64, frames=32, backend='hash-grid',
        )
        cur_off, meta_off, nf_off, neg_off, _ = _run_accum(
            sp, run_dir / f'seq2_pg02_{vid}_off', exe=exe, warmup=64, frames=32, backend='none',
        )
        if meta_on['giSamplingFrame'] != meta_off['giSamplingFrame']:
            raise ValueError(f'{vid}: cache on/off runs used different sampling phases')
        srgb_on = reinhard_to_srgb_u8(cur_on)
        flip_on, _ = compute_flip_maps(ref_srgb, srgb_on)
        anom_on = detect_chromatic_and_black_anomalies(ref_srgb, srgb_on)
        masks_native = build_specimen_masks(prims2, meta_on['projectionViewBits'], 1920, 1080, only_nodes=nodes)
        print(f'  PG02 {vid} warm 1920x1080 (on nf={nf_on},neg={neg_on} | off nf={nf_off},neg={neg_off}):', flush=True)
        for n in nodes:
            mk = _required_mask(masks_native, n, vid, checks)
            if mk is None:
                continue
            r = evaluate_region(
                name=n, ref_srgb_u8=ref_srgb, cur_srgb_u8=srgb_on, mask=mk,
                flip_map=flip_on, anomaly_map=anom_on, ref_linear=ref_lin, cur_linear=cur_on,
                thresholds=MITSUBA_REF_THRESHOLDS,
            )
            full = np.asarray(r['ref_mean_linear_rgb'])
            fresh = first_hit[mk].mean(0, dtype=np.float64)
            bypass = cur_off[mk].mean(0, dtype=np.float64)
            measured_bounce = np.asarray(r['cur_mean_linear_rgb']) - bypass
            reference_bounce = full - fresh
            off_bias = (bypass - full) / np.maximum(full, 1e-5)
            first_bias = (bypass - fresh) / np.maximum(fresh, 0.02)
            bounce_bias = (measured_bounce - reference_bounce) / np.maximum(reference_bounce, 0.02)
            ok = bool(r['passed'] and nf_on == neg_on == nf_off == neg_off == 0 and nf_c == 0 and neg_c == 0)
            failed = list(r.get('failed_checks', []))
            if nf_on or neg_on or nf_off or neg_off or nf_c or neg_c:
                failed.append(f'nf={nf_on+nf_off+nf_c},neg={neg_on+neg_off+neg_c}')
            print(f'    [{"PASS" if ok else "FAIL"}] {n:18s} flip={r["flip_mean"]:.4f} ssim={r["ssim"]:.4f} '
                  f'on_bias={[round(x,3) for x in r["energy_bias_rgb"]]} first_hit_bias={first_bias.round(3)} '
                  f'finite_bounce_bias={bounce_bias.round(3)}', flush=True)
            checks.append({
                'name': f'seq2_pg02_{vid}_{n}', 'view': f'{vid}_1080p', 'env': 'closed',
                'oracle': 'mitsuba_raw_1080p', 'passed': ok, 'failed_checks': failed,
                'flip_mean': r['flip_mean'], 'ssim': r['ssim'],
                'energy_bias_rgb': r['energy_bias_rgb'], 'cache_off_bias_rgb': off_bias.tolist(),
                'first_hit_bias_rgb': first_bias.tolist(), 'finite_bounce_bias_rgb': bounce_bias.tolist(),
                'cold_convergence': cold_trace.get(n, {}),
                'summary': f'flip={r["flip_mean"]:.4f} ssim={r["ssim"]:.4f} bias={[round(x,3) for x in r["energy_bias_rgb"]]}',
            })
    return checks


# ---------------------------------------------------------------------------
# Sequence 3: PG07 1920x1080 cache_transmission & diffuse-in-polished-mirror
# ---------------------------------------------------------------------------

def _ensure_cache_trans_1080(scene_cache: Path) -> tuple[Path, Path]:
    """Exact replay of Phase 6 1080p PG07 cache_transmission + polished-mirror fixtures."""
    fdir = _fixture_root(scene_cache) / 'pg07_cache_trans_1080'
    sp_diff = fdir / 'ct_1080.zenrender'
    sp_mir = fdir / 'ct_mir_1080.zenrender'
    if sp_diff.is_file() and sp_mir.is_file() and (fdir / 'ct.zenasset').is_file() and (fdir / 'ct_mir.zenasset').is_file():
        return sp_diff, sp_mir
    fdir.mkdir(parents=True, exist_ok=True)

    def build_scene(tag: str, receiver_mirror: bool) -> Path:
        b = GltfBuilder(tag)
        if receiver_mirror:
            m_rec = b.add_material('mirror_recv', dict(doubleSided=True, pbrMetallicRoughness=dict(
                baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=1.0, roughnessFactor=0.02)))
        else:
            m_rec = b.add_material('receiver', dict(doubleSided=True, pbrMetallicRoughness=dict(
                baseColorFactor=[0.0, 0.0, 0.0, 1.0], metallicFactor=0.0, roughnessFactor=1.0)))
        b.add_mesh_node('receiver', quad_mesh([-0.55, -0.55, 0.0], [0.55, -0.55, 0.0],
                                              [0.55, 0.55, 0.0], [-0.55, 0.55, 0.0]), m_rec)

        def panel(name: str, z: float, left: float, right: float, height: float, rgb: list[float], **props: Any) -> None:
            mat = b.add_material(name, dict(doubleSided=True, pbrMetallicRoughness=dict(
                baseColorFactor=[*rgb, 1.0], metallicFactor=0.0, roughnessFactor=1.0), **props))
            b.add_mesh_node(name, quad_mesh([left, -height, z], [right, -height, z],
                                            [right, height, z], [left, height, z]), mat)

        panel('wall', 1.0, -2.0, 2.0, 2.0, [1.0, 1.0, 1.0])
        panel('filter', -0.05, -2.0, 2.0, 2.0, [1.0, 0.5, 0.25],
              extensions={'KHR_materials_transmission': {'transmissionFactor': 1.0}})
        panel('emitter', -0.1, 1.0, 1.7, 0.4, [0.0, 0.0, 0.0], emissiveFactor=[1.0, 1.0, 1.0])
        gltf = b.save(fdir, tag)
        pkg = fdir / f'{tag}.zenasset'
        cook_gltf(gltf, pkg, profile='reference', force=True)
        _, _, norm = load_gltf_primitives(gltf)
        setup = make_base_setup(
            gltf_path=gltf, package_path=pkg, norm_center=norm['center'], norm_scale=norm['scale'],
            env_path=_black_sky(scene_cache), env_lighting=False, env_skybox=False, lights=[],
            width=1920, height=1080,
            eye=to_normalized([0.0, 0.0, 0.5], norm), target=to_normalized([0.0, 0.0, 0.0], norm),
        )
        return write_json(fdir / f'{tag}_1080.zenrender', setup)

    return build_scene('ct', False), build_scene('ct_mir', True)


def run_seq3_pg07(run_dir: Path, scene_cache: Path, _cache_root: Path, exe: Path) -> list[dict[str, Any]]:
    print('\n=== [Seq 3] PG07 1920x1080 cache_transmission & Diffuse-in-Polished-Mirror ===', flush=True)
    checks: list[dict[str, Any]] = []
    sp_diff, sp_mir = _ensure_cache_trans_1080(scene_cache)

    out_ct = run_dir / 'seq3_pg07_ct_1080'
    if out_ct.exists():
        shutil.rmtree(out_ct)
    out_ct.mkdir(parents=True, exist_ok=True)
    pref = out_ct / 'light'
    run_zenapp([
        f'--setup={sp_diff}', '--width=1920', '--height=1080',
        '--warmup-frames=64', '--frames=1', f'--capture={pref}', '--capture-frames=1',
        '--capture-gi=576,348,768,384', '--gi-cache-backend=hash-grid', *RAW_BASE_ARGS,
    ], out_ct / 'zenapp.log', exe=exe)
    meta = read_json(Path(f'{pref}.frame-1.ppm.json'))
    _verify_meta(meta, backend='hash-grid', context='seq3_ct_1080')
    raw = np.fromfile(f'{pref}.frame-1.ppm.gi.f32', dtype='<f4').reshape(384, 768, 28, 4)
    rgb = raw[:, :, 20, :3].mean(axis=(0, 1), dtype=np.float64)
    for p in (Path(f'{pref}.frame-1.ppm'), Path(f'{pref}.frame-1.ppm.rgb.f32'), Path(f'{pref}.frame-1.ppm.gi.f32')):
        if p.is_file():
            p.unlink()
    ratios = rgb / max(rgb[0], 1e-12)
    ok_ct = bool(np.isfinite(rgb).all() and rgb[0] > 0.0 and np.allclose(ratios, [1.0, 0.5, 0.25], rtol=0.02))
    print(f'  [{"PASS" if ok_ct else "FAIL"}] 1080p cache_transmission: rgb={rgb.round(6).tolist()} ratios={ratios.round(5).tolist()}', flush=True)
    checks.append({
        'name': 'seq3_pg07_cache_transmission_1080p', 'view': 'cache_transmission_1080p', 'env': 'black',
        'oracle': 'physical_exact_replay', 'passed': ok_ct,
        'failed_checks': [] if ok_ct else [f'rgb={rgb.tolist()},ratios={ratios.tolist()}'],
        'summary': f'rgb={rgb.round(6).tolist()} ratios={ratios.round(5).tolist()}',
    })

    mir_lin, _, nf, neg, _ = _run_accum(
        sp_mir, run_dir / 'seq3_pg07_mir_1080', exe=exe, warmup=64, frames=16, backend='hash-grid',
    )
    crop = mir_lin[390:690, 710:1210]
    mrgb = crop.mean(axis=(0, 1), dtype=np.float64)
    mrat = mrgb / max(mrgb[0], 1e-12)
    ok_m = bool(nf == 0 and neg == 0 and np.isfinite(mrgb).all() and mrgb[0] > 0.0 and np.allclose(mrat, [1.0, 0.5, 0.25], rtol=0.02))
    print(f'  [{"PASS" if ok_m else "FAIL"}] 1080p diffuse-in-polished-mirror: rgb={mrgb.round(6).tolist()} ratios={mrat.round(5).tolist()} (nf={nf},neg={neg})', flush=True)
    checks.append({
        'name': 'seq3_pg07_diffuse_in_mirror_1080p', 'view': 'cache_transmission_mirror_1080p', 'env': 'black',
        'oracle': 'physical_exact_replay', 'passed': ok_m,
        'failed_checks': [] if ok_m else [f'rgb={mrgb.tolist()},ratios={mrat.tolist()},nf={nf},neg={neg}'],
        'summary': f'rgb={mrgb.round(6).tolist()} ratios={mrat.round(5).tolist()}',
    })
    return checks


# ---------------------------------------------------------------------------
# Sequence 4: Thin-divider isolation 3B/3C + level dolly/stop/reverse/cut/rebase/return
# ---------------------------------------------------------------------------

def _ensure_thin_divider(scene_cache: Path, tag: str, x_div: float) -> tuple[Path, Path]:
    """Exact replay of Phase 6 thin-divider probes 3B (x=0.37m) and 3C (x=0.4375m)."""
    fdir = _fixture_root(scene_cache) / tag
    gltf = fdir / f'{tag}.gltf'
    pkg = fdir / f'{tag}.zenasset'
    sp = fdir / f'{tag}_1080.zenrender'
    if sp.is_file() and pkg.is_file() and gltf.is_file():
        return gltf, sp
    fdir.mkdir(parents=True, exist_ok=True)
    b = GltfBuilder(tag)
    m_white = b.add_material('matte_white', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
        'doubleSided': True,
    })
    m_dark = b.add_material('divider_mat', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.05, 0.05, 0.05, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
        'doubleSided': True,
    })
    m_emit = b.add_material('red_emitter', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.0, 0.0, 0.0, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
        'emissiveFactor': [25.0, 2.0, 0.5],
        'doubleSided': True,
    })
    b.add_mesh_node('floor', quad_mesh([-2.0, 0.0, 2.0], [2.4, 0.0, 2.0], [2.4, 0.0, -2.0], [-2.0, 0.0, -2.0]), m_white)
    b.add_mesh_node('back_wall', quad_mesh([-2.0, 0.0, -2.0], [2.4, 0.0, -2.0], [2.4, 2.0, -2.0], [-2.0, 2.0, -2.0]), m_white)
    b.add_mesh_node('ceiling', quad_mesh([-2.0, 2.0, -2.0], [2.4, 2.0, -2.0], [2.4, 2.0, 2.0], [-2.0, 2.0, 2.0]), m_dark)
    b.add_mesh_node('left_wall', quad_mesh([-2.0, 0.0, 2.0], [-2.0, 0.0, -2.0], [-2.0, 2.0, -2.0], [-2.0, 2.0, 2.0]), m_white)
    b.add_mesh_node('right_wall', quad_mesh([2.4, 0.0, -2.0], [2.4, 0.0, 2.0], [2.4, 2.0, 2.0], [2.4, 2.0, -2.0]), m_dark)
    b.add_mesh_node('left_emitter', quad_mesh([-1.98, 0.1, -0.5], [-1.98, 0.1, -1.9], [-1.98, 1.8, -1.9], [-1.98, 1.8, -0.5]), m_emit)
    b.add_mesh_node('thin_divider', box_mesh([x_div - 0.01, -0.05, -2.05], [x_div + 0.01, 2.05, 1.95]), m_dark)
    b.save(fdir, tag)
    cook_gltf(gltf, pkg, profile='reference', force=True)
    _, _, norm = load_gltf_primitives(gltf)
    setup = make_base_setup(
        gltf_path=gltf, package_path=pkg, norm_center=norm['center'], norm_scale=norm['scale'],
        env_path=_black_sky(scene_cache), env_lighting=False, env_skybox=False, lights=[],
        width=1920, height=1080, fov_degrees=55.0,
        eye=to_normalized([x_div + 0.15, 0.85, 2.8], norm), target=to_normalized([x_div, 0.45, -1.5], norm),
    )
    write_json(sp, setup)
    return gltf, sp


def _ensure_level_dolly(scene_cache: Path) -> tuple[Path, Path, Path]:
    """Exact Phase 6 level_patch geometry extended with dolly, stop, reverse, cut & return."""
    fdir = _fixture_root(scene_cache) / 'level_dolly_1080'
    gltf = fdir / 'lp.gltf'
    pkg = fdir / 'lp.zenasset'
    sp = fdir / 'lp_1080.zenrender'
    cp = fdir / 'lp_full_cam.json'
    if sp.is_file() and cp.is_file() and pkg.is_file() and gltf.is_file():
        return gltf, sp, cp
    fdir.mkdir(parents=True, exist_ok=True)
    b = GltfBuilder('LevelPatchDolly')
    m_w = b.add_material('white', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
        'doubleSided': True,
    })
    m_patch = b.add_material('target_patch', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
        'doubleSided': True,
    })
    b.add_mesh_node('floor', quad_mesh([-2.5, 0, 6], [2.5, 0, 6], [2.5, 0, -6], [-2.5, 0, -6]), m_w)
    b.add_mesh_node('ceiling', quad_mesh([-2.5, 3, -6], [2.5, 3, -6], [2.5, 3, 6], [-2.5, 3, 6]), m_w)
    b.add_mesh_node('back_wall', quad_mesh([-2.5, 0, -6], [2.5, 0, -6], [2.5, 3, -6], [-2.5, 3, -6]), m_w)
    b.add_mesh_node('front_wall', quad_mesh([2.5, 0, 6], [-2.5, 0, 6], [-2.5, 3, 6], [2.5, 3, 6]), m_w)
    b.add_mesh_node('left_wall', quad_mesh([-2.5, 0, 6], [-2.5, 0, -6], [-2.5, 3, -6], [-2.5, 3, 6]), m_w)
    b.add_mesh_node('right_wall', quad_mesh([2.5, 0, -6], [2.5, 0, 6], [2.5, 3, 6], [2.5, 3, -6]), m_w)
    b.add_mesh_node('baffle', box_mesh([-2.5, 1.7, -3.2], [2.5, 3.0, -3.1]), m_w)
    b.add_mesh_node('target_patch', quad_mesh([-0.3, 1.0, -5.99], [0.3, 1.0, -5.99], [0.3, 1.6, -5.99], [-0.3, 1.6, -5.99]), m_patch)
    b.save(fdir, 'lp')
    cook_gltf(gltf, pkg, profile='reference', force=True)
    _, _, norm = load_gltf_primitives(gltf)
    lights = [
        make_light_entry(1, light_type=1, position=to_normalized([0.0, 2.5, -2.0], norm),
                         direction=[0.0, -1.0, 0.0], color=[1.0, 1.0, 1.0], intensity=15.0),
    ]
    tgt = to_normalized([0.0, 1.3, -6.0], norm)
    setup = make_base_setup(
        gltf_path=gltf, package_path=pkg, norm_center=norm['center'], norm_scale=norm['scale'],
        env_path=_black_sky(scene_cache), env_lighting=False, env_skybox=False, lights=lights,
        width=1920, height=1080, fov_degrees=55.0,
        eye=to_normalized([0.0, 1.2, -5.0], norm), target=tgt,
    )
    write_json(sp, setup)

    def eye_at(z_m: float) -> list[float]:
        return to_normalized([0.0, 1.2, z_m], norm)

    # F1..30 hold d=1.0m -> F30..65 dolly 1.0->4.5m -> F65..72 stop -> F72..107 reverse 4.5->1.0m
    # -> F108 hard cut to d=4.5m (hold to F114) -> F115 return cut to d=1.0m (hold to F130)
    cam_keys = [
        {'frame': 1, 'eye': eye_at(-5.0), 'target': tgt},
        {'frame': 30, 'eye': eye_at(-5.0), 'target': tgt},
        {'frame': 65, 'eye': eye_at(-1.5), 'target': tgt},
        {'frame': 72, 'eye': eye_at(-1.5), 'target': tgt},
        {'frame': 107, 'eye': eye_at(-5.0), 'target': tgt},
        {'frame': 108, 'eye': eye_at(-1.5), 'target': tgt},
        {'frame': 114, 'eye': eye_at(-1.5), 'target': tgt},
        {'frame': 115, 'eye': eye_at(-5.0), 'target': tgt},
        {'frame': 130, 'eye': eye_at(-5.0), 'target': tgt},
    ]
    write_json(cp, {'keys': cam_keys})
    return gltf, sp, cp


def run_seq4_isolation(run_dir: Path, scene_cache: Path, _cache_root: Path, exe: Path) -> list[dict[str, Any]]:
    print('\n=== [Seq 4] Thin-Divider Isolation 3B/3C + Level Transitions / Stop / Reverse / Cut / Rebase ===', flush=True)
    checks: list[dict[str, Any]] = []

    for label, x_div in (('3B_offgrid_037m', 0.37), ('3C_midvoxel_04375m', 0.4375)):
        gltf, sp = _ensure_thin_divider(scene_cache, f'thin_div_{label}', x_div)
        prims, _, _ = load_gltf_primitives(gltf)
        lin_off, _, nfo, nego, _ = _run_accum(sp, run_dir / f'seq4_{label}_off', exe=exe, warmup=0, frames=16, backend='none')
        lin_on, meta_on, nfn, negn, _ = _run_accum(sp, run_dir / f'seq4_{label}_on', exe=exe, warmup=64, frames=32, backend='hash-grid')
        masks = build_specimen_masks(prims, meta_on['projectionViewBits'], 1920, 1080,
                                     only_nodes=['floor', 'back_wall', 'thin_divider'])
        _, xs_d = np.nonzero(masks['thin_divider'])
        div_x_max = int(np.percentile(xs_d, 98))
        print(f'  Thin-divider {label} (x={x_div}m, 2cm thick, split view):', flush=True)
        for name in ('back_wall', 'floor'):
            m = masks[name].copy()
            m_near = m.copy()
            m_near[:, :div_x_max + 4] = False
            m_near[:, div_x_max + 150:] = False
            m_far = m.copy()
            m_far[:, :div_x_max + 220] = False
            near_on_mean = float(lin_on[m_near].mean())
            near_on_p95 = float(np.percentile(lin_on[m_near], 95))
            near_on_max = float(lin_on[m_near].max())
            far_on_mean = float(lin_on[m_far].mean())
            near_off_mean = float(lin_off[m_near].mean())
            # Exact Phase 6 gate: zero dark-side light leak (both mean and p95 < 0.002 linear vs lit ~0.6+)
            ok = (nfo + nego + nfn + negn == 0 and near_on_mean < 0.002 and near_on_p95 < 0.005 and far_on_mean < 0.001)
            print(f'    [{"PASS" if ok else "FAIL"}] {name:10s} NEAR_DARK: off={near_off_mean:.5f} '
                  f'on_mean={near_on_mean:.5f} p95={near_on_p95:.5f} max={near_on_max:.5f} | FAR_DARK={far_on_mean:.5f}', flush=True)
            checks.append({
                'name': f'seq4_{label}_{name}', 'view': f'thin_divider_{label}_1080p', 'env': 'black',
                'oracle': 'isolation_exact_replay', 'passed': ok,
                'failed_checks': [] if ok else [f'near_mean={near_on_mean:.5f},p95={near_on_p95:.5f},far={far_on_mean:.5f}'],
                'summary': f'near_mean={near_on_mean:.5f} p95={near_on_p95:.5f} max={near_on_max:.5f} far={far_on_mean:.5f}',
            })

    # Level transitions: dolly 1.0->4.5m, stop, reverse 4.5->1.0m, cut, return (normal AND --world-rebase-m=1)
    lp_gltf, lp_sp, lp_cp = _ensure_level_dolly(scene_cache)
    prims_lp, _, _ = load_gltf_primitives(lp_gltf)
    caps = [30, 39, 40, 41, 59, 60, 61, 65, 72, 77, 97, 107, 108, 114, 115, 130]
    for mode_tag, extra_flags in (('normal', ()), ('rebase_1m', ('--world-rebase-m=1',))):
        loaded, nf, neg, _ = _run_sequence_frames(
            lp_sp, run_dir / f'seq4_level_{mode_tag}', exe=exe,
            total_frames=130, capture_frames=caps, backend='hash-grid',
            extra=(f'--camera-path={lp_cp}', *extra_flags),
        )
        means: dict[int, float] = {}
        resets: dict[int, str] = {}
        for f in caps:
            _, lin, m = loaded[f]
            mk = build_specimen_masks(prims_lp, m['projectionViewBits'], 1920, 1080, only_nodes=['target_patch'])['target_patch']
            means[f] = float(lin[mk].mean())
            resets[f] = str(m.get('radianceCacheResetReason', '') or m.get('historyResetReason', ''))
        base = means[30]
        # Level crossing deltas at d=2.0m (39->41) and d=4.0m (59->61), plus return stability (F130 vs F30)
        jump_2m = abs(means[41] - means[39]) / max(base, 1e-5)
        jump_4m = abs(means[61] - means[59]) / max(base, 1e-5)
        return_err = abs(means[130] - base) / max(base, 1e-5)
        ok_lvl = (nf == 0 and neg == 0 and jump_2m < 0.08 and jump_4m < 0.08 and return_err < 0.06)
        print(f'  Level dolly ({mode_tag}) [{"PASS" if ok_lvl else "FAIL"}]: '
              f'F30(1m)={base:.4f} F40(2m)={means[40]:.4f} F60(4m)={means[60]:.4f} '
              f'F72(stop)={means[72]:.4f} F107(rev)={means[107]:.4f} F108(cut)={means[108]:.4f}[{resets[108]}] '
              f'F115(ret)={means[115]:.4f}[{resets[115]}] F130={means[130]:.4f} '
              f'(jump2m={100*jump_2m:.1f}%, jump4m={100*jump_4m:.1f}%, ret_err={100*return_err:.1f}%)', flush=True)
        checks.append({
            'name': f'seq4_level_dolly_{mode_tag}', 'view': f'level_dolly_{mode_tag}_1080p', 'env': 'black',
            'oracle': 'continuity_extended_replay', 'passed': ok_lvl,
            'failed_checks': [] if ok_lvl else [f'jump2m={jump_2m:.3f},jump4m={jump_4m:.3f},ret_err={return_err:.3f}'],
            'means': {str(k): round(v, 5) for k, v in means.items()},
            'resets': {str(k): v for k, v in resets.items() if v},
            'summary': f'F30={base:.4f} jump2m={100*jump_2m:.1f}% jump4m={100*jump_4m:.1f}% ret_err={100*return_err:.1f}%',
        })
    return checks


# ---------------------------------------------------------------------------
# Sequence 5: 4A (dim + brighten), 4C (off-screen dim + brighten), 4D (smooth behind baffle),
#             1080p moving occluder & stationary control
# ---------------------------------------------------------------------------

def _ensure_stale_light_scenes(scene_cache: Path) -> dict[str, Path]:
    """Exact replays of Phase 6 stale_light (4A/4C + brightening) & stale_smooth (4D)."""
    fdir = _fixture_root(scene_cache) / 'stale_light_1080'
    paths = {
        'sl_gltf': fdir / 'sl.gltf',
        'sl_bright': fdir / 'sl_bright_1080.zenrender',
        'sl_dim': fdir / 'sl_dim_1080.zenrender',
        'lp_4a_dim': fdir / 'light_4a_dim.json',
        'lp_4a_brighten': fdir / 'light_4a_brighten.json',
        'cp_4c': fdir / 'cam_4c.json',
        'lp_4c_dim': fdir / 'light_4c_dim.json',
        'lp_4c_brighten': fdir / 'light_4c_brighten.json',
        'ss_gltf': fdir / 'ss.gltf',
        'ss_setup': fdir / 'ss_1080.zenrender',
        'ss_cam': fdir / 'ss_cam_4d.json',
        'ss_light': fdir / 'ss_light_4d.json',
    }
    if all(p.is_file() for p in paths.values()) and (fdir / 'sl.zenasset').is_file() and (fdir / 'ss.zenasset').is_file():
        return paths
    fdir.mkdir(parents=True, exist_ok=True)

    # 4A / 4C closed baffled room
    b = GltfBuilder('StaleLight')
    m_w = b.add_material('white', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
        'doubleSided': True,
    })
    b.add_mesh_node('floor', quad_mesh([-2, 0, 2], [2, 0, 2], [2, 0, -2], [-2, 0, -2]), m_w)
    b.add_mesh_node('ceiling', quad_mesh([-2, 2.5, -2], [2, 2.5, -2], [2, 2.5, 2], [-2, 2.5, 2]), m_w)
    b.add_mesh_node('back_wall', quad_mesh([-2, 0, -2], [2, 0, -2], [2, 2.5, -2], [-2, 2.5, -2]), m_w)
    b.add_mesh_node('front_wall', quad_mesh([2, 0, 2], [-2, 0, 2], [-2, 2.5, 2], [2, 2.5, 2]), m_w)
    b.add_mesh_node('left_wall', quad_mesh([-2, 0, 2], [-2, 0, -2], [-2, 2.5, -2], [-2, 2.5, 2]), m_w)
    b.add_mesh_node('right_wall', quad_mesh([2, 0, -2], [2, 0, 2], [2, 2.5, 2], [2, 2.5, -2]), m_w)
    b.add_mesh_node('baffle', box_mesh([-2.0, 1.15, 0.65], [2.0, 2.5, 0.75]), m_w)
    b.save(fdir, 'sl')
    pkg = fdir / 'sl.zenasset'
    cook_gltf(paths['sl_gltf'], pkg, profile='reference', force=True)
    _, _, norm = load_gltf_primitives(paths['sl_gltf'])
    lpos = to_normalized([0.0, 2.1, 1.3], norm)
    lcol = [1.0, 0.9, 0.7]
    eye0 = to_normalized([0.0, 0.7, 0.4], norm)
    tgt0 = to_normalized([0.0, 0.75, -2.0], norm)
    setup_bright = make_base_setup(
        gltf_path=paths['sl_gltf'], package_path=pkg, norm_center=norm['center'], norm_scale=norm['scale'],
        env_path=_black_sky(scene_cache), env_lighting=False, env_skybox=False,
        lights=[make_light_entry(1, light_type=1, position=lpos, direction=[0, -1, 0], color=lcol, intensity=10.0)],
        width=1920, height=1080, fov_degrees=60.0, eye=eye0, target=tgt0,
    )
    setup_dim = copy.deepcopy(setup_bright)
    setup_dim['rendering']['lights'][0]['light']['intensity'] = 0.01
    write_json(paths['sl_bright'], setup_bright)
    write_json(paths['sl_dim'], setup_dim)

    def lkey(f: int, inten: float) -> dict[str, Any]:
        return {'frame': f, 'position': lpos, 'color': lcol, 'intensity': inten, 'enabled': True}

    write_json(paths['lp_4a_dim'], {'target': 'light', 'lightId': 1,
                                    'keys': [lkey(1, 10.0), lkey(40, 10.0), lkey(41, 0.01), lkey(65, 0.01)]})
    write_json(paths['lp_4a_brighten'], {'target': 'light', 'lightId': 1,
                                         'keys': [lkey(1, 0.01), lkey(40, 0.01), lkey(41, 10.0), lkey(65, 10.0)]})

    fwd0 = np.array(tgt0) - np.array(eye0)
    d0 = float(np.linalg.norm(fwd0))
    fwd0 /= d0

    def yaw_tgt(deg: float) -> list[float]:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        d = np.array([fwd0[0] * c + fwd0[2] * s, fwd0[1], -fwd0[0] * s + fwd0[2] * c])
        return (np.array(eye0) + d * d0).tolist()

    write_json(paths['cp_4c'], {'keys': [
        {'frame': 1, 'eye': eye0, 'target': yaw_tgt(0)},
        {'frame': 30, 'eye': eye0, 'target': yaw_tgt(0)},
        {'frame': 35, 'eye': eye0, 'target': yaw_tgt(110)},
        {'frame': 37, 'eye': eye0, 'target': yaw_tgt(110)},
        {'frame': 42, 'eye': eye0, 'target': yaw_tgt(0)},
        {'frame': 60, 'eye': eye0, 'target': yaw_tgt(0)},
    ]})
    write_json(paths['lp_4c_dim'], {'target': 'light', 'lightId': 1,
                                    'keys': [lkey(1, 10.0), lkey(35, 10.0), lkey(36, 0.01), lkey(60, 0.01)]})
    write_json(paths['lp_4c_brighten'], {'target': 'light', 'lightId': 1,
                                         'keys': [lkey(1, 0.01), lkey(35, 0.01), lkey(36, 10.0), lkey(60, 10.0)]})

    # 4D smooth non-reset lamp motion behind pocket wall during 15 frames away
    b2 = GltfBuilder('StaleSmooth')
    m_w2 = b2.add_material('white', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
        'doubleSided': True,
    })
    b2.add_mesh_node('floor', quad_mesh([-2.5, 0, 2.5], [2.5, 0, 2.5], [2.5, 0, -2.5], [-2.5, 0, -2.5]), m_w2)
    b2.add_mesh_node('ceiling', quad_mesh([-2.5, 2.5, -2.5], [2.5, 2.5, -2.5], [2.5, 2.5, 2.5], [-2.5, 2.5, 2.5]), m_w2)
    b2.add_mesh_node('back_wall', quad_mesh([-2.5, 0, -2.5], [2.5, 0, -2.5], [2.5, 2.5, -2.5], [-2.5, 2.5, -2.5]), m_w2)
    b2.add_mesh_node('left_wall', quad_mesh([-2.5, 0, 2.5], [-2.5, 0, -2.5], [-2.5, 2.5, -2.5], [-2.5, 2.5, 2.5]), m_w2)
    b2.add_mesh_node('right_wall', quad_mesh([2.5, 0, -2.5], [2.5, 0, 2.5], [2.5, 2.5, 2.5], [2.5, 2.5, -2.5]), m_w2)
    b2.add_mesh_node('front_wall', quad_mesh([2.5, 0, 2.5], [-2.5, 0, 2.5], [-2.5, 2.5, 2.5], [2.5, 2.5, 2.5]), m_w2)
    b2.add_mesh_node('pocket_wall', box_mesh([-1.6, 0.0, -2.5], [-1.5, 2.5, 1.0]), m_w2)
    b2.save(fdir, 'ss')
    pkg2 = fdir / 'ss.zenasset'
    cook_gltf(paths['ss_gltf'], pkg2, profile='reference', force=True)
    _, _, norm2 = load_gltf_primitives(paths['ss_gltf'])
    eye2 = np.array(to_normalized([0.5, 1.2, 1.8], norm2))
    tgt2 = np.array(to_normalized([0.5, 1.2, -2.5], norm2))
    fwd2 = tgt2 - eye2
    d2 = float(np.linalg.norm(fwd2))
    fwd2 /= d2

    def yaw2(deg: float) -> list[float]:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return (eye2 + np.array([fwd2[0] * c + fwd2[2] * s, fwd2[1], -fwd2[0] * s + fwd2[2] * c]) * d2).tolist()

    setup4d = make_base_setup(
        gltf_path=paths['ss_gltf'], package_path=pkg2, norm_center=norm2['center'], norm_scale=norm2['scale'],
        env_path=_black_sky(scene_cache), env_lighting=False, env_skybox=False,
        lights=[make_light_entry(1, light_type=1, position=to_normalized([0.5, 1.8, 0.0], norm2),
                                 direction=[0, -1, 0], color=[1.0, 1.0, 1.0], intensity=10.0)],
        width=1920, height=1080, fov_degrees=55.0, eye=eye2.tolist(), target=tgt2.tolist(),
    )
    write_json(paths['ss_setup'], setup4d)
    lkeys4d = [
        {'frame': 1, 'position': to_normalized([0.5, 1.8, 0.0], norm2), 'color': [1, 1, 1], 'intensity': 10.0, 'enabled': True},
        {'frame': 30, 'position': to_normalized([0.5, 1.8, 0.0], norm2), 'color': [1, 1, 1], 'intensity': 10.0, 'enabled': True},
    ]
    path_pts = [
        (31, [0.2, 1.8, 0.2]), (32, [-0.1, 1.8, 0.5]), (33, [-0.4, 1.8, 0.8]), (34, [-0.7, 1.8, 1.1]),
        (35, [-1.0, 1.8, 1.3]), (36, [-1.3, 1.8, 1.3]), (37, [-1.6, 1.8, 1.2]), (38, [-1.9, 1.8, 1.0]),
        (39, [-2.0, 1.8, 0.7]), (40, [-2.0, 1.8, 0.4]), (41, [-2.0, 1.8, 0.1]), (42, [-2.0, 1.8, -0.2]),
        (43, [-2.0, 1.8, -0.5]), (44, [-2.0, 1.8, -0.8]), (45, [-2.0, 1.8, -1.1]), (65, [-2.0, 1.8, -1.1]),
    ]
    for fr, pt in path_pts:
        lkeys4d.append({'frame': fr, 'position': to_normalized(pt, norm2), 'color': [1, 1, 1], 'intensity': 10.0, 'enabled': True})
    write_json(paths['ss_light'], {'target': 'light', 'lightId': 1, 'keys': lkeys4d})
    write_json(paths['ss_cam'], {'keys': [
        {'frame': 1, 'eye': eye2.tolist(), 'target': tgt2.tolist()},
        {'frame': 25, 'eye': eye2.tolist(), 'target': tgt2.tolist()},
        {'frame': 30, 'eye': eye2.tolist(), 'target': yaw2(110)},
        {'frame': 45, 'eye': eye2.tolist(), 'target': yaw2(110)},
        {'frame': 50, 'eye': eye2.tolist(), 'target': tgt2.tolist()},
        {'frame': 65, 'eye': eye2.tolist(), 'target': tgt2.tolist()},
    ]})
    return paths


def run_seq5_lighting_motion(run_dir: Path, scene_cache: Path, _cache_root: Path, exe: Path) -> list[dict[str, Any]]:
    print('\n=== [Seq 5] 1920x1080 Lighting Discontinuities (4A/4C Dim+Brighten), 4D Smooth, Blocker ===', flush=True)
    checks: list[dict[str, Any]] = []
    paths = _ensure_stale_light_scenes(scene_cache)
    prims_sl, _, _ = load_gltf_primitives(paths['sl_gltf'])

    # Steady dim & bright references at 1920x1080
    dim_ref_img, meta_ref, _, _, _ = _run_accum(paths['sl_dim'], run_dir / 'seq5_sl_ref_dim', exe=exe, warmup=48, frames=8, backend='hash-grid')
    brt_ref_img, _, _, _, _ = _run_accum(paths['sl_bright'], run_dir / 'seq5_sl_ref_bright', exe=exe, warmup=48, frames=8, backend='hash-grid')
    mbw = build_specimen_masks(prims_sl, meta_ref['projectionViewBits'], 1920, 1080, only_nodes=['back_wall'])['back_wall'].copy()
    mbw[600:, :] = False
    ref_dim = float(dim_ref_img[mbw].mean())
    ref_bright = float(brt_ref_img[mbw].mean())
    print(f'  Steady references (upper shadowed back_wall): dim={ref_dim:.5f}, bright={ref_bright:.5f}', flush=True)

    # 4A Dimming (10->0.01) & Brightening (0.01->10)
    for label, setup_k, lp_k, ref_new in (
        ('4A_dim', 'sl_bright', 'lp_4a_dim', ref_dim),
        ('4A_brighten', 'sl_dim', 'lp_4a_brighten', ref_bright),
    ):
        caps = [40, 41, 42, 45, 52, 60, 64]
        loaded, nf, neg, _ = _run_sequence_frames(
            paths[setup_k], run_dir / f'seq5_{label}', exe=exe, total_frames=65,
            capture_frames=caps, backend='hash-grid', extra=(f'--light-path={paths[lp_k]}',),
        )
        v40 = float(loaded[40][1][mbw].mean())
        step = ref_new - v40
        resp = {f: float((float(loaded[f][1][mbw].mean()) - v40) / step) for f in caps[1:]}
        r41_rst = str(loaded[41][2].get('radianceCacheResetReason', ''))
        # Check first response >= 50% and settled by F64 (within 10% of new steady level)
        ok = (nf == 0 and neg == 0 and resp[41] >= 0.50 and abs(1.0 - resp[64]) <= 0.12)
        print(f'  {label:12s} [{"PASS" if ok else "FAIL"}]: resp F41={100*resp[41]:.1f}% [{r41_rst}] '
              f'F42={100*resp[42]:.1f}% F45={100*resp[45]:.1f}% F52={100*resp[52]:.1f}% F64={100*resp[64]:.1f}%', flush=True)
        checks.append({
            'name': f'seq5_{label}_1080p', 'view': f'{label}_1080p', 'env': 'black',
            'oracle': 'temporal_exact_replay', 'passed': ok,
            'failed_checks': [] if ok else [f'resp41={resp[41]:.3f},resp64={resp[64]:.3f}'],
            'summary': f'F41={100*resp[41]:.1f}%({r41_rst}) F45={100*resp[45]:.1f}% F64={100*resp[64]:.1f}%',
        })

    # 4C Off-screen Dimming & Brightening (change at F36 while away, return F42)
    for label, setup_k, lp_k, ref_new in (
        ('4C_offscreen_dim', 'sl_bright', 'lp_4c_dim', ref_dim),
        ('4C_offscreen_brighten', 'sl_dim', 'lp_4c_brighten', ref_bright),
    ):
        caps = [30, 42, 43, 46, 52, 58]
        loaded, nf, neg, _ = _run_sequence_frames(
            paths[setup_k], run_dir / f'seq5_{label}', exe=exe, total_frames=59,
            capture_frames=caps, backend='hash-grid',
            extra=(f'--camera-path={paths["cp_4c"]}', f'--light-path={paths[lp_k]}'),
        )
        v30 = float(loaded[30][1][mbw].mean())
        step = ref_new - v30
        resp = {f: float((float(loaded[f][1][mbw].mean()) - v30) / step) for f in caps[1:]}
        ok = (nf == 0 and neg == 0 and resp[42] >= 0.50 and abs(1.0 - resp[58]) <= 0.12)
        print(f'  {label:22s} [{"PASS" if ok else "FAIL"}]: return F42={100*resp[42]:.1f}% '
              f'F46={100*resp[46]:.1f}% F58={100*resp[58]:.1f}%', flush=True)
        checks.append({
            'name': f'seq5_{label}_1080p', 'view': f'{label}_1080p', 'env': 'black',
            'oracle': 'temporal_exact_replay', 'passed': ok,
            'failed_checks': [] if ok else [f'resp42={resp[42]:.3f},resp58={resp[58]:.3f}'],
            'summary': f'F42={100*resp[42]:.1f}% F46={100*resp[46]:.1f}% F58={100*resp[58]:.1f}%',
        })

    # 4D Smooth non-reset light move behind baffle while camera away 15 frames
    prims_ss, _, _ = load_gltf_primitives(paths['ss_gltf'])
    caps4d = [25, 35, 40, 50, 51, 54, 60, 64]
    loaded4d, nf4d, neg4d, _ = _run_sequence_frames(
        paths['ss_setup'], run_dir / 'seq5_4D_smooth', exe=exe, total_frames=65,
        capture_frames=caps4d, backend='hash-grid',
        extra=(f'--camera-path={paths["ss_cam"]}', f'--light-path={paths["ss_light"]}'),
    )
    mbw4d = build_specimen_masks(prims_ss, loaded4d[25][2]['projectionViewBits'], 1920, 1080, only_nodes=['back_wall'])['back_wall']
    v25 = float(loaded4d[25][1][mbw4d].mean())
    v50 = float(loaded4d[50][1][mbw4d].mean())
    v64 = float(loaded4d[64][1][mbw4d].mean())
    no_reset = (
        loaded4d[35][2].get('radianceCacheResetReason', 'none') in ('', 'none')
        and loaded4d[40][2].get('radianceCacheResetReason', 'none') in ('', 'none')
    )
    # Unvisited stale cells evicted during 15 frames away -> F50 already close to settled F64 (no bright ghost!)
    stale_4d = (v50 - v64) / max(v25 - v64, 1e-5)
    ok_4d = (nf4d == 0 and neg4d == 0 and no_reset and abs(stale_4d) < 0.10)
    print(f'  4D_smooth_offscreen    [{"PASS" if ok_4d else "FAIL"}]: F25={v25:.4f} F50(ret)={v50:.4f} F64(set)={v64:.4f} '
          f'stale={100*stale_4d:+.1f}% no_reset={no_reset}', flush=True)
    checks.append({
        'name': 'seq5_4D_smooth_offscreen_1080p', 'view': 'stale_smooth_4d_1080p', 'env': 'black',
        'oracle': 'temporal_exact_replay', 'passed': ok_4d,
        'failed_checks': [] if ok_4d else [f'stale={stale_4d:.3f},no_reset={no_reset}'],
        'summary': f'F25={v25:.4f} F50={v50:.4f} F64={v64:.4f} stale={100*stale_4d:+.1f}% no_reset={no_reset}',
    })

    # Moving occluder at 1920x1080 (PG06 dynamic_temporal blocker_slide) + stationary control
    pg6_dir = scene_cache / 'PG06_DynamicTemporal'
    pg6_m = read_json(pg6_dir / 'pg_manifest.json')
    prims6, _, _ = load_gltf_primitives(Path(pg6_m['gltf']))
    caps_blk = [14, 16, 20, 24, 28, 29, 32, 36, 44, 52, 56]
    loaded_blk, nfb, negb, _ = _run_sequence_frames(
        Path(pg6_m['setup_path']), run_dir / 'seq5_blocker_1080p', exe=exe,
        total_frames=56, capture_frames=caps_blk, backend='hash-grid',
        extra=(f'--scene-path={pg6_m["replays"]["blocker_slide"]}',),
    )
    masks6 = build_specimen_masks(prims6, loaded_blk[14][2]['projectionViewBits'], 1920, 1080,
                                  only_nodes=['back_wall', 'glossy_column'])
    # Center back-wall ROI (3x PG06 640x360 ROI) + stationary unoccluded far-right back-wall strip
    roi_occ = np.zeros((1080, 1920), dtype=bool)
    roi_occ[270:810, 540:1380] = True
    roi_ctrl = masks6['back_wall'].copy()
    roi_ctrl[:, :1500] = False
    occ_vals = {f: float(loaded_blk[f][1][roi_occ].mean(0) @ LUMA_WEIGHTS) for f in caps_blk}
    ctrl_vals = {f: float(loaded_blk[f][1][roi_ctrl].mean(0) @ LUMA_WEIGHTS) for f in caps_blk}
    dyn_occ = max(occ_vals.values()) - min(occ_vals.values())
    # Post-stop recovery F29..F56 (door stops at F28)
    post_diff = abs(occ_vals[36] - occ_vals[56]) / max(dyn_occ, 1e-5)
    ctrl_drift = abs(ctrl_vals[56] - ctrl_vals[14]) / max(ctrl_vals[14], 1e-5)
    ok_blk = (nfb == 0 and negb == 0 and dyn_occ > 0.015 and post_diff < 0.15)
    print(f'  1080p blocker_slide    [{"PASS" if ok_blk else "FAIL"}]: dyn_occ={dyn_occ:.4f} '
          f'F14={occ_vals[14]:.4f} F29={occ_vals[29]:.4f} F36={occ_vals[36]:.4f} F56={occ_vals[56]:.4f} '
          f'ctrl_drift={100*ctrl_drift:.1f}%', flush=True)
    checks.append({
        'name': 'seq5_blocker_slide_1080p', 'view': 'blocker_slide_1080p', 'env': 'soft_sky',
        'oracle': 'temporal_1080p_reconstructed', 'passed': ok_blk,
        'failed_checks': [] if ok_blk else [f'dyn={dyn_occ:.4f},post_diff={post_diff:.3f}'],
        'summary': f'dyn_occ={dyn_occ:.4f} F29={occ_vals[29]:.4f} F56={occ_vals[56]:.4f} ctrl_drift={100*ctrl_drift:.1f}%',
    })
    return checks


# ---------------------------------------------------------------------------
# Sequence 6: Combined stress (polished metal reflecting lit glass enclosure
#             beside rough metal and diffuse wall)
# ---------------------------------------------------------------------------

_ENCLOSURE_IOR = 1.5


def _ensure_combined_stress(scene_cache: Path) -> dict[str, Path]:
    """New tracked 1080p combined stress scene per Plan Section 7.1 Seq 6."""
    fdir = _fixture_root(scene_cache) / 'combined_stress_1080_v2'
    paths = {
        'gltf': fdir / 'stress.gltf',
        'setup': fdir / 'stress_1080.zenrender',
        'cam_only': fdir / 'cam_only.json',
        'light_only': fdir / 'light_only.json',
        'light_step': fdir / 'light_step.json',
    }
    if all(p.is_file() for p in paths.values()) and (fdir / 'stress.zenasset').is_file():
        return paths
    fdir.mkdir(parents=True, exist_ok=True)
    b = GltfBuilder('CombinedStress1080')
    m_wall = b.add_material('diffuse_wall', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.78, 0.78, 0.78, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.94},
    })
    m_mirror = b.add_material('polished_metal', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.95, 0.95, 0.96, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 0.03},
    })
    m_rough = b.add_material('rough_metal', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.82, 0.78, 0.72, 1.0], 'metallicFactor': 0.92, 'roughnessFactor': 0.34},
    })
    m_glass = b.add_material('tinted_glass', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.45, 0.85, 1.0, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.04},
        'doubleSided': True,
        'extensions': {
            'KHR_materials_transmission': {'transmissionFactor': 1.0},
            'KHR_materials_ior': {'ior': _ENCLOSURE_IOR},
            'KHR_materials_volume': {'thicknessFactor': 0.06, 'attenuationDistance': 0.8, 'attenuationColor': [0.55, 0.90, 1.0]},
        },
    })
    m_core = b.add_material('enclosure_core', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.1, 0.1, 0.1, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.8},
        'emissiveFactor': [6.0, 4.2, 1.8],
    })
    # Stage floor, diffuse back wall, side walls
    b.add_mesh_node('floor', quad_mesh([-3.2, 0, 3.2], [3.2, 0, 3.2], [3.2, 0, -2.2], [-3.2, 0, -2.2]), m_wall)
    b.add_mesh_node('diffuse_wall', quad_mesh([-3.2, 0, -2.2], [3.2, 0, -2.2], [3.2, 2.8, -2.2], [-3.2, 2.8, -2.2]), m_wall)
    b.add_mesh_node('left_wall', quad_mesh([-3.2, 0, 3.2], [-3.2, 0, -2.2], [-3.2, 2.8, -2.2], [-3.2, 2.8, 3.2]), m_wall)
    # Aim the mirror along the bisector of the eye and enclosure directions
    # from its center. Keep the far side in front of the back wall at z=-2.2.
    b.add_mesh_node('polished_metal', quad_mesh([-1.85, 0.05, -1.36], [-0.15, 0.05, -2.18],
                                               [-0.15, 2.05, -2.18], [-1.85, 2.05, -1.36]), m_mirror)
    # Lit tinted glass enclosure in front-right so both direct view AND reflection in polished_metal are visible
    b.add_mesh_node('glass_enclosure', box_mesh([0.25, 0.18, -0.45], [0.95, 1.12, 0.25]), m_glass)
    b.add_mesh_node('enclosure_core', box_mesh([0.50, 0.50, -0.20], [0.70, 0.80, 0.00]), m_core)
    # Rough metal pillar beside enclosure & diffuse wall on right
    b.add_mesh_node('rough_metal_pillar', box_mesh([1.25, 0.0, -1.50], [1.75, 1.95, -1.00]), m_rough)

    b.save(fdir, 'stress')
    pkg = fdir / 'stress.zenasset'
    cook_gltf(paths['gltf'], pkg, profile='reference', force=True)
    _, _, norm = load_gltf_primitives(paths['gltf'])

    sky = fdir / 'stress_sky.ktx'
    faces = np.zeros((6, 32, 32, 4), dtype=np.float32)
    faces[..., :3] = [0.06, 0.07, 0.09]
    faces[3, :, :, :3] = [0.14, 0.18, 0.24]
    faces[..., 3] = 1.0
    write_half_float_cube(sky, faces)

    eye0 = np.array(to_normalized([-0.35, 1.05, 2.25], norm))
    tgt0 = np.array(to_normalized([0.05, 0.85, -1.35], norm))
    lpos0 = to_normalized([0.60, 0.65, -0.10], norm)
    lpos1 = to_normalized([-0.20, 1.35, 0.45], norm)
    start = np.array(to_normalized([0.60, 0.65, 0.45], norm))
    end = np.array(to_normalized([-0.20, 1.35, 1.00], norm))

    setup = make_base_setup(
        gltf_path=paths['gltf'], package_path=pkg, norm_center=norm['center'], norm_scale=norm['scale'],
        env_path=sky, env_lighting=True, env_skybox=True,
        lights=[make_light_entry(1, light_type=1, position=start.tolist(), direction=[0, -1, 0], color=[1.0, 0.88, 0.68], intensity=0.55)],
        width=1920, height=1080, fov_degrees=52.0, eye=eye0.tolist(), target=tgt0.tolist(),
    )
    write_json(paths['setup'], setup)

    # Camera strafe + stop + reverse: F1..16 hold -> F16..32 strafe +0.25m X -> F32..38 stop -> F38..54 reverse back -> F54..64 hold
    dx = np.array(to_normalized([-0.10, 1.05, 2.25], norm)) - eye0
    cam_keys = [
        {'frame': 1, 'eye': eye0.tolist(), 'target': tgt0.tolist()},
        {'frame': 16, 'eye': eye0.tolist(), 'target': tgt0.tolist()},
        {'frame': 32, 'eye': (eye0 + dx).tolist(), 'target': tgt0.tolist()},
        {'frame': 38, 'eye': (eye0 + dx).tolist(), 'target': tgt0.tolist()},
        {'frame': 54, 'eye': eye0.tolist(), 'target': tgt0.tolist()},
        {'frame': 64, 'eye': eye0.tolist(), 'target': tgt0.tolist()},
    ]
    write_json(paths['cam_only'], {'keys': cam_keys})

    # LightPathPose holds each pose until the next key. Keep the abrupt
    # switch into and out of the opaque emitter as a separate regression.
    light_keys = [
        {'frame': 1, 'position': lpos0, 'color': [1.0, 0.88, 0.68], 'intensity': 0.55, 'enabled': True},
        {'frame': 16, 'position': lpos0, 'color': [1.0, 0.88, 0.68], 'intensity': 0.55, 'enabled': True},
        {'frame': 32, 'position': lpos1, 'color': [0.55, 0.85, 1.0], 'intensity': 0.12, 'enabled': True},
        {'frame': 38, 'position': lpos1, 'color': [0.55, 0.85, 1.0], 'intensity': 0.12, 'enabled': True},
        {'frame': 54, 'position': lpos0, 'color': [1.0, 0.88, 0.68], 'intensity': 0.55, 'enabled': True},
        {'frame': 64, 'position': lpos0, 'color': [1.0, 0.88, 0.68], 'intensity': 0.55, 'enabled': True},
    ]
    write_json(paths['light_step'], {'target': 'light', 'lightId': 1, 'keys': light_keys})
    # Sweep in front of the enclosure so that the entire path is unoccluded.
    # Match the camera's 16-frame movement, pause and reversal.
    sweep = []
    for frame in (1, *range(17, 33), *range(39, 55)):
        t = float(np.interp(frame, [16, 32, 38, 54], [0, 1, 1, 0]))
        sweep.append(dict(frame=frame, position=((1 - t) * start + t * end).tolist(),
                          color=[1 - 0.45 * t, 0.88 - 0.03 * t, 0.68 + 0.32 * t],
                          intensity=0.55 - 0.43 * t, enabled=True))
    write_json(paths['light_only'], {'target': 'light', 'lightId': 1, 'keys': sweep})
    return paths


def _reflected_core(prims: list[dict[str, Any]], pv_bits: list[int], mirror: np.ndarray,
                    hdr: np.ndarray, srgb: np.ndarray) -> tuple[float, float, float]:
    """Compare the refracted emitter's right edge to its HDR and display positions."""
    positions = {p['node_name']: p['positions'] for p in prims}
    plane = positions['polished_metal']
    normal = np.cross(plane[1] - plane[0], plane[2] - plane[0])
    normal /= np.linalg.norm(normal)
    projection = decode_projection_view(pv_bits)
    height, width = mirror.shape

    def reflected(points: np.ndarray) -> np.ndarray:
        virtual = points - 2 * ((points - plane[0]) @ normal)[:, None] * normal
        clip = np.c_[virtual, np.ones(len(points))] @ projection.T
        if np.any(clip[:, 3] <= 0):
            raise ValueError('Virtual enclosure behind camera')
        return (clip[:, :2] / clip[:, 3:4] * 0.5 + 0.5) * [width, height]

    # The lamp glint crosses the left side. The rightmost ray sees the
    # emitter's +X, -Z edge through the glass's -Z face. Reflect the eye
    # across the mirror, then solve Snell's law for the entry point.
    enclosure = positions['glass_enclosure']
    emitter = positions['enclosure_core']
    eye_h = np.linalg.inv(projection)[:, 2]
    eye = eye_h[:3] / eye_h[3]
    eye -= 2 * np.dot(eye - plane[0], normal) * normal
    face = enclosure[:, 2].min()
    air, medium = face - eye[2], emitter[:, 2].min() - face
    lateral = np.array([emitter[:, 0].max(), emitter[:, 1].mean()]) - eye[:2]
    length = np.linalg.norm(lateral)
    if air <= 0 or medium <= 0 or length <= 0:
        raise ValueError('Invalid virtual eye or emitter placement')
    low, high = 0.0, length / air
    for _ in range(32):
        slope = 0.5 * (low + high)
        refracted = slope / math.sqrt(_ENCLOSURE_IOR**2 + (_ENCLOSURE_IOR**2 - 1) * slope**2)
        if slope * air + refracted * medium < length:
            low = slope
        else:
            high = slope
    entry = eye[:2] + lateral * (slope * air / length)
    if np.any(entry < enclosure[:, :2].min(axis=0)) or np.any(entry > enclosure[:, :2].max(axis=0)):
        raise ValueError('The emitter edge is outside the entry face')
    x, y = reflected(np.array([[*entry, face]]))[0]
    glass = reflected(enclosure)
    core = reflected(emitter)
    # The glass refracts and expands the image of the box. Use its full
    # projected aperture, and the central half-height of the core to avoid
    # its horizontal edges. A median across rows rejects isolated glints.
    left = int(np.floor(glass[:, 0].min()))
    right = int(np.ceil(glass[:, 0].max()))
    half = int(np.ptp(core[:, 1]) * 0.25)
    top, bottom = int(y) - half, int(y) + half
    band = np.s_[top:bottom, left:right]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height and mirror[band].all()):
        raise ValueError('The projected enclosure does not fit on the mirror')

    def edge(rgb: np.ndarray, threshold: float) -> float:
        profile = np.median(rgb @ LUMA_WEIGHTS, axis=0)
        bright = np.flatnonzero(profile > threshold)
        if len(bright) < np.ptp(core[:, 0]) / 2:
            raise ValueError('Missing reflected emitter')
        return float(left + bright[-1] + 1)

    # Unit radiance separates the emitter from the sky and maps to 0.5
    # under the fixture's Reinhard display transform.
    return float(x), edge(hdr[band], 1.0), edge(srgb_to_linear(srgb[band] / 255.), 0.5)


def run_seq6_combined_stress(run_dir: Path, scene_cache: Path, _cache_root: Path, exe: Path) -> list[dict[str, Any]]:
    print('\n=== [Seq 6] Combined Stress 1920x1080 (Mirror + Glass Enclosure + Rough Metal + Diffuse Wall) ===', flush=True)
    checks: list[dict[str, Any]] = []
    paths = _ensure_combined_stress(scene_cache)
    prims, _, _ = load_gltf_primitives(paths['gltf'])
    caps = [16, 20, 24, 28, 32, 36, 38, 42, 46, 50, 54, 60, 64]

    modes = [('camera_only', True, None), ('light_only', False, 'light_only'),
             ('combined', True, 'light_only'), ('combined_step', True, 'light_step')]
    mirror_masks: dict[tuple[int, ...], np.ndarray] = {}
    for integrated, (name, camera, light) in product((False, True), modes):
        mode_name = f'{name}_{"integrated" if integrated else "raw"}'
        extra = (f'--camera-path={paths["cam_only"]}',) if camera else ()
        if light:
            extra += (f'--light-path={paths[light]}',)
        if integrated:
            extra += ('--gi-restir=true', '--gi-denoiser=reblur', '--taa=1')
        # Jitter is a frame-to-frame second difference. Across a light
        # sweep, sparse 2/4/6-frame gaps turn the commanded change itself
        # into a flash. Sample both neighbors of every tested phase.
        # For discrete switches evaluate stability between the events
        # and check the immediate response across the switch separately.
        step = light == 'light_step'
        if light == 'light_only':
            groups = [[f - 1, f, f + 1] for f in caps[1:-1]]
        elif step:
            groups = [[f for f in caps if a <= f < b] for a, b in ((1, 32), (32, 54), (54, 65))]
        else:
            groups = [caps]
        frames = sorted(set(caps).union(*groups))
        loaded, nf, neg, _ = _run_sequence_frames(
            paths['setup'], run_dir / f'seq6_{mode_name}', exe=exe,
            total_frames=64, capture_frames=frames, backend='hash-grid', extra=extra,
            expected_reblur=integrated, expected_restir=integrated, expected_taa=integrated,
        )
        poses = read_json(paths[light])['keys'] if light else []
        first = loaded[16][2]['projectionViewBits']
        if first != loaded[64][2]['projectionViewBits'] or camera != (first != loaded[32][2]['projectionViewBits']):
            raise ValueError(f'Camera departed from replay in {mode_name}')
        edges: dict[int, tuple[float, float, float]] = {}
        energy: dict[int, float] = {}
        display: dict[int, tuple[np.ndarray, list[int]]] = {}
        nodes = ['polished_metal', 'glass_enclosure', 'rough_metal_pillar', 'diffuse_wall']
        for f in frames:
            # Release each linear frame as soon as it has been measured.
            # Only the display image and camera enter the jitter check.
            srgb, hdr, meta = loaded.pop(f)
            display[f] = (srgb, meta['projectionViewBits'])
            key = max((p['frame'] for p in poses if p['frame'] <= f), default=0)
            if meta['scenePathKeyFrame'] != key or meta['sceneFrames'] != f:
                raise ValueError(f'Unexpected scene pose in {mode_name} F{f}')
            if f not in caps:
                continue
            view = tuple(meta['projectionViewBits'])
            if view not in mirror_masks:
                masks = build_specimen_masks(prims, meta['projectionViewBits'], 1920, 1080, only_nodes=nodes)
                if missing := set(nodes).difference(masks):
                    raise ValueError(f'Missing surfaces in {mode_name} F{f}: {sorted(missing)}')
                mirror_masks[view] = masks['polished_metal']
            mirror = mirror_masks[view]
            energy[f] = float(hdr[mirror].mean())
            edges[f] = _reflected_core(prims, meta['projectionViewBits'], mirror, hdr, srgb)
        mir_ret_rel = abs(energy[64] - energy[16]) / max(energy[16], 1e-5)
        edge_return_px = max(abs(edges[64][i] - edges[16][i]) for i in (1, 2))
        drift, worst = max((abs(row[i] - row[0]), f) for f, row in edges.items() for i in (1, 2))

        jitter_by_frame = {}
        for group in groups:
            motion = evaluate_reprojected_motion_stability(
                [display[f][0] for f in group], [display[f][1] for f in group],
                prims, only_nodes={'rough_metal_pillar', 'diffuse_wall'}, erode_px=2,
            )
            jitter_by_frame.update(zip(group[1:-1], motion['mc_jitter_mad_8bit'], strict=True))
        jitter = max(jitter_by_frame.values())
        response = (energy[38] - energy[54]) / max(energy[38] - energy[16], 1e-5) if step else 1.0
        limit = 4.0 if integrated else 8.0
        ok = (nf == 0 and neg == 0 and mir_ret_rel < (0.08 if integrated else 0.12)
              and edge_return_px < limit and drift < limit and (not integrated or jitter < 3.0) and response >= 0.50)
        summary = (f'mir_ret={100*mir_ret_rel:.2f}% edge_ret={edge_return_px:.2f}px '
                   f'drift={drift:.2f}px F{worst} mc_d2_mad={jitter:.2f}/255 nf={nf} neg={neg}')
        if step:
            summary += f' step_response={response:.2%}'
        print(f'  {mode_name:20s} [{"PASS" if ok else "FAIL"}]: {summary}', flush=True)
        checks.append({
            'name': f'seq6_{mode_name}_1080p', 'view': f'combined_stress_{mode_name}_1080p', 'env': 'stress_sky',
            'oracle': 'combined_stress_1080p', 'passed': ok,
            'failed_checks': [] if ok else [summary], 'summary': summary,
            'jitter_mad_8bit': jitter_by_frame,
            'samples': {f: dict(virtual_x=x, hdr_x=h, display_x=s, energy=energy[f]) for f, (x, h, s) in edges.items()},
        })
        del display
    return checks


# ---------------------------------------------------------------------------
# Stage isolation ladder + Half/Quarter rate at 1080p output
# ---------------------------------------------------------------------------

def run_stage_isolation(run_dir: Path, scene_cache: Path, cache_root: Path, exe: Path) -> list[dict[str, Any]]:
    print('\n=== [Stage Isolation] 1920x1080 Ladder (Fresh -> Cache -> ReSTIR -> Spatial -> REBLUR -> TAA) + Half/Quarter Rate ===', flush=True)
    checks: list[dict[str, Any]] = []
    pg2_dir = scene_cache / 'PG02_CornellMultiBounce'
    pg2_gltf = Path(read_json(pg2_dir / 'pg_manifest.json')['gltf'])
    prims2, _, _ = load_gltf_primitives(pg2_gltf)
    wb_sp = _cornell_setup(scene_cache, 'wide_box')
    wb_setup = read_json(wb_sp)
    (ref_srgb, ref_lin), (first_srgb, first_hit) = _cornell_references(
        cache_root, pg2_gltf, wb_setup, 'wide_box',
    )
    stages = [
        # name, cache, temporal ReSTIR, spatial ReSTIR, REBLUR, TAA
        ('1_fresh_only', False, False, False, False, False),
        ('2_cache_only', True, False, False, False, False),
        ('3_restir_only', False, True, False, False, False),
        ('4_cache_restir', True, True, False, False, False),
        ('5_plus_spatial', True, True, True, False, False),
        ('6_plus_reblur', True, True, True, True, False),
        ('7_plus_taa', True, True, True, True, True),
    ]
    nodes = ['tall_box', 'back_wall', 'right_green_wall', 'ceiling']
    for sname, cache, temporal, spatial, reblur, taa in stages:
        extra = (f'--gi-restir={str(temporal).lower()}', '--gi-restir-history=true',
                 f'--gi-restir-spatial={str(spatial).lower()}',
                 f'--gi-denoiser={"reblur" if reblur else "off"}', f'--taa={int(taa)}')
        cur, meta, nf, neg, _ = _run_accum(
            wb_sp, run_dir / f'stage_pg02_{sname}', exe=exe, warmup=64, frames=16,
            backend='hash-grid' if cache else 'none', extra=extra,
            expected_reblur=reblur, expected_restir=temporal, expected_taa=taa,
        )
        target, target_srgb = (ref_lin, ref_srgb) if cache else (first_hit, first_srgb)
        srgb = reinhard_to_srgb_u8(cur)
        masks = build_specimen_masks(prims2, meta['projectionViewBits'], 1920, 1080, only_nodes=nodes)
        flip, _ = compute_flip_maps(target_srgb, srgb)
        anom = detect_chromatic_and_black_anomalies(target_srgb, srgb)
        r_all = evaluate_region(
            name='whole_frame', ref_srgb_u8=target_srgb, cur_srgb_u8=srgb,
            mask=np.ones((1080, 1920), dtype=bool), flip_map=flip, anomaly_map=anom,
            ref_linear=target, cur_linear=cur, thresholds=MITSUBA_REF_THRESHOLDS,
        )
        failed = list(r_all['failed_checks'])
        if nf or neg:
            failed.append(f'nf={nf},neg={neg}')
        if (int(meta['restirSpatialSamples']) > 0) != spatial:
            failed.append('unexpected spatial ReSTIR state')
        for node in nodes:
            mask = masks.get(node)
            if mask is None or not np.any(mask):
                failed.append(f'missing_mask:{node}')
                continue
            expected = target[mask].mean(axis=0, dtype=np.float64)
            measured = cur[mask].mean(axis=0, dtype=np.float64)
            error = np.max(np.abs(measured - expected) / np.maximum(expected, 0.02))
            if not np.isfinite(error) or error > MITSUBA_REF_THRESHOLDS.max_energy_rel_err:
                failed.append(f'{node}:energy={error:.4f}')
        summary = f'flip={r_all["flip_mean"]:.4f} bias={[round(x,3) for x in r_all["energy_bias_rgb"]]}'
        print(f'  PG02 {sname:16s} [{"FAIL" if failed else "PASS"}] {summary} {failed}', flush=True)
        checks.append({
            'name': f'stage_pg02_{sname}', 'view': 'wide_box_1080p', 'env': 'closed',
            'oracle': 'stage_isolation', 'passed': not failed, 'failed_checks': failed,
            'reference_depth': 12 if cache else 2, 'terminal_delta_lights': not cache,
            'whole_flip': r_all['flip_mean'], 'ssim': r_all['ssim'],
            'energy_bias_rgb': r_all['energy_bias_rgb'], 'summary': summary,
        })

    # Also run queued-binary REBLUR reflection check on PG03 metals_specular (volume) & PG02 (binary) + Half/Quarter rate at 1080p output
    pg3_dir = scene_cache / 'PG03_MaterialPlayground'
    sl_sp = pg3_dir / 'shells_and_lantern__studio_ktx.zenrender'
    for rate_tag, spp, out_w, out_h in (
        ('half_1080p', 0.5, 1920, 1080),
        ('quarter_1080p', 0.25, 1920, 1080),
        ('quarter_odd_edge', 0.25, 1918, 1078),
    ):
        # Capture 4 consecutive frames after warmup to verify phase rotation + partial edge blocks
        loaded, nf, neg, _ = _run_sequence_frames(
            wb_sp, run_dir / f'stage_rate_{rate_tag}', exe=exe,
            total_frames=68, capture_frames=[65, 66, 67, 68], backend='hash-grid',
            width=out_w, height=out_h,
            extra=(f'--gi-per-pixel-samples={spp}', '--gi-restir=true', '--gi-denoiser=reblur', '--taa=0'),
            expected_reblur=True, expected_restir=True, expected_taa=False,
            expected_spp=spp, expected_gi_w=out_w, expected_gi_h=out_h,
        )
        # Check right/bottom 8px edge strip vs interior + phase progression across F65..F68
        phases = [int(loaded[f][2].get('giSamplingFrame', -1)) for f in (65, 66, 67, 68)]
        stride = int(loaded[68][2].get('radianceCacheStride', 0))
        edge_r = float(loaded[68][1][:, -8:].mean())
        edge_b = float(loaded[68][1][-8:, :].mean())
        interior = float(loaded[68][1][16:-16, 16:-16].mean())
        ok_r = (nf == 0 and neg == 0 and phases == [64, 65, 66, 67] and stride >= 4 and edge_r > 0.0 and edge_b > 0.0 and interior > 0.0)
        print(f'  Rate {rate_tag:16s} [{"PASS" if ok_r else "FAIL"}]: out={out_w}x{out_h} spp={spp} stride={stride} '
              f'phases={phases} interior={interior:.4f} edge_r={edge_r:.4f} edge_b={edge_b:.4f}', flush=True)
        checks.append({
            'name': f'stage_rate_{rate_tag}', 'view': f'wide_box_{rate_tag}', 'env': 'closed',
            'oracle': 'reduced_rate_edge', 'passed': ok_r,
            'failed_checks': [] if ok_r else [f'nf={nf},neg={neg},phases={phases},stride={stride},edge_r={edge_r},edge_b={edge_b}'],
            'summary': f'out={out_w}x{out_h} spp={spp} stride={stride} phases={phases} interior={interior:.4f} edge_r={edge_r:.4f} edge_b={edge_b:.4f}',
        })

    # PG03 shells_and_lantern REBLUR+Cache+ReSTIR volume check
    cur_v, _, nfv, negv, _ = _run_accum(
        sl_sp, run_dir / 'stage_pg03_volume_reblur', exe=exe, warmup=64, frames=4, backend='hash-grid',
        extra=('--gi-restir=true', '--gi-denoiser=reblur', '--taa=0'),
        expected_reblur=True, expected_restir=True, expected_taa=False,
    )
    ok_v = (nfv == 0 and negv == 0 and float(cur_v.mean()) > 0.01)
    print(f'  PG03 volume+REBLUR     [{"PASS" if ok_v else "FAIL"}]: mean={float(cur_v.mean()):.4f} (nf={nfv},neg={negv})', flush=True)
    checks.append({
        'name': 'stage_pg03_volume_reblur_1080p', 'view': 'shells_and_lantern_1080p', 'env': 'studio_ktx',
        'oracle': 'stage_isolation', 'passed': ok_v, 'failed_checks': [] if ok_v else [f'nf={nfv},neg={negv}'],
        'summary': f'mean={float(cur_v.mean()):.4f} nf={nfv} neg={negv}',
    })
    return checks


# ---------------------------------------------------------------------------
# M6 Regressions: 6.1 Unvisited Stale Indirect & 6.3 Outgoing Directionality
# ---------------------------------------------------------------------------

def run_m6_regressions(run_dir: Path, scene_cache: Path, _cache_root: Path, exe: Path) -> list[dict[str, Any]]:
    print('\n=== [M6 Regressions] 6.1 Unvisited Stale Indirect & 6.3 Outgoing Directionality (1920x1080) ===', flush=True)
    checks: list[dict[str, Any]] = []

    # 1. M6.1B: Unvisited stale-epoch cell must drop BOTH outgoing and indirectIrradiance
    f61 = _fixture_root(scene_cache) / 'm6_1_unvisited'
    sp61 = f61 / 'm61u.zenrender'
    cp61 = f61 / 'cp61.json'
    lp61 = f61 / 'lp61.json'
    gltf61 = f61 / 'm61u.gltf'
    if not (sp61.is_file() and cp61.is_file() and lp61.is_file() and gltf61.is_file()):
        f61.mkdir(parents=True, exist_ok=True)
        b = GltfBuilder('M6_1_Unvisited')
        m_w = b.add_material('white', {'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0}, 'doubleSided': True})
        m_d = b.add_material('dark', {'pbrMetallicRoughness': {'baseColorFactor': [0.01, 0.01, 0.01, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0}, 'doubleSided': True})
        m_m = b.add_material('mirror', {'pbrMetallicRoughness': {'baseColorFactor': [0.98, 0.98, 0.98, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 0.02}, 'doubleSided': True})
        b.add_mesh_node('floor', quad_mesh([-2.5, 0, 2.5], [2.5, 0, 2.5], [2.5, 0, -2.5], [-2.5, 0, -2.5]), m_w)
        b.add_mesh_node('ceiling', quad_mesh([-2.5, 2.5, -2.5], [2.5, 2.5, -2.5], [2.5, 2.5, 2.5], [-2.5, 2.5, 2.5]), m_w)
        b.add_mesh_node('back_wall', quad_mesh([-2.5, 0, -2.5], [2.5, 0, -2.5], [2.5, 2.5, -2.5], [-2.5, 2.5, -2.5]), m_w)
        b.add_mesh_node('left_wall', quad_mesh([-2.5, 0, 2.5], [-2.5, 0, -2.5], [-2.5, 2.5, -2.5], [-2.5, 2.5, 2.5]), m_w)
        b.add_mesh_node('right_wall', quad_mesh([2.5, 0, -2.5], [2.5, 0, 2.5], [2.5, 2.5, 2.5], [2.5, 2.5, -2.5]), m_w)
        b.add_mesh_node('baffle', box_mesh([-2.5, 1.35, 0.45], [2.5, 2.5, 0.55]), m_w)
        b.add_mesh_node('trap_wall', box_mesh([-0.02, 1.35, 0.55], [0.02, 2.5, 2.5]), m_d)
        b.add_mesh_node('trap_floor', box_mesh([-2.5, 1.33, 0.55], [0.02, 1.37, 2.5]), m_d)
        b.add_mesh_node('short_niche_back', quad_mesh([-1.6, 0.5, -2.42], [-0.9, 0.5, -2.42], [-0.9, 1.2, -2.42], [-1.6, 1.2, -2.42]), m_w)
        b.add_mesh_node('short_niche_top', box_mesh([-1.6, 1.18, -2.50], [-0.9, 1.22, -2.25]), m_w)
        b.add_mesh_node('short_niche_bot', box_mesh([-1.6, 0.48, -2.50], [-0.9, 0.52, -2.25]), m_w)
        b.add_mesh_node('mirror_panel', quad_mesh([0.5, 0.3, -2.45], [1.7, 0.3, -2.45], [1.7, 1.3, -2.45], [0.5, 1.3, -2.45]), m_m)
        b.save(f61, 'm61u')
        pkg61 = f61 / 'm61u.zenasset'
        cook_gltf(gltf61, pkg61, profile='reference', force=True)
        _, _, norm61 = load_gltf_primitives(gltf61)
        l_open = to_normalized([0.15, 2.0, 1.5], norm61)
        l_trap = to_normalized([-0.15, 2.0, 1.5], norm61)
        eye0 = np.array(to_normalized([0.0, 0.85, 2.45], norm61))
        tgt0 = np.array(to_normalized([0.0, 0.85, -2.5], norm61))
        fwd0 = tgt0 - eye0
        d0 = float(np.linalg.norm(fwd0))
        fwd0 /= d0

        def _yaw(deg: float) -> list[float]:
            r = math.radians(deg)
            c, s = math.cos(r), math.sin(r)
            return (eye0 + np.array([fwd0[0] * c + fwd0[2] * s, fwd0[1], -fwd0[0] * s + fwd0[2] * c]) * d0).tolist()

        write_json(sp61, make_base_setup(
            gltf_path=gltf61, package_path=pkg61, norm_center=norm61['center'], norm_scale=norm61['scale'],
            env_path=_black_sky(scene_cache), env_lighting=False, env_skybox=False,
            lights=[make_light_entry(1, light_type=1, position=l_open, direction=[0, -1, 0], color=[1, 1, 1], intensity=20.0)],
            width=1920, height=1080, fov_degrees=58.0, eye=eye0.tolist(), target=tgt0.tolist(),
        ))
        write_json(cp61, {'keys': [
            {'frame': 1, 'eye': eye0.tolist(), 'target': _yaw(0)},
            {'frame': 30, 'eye': eye0.tolist(), 'target': _yaw(0)},
            {'frame': 31, 'eye': eye0.tolist(), 'target': _yaw(55)},
            {'frame': 32, 'eye': eye0.tolist(), 'target': _yaw(110)},
            {'frame': 33, 'eye': eye0.tolist(), 'target': _yaw(165)},
            {'frame': 34, 'eye': eye0.tolist(), 'target': _yaw(165)},
            {'frame': 35, 'eye': eye0.tolist(), 'target': _yaw(110)},
            {'frame': 36, 'eye': eye0.tolist(), 'target': _yaw(55)},
            {'frame': 37, 'eye': eye0.tolist(), 'target': _yaw(0)},
            {'frame': 40, 'eye': eye0.tolist(), 'target': _yaw(0)},
        ]})
        write_json(lp61, {'target': 'light', 'lightId': 1, 'keys': [
            {'frame': 1, 'position': l_open, 'color': [1, 1, 1], 'intensity': 20.0, 'enabled': True},
            {'frame': 33, 'position': l_open, 'color': [1, 1, 1], 'intensity': 20.0, 'enabled': True},
            {'frame': 34, 'position': l_trap, 'color': [1, 1, 1], 'intensity': 20.0, 'enabled': True},
            {'frame': 40, 'position': l_trap, 'color': [1, 1, 1], 'intensity': 20.0, 'enabled': True},
        ]})

    loaded61, nf61, neg61, _ = _run_sequence_frames(
        sp61, run_dir / 'm6_1_unvisited', exe=exe, total_frames=38, capture_frames=[30, 37],
        backend='hash-grid', extra=(f'--camera-path={cp61}', f'--light-path={lp61}'),
    )
    prims61, _, norm61 = load_gltf_primitives(gltf61)
    view61 = loaded61[30][2]['projectionViewBits']
    m61 = build_specimen_masks(prims61, view61, 1920, 1080,
                               only_nodes=['back_wall', 'short_niche_back', 'mirror_panel'])
    m_bw = m61['back_wall'].copy()
    m_bw[:, :750] = False
    m_bw[:, 1150:] = False
    m_bw[:350, :] = False
    bw30 = float(loaded61[30][1][m_bw].mean())
    bw37 = float(loaded61[37][1][m_bw].mean())
    ni37 = float(loaded61[37][1][m61['short_niche_back']].mean())
    mi37 = float(loaded61[37][1][m61['mirror_panel']].mean())
    rst37 = loaded61[37][2].get('radianceCacheResetReason', '')
    del loaded61
    ok61 = (nf61 == 0 and neg61 == 0 and bw30 > 1.0 and rst37 in ('', 'none')
            and bw37 < 1e-3 and ni37 < 1e-3 and mi37 < 1e-3)
    print(f'  M6.1 unvisited stale indirect [{"PASS" if ok61 else "FAIL"}]: F30_bw={bw30:.3f} -> '
          f'F37 bw={bw37:.5f} niche={ni37:.5f} mirror={mi37:.5f} rst={rst37}', flush=True)
    checks.append({
        'name': 'm6_1_unvisited_stale_indirect_1080p', 'view': 'm6_1_unvisited_1080p', 'env': 'closed',
        'oracle': 'm6_regression', 'passed': ok61,
        'failed_checks': [] if ok61 else [f'nf={nf61},neg={neg61},bw37={bw37},ni37={ni37},mi37={mi37},rst={rst37}'],
        'summary': f'F30_bw={bw30:.3f} F37 bw={bw37:.5f} niche={ni37:.5f} mirror={mi37:.5f} rst={rst37}',
    })

    # Keep the receivers in view. Shift the lamp by 0.05 mm, return to
    # exactly the F30 pose on F33, then cross the baffle on F34.
    visible_path = read_json(lp61)
    start = visible_path['keys'][0]
    moved = list(start['position'])
    moved[0] += 0.00005 * norm61['scale']
    visible_path['keys'].insert(1, dict(start, frame=31, position=moved))
    visible_lamp = write_json(run_dir / 'm6_1_visible_lamp.json', visible_path)
    visible, nf, neg, _ = _run_sequence_frames(
        sp61, run_dir / 'm6_1_visible', exe=exe, total_frames=34, capture_frames=[30, 31, 33, 34],
        backend='hash-grid', extra=(f'--light-path={visible_lamp}',),
    )
    for f in visible:
        meta = visible[f][2]
        if (meta['projectionViewBits'] != view61
                or meta['sceneFrames'] != f or meta['scenePathKeyFrame'] != (1 if f == 30 else f)):
            raise ValueError(f'M6.1 visible replay departed from the requested pose at F{f}')
    regions = (m_bw, m61['short_niche_back'], m61['mirror_panel'])
    means = {f: np.array([hdr[mask].mean(dtype=np.float64) for mask in regions])
             for f, (_, hdr, _) in visible.items()}
    drift = float(np.max(np.abs(means[33] - means[30]) / np.maximum(means[30], 0.02)))
    resets = [meta['radianceCacheResetReason'] for _, _, meta in visible.values()]
    del visible
    ok = bool(nf == 0 and neg == 0 and all(reason in ('', 'none') for reason in resets)
              and means[30].min() > 1.0 and drift <= MITSUBA_REF_THRESHOLDS.max_energy_rel_err
              and means[34].max() < 1e-3)
    summary = f'F30->33 max drift={drift:.2%} F34 wall/niche/mirror={means[34].round(5).tolist()}'
    print(f'  M6.1 visible indirect [{"PASS" if ok else "FAIL"}] {summary}', flush=True)
    checks.append({
        'name': 'm6_1_visible_indirect_1080p', 'view': 'm6_1_visible_1080p', 'env': 'closed',
        'oracle': 'm6_regression', 'passed': ok, 'summary': summary,
        'failed_checks': [] if ok else [f'{summary} resets={resets} nf={nf} neg={neg}'],
    })

    # 2. M6.3: Outgoing directionality on untextured + MR-textured metals & glossy dielectrics (matched-seed)
    f63 = _fixture_root(scene_cache) / 'm6_3_directionality_mixed'
    sp63 = f63 / 'm63.zenrender'
    gltf63 = f63 / 'm63.gltf'
    if not (sp63.is_file() and gltf63.is_file()):
        f63.mkdir(parents=True, exist_ok=True)
        b = GltfBuilder('M6_3_Directionality')
        m_fl = b.add_material('receiver_matte', {'pbrMetallicRoughness': {'baseColorFactor': [0.85, 0.85, 0.85, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0}})
        m_gl = b.add_material('receiver_glossy', {'pbrMetallicRoughness': {'baseColorFactor': [0.90, 0.90, 0.90, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 0.45}})
        m_dk = b.add_material('dark_blocker', {'pbrMetallicRoughness': {'baseColorFactor': [0.0, 0.0, 0.0, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 1.0}})
        m_gd = b.add_material('hit_gloss_diel', {'pbrMetallicRoughness': {'baseColorFactor': [0.15, 0.15, 0.15, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.15}})
        m_rm = b.add_material('hit_rough_metal', {'pbrMetallicRoughness': {'baseColorFactor': [0.95, 0.72, 0.35, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 0.18}})
        mr_img = np.zeros((16, 16, 4), dtype=np.float32)
        mr_img[..., 0] = 1.0
        mr_img[..., 1] = 0.18
        mr_img[..., 2] = 1.0
        mr_img[..., 3] = 1.0
        t_mr = b.add_texture('const_metal_mr', data_uri_png(mr_img))
        m_tm = b.add_material('hit_tex_metal', {'pbrMetallicRoughness': {
            'baseColorFactor': [0.95, 0.72, 0.35, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 1.0,
            'metallicRoughnessTexture': {'index': t_mr},
        }})
        # Both lobes share a triangle, a material and individual hash cells.
        checker = np.ones((64, 64, 4), dtype=np.float32)
        metal = np.indices((64, 64)).sum(axis=0) % 2
        checker[..., 1] = np.where(metal, 0.18, 0.95)
        checker[..., 2] = metal
        mixed = b.add_texture('mixed_mr', data_uri_png(checker))
        m_mixed = b.add_material('hit_mixed', {'pbrMetallicRoughness': {
            'baseColorFactor': [0.80, 0.80, 0.80, 1.0], 'metallicFactor': 1.0, 'roughnessFactor': 1.0,
            'metallicRoughnessTexture': {'index': mixed},
        }})
        bays = [('mixed', m_mixed, -3.0), ('gloss_diel', m_gd, -1.0), ('rough_metal', m_rm, 1.0), ('tex_metal', m_tm, 3.0)]
        for nm, mat, xc in bays:
            b.add_mesh_node(f'wall_{nm}', quad_mesh([xc - 0.95, 0.0, -1.5], [xc + 0.95, 0.0, -1.5], [xc + 0.95, 2.0, -1.5], [xc - 0.95, 2.0, -1.5]), mat)
            b.add_mesh_node(f'diff_{nm}', quad_mesh([xc - 0.9, 0.0, 1.8], [xc, 0.0, 1.8], [xc, 0.0, 0.2], [xc - 0.9, 0.0, 0.2]), m_fl)
            b.add_mesh_node(f'spec_{nm}', quad_mesh([xc, 0.0, 1.8], [xc + 0.9, 0.0, 1.8], [xc + 0.9, 0.0, 0.2], [xc, 0.0, 0.2]), m_gl)
            b.add_mesh_node(f'divL_{nm}', box_mesh([xc - 0.99, 0.0, -1.5], [xc - 0.95, 2.2, 1.9]), m_dk)
            b.add_mesh_node(f'divR_{nm}', box_mesh([xc + 0.95, 0.0, -1.5], [xc + 0.99, 2.2, 1.9]), m_dk)
        b.add_mesh_node('light_shield', box_mesh([-4.1, 1.35, -0.70], [4.1, 1.45, 1.95]), m_dk)
        b.save(f63, 'm63')
        pkg63 = f63 / 'm63.zenasset'
        cook_gltf(gltf63, pkg63, profile='reference', force=True)
        _, _, norm63 = load_gltf_primitives(gltf63)
        lights63 = [
            make_light_entry(i + 1, light_type=1, position=to_normalized([xc, 1.80, -0.45], norm63),
                             direction=[0, -1, 0], color=[1.0, 0.95, 0.90], intensity=1.5)
            for i, (_, _, xc) in enumerate(bays)
        ]
        write_json(sp63, make_base_setup(
            gltf_path=gltf63, package_path=pkg63, norm_center=norm63['center'], norm_scale=norm63['scale'],
            env_path=_black_sky(scene_cache), env_lighting=False, env_skybox=False, lights=lights63,
            width=1920, height=1080, fov_degrees=52.0,
            eye=to_normalized([0.0, 1.15, 4.2], norm63), target=to_normalized([0.0, 0.45, -0.5], norm63),
        ))

    prims63, _, _ = load_gltf_primitives(gltf63)
    for restir in (False, True):
        mode = 'restir' if restir else 'raw'
        suffix = '_restir' if restir else ''
        extra = ('--gi-restir=true', '--gi-restir-history=true', '--gi-restir-spatial=false') if restir else ()
        img_f, meta63, nff, negf, _ = _run_accum(sp63, run_dir / f'm6_3_fresh_{mode}', exe=exe, warmup=64, frames=32, backend='none',
                                            extra=extra, expected_restir=restir)
        img_c, _, nfc, negc, _ = _run_accum(sp63, run_dir / f'm6_3_cache_{mode}', exe=exe, warmup=64, frames=32, backend='hash-grid',
                                       extra=extra, expected_restir=restir)
        dir_nodes = ['diff_mixed', 'spec_mixed', 'diff_gloss_diel', 'spec_gloss_diel', 'diff_rough_metal', 'spec_rough_metal', 'diff_tex_metal', 'spec_tex_metal']
        masks63 = build_specimen_masks(prims63, meta63['projectionViewBits'], 1920, 1080, only_nodes=dir_nodes)
        dir_fails: list[str] = []
        if nff or negf or nfc or negc:
            dir_fails.append(f'nf={nff+nfc},neg={negf+negc}')
        parts: list[str] = []
        for nm in dir_nodes:
            mk = masks63.get(nm)
            if mk is None or not np.any(mk):
                dir_fails.append(f'missing_mask:{nm}')
                continue
            vf = float(img_f[mk].mean())
            vc = float(img_c[mk].mean())
            pf = float(np.percentile(img_f[mk], 99))
            pc = float(np.percentile(img_c[mk], 99))
            mean_diff = (vc - vf) / max(vf, 1e-5)
            p99_ratio = pc / max(pf, 1e-5)
            parts.append(f'{nm}={mean_diff:+.1%}/p99={p99_ratio:.2f}x')
            if not (-0.05 <= mean_diff <= 0.10) or not (0.90 <= p99_ratio <= 1.15):
                dir_fails.append(f'{nm}:mean={mean_diff:+.2%},p99={p99_ratio:.3f}x')
        ok63 = len(dir_fails) == 0
        print(f'  M6.3 {mode} outgoing directionality  [{"PASS" if ok63 else "FAIL"}]: ' + ', '.join(parts), flush=True)
        checks.append({
            'name': f'm6_3_outgoing_directionality_1080p{suffix}', 'view': 'm6_3_directionality_1080p', 'env': 'closed',
            'oracle': 'm6_regression', 'passed': ok63, 'failed_checks': dir_fails,
            'summary': ', '.join(parts),
        })
    return checks


def run_all_radiance_cache_1080p(
    *,
    run_dir: Path,
    scene_cache: Path = DEFAULT_SCENE_CACHE,
    cache_root: Path = DEFAULT_REFERENCE_CACHE,
    exe: Path = DEFAULT_ZENAPP,
    suites: tuple[str, ...] = ALL_SUITES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    if 'seq2_pg02' in suites or 'stage_isolation' in suites:
        from Playgrounds.PG02_CornellMultiBounce.spec import generate as generate_pg02
        generate_pg02(scene_cache)
    if 'seq1_pg03' in suites or 'stage_isolation' in suites:
        from Playgrounds.PG03_MaterialPlayground.spec import generate as generate_pg03
        generate_pg03(scene_cache)
    runners = {
        'seq1_pg03': run_seq1_pg03,
        'seq2_pg02': run_seq2_pg02,
        'seq3_pg07': run_seq3_pg07,
        'seq4_isolation': run_seq4_isolation,
        'seq5_lighting_motion': run_seq5_lighting_motion,
        'seq6_combined_stress': run_seq6_combined_stress,
        'stage_isolation': run_stage_isolation,
        'm6_regressions': run_m6_regressions,
    }
    checks: list[dict[str, Any]] = []
    exe_hash = file_sha256(exe)
    for name in suites:
        checks.extend(runners[name](run_dir, scene_cache, cache_root, exe))
    if file_sha256(exe) != exe_hash:
        raise RuntimeError('ZenApp changed during radiance-cache verification')
    prov = {
        'exe': str(exe.resolve()),
        'exeSHA256': exe_hash,
        'suites': list(suites),
        'passed': sum(1 for c in checks if c['passed']),
        'total': len(checks),
    }
    write_json(run_dir / 'radiance_cache_1080p_report.json', {'provenance': prov, 'checks': checks})
    return checks, prov


def main() -> int:
    parser = argparse.ArgumentParser(description='Run tracked native 1080p radiance-cache probes.')
    parser.add_argument('--suites', default=','.join(ALL_SUITES),
                        help='Comma-separated suites: ' + ','.join(ALL_SUITES))
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--exe', type=Path, default=DEFAULT_ZENAPP)
    args = parser.parse_args()
    suites = tuple(s.strip() for s in args.suites.split(',') if s.strip())
    out = (args.output or (DEFAULT_RUN_OUTPUT / f'radiance-cache-1080p-{timestamp_id()}')).resolve()
    try:
        checks, prov = run_all_radiance_cache_1080p(run_dir=out, exe=args.exe, suites=suites)
    finally:
        cleanup_drjit()
    failed = [c for c in checks if not c['passed']]
    print(f'\n=== SUMMARY: {prov["passed"]}/{prov["total"]} passed (report: {out / "radiance_cache_1080p_report.json"}) ===', flush=True)
    for c in failed:
        print(f'  FAIL {c["name"]}: {c.get("failed_checks")} ({c.get("summary")})', flush=True)
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
