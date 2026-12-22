"""Per-region & per-specimen visual correctness metrics (NVIDIA FLIP, SSIM, UE5 local/global, anomaly guards)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

try:
    import flip_evaluator
except ImportError:
    flip_evaluator = None


LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


@dataclass(frozen=True)
class MetricThresholds:
    """Pass/fail contract for one masked region or specimen."""
    max_flip_mean: float = 0.08
    max_flip_p99: float = 0.25
    max_energy_rel_err: float = 0.10
    min_ssim: float = 0.92
    max_local_block_err: float = 0.10   # UE5 MaximumLocalError (0..1 fraction of bad pixels in worst 16x16 block)
    max_global_err: float = 0.02        # UE5 MaximumGlobalError (0..1 fraction of bad pixels in mask)
    ue5_channel_tol_8bit: float = 16.0  # Per-channel tolerance in 8-bit sRGB levels before counting as bad
    max_anomaly_fraction: float = 0.001 # Chromatic / black-hole anomaly fraction
    max_anomaly_pixels: int = 5
    max_srgb_rmse: float = 12.0
    max_p995_8bit: float = 36.0
    check_energy: bool = True
    check_ssim: bool = True
    check_local_global: bool = True


MITSUBA_REF_THRESHOLDS = MetricThresholds(
    max_flip_mean=0.095,
    max_flip_p99=0.30,
    max_energy_rel_err=0.12,
    min_ssim=0.90,
    max_local_block_err=0.20,
    max_global_err=0.05,
    ue5_channel_tol_8bit=24.0,
    max_anomaly_fraction=0.002,
    max_anomaly_pixels=8,
    max_srgb_rmse=16.0,
    max_p995_8bit=48.0,
)


# Compact Magma colormap control points (matplotlib/NVIDIA FLIP standard) for instant single-pass visualization.
_MAGMA_ANCHORS = np.array([
    [0.001, 0.000, 0.014],
    [0.110, 0.063, 0.267],
    [0.316, 0.071, 0.485],
    [0.504, 0.147, 0.506],
    [0.716, 0.215, 0.475],
    [0.904, 0.320, 0.388],
    [0.987, 0.535, 0.382],
    [0.997, 0.774, 0.535],
    [0.987, 0.991, 0.750],
], dtype=np.float32)
_MAGMA_LUT = np.stack([
    np.interp(np.linspace(0.0, 1.0, 256), np.linspace(0.0, 1.0, len(_MAGMA_ANCHORS)), _MAGMA_ANCHORS[:, c])
    for c in range(3)
], axis=-1)
_MAGMA_LUT_U8 = np.clip(np.round(_MAGMA_LUT * 255.0), 0, 255).astype(np.uint8)


def flip_to_magma_u8(err_map: np.ndarray) -> np.ndarray:
    idx = np.clip(np.round(np.clip(err_map, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    return _MAGMA_LUT_U8[idx]


def compute_flip_maps(ref_srgb_u8: np.ndarray, cur_srgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute NVIDIA FLIP LDR error map [H, W] float32 in [0..1] and Magma RGB uint8 in a single FLIP pass."""
    ref_01 = np.ascontiguousarray(ref_srgb_u8, dtype=np.float32) / 255.0
    cur_01 = np.ascontiguousarray(cur_srgb_u8, dtype=np.float32) / 255.0
    if flip_evaluator is not None:
        raw_map, _, _ = flip_evaluator.evaluate(
            ref_01, cur_01, 'LDR', inputsRGB=True, applyMagma=False, computeMeanError=False
        )
        err = np.asarray(raw_map, dtype=np.float32)
        if err.ndim == 3:
            err = err[..., 0]
        return err, flip_to_magma_u8(err)
    # Deterministic perceptual fallback if flip_evaluator is unavailable.
    diff = np.sqrt(np.mean((cur_01 - ref_01) ** 2, axis=-1)).astype(np.float32)
    return diff, flip_to_magma_u8(diff)


def _box_filter_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable 2D box filter using summed-area tables (no SciPy dependency)."""
    k = 2 * radius + 1
    padded = np.pad(arr.astype(np.float64), ((radius, radius), (radius, radius)), mode='edge')
    cs = np.cumsum(padded, axis=0)
    cs = np.vstack([np.zeros((1, cs.shape[1]), dtype=np.float64), cs])
    vert = cs[k:, :] - cs[:-k, :]
    cs2 = np.cumsum(vert, axis=1)
    cs2 = np.hstack([np.zeros((cs2.shape[0], 1), dtype=np.float64), cs2])
    horiz = cs2[:, k:] - cs2[:, :-k]
    return horiz / float(k * k)


def compute_masked_ssim(ref_srgb_u8: np.ndarray, cur_srgb_u8: np.ndarray, mask: np.ndarray,
                        radius: int = 3) -> float:
    """Wang et al. luminance SSIM evaluated over pixels inside `mask`."""
    if not np.any(mask):
        return 1.0
    x = (ref_srgb_u8.astype(np.float32) @ LUMA_WEIGHTS) / 255.0
    y = (cur_srgb_u8.astype(np.float32) @ LUMA_WEIGHTS) / 255.0
    mu_x = _box_filter_2d(x, radius)
    mu_y = _box_filter_2d(y, radius)
    sig_x2 = np.maximum(_box_filter_2d(x * x, radius) - mu_x * mu_x, 0.0)
    sig_y2 = np.maximum(_box_filter_2d(y * y, radius) - mu_y * mu_y, 0.0)
    sig_xy = _box_filter_2d(x * y, radius) - mu_x * mu_y
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map[mask]))


def detect_chromatic_and_black_anomalies(ref_srgb_u8: np.ndarray, cur_srgb_u8: np.ndarray) -> np.ndarray:
    """Boolean [H, W] map catching localized black holes and signed-difference chromatic blowups.

    Catches artifacts such as the khr_anisotropy blue/black sun hole where one or two RGB
    channels are over-subtracted to 0 while the third stays saturated.
    """
    ref_f = ref_srgb_u8.astype(np.float32)
    cur_f = cur_srgb_u8.astype(np.float32)
    ref_luma = ref_f @ LUMA_WEIGHTS
    cur_luma = cur_f @ LUMA_WEIGHTS

    black_hole = (cur_luma < 5.0) & (ref_luma > 35.0)

    # Chromaticity / saturation blowup accompanied by severe darkening:
    # e.g. neutral silver ball turning deep navy blue (R=0, G=5, B=110) where ref is bright neutral.
    ref_chroma = ref_f - ref_luma[..., None]
    cur_chroma = cur_f - cur_luma[..., None]
    chroma_delta = np.max(np.abs(cur_chroma - ref_chroma), axis=-1)
    chromatic_hole = (chroma_delta > 45.0) & (cur_luma < 0.55 * ref_luma) & (ref_luma > 30.0)
    return black_hole | chromatic_hole


def compute_ue5_local_global_error(ref_srgb_u8: np.ndarray, cur_srgb_u8: np.ndarray, mask: np.ndarray,
                                   channel_tol_8bit: float = 16.0, block_size: int = 16) -> tuple[float, float]:
    """UE5 FImageComparer-inspired MaximumLocalError (16x16 blocks) and MaximumGlobalError over `mask`."""
    total_px = int(np.count_nonzero(mask))
    if total_px == 0:
        return 0.0, 0.0
    max_diff = np.max(np.abs(cur_srgb_u8.astype(np.float32) - ref_srgb_u8.astype(np.float32)), axis=-1)
    bad = (max_diff > float(channel_tol_8bit)) & mask
    global_err = float(np.count_nonzero(bad)) / float(total_px)

    h, w = mask.shape
    bh = (h // block_size) * block_size
    bw = (w // block_size) * block_size
    if bh == 0 or bw == 0:
        return global_err, global_err
    mask_blocks = mask[:bh, :bw].reshape(bh // block_size, block_size, bw // block_size, block_size).sum(axis=(1, 3))
    bad_blocks = bad[:bh, :bw].reshape(bh // block_size, block_size, bw // block_size, block_size).sum(axis=(1, 3))
    min_block_px = max(16, (block_size * block_size) // 4)
    eligible = mask_blocks >= min_block_px
    if not np.any(eligible):
        return global_err, global_err
    local_err = float(np.max(bad_blocks[eligible].astype(np.float64) / mask_blocks[eligible].astype(np.float64)))
    return local_err, global_err


def evaluate_region(
    *,
    name: str,
    ref_srgb_u8: np.ndarray,
    cur_srgb_u8: np.ndarray,
    mask: np.ndarray,
    flip_map: np.ndarray,
    anomaly_map: np.ndarray,
    ref_linear: np.ndarray | None = None,
    cur_linear: np.ndarray | None = None,
    thresholds: MetricThresholds = MITSUBA_REF_THRESHOLDS,
) -> dict[str, Any]:
    """Compute all metrics for a masked region/specimen and check against `thresholds`."""
    m = np.asarray(mask, dtype=bool)
    px_count = int(np.count_nonzero(m))
    if px_count == 0:
        return {'name': name, 'pixels': 0, 'skipped': True, 'passed': True, 'failed_checks': []}

    non_finite_px = 0
    negative_px = 0
    energy_rel_err = 0.0
    energy_bias_rgb = [0.0, 0.0, 0.0]
    ref_mean_rgb = None
    cur_mean_rgb = None

    if cur_linear is not None:
        cur_vals = cur_linear[m]
        non_finite_px = int(np.count_nonzero(~np.all(np.isfinite(cur_vals), axis=-1)))
        negative_px = int(np.count_nonzero(np.any(cur_vals < -1e-4, axis=-1)))
        if ref_linear is not None and non_finite_px == 0:
            ref_vals = ref_linear[m]
            finite_ref = np.all(np.isfinite(ref_vals), axis=-1)
            if np.any(finite_ref):
                ref_m = ref_vals[finite_ref].mean(axis=0, dtype=np.float64)
                cur_m = cur_vals[finite_ref].mean(axis=0, dtype=np.float64)
                denom = np.maximum(ref_m, 0.02)
                bias = (cur_m - ref_m) / denom
                energy_bias_rgb = [float(v) for v in bias]
                energy_rel_err = float(np.max(np.abs(bias)))
                ref_mean_rgb = [float(v) for v in ref_m]
                cur_mean_rgb = [float(v) for v in cur_m]
    else:
        # Fallback to linearized sRGB if linear buffer is absent.
        ref_lin_f = (ref_srgb_u8[m].astype(np.float64) / 255.0) ** 2.2
        cur_lin_f = (cur_srgb_u8[m].astype(np.float64) / 255.0) ** 2.2
        ref_m = ref_lin_f.mean(axis=0)
        cur_m = cur_lin_f.mean(axis=0)
        denom = np.maximum(ref_m, 0.02)
        bias = (cur_m - ref_m) / denom
        energy_bias_rgb = [float(v) for v in bias]
        energy_rel_err = float(np.max(np.abs(bias)))
        ref_mean_rgb = [float(v) for v in ref_m]
        cur_mean_rgb = [float(v) for v in cur_m]

    flip_vals = flip_map[m]
    flip_mean = float(np.mean(flip_vals))
    flip_p99 = float(np.percentile(flip_vals, 99.0))
    flip_max = float(np.max(flip_vals))

    diff_srgb = cur_srgb_u8[m].astype(np.float64) - ref_srgb_u8[m].astype(np.float64)
    srgb_rmse = float(np.sqrt(np.mean(diff_srgb ** 2)))
    max_ch_diff = np.max(np.abs(diff_srgb), axis=-1)
    p995_8bit = float(np.percentile(max_ch_diff, 99.5))

    ssim = compute_masked_ssim(ref_srgb_u8, cur_srgb_u8, m)
    local_err, global_err = compute_ue5_local_global_error(
        ref_srgb_u8, cur_srgb_u8, m, channel_tol_8bit=thresholds.ue5_channel_tol_8bit
    )
    anom_px = int(np.count_nonzero(anomaly_map & m))
    anom_frac = float(anom_px) / float(px_count)

    result = {
        'name': name,
        'pixels': px_count,
        'skipped': False,
        'non_finite_pixels': non_finite_px,
        'negative_pixels': negative_px,
        'flip_mean': flip_mean,
        'flip_p99': flip_p99,
        'flip_max': flip_max,
        'energy_rel_err': energy_rel_err,
        'energy_bias_rgb': energy_bias_rgb,
        'ref_mean_linear_rgb': ref_mean_rgb,
        'cur_mean_linear_rgb': cur_mean_rgb,
        'ssim': ssim,
        'local_block_err': local_err,
        'global_err': global_err,
        'anomaly_pixels': anom_px,
        'anomaly_fraction': anom_frac,
        'srgb_rmse': srgb_rmse,
        'p995_8bit': p995_8bit,
        'thresholds': asdict(thresholds),
    }
    failed = _region_failures(result, thresholds)
    return dict(result, passed=not failed, failed_checks=failed)


def _region_failures(region: dict[str, Any], limits: MetricThresholds, allowance: float = 0.0) -> list[str]:
    failed: list[str] = []

    def upper(name: str, value: float, limit: float, digits: int = 4, scale: float = 1.0) -> None:
        # An allowance can only relax a limit. Invalid pixels and anomalies are independent guards.
        limit = max(limit, allowance * scale)
        if value > limit:
            failed.append(f'{name}={value:.{digits}f}>{limit:.{digits}f}')

    if region['non_finite_pixels'] > 0:
        failed.append(f'non_finite={region["non_finite_pixels"]}')
    if region['negative_pixels'] > 0:
        failed.append(f'negative_linear={region["negative_pixels"]}')
    upper('flip_mean', region['flip_mean'], limits.max_flip_mean)
    upper('flip_p99', region['flip_p99'], limits.max_flip_p99)
    if limits.check_energy:
        upper('energy_err', region['energy_rel_err'], limits.max_energy_rel_err)
    min_ssim = min(limits.min_ssim, 1 - allowance)
    if limits.check_ssim and region['ssim'] < min_ssim:
        failed.append(f'ssim={region["ssim"]:.4f}<{min_ssim:.4f}')
    if limits.check_local_global:
        upper('local_err', region['local_block_err'], limits.max_local_block_err)
        upper('global_err', region['global_err'], limits.max_global_err)
    if region['anomaly_pixels'] > limits.max_anomaly_pixels and region['anomaly_fraction'] > limits.max_anomaly_fraction:
        failed.append(f'anomalies={region["anomaly_pixels"]}px({region["anomaly_fraction"]:.2%})')
    upper('srgb_rmse', region['srgb_rmse'], limits.max_srgb_rmse, 2, scale=255)
    upper('p995_8bit', region['p995_8bit'], limits.max_p995_8bit, 1, scale=255)
    return failed


def apply_image_error_gate(playground: dict[str, Any], percent: float) -> None:
    """Reassess Mitsuba comparisons using unrounded measurements, keeping the original oracle verdict."""
    if not 0 < percent <= 100:
        raise ValueError('Image error allowance must be in (0, 100] percent.')
    for check in playground['checks']:
        if check.get('oracle') != 'mitsuba' or check.get('skipped'):
            continue
        original = MetricThresholds(**check['thresholds'])
        check.setdefault('oracle_failed_checks', check['failed_checks'])
        check['failed_checks'] = _region_failures(check, original, percent / 100)
        check['passed'] = not check['failed_checks']
    playground['passed'] = all(c['passed'] for c in playground['checks'])


def evaluate_temporal_stability(
    frames_srgb: list[np.ndarray],
    frames_linear: list[np.ndarray] | None = None,
    roi_mask: np.ndarray | None = None,
    change_index: int | None = None,
) -> dict[str, Any]:
    """Measure frame-to-frame luminance stability, 2nd-difference jitter, firefly peaks, and settling."""
    lumas = [f.astype(np.float32) @ LUMA_WEIGHTS for f in frames_srgb]
    mask = np.ones_like(lumas[0], dtype=bool) if roi_mask is None else np.asarray(roi_mask, dtype=bool)
    px_count = int(np.count_nonzero(mask))
    step_mads: list[float] = []
    step_p99s: list[float] = []
    step_maxs: list[float] = []
    jitter_mads: list[float] = []
    jitter_p99s: list[float] = []
    jitter_maxs: list[float] = []
    if px_count > 0:
        for a, b in zip(lumas[:-1], lumas[1:]):
            delta = np.abs(b[mask] - a[mask])
            step_mads.append(float(np.mean(delta)))
            step_p99s.append(float(np.percentile(delta, 99.0)))
            step_maxs.append(float(np.max(delta)))
        for prev_l, cur_l, next_l in zip(lumas[:-2], lumas[1:-1], lumas[2:]):
            # Temporal 2nd difference cancels smooth linear drift while isolating oscillation and fireflies.
            jitter = 0.5 * np.abs(next_l[mask] - 2.0 * cur_l[mask] + prev_l[mask])
            jitter_mads.append(float(np.mean(jitter)))
            jitter_p99s.append(float(np.percentile(jitter, 99.0)))
            jitter_maxs.append(float(np.max(jitter)))
        stack = np.stack([l[mask] for l in lumas], axis=0)
        tstd = np.std(stack, axis=0)
        tstd_mean = float(np.mean(tstd))
        tstd_p99 = float(np.percentile(tstd, 99.0))
        tstd_max = float(np.max(tstd))
    else:
        tstd_mean = 0.0
        tstd_p99 = 0.0
        tstd_max = 0.0

    result: dict[str, Any] = {
        'frame_count': len(frames_srgb),
        'roi_pixels': px_count,
        'step_mad_8bit': step_mads,
        'step_p99_8bit': step_p99s,
        'step_max_8bit': step_maxs,
        'max_step_mad_8bit': max(step_mads) if step_mads else 0.0,
        'max_step_p99_8bit': max(step_p99s) if step_p99s else 0.0,
        'max_step_max_8bit': max(step_maxs) if step_maxs else 0.0,
        'jitter_mad_8bit': jitter_mads,
        'jitter_p99_8bit': jitter_p99s,
        'jitter_max_8bit': jitter_maxs,
        'max_jitter_mad_8bit': max(jitter_mads) if jitter_mads else 0.0,
        'max_jitter_p99_8bit': max(jitter_p99s) if jitter_p99s else 0.0,
        'max_jitter_max_8bit': max(jitter_maxs) if jitter_maxs else 0.0,
        'temporal_std_mean_8bit': tstd_mean,
        'temporal_std_p99_8bit': tstd_p99,
        'temporal_std_max_8bit': tstd_max,
    }

    if frames_linear is not None and px_count > 0:
        means = np.array([f[mask].mean(axis=0, dtype=np.float64) for f in frames_linear])
        result['finite'] = bool(np.all(np.isfinite(means)))
        result['roi_linear_means'] = means.tolist()
        tail = means[-min(8, len(means)):]
        settled = tail.mean(axis=0)
        sigma = tail.std(axis=0)
        result['settled_rgb'] = settled.tolist()
        result['held_sigma_rgb'] = sigma.tolist()
        result['dynamic_range_rgb'] = np.ptp(means, axis=0).tolist()
        if change_index is not None and 0 <= change_index < len(means):
            tol = 0.006 + 3.0 * sigma
            after = means[change_index:]
            outside = np.any(np.abs(after - settled[None, :]) > tol[None, :], axis=1)
            excursions = np.flatnonzero(outside)
            result['settle_frames_after_change'] = int(excursions[-1] + 1) if excursions.size else 0
            # Convergence ratio at +4 and +16 after change vs before change
            before_rgb = means[max(0, change_index - 1)]
            total_delta = float(np.linalg.norm(settled - before_rgb))
            if total_delta > 1e-4:
                for offset in (4, 16):
                    idx = min(len(means) - 1, change_index + offset)
                    rem = float(np.linalg.norm(means[idx] - settled))
                    result[f'convergence_at_plus_{offset}'] = float(np.clip(1.0 - rem / total_delta, 0.0, 1.0))
    return result


def _reproject_luma(
    world_pts: np.ndarray,
    src_ids: np.ndarray,
    target_pv: np.ndarray,
    target_luma: np.ndarray,
    target_ids: np.ndarray,
    target_depth: np.ndarray,
    width: int,
    height: int,
    depth_tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproject world points into a target frame, returning (valid_mask, bilinear_luma)."""
    n = len(world_pts)
    valid = np.zeros(n, dtype=bool)
    sampled = np.zeros(n, dtype=np.float32)
    if n == 0:
        return valid, sampled

    ones = np.ones((n, 1), dtype=np.float64)
    clip = np.hstack([world_pts, ones]) @ target_pv.T
    in_front = clip[:, 3] > 1e-7
    if not np.any(in_front):
        return valid, sampled

    ndc = np.zeros((n, 3), dtype=np.float64)
    ndc[in_front] = clip[in_front, :3] / clip[in_front, 3:4]
    fx = (ndc[:, 0] * 0.5 + 0.5) * float(width) - 0.5
    fy = (ndc[:, 1] * 0.5 + 0.5) * float(height) - 0.5
    in_bounds = (
        in_front
        & (ndc[:, 2] >= 0.0)
        & (ndc[:, 2] <= 1.0)
        & (fx >= 0.0)
        & (fx < float(width - 1))
        & (fy >= 0.0)
        & (fy < float(height - 1))
    )
    if not np.any(in_bounds):
        return valid, sampled

    idx = np.flatnonzero(in_bounds)
    fxi = fx[idx]
    fyi = fy[idx]
    x0 = np.floor(fxi).astype(np.int32)
    y0 = np.floor(fyi).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    tx = (fxi - x0).astype(np.float64)
    ty = (fyi - y0).astype(np.float64)

    sid = src_ids[idx]
    same_id = (
        (target_ids[y0, x0] == sid)
        & (target_ids[y0, x1] == sid)
        & (target_ids[y1, x0] == sid)
        & (target_ids[y1, x1] == sid)
    )
    z00 = target_depth[y0, x0]
    z10 = target_depth[y0, x1]
    z01 = target_depth[y1, x0]
    z11 = target_depth[y1, x1]
    z_interp = (1.0 - ty) * ((1.0 - tx) * z00 + tx * z10) + ty * ((1.0 - tx) * z01 + tx * z11)
    same_depth = same_id & (np.abs(ndc[idx, 2] - z_interp) <= depth_tol)
    if not np.any(same_depth):
        return valid, sampled

    ok = idx[same_depth]
    x0_ok, y0_ok, x1_ok, y1_ok = x0[same_depth], y0[same_depth], x1[same_depth], y1[same_depth]
    tx_ok = tx[same_depth].astype(np.float32)
    ty_ok = ty[same_depth].astype(np.float32)
    l00 = target_luma[y0_ok, x0_ok]
    l10 = target_luma[y0_ok, x1_ok]
    l01 = target_luma[y1_ok, x0_ok]
    l11 = target_luma[y1_ok, x1_ok]
    sampled[ok] = (1.0 - ty_ok) * ((1.0 - tx_ok) * l00 + tx_ok * l10) + ty_ok * ((1.0 - tx_ok) * l01 + tx_ok * l11)
    valid[ok] = True
    return valid, sampled


def evaluate_reprojected_motion_stability(
    frames_srgb: list[np.ndarray],
    pv_bits_list: list[list[int]],
    primitives: list[dict[str, Any]],
    *,
    only_nodes: set[str] | None = None,
    skip_nodes: set[str] | None = None,
    erode_px: int = 2,
    depth_tol: float = 2e-3,
) -> dict[str, Any]:
    """Measure motion-compensated 1st- and 2nd-difference luminance stability during camera motion.

    Reprojects eroded interior surface pixels using exact glTF depth and per-frame projection-view
    matrices so genuine temporal boiling/flickering is caught during camera orbits and pans while
    excluding silhouette fringes and disocclusions.
    """
    from masks import decode_projection_view, erode_mask, rasterize_node_ids_and_depth

    n_frames = len(frames_srgb)
    if n_frames < 2 or len(pv_bits_list) != n_frames:
        return {
            'frame_count': n_frames,
            'valid_pixels_min': 0,
            'mc_step_mad_8bit': [],
            'mc_step_p99_8bit': [],
            'max_mc_step_mad_8bit': 0.0,
            'max_mc_step_p99_8bit': 0.0,
            'mc_jitter_mad_8bit': [],
            'mc_jitter_p99_8bit': [],
            'mc_jitter_max_8bit': [],
            'max_mc_jitter_mad_8bit': 0.0,
            'max_mc_jitter_p99_8bit': 0.0,
            'max_mc_jitter_max_8bit': 0.0,
        }

    h, w = frames_srgb[0].shape[:2]
    lumas = [f.astype(np.float32) @ LUMA_WEIGHTS for f in frames_srgb]
    pvs = [decode_projection_view(bits) for bits in pv_bits_list]
    inv_pvs = [np.linalg.inv(pv) for pv in pvs]
    rasters = [rasterize_node_ids_and_depth(primitives, bits, w, h, skip_nodes=skip_nodes) for bits in pv_bits_list]

    eroded_masks: list[np.ndarray] = []
    for id_buf, _, node_names in rasters:
        mask = np.zeros((h, w), dtype=bool)
        for nid, nname in enumerate(node_names):
            if only_nodes is not None and nname not in only_nodes:
                continue
            raw = id_buf == nid
            if np.any(raw):
                mask |= erode_mask(raw, pixels=erode_px)
        eroded_masks.append(mask)

    mc_step_mads: list[float] = []
    mc_step_p99s: list[float] = []
    mc_jitter_mads: list[float] = []
    mc_jitter_p99s: list[float] = []
    mc_jitter_maxs: list[float] = []
    valid_counts: list[int] = []

    for t in range(1, n_frames):
        id_cur, depth_cur, _ = rasters[t]
        ys, xs = np.nonzero(eroded_masks[t])
        if ys.size == 0:
            valid_counts.append(0)
            continue
        ndc_x = ((xs.astype(np.float64) + 0.5) / float(w)) * 2.0 - 1.0
        ndc_y = ((ys.astype(np.float64) + 0.5) / float(h)) * 2.0 - 1.0
        ndc_z = depth_cur[ys, xs]
        ndc_h = np.stack([ndc_x, ndc_y, ndc_z, np.ones_like(ndc_z)], axis=-1)
        world_h = ndc_h @ inv_pvs[t].T
        world = world_h[:, :3] / world_h[:, 3:4]
        src_ids = id_cur[ys, xs]
        cur_vals = lumas[t][ys, xs]

        prev_ids, prev_depth, _ = rasters[t - 1]
        v_prev, l_prev = _reproject_luma(world, src_ids, pvs[t - 1], lumas[t - 1], prev_ids, prev_depth, w, h, depth_tol)
        n_prev = int(np.count_nonzero(v_prev))
        valid_counts.append(n_prev)
        if n_prev > 0:
            d1 = np.abs(cur_vals[v_prev] - l_prev[v_prev])
            mc_step_mads.append(float(np.mean(d1)))
            mc_step_p99s.append(float(np.percentile(d1, 99.0)))

        if t + 1 < n_frames:
            next_ids, next_depth, _ = rasters[t + 1]
            v_next, l_next = _reproject_luma(
                world, src_ids, pvs[t + 1], lumas[t + 1], next_ids, next_depth, w, h, depth_tol
            )
            v_both = v_prev & v_next
            n_both = int(np.count_nonzero(v_both))
            valid_counts.append(n_both)
            if n_both > 0:
                d2 = 0.5 * np.abs(l_next[v_both] - 2.0 * cur_vals[v_both] + l_prev[v_both])
                mc_jitter_mads.append(float(np.mean(d2)))
                mc_jitter_p99s.append(float(np.percentile(d2, 99.0)))
                mc_jitter_maxs.append(float(np.max(d2)))

    return {
        'frame_count': n_frames,
        'valid_pixels_min': min(valid_counts) if valid_counts else 0,
        'mc_step_mad_8bit': mc_step_mads,
        'mc_step_p99_8bit': mc_step_p99s,
        'max_mc_step_mad_8bit': max(mc_step_mads) if mc_step_mads else 0.0,
        'max_mc_step_p99_8bit': max(mc_step_p99s) if mc_step_p99s else 0.0,
        'mc_jitter_mad_8bit': mc_jitter_mads,
        'mc_jitter_p99_8bit': mc_jitter_p99s,
        'mc_jitter_max_8bit': mc_jitter_maxs,
        'max_mc_jitter_mad_8bit': max(mc_jitter_mads) if mc_jitter_mads else 0.0,
        'max_mc_jitter_p99_8bit': max(mc_jitter_p99s) if mc_jitter_p99s else 0.0,
        'max_mc_jitter_max_8bit': max(mc_jitter_maxs) if mc_jitter_maxs else 0.0,
    }
