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


ENGINE_REF_THRESHOLDS = MetricThresholds(
    max_flip_mean=0.045,
    max_flip_p99=0.16,
    max_energy_rel_err=0.06,
    min_ssim=0.955,
    max_local_block_err=0.10,
    max_global_err=0.02,
    ue5_channel_tol_8bit=14.0,
    max_anomaly_fraction=0.001,
    max_anomaly_pixels=5,
    max_srgb_rmse=7.0,
    max_p995_8bit=28.0,
)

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
    thresholds: MetricThresholds = ENGINE_REF_THRESHOLDS,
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

    failed: list[str] = []
    if non_finite_px > 0:
        failed.append(f'non_finite={non_finite_px}')
    if negative_px > 0:
        failed.append(f'negative_linear={negative_px}')
    if flip_mean > thresholds.max_flip_mean:
        failed.append(f'flip_mean={flip_mean:.4f}>{thresholds.max_flip_mean:.4f}')
    if flip_p99 > thresholds.max_flip_p99:
        failed.append(f'flip_p99={flip_p99:.4f}>{thresholds.max_flip_p99:.4f}')
    if thresholds.check_energy and energy_rel_err > thresholds.max_energy_rel_err:
        failed.append(f'energy_err={energy_rel_err:.4f}>{thresholds.max_energy_rel_err:.4f}')
    if thresholds.check_ssim and ssim < thresholds.min_ssim:
        failed.append(f'ssim={ssim:.4f}<{thresholds.min_ssim:.4f}')
    if thresholds.check_local_global:
        if local_err > thresholds.max_local_block_err:
            failed.append(f'local_err={local_err:.4f}>{thresholds.max_local_block_err:.4f}')
        if global_err > thresholds.max_global_err:
            failed.append(f'global_err={global_err:.4f}>{thresholds.max_global_err:.4f}')
    if anom_px > thresholds.max_anomaly_pixels and anom_frac > thresholds.max_anomaly_fraction:
        failed.append(f'anomalies={anom_px}px({anom_frac*100:.2f}%)')
    if srgb_rmse > thresholds.max_srgb_rmse:
        failed.append(f'srgb_rmse={srgb_rmse:.2f}>{thresholds.max_srgb_rmse:.2f}')
    if p995_8bit > thresholds.max_p995_8bit:
        failed.append(f'p995_8bit={p995_8bit:.1f}>{thresholds.max_p995_8bit:.1f}')

    return {
        'name': name,
        'pixels': px_count,
        'skipped': False,
        'passed': len(failed) == 0,
        'failed_checks': failed,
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


def evaluate_temporal_stability(
    frames_srgb: list[np.ndarray],
    frames_linear: list[np.ndarray] | None = None,
    roi_mask: np.ndarray | None = None,
    change_index: int | None = None,
) -> dict[str, Any]:
    """Measure frame-to-frame luminance stability and post-change settling for PG06 replays."""
    lumas = [f.astype(np.float32) @ LUMA_WEIGHTS for f in frames_srgb]
    mask = np.ones_like(lumas[0], dtype=bool) if roi_mask is None else np.asarray(roi_mask, dtype=bool)
    step_mads = []
    step_p99s = []
    for a, b in zip(lumas[:-1], lumas[1:]):
        delta = np.abs(b[mask] - a[mask])
        step_mads.append(float(np.mean(delta)))
        step_p99s.append(float(np.percentile(delta, 99.0)))

    result: dict[str, Any] = {
        'frame_count': len(frames_srgb),
        'roi_pixels': int(np.count_nonzero(mask)),
        'step_mad_8bit': step_mads,
        'step_p99_8bit': step_p99s,
        'max_step_mad_8bit': max(step_mads) if step_mads else 0.0,
        'max_step_p99_8bit': max(step_p99s) if step_p99s else 0.0,
    }

    if frames_linear is not None:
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
