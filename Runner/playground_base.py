"""Shared execution & verification helpers for visual playgrounds (PG01-PG07)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_REFERENCE_CACHE,
    DEFAULT_ZENAPP,
    build_provenance,
    load_capture_pair,
    read_json,
    run_zenapp,
    write_json,
)
from masks import dilate_mask, erode_mask, rasterize_node_ids
from metrics import (
    MITSUBA_REF_THRESHOLDS,
    MetricThresholds,
    compute_flip_maps,
    detect_chromatic_and_black_anomalies,
    evaluate_region,
)
from reference import get_or_build_reference, load_gltf_primitives
from report import save_contact_sheet


@dataclass
class ViewSpec:
    view_id: str
    env_id: str
    setup_path: Path
    gltf_path: Path
    width: int = 960
    height: int = 540
    frames: int = 48
    mitsuba_spp: int = 1024
    specimens: list[str] | None = None  # None = evaluate full-frame + all visible non-skipped nodes
    exclude_specimens: set[str] = field(default_factory=set)
    skip_nodes: set[str] = field(default_factory=set)
    thresholds: MetricThresholds | None = None
    specimen_thresholds: dict[str, MetricThresholds] = field(default_factory=dict)
    evaluate_whole_frame: bool = True
    extra_zenapp_args: list[str] = field(default_factory=list)


def capture_view_zenapp(
    view: ViewSpec,
    out_dir: Path,
    *,
    exe: Path = DEFAULT_ZENAPP,
    backend: str = 'hardware',
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any], list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f'{view.view_id}__{view.env_id}'
    args = [
        f'--setup={view.setup_path}',
        '--fixed-step',
        '--windowed',
        f'--width={view.width}',
        f'--height={view.height}',
        f'--backend={backend}',
        '--gi-method=per-pixel-diffuse',
        '--no-ui',
        '--vsync=0',
        '--async-compute=0',
        '--warmup-frames=0',
        '--capture-linear-rgb',
        f'--frames={view.frames}',
        f'--capture={prefix}',
        f'--capture-frames={view.frames}',
        *view.extra_zenapp_args,
    ]
    cmd = run_zenapp(args, out_dir / f'{view.view_id}__{view.env_id}.zenapp.log', exe=exe)
    ppm = Path(f'{prefix}.frame-{view.frames}.ppm')
    srgb_u8, linear, meta = load_capture_pair(ppm)
    if meta.get('backend') != backend or meta.get('tierFallback'):
        raise RuntimeError(
            f'{view.view_id}/{view.env_id}: unexpected backend={meta.get("backend")} tierFallback={meta.get("tierFallback")}'
        )
    if (meta.get('width'), meta.get('height')) != (view.width, view.height):
        raise RuntimeError(f'{view.view_id}/{view.env_id}: extent mismatch {meta.get("width")}x{meta.get("height")}')
    return srgb_u8, linear, meta, cmd


def build_views_references(
    playground_id: str,
    views: list[ViewSpec],
    *,
    cache_root: Path = DEFAULT_REFERENCE_CACHE,
    force: bool = False,
    mitsuba_spp: int | None = None,
) -> list[dict[str, Any]]:
    """Build or refresh cached Mitsuba 3 CUDA ground-truth references for a list of views."""
    built: list[dict[str, Any]] = []
    for v in views:
        setup = read_json(v.setup_path)
        spp = int(mitsuba_spp) if mitsuba_spp else int(v.mitsuba_spp)
        _, _, mi_meta = get_or_build_reference(
            cache_root=cache_root,
            playground_id=playground_id,
            view_id=v.view_id,
            env_id=v.env_id,
            gltf_path=v.gltf_path,
            setup=setup,
            width=v.width,
            height=v.height,
            spp=spp,
            force=force,
            skip_nodes=v.skip_nodes,
        )
        built.append({'view': v.view_id, 'env': v.env_id, 'oracle': 'mitsuba', 'spp': spp, 'meta': mi_meta})
    return built


def _load_or_rasterize_node_ids(
    *,
    cache_root: Path,
    playground_id: str,
    view_id: str,
    env_id: str,
    gltf_path: Path,
    pv_bits: list[int],
    width: int,
    height: int,
    skip_nodes: set[str],
    primitives_cache: dict[Path, list[dict[str, Any]]] | None = None,
) -> tuple[np.ndarray, list[str]]:
    mask_dir = Path(cache_root) / playground_id / f'{view_id}__{env_id}__masks'
    mask_cache_npz = mask_dir / 'node_ids.npz'
    mask_cache_meta = mask_dir / 'node_ids.json'
    if mask_cache_npz.is_file() and mask_cache_meta.is_file():
        try:
            m_info = read_json(mask_cache_meta)
            if (
                m_info.get('pv_bits') == pv_bits
                and (m_info.get('w'), m_info.get('h')) == (width, height)
                and sorted(m_info.get('skip_nodes', [])) == sorted(skip_nodes)
            ):
                return np.load(mask_cache_npz)['id_buf'], m_info['node_names']
        except Exception:
            pass

    gltf_resolved = gltf_path.resolve()
    if primitives_cache is not None and gltf_resolved in primitives_cache:
        primitives = primitives_cache[gltf_resolved]
    else:
        primitives, _, _ = load_gltf_primitives(gltf_resolved)
        if primitives_cache is not None:
            primitives_cache[gltf_resolved] = primitives

    id_buf, node_names = rasterize_node_ids(primitives, pv_bits, width, height, skip_nodes=skip_nodes)
    mask_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mask_cache_npz, id_buf=id_buf.astype(np.int16))
    write_json(mask_cache_meta, {
        'pv_bits': pv_bits,
        'w': width,
        'h': height,
        'skip_nodes': sorted(skip_nodes),
        'node_names': node_names,
    })
    return id_buf, node_names


def evaluate_capture_against_oracle(
    *,
    playground_id: str,
    view_id: str,
    env_id: str,
    oracle: str,
    cur_srgb: np.ndarray,
    cur_linear: np.ndarray | None,
    ref_srgb: np.ndarray,
    ref_linear: np.ndarray | None,
    run_dir: Path,
    default_thresholds: MetricThresholds,
    specimen_thresholds: dict[str, MetricThresholds] | None = None,
    evaluate_whole_frame: bool = True,
    specimen_masks: dict[str, np.ndarray] | None = None,
    allowed_specimens: set[str] | None = None,
    exclude_specimens: set[str] | None = None,
    whole_frame_exclude_mask: np.ndarray | None = None,
    save_all_sheets: bool = False,
) -> list[dict[str, Any]]:
    """Compare one ZenApp capture against a ground-truth reference across whole frame + specimens."""
    height, width = cur_srgb.shape[:2]
    flip_map, flip_magma = compute_flip_maps(ref_srgb, cur_srgb)
    anomaly_map = detect_chromatic_and_black_anomalies(ref_srgb, cur_srgb)
    sp_th_map = specimen_thresholds or {}
    excluded = exclude_specimens or set()
    checks: list[dict[str, Any]] = []

    if evaluate_whole_frame:
        full_mask = np.ones((height, width), dtype=bool)
        full_mask[:2, :] = False
        full_mask[-2:, :] = False
        full_mask[:, :2] = False
        full_mask[:, -2:] = False
        if whole_frame_exclude_mask is not None and np.any(whole_frame_exclude_mask):
            full_mask &= ~whole_frame_exclude_mask
        whole_res = evaluate_region(
            name='__whole_frame__',
            ref_srgb_u8=ref_srgb,
            cur_srgb_u8=cur_srgb,
            mask=full_mask,
            flip_map=flip_map,
            anomaly_map=anomaly_map,
            ref_linear=ref_linear,
            cur_linear=cur_linear,
            thresholds=default_thresholds,
        )
        whole_res.update(view=view_id, env=env_id, oracle=oracle)
        if not whole_res['passed'] or save_all_sheets or whole_res['flip_mean'] > default_thresholds.max_flip_mean * 0.75:
            sheet_rel = Path(playground_id) / f'{view_id}__{env_id}__{oracle}__whole.png'
            save_contact_sheet(
                run_dir / sheet_rel,
                ref_srgb_u8=ref_srgb,
                cur_srgb_u8=cur_srgb,
                flip_magma_u8=flip_magma,
                anomaly_map=anomaly_map,
                title=f'{playground_id}/{view_id}/{env_id} [{oracle}]',
            )
            whole_res['contact_sheet'] = sheet_rel.as_posix()
        checks.append(whole_res)

    if specimen_masks:
        for sp_name, sp_mask in sorted(specimen_masks.items()):
            if sp_name in excluded:
                continue
            if allowed_specimens is not None and sp_name not in allowed_specimens:
                continue
            th = sp_th_map.get(sp_name, default_thresholds)
            res = evaluate_region(
                name=sp_name,
                ref_srgb_u8=ref_srgb,
                cur_srgb_u8=cur_srgb,
                mask=sp_mask,
                flip_map=flip_map,
                anomaly_map=anomaly_map,
                ref_linear=ref_linear,
                cur_linear=cur_linear,
                thresholds=th,
            )
            res.update(view=view_id, env=env_id, oracle=oracle)
            if not res['passed'] or save_all_sheets or res['anomaly_pixels'] > 0:
                sheet_rel = Path(playground_id) / f'{view_id}__{env_id}__{oracle}__{sp_name}.png'
                save_contact_sheet(
                    run_dir / sheet_rel,
                    ref_srgb_u8=ref_srgb,
                    cur_srgb_u8=cur_srgb,
                    flip_magma_u8=flip_magma,
                    anomaly_map=anomaly_map,
                    crop_mask=sp_mask,
                    title=f'{sp_name} [{oracle}]',
                )
                res['contact_sheet'] = sheet_rel.as_posix()
            checks.append(res)

    return checks


def evaluate_view(
    *,
    playground_id: str,
    view: ViewSpec,
    run_dir: Path,
    cache_root: Path = DEFAULT_REFERENCE_CACHE,
    exe: Path = DEFAULT_ZENAPP,
    rebuild_reference: bool = False,
    save_all_sheets: bool = False,
    mitsuba_spp: int | None = None,
    primitives_cache: dict[Path, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one view through ZenApp and compare against its Mitsuba 3 CUDA ground-truth reference."""
    setup = read_json(view.setup_path)
    view_dir = run_dir / playground_id / f'{view.view_id}__{view.env_id}'
    cur_srgb, cur_linear, cap_meta, cmd = capture_view_zenapp(view, view_dir, exe=exe)

    specimen_masks: dict[str, np.ndarray] = {}
    whole_frame_exclude_mask: np.ndarray | None = None
    want_specimens = view.specimens is None or len(view.specimens) > 0 or len(view.exclude_specimens) > 0
    pv_bits = cap_meta.get('projectionViewBits')
    if want_specimens and pv_bits:
        id_buf, node_names = _load_or_rasterize_node_ids(
            cache_root=cache_root,
            playground_id=playground_id,
            view_id=view.view_id,
            env_id=view.env_id,
            gltf_path=view.gltf_path,
            pv_bits=pv_bits,
            width=view.width,
            height=view.height,
            skip_nodes=view.skip_nodes,
            primitives_cache=primitives_cache,
        )
        excl_union = np.zeros((view.height, view.width), dtype=bool)
        for nid, nname in enumerate(node_names):
            raw = id_buf == nid
            if nname in view.exclude_specimens and np.any(raw):
                excl_union |= raw
            if int(np.count_nonzero(raw)) < 64:
                continue
            eroded = erode_mask(raw, pixels=2)
            if int(np.count_nonzero(eroded)) >= 64:
                specimen_masks[nname] = eroded
        if np.any(excl_union):
            whole_frame_exclude_mask = dilate_mask(excl_union, pixels=2)

    specimen_means: dict[str, list[float]] = {}
    if cur_linear is not None and specimen_masks:
        for sp_name, sp_mask in sorted(specimen_masks.items()):
            vals = cur_linear[sp_mask]
            finite = np.all(np.isfinite(vals), axis=-1)
            if np.any(finite):
                specimen_means[sp_name] = [float(x) for x in vals[finite].mean(axis=0, dtype=np.float64)]

    spp = int(mitsuba_spp) if mitsuba_spp else int(view.mitsuba_spp)
    ref_srgb, ref_linear, _ = get_or_build_reference(
        cache_root=cache_root,
        playground_id=playground_id,
        view_id=view.view_id,
        env_id=view.env_id,
        gltf_path=view.gltf_path,
        setup=setup,
        width=view.width,
        height=view.height,
        spp=spp,
        force=rebuild_reference,
        skip_nodes=view.skip_nodes,
    )
    allowed = set(view.specimens) if view.specimens is not None else None
    checks = evaluate_capture_against_oracle(
        playground_id=playground_id,
        view_id=view.view_id,
        env_id=view.env_id,
        oracle='mitsuba',
        cur_srgb=cur_srgb,
        cur_linear=cur_linear,
        ref_srgb=ref_srgb,
        ref_linear=ref_linear,
        run_dir=run_dir,
        default_thresholds=view.thresholds or MITSUBA_REF_THRESHOLDS,
        specimen_thresholds=view.specimen_thresholds,
        evaluate_whole_frame=view.evaluate_whole_frame,
        specimen_masks=specimen_masks,
        allowed_specimens=allowed,
        exclude_specimens=view.exclude_specimens,
        whole_frame_exclude_mask=whole_frame_exclude_mask,
        save_all_sheets=save_all_sheets,
    )

    prov = build_provenance(exe, view.setup_path, [cmd], cap_meta)
    if specimen_means:
        prov['specimen_mean_linear_rgb'] = specimen_means
    write_json(view_dir / 'provenance.json', prov)
    return checks, prov
