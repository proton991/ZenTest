"""Exact per-node projected glTF triangle rasterization and 2-px eroded specimen masks."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter


def decode_projection_view(pv_bits: list[int]) -> np.ndarray:
    """Decode ZenApp's column-major uint32 projectionViewBits into a 4x4 row-major float64 matrix."""
    return np.array(pv_bits, dtype=np.uint32).view(np.float32).reshape(4, 4).T.astype(np.float64)


def project_world_point(world_norm: np.ndarray, pv_bits: list[int], width: int, height: int) -> tuple[int, int] | None:
    pv = decode_projection_view(pv_bits)
    clip = pv @ np.array([world_norm[0], world_norm[1], world_norm[2], 1.0], dtype=np.float64)
    if clip[3] <= 1e-7:
        return None
    ndc = clip[:3] / clip[3]
    if not (0.0 <= ndc[2] <= 1.0):
        return None
    px = (ndc[0] * 0.5 + 0.5) * width
    py = (ndc[1] * 0.5 + 0.5) * height
    if 0.0 <= px < width and 0.0 <= py < height:
        return int(px), int(py)
    return None


def erode_mask(mask: np.ndarray, pixels: int = 2) -> np.ndarray:
    """Exact Chebyshev binary erosion by `pixels` px (removes silhouette AA fringes)."""
    if pixels <= 0 or not np.any(mask):
        return mask.copy()
    k = 2 * pixels + 1
    img = Image.fromarray((mask.astype(np.uint8)) * 255, mode='L')
    eroded = img.filter(ImageFilter.MinFilter(size=k))
    return np.asarray(eroded, dtype=np.uint8) > 127


def dilate_mask(mask: np.ndarray, pixels: int = 2) -> np.ndarray:
    """Exact Chebyshev binary dilation by `pixels` px (excludes silhouette AA fringes of ignored nodes)."""
    if pixels <= 0 or not np.any(mask):
        return mask.copy()
    k = 2 * pixels + 1
    img = Image.fromarray((mask.astype(np.uint8)) * 255, mode='L')
    dilated = img.filter(ImageFilter.MaxFilter(size=k))
    return np.asarray(dilated, dtype=np.uint8) > 127


def _clip_triangle_near(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, eps: float = 1e-6) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Clip a homogeneous clip-space triangle against z >= 0 (Vulkan near plane) and w > eps."""
    poly = [v0, v1, v2]
    # Clip against clip_z >= 0 and clip_w >= eps
    for plane_fn in (lambda p: p[2], lambda p: p[3] - eps):
        if not poly:
            return []
        out = []
        prev = poly[-1]
        prev_d = plane_fn(prev)
        for curr in poly:
            curr_d = plane_fn(curr)
            if curr_d >= 0.0:
                if prev_d < 0.0:
                    t = prev_d / (prev_d - curr_d)
                    out.append(prev + t * (curr - prev))
                out.append(curr)
            elif prev_d >= 0.0:
                t = prev_d / (prev_d - curr_d)
                out.append(prev + t * (curr - prev))
            prev, prev_d = curr, curr_d
        poly = out
    if len(poly) < 3:
        return []
    return [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]


def rasterize_node_ids_and_depth(
    primitives: list[dict[str, Any]],
    pv_bits: list[int],
    width: int,
    height: int,
    skip_nodes: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Z-buffered software rasterization returning (node_id [H, W] int32, ndc_depth [H, W] float64, node names)."""
    pv = decode_projection_view(pv_bits)
    depth_buf = np.full((height, width), np.inf, dtype=np.float64)
    id_buf = np.full((height, width), -1, dtype=np.int32)

    node_names: list[str] = []
    name_to_id: dict[str, int] = {}
    skip = skip_nodes or set()

    for prim in primitives:
        nname = prim.get('node_name', '')
        if nname in skip:
            continue
        if nname not in name_to_id:
            name_to_id[nname] = len(node_names)
            node_names.append(nname)
        nid = name_to_id[nname]

        pos = prim['positions']
        faces = prim['faces']
        if len(faces) == 0:
            continue

        ones = np.ones((len(pos), 1), dtype=np.float64)
        clip_all = np.hstack([pos, ones]) @ pv.T  # [V, 4]

        tri_clips = clip_all[faces]  # [T, 3, 4]
        w_vals = tri_clips[..., 3]
        z_vals = tri_clips[..., 2]

        # Reject triangles completely behind near plane or far plane
        completely_behind = np.all((z_vals < 0.0) | (w_vals <= 1e-6), axis=1)
        completely_far = np.all(z_vals > w_vals, axis=1)
        keep_mask = ~(completely_behind | completely_far)
        tri_indices = np.flatnonzero(keep_mask)

        for ti in tri_indices:
            c0, c1, c2 = tri_clips[ti]
            if c0[2] >= 0.0 and c1[2] >= 0.0 and c2[2] >= 0.0 and c0[3] > 1e-6 and c1[3] > 1e-6 and c2[3] > 1e-6:
                clipped_tris = [(c0, c1, c2)]
            else:
                clipped_tris = _clip_triangle_near(c0, c1, c2)

            for a, b, c in clipped_tris:
                na = a[:3] / a[3]
                nb = b[:3] / b[3]
                nc = c[:3] / c[3]
                x0, y0, z0 = (na[0] * 0.5 + 0.5) * width, (na[1] * 0.5 + 0.5) * height, na[2]
                x1, y1, z1 = (nb[0] * 0.5 + 0.5) * width, (nb[1] * 0.5 + 0.5) * height, nb[2]
                x2, y2, z2 = (nc[0] * 0.5 + 0.5) * width, (nc[1] * 0.5 + 0.5) * height, nc[2]

                min_x = max(0, int(np.floor(min(x0, x1, x2))))
                max_x = min(width - 1, int(np.ceil(max(x0, x1, x2))))
                min_y = max(0, int(np.floor(min(y0, y1, y2))))
                max_y = min(height - 1, int(np.ceil(max(y0, y1, y2))))
                if min_x > max_x or min_y > max_y:
                    continue

                area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
                if abs(area) < 1e-7:
                    continue
                inv_area = 1.0 / area

                xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
                ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
                gx, gy = np.meshgrid(xs, ys)

                w0 = ((x1 - gx) * (y2 - gy) - (y1 - gy) * (x2 - gx)) * inv_area
                w1 = ((x2 - gx) * (y0 - gy) - (y2 - gy) * (x0 - gx)) * inv_area
                w2 = 1.0 - w0 - w1

                inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                if not np.any(inside):
                    continue

                # Exact screen-space perspective depth: NDC z = clip_z / clip_w is linear in screen space!
                z_interp = w0 * z0 + w1 * z1 + w2 * z2
                valid_z = inside & (z_interp >= 0.0) & (z_interp <= 1.0)

                sub_depth = depth_buf[min_y:max_y + 1, min_x:max_x + 1]
                closer = valid_z & (z_interp < sub_depth)
                if np.any(closer):
                    sub_depth[closer] = z_interp[closer]
                    id_buf[min_y:max_y + 1, min_x:max_x + 1][closer] = nid

    return id_buf, depth_buf, node_names


def rasterize_node_ids(
    primitives: list[dict[str, Any]],
    pv_bits: list[int],
    width: int,
    height: int,
    skip_nodes: set[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Z-buffered software rasterization returning per-pixel node_id [H, W] int32 (-1 = sky) and node names."""
    id_buf, _, node_names = rasterize_node_ids_and_depth(primitives, pv_bits, width, height, skip_nodes=skip_nodes)
    return id_buf, node_names


def build_specimen_masks(
    primitives: list[dict[str, Any]],
    pv_bits: list[int],
    width: int,
    height: int,
    *,
    erode_px: int = 2,
    min_pixels: int = 64,
    only_nodes: list[str] | None = None,
    skip_nodes: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute eroded boolean masks for each visible specimen node in the camera view."""
    id_buf, node_names = rasterize_node_ids(primitives, pv_bits, width, height, skip_nodes=skip_nodes)
    allowed = set(only_nodes) if only_nodes is not None else None
    masks: dict[str, np.ndarray] = {}
    for nid, nname in enumerate(node_names):
        if allowed is not None and nname not in allowed:
            continue
        raw = id_buf == nid
        if int(np.count_nonzero(raw)) < min_pixels:
            continue
        eroded = erode_mask(raw, pixels=erode_px)
        if int(np.count_nonzero(eroded)) >= min_pixels:
            masks[nname] = eroded
    return masks
