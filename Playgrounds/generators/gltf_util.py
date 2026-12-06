"""Shared procedural glTF 2.0 geometry, texture, environment, and setup builders for ZenTest Playgrounds."""
from __future__ import annotations

import base64
import copy
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def data_uri_png(rgba_float: np.ndarray) -> str:
    raw = np.clip(np.round(rgba_float * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(raw, mode='RGBA').save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def quad_mesh(p0, p1, p2, p3, uv0=None, uv1=None, color=None, tiles: tuple[float, float] = (1.0, 1.0)):
    """Outward-facing quad (2 triangles) with explicit normals, UVs, and optional vertex colors."""
    a, b, c, d = [np.asarray(p, dtype=np.float32) for p in (p0, p1, p2, p3)]
    n = np.cross(b - a, c - a)
    n /= max(float(np.linalg.norm(n)), 1e-12)
    positions = np.stack([a, b, c, d], axis=0)
    normals = np.tile(n[None, :], (4, 1))
    tx, ty = tiles
    u0 = (
        np.array([[0, ty], [tx, ty], [tx, 0], [0, 0]], dtype=np.float32)
        if uv0 is None
        else np.asarray(uv0, dtype=np.float32)
    )
    u1 = u0.copy() if uv1 is None else np.asarray(uv1, dtype=np.float32)
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    cols = None if color is None else np.asarray(color, dtype=np.float32)
    return positions, normals, u0, u1, cols, indices


def box_mesh(lo, hi, color=None, inward: bool = False):
    """Axis-aligned box (12 triangles, flat normals per face). Set inward=True for room enclosures."""
    x0, y0, z0 = [float(v) for v in lo]
    x1, y1, z1 = [float(v) for v in hi]
    faces = [
        ([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]),  # +Z
        ([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]),  # -Z
        ([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]),  # +X
        ([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]),  # -X
        ([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]),  # +Y
        ([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]),  # -Y
    ]
    all_p, all_n, all_u0, all_u1, all_i = [], [], [], [], []
    for k, (p0, p1, p2, p3) in enumerate(faces):
        if inward:
            p0, p1, p2, p3 = p0, p3, p2, p1
        pos, nrm, u0, u1, _, idx = quad_mesh(p0, p1, p2, p3)
        all_p.append(pos)
        all_n.append(nrm)
        all_u0.append(u0)
        all_u1.append(u1)
        all_i.append(idx + k * 4)
    pos = np.concatenate(all_p, axis=0)
    nrm = np.concatenate(all_n, axis=0)
    uv0 = np.concatenate(all_u0, axis=0)
    uv1 = np.concatenate(all_u1, axis=0)
    ind = np.concatenate(all_i, axis=0)
    cols = None if color is None else np.tile(np.asarray(color, dtype=np.float32)[None, :], (len(pos), 1))
    return pos, nrm, uv0, uv1, cols, ind


def sphere_mesh(center, radius: float, rings: int = 16, sectors: int = 28):
    """Closed outward-facing UV sphere with smooth normals."""
    cx, cy, cz = [float(v) for v in center]
    pos, nrm, uv0, ind = [], [], [], []
    for r in range(rings + 1):
        theta = math.pi * r / rings
        st, ct = math.sin(theta), math.cos(theta)
        for s in range(sectors + 1):
            phi = 2.0 * math.pi * s / sectors
            nx, ny, nz = st * math.cos(phi), ct, st * math.sin(phi)
            pos.append([cx + radius * nx, cy + radius * ny, cz + radius * nz])
            nrm.append([nx, ny, nz])
            uv0.append([s / sectors, r / rings])
    stride = sectors + 1
    for r in range(rings):
        for s in range(sectors):
            a = r * stride + s
            b = a + 1
            c = a + stride
            d = c + 1
            if r > 0:
                ind.extend([a, b, c])
            if r < rings - 1:
                ind.extend([b, d, c])
    pos_a = np.asarray(pos, dtype=np.float32)
    nrm_a = np.asarray(nrm, dtype=np.float32)
    uv0_a = np.asarray(uv0, dtype=np.float32)
    return pos_a, nrm_a, uv0_a, uv0_a.copy(), None, np.asarray(ind, dtype=np.uint32)


def cylinder_mesh(center_bottom, radius: float, height: float, segments: int = 16):
    """Vertical closed cylinder along +Y with smooth sides and flat caps."""
    cx, cy, cz = [float(v) for v in center_bottom]
    pos, nrm, uv0, ind = [], [], [], []
    for s in range(segments + 1):
        phi = 2.0 * math.pi * s / segments
        nx, nz = math.cos(phi), math.sin(phi)
        pos.append([cx + radius * nx, cy, cz + radius * nz])
        nrm.append([nx, 0.0, nz])
        uv0.append([s / segments, 1.0])
        pos.append([cx + radius * nx, cy + height, cz + radius * nz])
        nrm.append([nx, 0.0, nz])
        uv0.append([s / segments, 0.0])
    for s in range(segments):
        a = s * 2
        b = a + 1
        c = a + 2
        d = a + 3
        ind.extend([a, b, c, b, d, c])
    # Top & bottom caps
    for is_top in (False, True):
        y = cy + height if is_top else cy
        ny = 1.0 if is_top else -1.0
        center_idx = len(pos)
        pos.append([cx, y, cz])
        nrm.append([0.0, ny, 0.0])
        uv0.append([0.5, 0.5])
        ring_start = len(pos)
        for s in range(segments):
            phi = 2.0 * math.pi * s / segments
            px, pz = math.cos(phi), math.sin(phi)
            pos.append([cx + radius * px, y, cz + radius * pz])
            nrm.append([0.0, ny, 0.0])
            uv0.append([0.5 + 0.5 * px, 0.5 + 0.5 * pz])
        for s in range(segments):
            v1 = ring_start + s
            v2 = ring_start + ((s + 1) % segments)
            if is_top:
                ind.extend([center_idx, v2, v1])
            else:
                ind.extend([center_idx, v1, v2])
    pos_a = np.asarray(pos, dtype=np.float32)
    nrm_a = np.asarray(nrm, dtype=np.float32)
    uv0_a = np.asarray(uv0, dtype=np.float32)
    return pos_a, nrm_a, uv0_a, uv0_a.copy(), None, np.asarray(ind, dtype=np.uint32)


def rot_y_quat(degrees: float) -> list[float]:
    half = math.radians(degrees) * 0.5
    return [0.0, math.sin(half), 0.0, math.cos(half)]


def make_checker_texture(size: int = 128, cells: int = 8,
                         c0=(0.15, 0.15, 0.17), c1=(0.88, 0.88, 0.90)) -> str:
    yy, xx = np.mgrid[0:size, 0:size]
    step = max(1, size // cells)
    chk = (((xx // step) + (yy // step)) % 2).astype(np.float32)
    rgba = np.ones((size, size, 4), dtype=np.float32)
    for k in range(3):
        rgba[..., k] = c0[k] * (1.0 - chk) + c1[k] * chk
    return data_uri_png(rgba)


def make_cobble_normal_texture(size: int = 128, freq: float = 6.0, strength: float = 0.65) -> str:
    """High-frequency stone/cobble tangent-space normal map exercising normal-mapped glossy upsampling."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx + 0.5) / size
    v = (yy + 0.5) / size
    # Multi-octave deterministic height derivatives
    dx = (
        0.55 * np.cos(u * 2.0 * np.pi * freq) * np.sin(v * 2.0 * np.pi * freq)
        + 0.30 * np.cos((u + v) * 2.0 * np.pi * (freq * 2.0))
        + 0.15 * np.sin(u * 2.0 * np.pi * (freq * 4.0))
    ) * strength
    dy = (
        0.55 * np.sin(u * 2.0 * np.pi * freq) * np.cos(v * 2.0 * np.pi * freq)
        + 0.30 * np.cos((u - v) * 2.0 * np.pi * (freq * 2.0))
        + 0.15 * np.cos(v * 2.0 * np.pi * (freq * 4.0))
    ) * strength
    nx = np.clip(-dx, -0.85, 0.85)
    ny = np.clip(-dy, -0.85, 0.85)
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.05))
    rgba = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5, np.ones_like(nx)], axis=-1)
    return data_uri_png(rgba)


def make_foliage_cutout_texture(size: int = 128) -> str:
    """Deterministic leaf cluster alpha-mask texture."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx + 0.5) / size
    v = (yy + 0.5) / size
    alpha = np.zeros((size, size), dtype=np.float32)
    # 5 overlapping stylized leaf ellipses
    leaves = [
        (0.50, 0.50, 0.24, 0.42, 0.0),
        (0.28, 0.45, 0.16, 0.28, 0.45),
        (0.72, 0.45, 0.16, 0.28, -0.45),
        (0.35, 0.72, 0.14, 0.22, 0.65),
        (0.65, 0.72, 0.14, 0.22, -0.65),
    ]
    for cx, cy, rx, ry, ang in leaves:
        ca, sa = math.cos(ang), math.sin(ang)
        du, dv = u - cx, v - cy
        lu = ca * du - sa * dv
        lv = sa * du + ca * dv
        inside = (lu / rx) ** 2 + (lv / ry) ** 2 <= 1.0
        alpha = np.where(inside, 1.0, alpha)
    rgba = np.zeros((size, size, 4), dtype=np.float32)
    rgba[..., 0] = 0.18 + 0.12 * v
    rgba[..., 1] = 0.42 + 0.18 * (1.0 - np.abs(u - 0.5) * 2.0)
    rgba[..., 2] = 0.14
    rgba[..., 3] = alpha
    return data_uri_png(rgba)


def make_decal_texture(size: int = 64) -> str:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx + 0.5) / size
    v = (yy + 0.5) / size
    dist = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    rgba = np.ones((size, size, 4), dtype=np.float32)
    rgba[..., 0] = 0.26
    rgba[..., 1] = 0.21
    rgba[..., 2] = 0.17
    rgba[..., 3] = np.clip((0.46 - dist) / 0.12, 0.0, 1.0)
    return data_uri_png(rgba)


def make_light_entry(
    light_id: int,
    *,
    light_type: int,
    position: list[float],
    direction: list[float],
    color: list[float],
    intensity: float,
    light_range: float = 0.0,
    inner_deg: float = 18.0,
    outer_deg: float = 36.0,
    enabled: bool = True,
    casts_shadows: bool = True,
) -> dict[str, Any]:
    d = np.asarray(direction, dtype=np.float64)
    nrm = float(np.linalg.norm(d))
    if nrm > 1e-12:
        d = d / nrm
    return {
        'id': int(light_id),
        'origin': 1,
        'light': {
            'type': int(light_type),
            'position': [float(v) for v in position],
            'direction': [float(v) for v in d],
            'color': [float(v) for v in color],
            'intensity': float(intensity),
            'range': float(light_range),
            'innerAngleDegrees': float(inner_deg),
            'outerAngleDegrees': float(outer_deg),
            'enabled': bool(enabled),
            'castsShadows': bool(casts_shadows),
            'includeEnclosureInGI': True,
        },
    }


class GltfBuilder:
    """Minimal deterministic glTF 2.0 scene writer."""

    def __init__(self, scene_name: str = 'ZenTestPlayground'):
        self.scene_name = scene_name
        self.blob = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []
        self.textures: list[dict[str, Any]] = []
        self.samplers = [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}]
        self.materials: list[dict[str, Any]] = []
        self.meshes: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self.lights: list[dict[str, Any]] = []
        self.extensions_used: set[str] = set()
        self.tex_index: dict[str, int] = {}
        self.mat_index: dict[str, int] = {}
        self.node_index: dict[str, int] = {}

    def add_texture(self, key: str, data_uri: str) -> int:
        if key not in self.tex_index:
            img_idx = len(self.images)
            self.images.append({'uri': data_uri, 'mimeType': 'image/png'})
            tex_idx = len(self.textures)
            self.textures.append({'source': img_idx, 'sampler': 0})
            self.tex_index[key] = tex_idx
        return self.tex_index[key]

    def add_material(self, name: str, spec: dict[str, Any]) -> int:
        m = copy.deepcopy(spec)
        m['name'] = name
        for ext in m.get('extensions', {}):
            self.extensions_used.add(ext)
        for slot in ('baseColorTexture', 'metallicRoughnessTexture', 'normalTexture', 'occlusionTexture', 'emissiveTexture'):
            container = m.get('pbrMetallicRoughness', {}) if slot in ('baseColorTexture', 'metallicRoughnessTexture') else m
            if slot in container and 'extensions' in container[slot]:
                self.extensions_used.update(container[slot]['extensions'].keys())
        idx = len(self.materials)
        self.materials.append(m)
        self.mat_index[name] = idx
        return idx

    def _push_accessor(self, arr: np.ndarray, acc_type: str, comp_type: int,
                       target: int | None = None, bounds: bool = False) -> int:
        while len(self.blob) % 4:
            self.blob.append(0)
        offset = len(self.blob)
        raw = arr.tobytes()
        self.blob.extend(raw)
        bv: dict[str, Any] = {'buffer': 0, 'byteOffset': offset, 'byteLength': len(raw)}
        if target is not None:
            bv['target'] = target
        bv_idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        acc: dict[str, Any] = {'bufferView': bv_idx, 'componentType': comp_type, 'count': len(arr), 'type': acc_type}
        if bounds:
            acc['min'] = arr.min(axis=0).tolist()
            acc['max'] = arr.max(axis=0).tolist()
        acc_idx = len(self.accessors)
        self.accessors.append(acc)
        return acc_idx

    def add_mesh_node(self, name: str, geom, material_idx: int,
                      translation=None, rotation=None, scale=None) -> int:
        pos, nrm, uv0, uv1, cols, ind = geom
        attrs: dict[str, int] = {
            'POSITION': self._push_accessor(pos.astype('<f4'), 'VEC3', 5126, 34962, bounds=True),
            'NORMAL': self._push_accessor(nrm.astype('<f4'), 'VEC3', 5126, 34962),
            'TEXCOORD_0': self._push_accessor(uv0.astype('<f4'), 'VEC2', 5126, 34962),
            'TEXCOORD_1': self._push_accessor(uv1.astype('<f4'), 'VEC2', 5126, 34962),
        }
        if cols is not None:
            attrs['COLOR_0'] = self._push_accessor(cols.astype('<f4'), 'VEC4', 5126, 34962)
        ind_acc = self._push_accessor(ind.astype('<u4'), 'SCALAR', 5125, 34963)
        prim: dict[str, Any] = {'attributes': attrs, 'indices': ind_acc, 'material': material_idx}
        mesh_idx = len(self.meshes)
        self.meshes.append({'name': name, 'primitives': [prim]})
        node: dict[str, Any] = {'name': name, 'mesh': mesh_idx}
        if translation is not None:
            node['translation'] = [float(v) for v in translation]
        if rotation is not None:
            node['rotation'] = [float(v) for v in rotation]
        if scale is not None:
            node['scale'] = [float(v) for v in scale]
        idx = len(self.nodes)
        self.nodes.append(node)
        self.node_index[name] = idx
        return idx

    def save(self, folder: Path, stem: str) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        bin_name = f'{stem}.bin'
        (folder / bin_name).write_bytes(self.blob)
        doc: dict[str, Any] = {
            'asset': {'version': '2.0', 'generator': 'ZenTest Playground Generator'},
            'scene': 0,
            'scenes': [{'name': self.scene_name, 'nodes': list(range(len(self.nodes)))}],
            'nodes': self.nodes,
            'meshes': self.meshes,
            'materials': self.materials,
            'textures': self.textures,
            'images': self.images,
            'samplers': self.samplers,
            'accessors': self.accessors,
            'bufferViews': self.buffer_views,
            'buffers': [{'uri': bin_name, 'byteLength': len(self.blob)}],
        }
        if self.lights:
            self.extensions_used.add('KHR_lights_punctual')
            doc['extensions'] = {'KHR_lights_punctual': {'lights': self.lights}}
        if self.extensions_used:
            doc['extensionsUsed'] = sorted(self.extensions_used)
        gltf_path = folder / f'{stem}.gltf'
        gltf_path.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        return gltf_path


def to_normalized(pt, norm: dict[str, Any]) -> list[float]:
    c = np.asarray(norm['center'], dtype=np.float64)
    s = float(norm['scale'])
    return ((np.asarray(pt, dtype=np.float64) - c) * s).tolist()
