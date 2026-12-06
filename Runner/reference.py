"""Unified Tier-A (Mitsuba 3 CUDA) and Tier-B (converged ZenApp) ground-truth reference engine."""
from __future__ import annotations

import base64
import copy
import gc
import io
import json
import math
from pathlib import Path
import sys
from typing import Any
from urllib.parse import unquote
from urllib.request import url2pathname

import numpy as np
from PIL import Image

from common import (
    DEFAULT_REFERENCE_CACHE,
    DEFAULT_ZENAPP,
    SCHEMA_VERSION,
    file_sha256,
    json_sha256,
    load_capture_pair,
    read_json,
    read_ktx_cubemap,
    reinhard_to_srgb_u8,
    run_zenapp,
    write_json,
)


def schlick_fresnel(cos_theta: float, ior: float, specular_weight: float = 1.0,
                    specular_color=(1.0, 1.0, 1.0)) -> np.ndarray:
    cos_theta = float(np.clip(cos_theta, 0.0, 1.0))
    sc = np.asarray(specular_color, dtype=np.float64)
    if ior == 0.0:
        f0 = np.minimum(sc, 1.0) * specular_weight
        f90 = f0
    else:
        ior = max(float(ior), 1.0)
        diel_f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
        f0 = np.minimum(diel_f0 * sc, 1.0) * specular_weight
        f90 = np.full(3, float(specular_weight), dtype=np.float64)
    return f0 + (f90 - f0) * ((1.0 - cos_theta) ** 5)


def analytic_thin_transmittance(
    base_color=(1.0, 1.0, 1.0),
    alpha: float = 1.0,
    alpha_mode: str = 'OPAQUE',
    alpha_cutoff: float = 0.5,
    transmission: float = 0.0,
    metallic: float = 0.0,
    ior: float = 1.5,
    cos_theta: float = 1.0,
    specular_weight: float = 1.0,
    specular_color=(1.0, 1.0, 1.0),
    clearcoat: float = 0.0,
) -> np.ndarray:
    if alpha_mode == 'MASK':
        c = 1.0 if alpha >= alpha_cutoff else 0.0
    elif alpha_mode == 'BLEND':
        c = float(np.clip(alpha, 0.0, 1.0))
    else:
        c = 1.0
    if c <= 0.0:
        return np.ones(3, dtype=np.float64)
    fresnel = schlick_fresnel(cos_theta, ior, specular_weight, specular_color)
    coat_f = 0.04 + 0.96 * ((1.0 - float(np.clip(cos_theta, 0.0, 1.0))) ** 5)
    t_coat = 1.0 - clearcoat * coat_f
    optical = transmission * (1.0 - metallic) * np.asarray(base_color, dtype=np.float64) * (1.0 - fresnel) * t_coat
    return np.clip((1.0 - c) + c * optical, 0.0, 1.0)


def analytic_volume_transmittance(
    thickness_world: float,
    attenuation_color=(1.0, 1.0, 1.0),
    attenuation_distance: float = float('inf'),
    base_color=(1.0, 1.0, 1.0),
    transmission: float = 1.0,
    metallic: float = 0.0,
    ior: float = 1.5,
    cos_theta: float = 1.0,
    interfaces: int = 2,
    specular_weight: float = 1.0,
    specular_color=(1.0, 1.0, 1.0),
    clearcoat: float = 0.0,
) -> np.ndarray:
    fresnel = schlick_fresnel(cos_theta, ior, specular_weight, specular_color)
    coat_f = 0.04 + 0.96 * ((1.0 - float(np.clip(cos_theta, 0.0, 1.0))) ** 5)
    t_coat = 1.0 - clearcoat * coat_f
    surface = np.sqrt(transmission * (1.0 - metallic) * np.asarray(base_color, dtype=np.float64))
    iface = (surface * (1.0 - fresnel) * t_coat) ** interfaces
    if math.isfinite(attenuation_distance) and attenuation_distance > 0.0:
        att = np.power(
            np.maximum(np.asarray(attenuation_color, dtype=np.float64), 1e-6),
            thickness_world / attenuation_distance,
        )
    else:
        att = np.ones(3, dtype=np.float64)
    return np.clip(iface * att, 0.0, 1.0)


def _decode_uri(base_dir: Path, uri: str) -> bytes:
    if uri.startswith('data:'):
        return base64.b64decode(uri.split(',', 1)[1])
    if uri.startswith('file:'):
        return Path(url2pathname(uri.removeprefix('file:'))).read_bytes()
    return (base_dir / unquote(uri)).read_bytes()


def _node_matrix(node: dict[str, Any]) -> np.ndarray:
    if 'matrix' in node:
        return np.array(node['matrix'], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get('rotation', [0.0, 0.0, 0.0, 1.0])
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, :3] *= np.asarray(node.get('scale', [1.0, 1.0, 1.0]), dtype=np.float64)[None, :]
    m[:3, 3] = np.asarray(node.get('translation', [0.0, 0.0, 0.0]), dtype=np.float64)
    return m


def load_gltf_primitives(gltf_path: Path | str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Parse a glTF 2.0 scene into ZenEngine-normalized world-space primitives + full material metadata."""
    path = Path(gltf_path)
    doc = json.loads(path.read_text(encoding='utf-8'))
    buffers = [_decode_uri(path.parent, b['uri']) for b in doc.get('buffers', [])]

    def accessor(index: int) -> np.ndarray:
        a = doc['accessors'][index]
        view = doc['bufferViews'][a['bufferView']]
        dtype = np.dtype({5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']])
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
        out = np.ndarray(
            (a['count'], width),
            dtype,
            buffer=buffers[view['buffer']],
            offset=view.get('byteOffset', 0) + a.get('byteOffset', 0),
            strides=(view.get('byteStride', width * dtype.itemsize), dtype.itemsize),
        ).astype(np.float64)
        if a.get('normalized'):
            out = np.maximum(-1.0, out / np.iinfo(dtype).max)
        return out

    def load_image(tex_info: dict[str, Any] | None, srgb: bool) -> np.ndarray | None:
        if not tex_info:
            return None
        tex = doc['textures'][tex_info['index']]
        img = doc['images'][tex['source']]
        if 'uri' in img:
            raw = _decode_uri(path.parent, img['uri'])
        else:
            v = doc['bufferViews'][img['bufferView']]
            raw = buffers[v['buffer']][v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]
        rgba = np.asarray(Image.open(io.BytesIO(raw)).convert('RGBA'), dtype=np.float32) / 255.0
        if srgb:
            rgb = rgba[..., :3]
            rgba[..., :3] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return rgba

    def extract_uv(tex_info: dict[str, Any] | None, attributes: dict[str, int], count: int) -> np.ndarray:
        if not tex_info:
            return np.zeros((count, 2), dtype=np.float64)
        tr = tex_info.get('extensions', {}).get('KHR_texture_transform', {})
        channel = tr.get('texCoord', tex_info.get('texCoord', 0))
        key = f'TEXCOORD_{channel}'
        uv = accessor(attributes[key]) if key in attributes else np.zeros((count, 2), dtype=np.float64)
        c, s = math.cos(tr.get('rotation', 0.0)), math.sin(tr.get('rotation', 0.0))
        scale = np.asarray(tr.get('scale', [1.0, 1.0]), dtype=np.float64)
        offset = np.asarray(tr.get('offset', [0.0, 0.0]), dtype=np.float64)
        return (uv * scale) @ np.array([[c, s], [-s, c]]) + offset

    materials: list[dict[str, Any]] = []
    for idx, m in enumerate(doc.get('materials', [])):
        pbr = m.get('pbrMetallicRoughness', {})
        ext = m.get('extensions', {})
        sg = ext.get('KHR_materials_pbrSpecularGlossiness')
        base_factor = list(sg.get('diffuseFactor', [1, 1, 1, 1])) if sg else list(pbr.get('baseColorFactor', [1, 1, 1, 1]))
        base_tex = sg.get('diffuseTexture') if sg else pbr.get('baseColorTexture')
        spec_ext = ext.get('KHR_materials_specular', {})
        trans_ext = ext.get('KHR_materials_transmission', {})
        vol_ext = ext.get('KHR_materials_volume', {})
        cc_ext = ext.get('KHR_materials_clearcoat', {})
        dt_ext = ext.get('KHR_materials_diffuse_transmission', {})
        aniso_ext = ext.get('KHR_materials_anisotropy', {})
        em_str = ext.get('KHR_materials_emissive_strength', {}).get('emissiveStrength', 1.0)
        normal_tex = m.get('normalTexture')
        materials.append(dict(
            index=idx,
            name=m.get('name', f'mat_{idx}'),
            alpha_mode=m.get('alphaMode', 'OPAQUE'),
            alpha_cutoff=float(m.get('alphaCutoff', 0.5)),
            double_sided=bool(m.get('doubleSided', False)),
            unlit='KHR_materials_unlit' in ext,
            base_color=np.asarray(base_factor[:3], dtype=np.float64),
            alpha=float(base_factor[3]),
            metallic=0.0 if sg else float(pbr.get('metallicFactor', 1.0)),
            roughness=(1.0 - float(sg.get('glossinessFactor', 1.0))) if sg else float(pbr.get('roughnessFactor', 1.0)),
            emissive=np.asarray(m.get('emissiveFactor', [0, 0, 0]), dtype=np.float64) * float(em_str),
            emissive_tex_info=m.get('emissiveTexture'),
            emissive_image=load_image(m.get('emissiveTexture'), srgb=True),
            ior=float(ext.get('KHR_materials_ior', {}).get('ior', 1.5)),
            specular_weight=float(spec_ext.get('specularFactor', 1.0)),
            specular_color=np.asarray(spec_ext.get('specularColorFactor', [1, 1, 1]), dtype=np.float64),
            transmission=float(trans_ext.get('transmissionFactor', 0.0)),
            thickness=float(vol_ext.get('thicknessFactor', 0.0)),
            attenuation_distance=float(vol_ext.get('attenuationDistance', float('inf'))),
            attenuation_color=np.asarray(vol_ext.get('attenuationColor', [1, 1, 1]), dtype=np.float64),
            clearcoat=float(cc_ext.get('clearcoatFactor', 0.0)),
            clearcoat_roughness=float(cc_ext.get('clearcoatRoughnessFactor', 0.0)),
            anisotropy=float(aniso_ext.get('anisotropyStrength', 0.0)),
            diffuse_transmission=float(dt_ext.get('diffuseTransmissionFactor', 0.0)),
            diffuse_transmission_color=np.asarray(dt_ext.get('diffuseTransmissionColorFactor', [1, 1, 1]), dtype=np.float64),
            base_tex_info=base_tex,
            base_image=load_image(base_tex, srgb=True),
            trans_tex_info=trans_ext.get('transmissionTexture'),
            trans_image=load_image(trans_ext.get('transmissionTexture'), srgb=False),
            mr_tex_info=pbr.get('metallicRoughnessTexture'),
            mr_image=load_image(pbr.get('metallicRoughnessTexture'), srgb=False),
            normal_tex_info=normal_tex,
            normal_image=load_image(normal_tex, srgb=False),
            normal_scale=float(normal_tex.get('scale', 1.0)) if normal_tex else 1.0,
        ))

    primitives: list[dict[str, Any]] = []

    def visit(node_index: int, parent: np.ndarray) -> None:
        node = doc['nodes'][node_index]
        world = parent @ _node_matrix(node)
        if 'mesh' in node:
            lin = world[:3, :3]
            nmat = np.linalg.inv(lin).T
            flip = np.linalg.det(lin) < 0.0
            for prim_idx, prim in enumerate(doc['meshes'][node['mesh']]['primitives']):
                attrs = prim['attributes']
                pos = accessor(attrs['POSITION']) @ lin.T + world[:3, 3]
                faces = (
                    accessor(prim['indices']).astype(np.uint32).reshape(-1, 3)
                    if 'indices' in prim
                    else np.arange(len(pos), dtype=np.uint32).reshape(-1, 3)
                )
                if flip:
                    faces = faces[:, ::-1].copy()
                normals = None
                if 'NORMAL' in attrs:
                    normals = accessor(attrs['NORMAL']) @ nmat.T
                    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
                mat_idx = prim.get('material', -1)
                mat = materials[mat_idx] if mat_idx >= 0 else None
                uv_src = None
                if mat:
                    uv_src = mat['base_tex_info'] or mat['emissive_tex_info'] or mat['normal_tex_info'] or mat['mr_tex_info']
                uv = extract_uv(uv_src, attrs, len(pos))
                trans_uv = extract_uv(mat['trans_tex_info'] if mat else None, attrs, len(pos))
                vcol = np.ones((len(pos), 4), dtype=np.float64)
                if 'COLOR_0' in attrs:
                    c = accessor(attrs['COLOR_0'])
                    vcol[:, :c.shape[1]] = c
                primitives.append(dict(
                    node_name=node.get('name', f'node_{node_index}'),
                    mesh=node['mesh'],
                    primitive=prim_idx,
                    material_index=mat_idx,
                    material=mat,
                    positions=pos,
                    normals=normals,
                    faces=faces,
                    uv=uv,
                    trans_uv=trans_uv,
                    vertex_color=vcol,
                ))
        for child in node.get('children', []):
            visit(child, world)

    for root in doc['scenes'][doc.get('scene', 0)]['nodes']:
        visit(root, np.eye(4, dtype=np.float64))

    all_pos = np.concatenate([p['positions'][p['faces'].ravel()] for p in primitives])
    lo, hi = all_pos.min(axis=0), all_pos.max(axis=0)
    center = (lo + hi) * 0.5
    extent = float(np.max(hi - lo))
    scale = 1.0 / max(extent, 1e-12)
    for p in primitives:
        p['positions'] = (p['positions'] - center) * scale

    return primitives, materials, dict(center=center.tolist(), scale=scale, extent=extent)


_MITSUBA_MODULE = None


def setup_mitsuba(backend: str = 'cuda'):
    """Initialize Mitsuba 3 with its CUDA backend once per process."""
    global _MITSUBA_MODULE
    if backend != 'cuda':
        raise ValueError(f'Ground-truth references require the CUDA backend, not {backend!r}')
    if _MITSUBA_MODULE is not None:
        return _MITSUBA_MODULE
    import mitsuba as mi
    mi.set_variant('cuda_ad_rgb')
    import drjit as dr
    dr.eval(dr.zeros(mi.Float, 1))
    _MITSUBA_MODULE = mi
    return mi


def cleanup_drjit() -> None:
    if 'drjit' in sys.modules:
        import drjit
        gc.collect()
        drjit.sync_thread()
        drjit.flush_kernel_cache()
        drjit.flush_malloc_cache()


def _sample_ktx_cube_world(cube: np.ndarray, directions: np.ndarray, rotation_rad: float = 0.0) -> np.ndarray:
    """Sample a ZenEngine file-loaded KTX cubemap matching skybox.frag EnvironmentSourceDirection."""
    d = directions.copy()
    if abs(rotation_rad) > 1e-9:
        c, s = math.cos(rotation_rad), math.sin(rotation_rad)
        rx = c * d[:, 0] - s * d[:, 2]
        rz = s * d[:, 0] + c * d[:, 2]
        d[:, 0], d[:, 2] = rx, rz
    # File cubemaps use inverted Y in ZenEngine (EnvironmentSourceDirection flips Y).
    d[:, 1] = -d[:, 1]

    axis = np.argmax(np.abs(d), axis=1)
    faces = axis * 2 + (d[np.arange(len(d)), axis] < 0)
    uv = np.empty((len(d), 2), dtype=np.float64)
    for face in range(6):
        mask = faces == face
        if not np.any(mask):
            continue
        x, y, z = d[mask].T
        major = np.maximum(np.abs(d[mask, axis[mask]]), 1e-12)
        sc, tc = ((-z, -y), (z, -y), (x, z), (x, -z), (x, -y), (-x, -y))[face]
        uv[mask] = np.stack((sc / major, tc / major), axis=-1) * 0.5 + 0.5

    size = cube.shape[1]
    px = uv[:, 0] * size - 0.5
    py = uv[:, 1] * size - 0.5
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    fx = (px - x0)[:, None]
    fy = (py - y0)[:, None]
    out = np.zeros((len(d), 3), dtype=np.float64)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        xi = np.clip(x0 + dx, 0, size - 1)
        yi = np.clip(y0 + dy, 0, size - 1)
        w = (fx if dx else (1.0 - fx)) * (fy if dy else (1.0 - fy))
        out += cube[faces, yi, xi, :3] * w
    return out


def _ktx_to_mitsuba_equirect(ktx_path: Path, rotation_deg: float = 0.0, width: int = 512) -> np.ndarray:
    """Resample a ZenEngine KTX cubemap into Mitsuba's exact (theta, phi) equirectangular float32 bitmap."""
    cube = read_ktx_cubemap(ktx_path)
    height = width // 2
    u = (np.arange(width, dtype=np.float64) + 0.5) / width
    v = (np.arange(height, dtype=np.float64) + 0.5) / height
    theta, phi = np.meshgrid(v * np.pi, u * 2.0 * np.pi, indexing='ij')
    dirs = np.stack(
        [np.sin(theta) * np.sin(phi), np.cos(theta), -np.sin(theta) * np.cos(phi)],
        axis=-1,
    ).reshape(-1, 3)
    radiance = _sample_ktx_cube_world(cube, dirs, rotation_rad=math.radians(rotation_deg))
    return np.maximum(radiance.reshape(height, width, 3), 0.0).astype(np.float32)


def _mitsuba_bsdf(mi, m: dict[str, Any] | None, *, enable_normal_maps: bool = True,
                  vertex_color_mean: np.ndarray | None = None) -> dict[str, Any]:
    if m is None:
        return {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [0.5, 0.5, 0.5]}}
    if m.get('unlit'):
        # Display-referred unlit cards do not emit GI into neighbors; use flat diffuse so neighbors stay unpolluted.
        bc_unlit = np.clip(np.asarray(m['base_color'], dtype=np.float64), 0.0, 1.0).tolist()
        return {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': bc_unlit}}

    bc = np.asarray(m['base_color'], dtype=np.float64)
    if vertex_color_mean is not None:
        bc = bc * np.asarray(vertex_color_mean[:3], dtype=np.float64)
    rgb = np.clip(bc, 0.0, 1.0).tolist()
    base_color_param: dict[str, Any] = {'type': 'rgb', 'value': rgb}
    if m['base_image'] is not None:
        tex_rgb = np.clip(m['base_image'][..., :3] * bc[None, None, :], 0.0, 1.0).astype(np.float32)
        base_color_param = {'type': 'bitmap', 'bitmap': mi.Bitmap(tex_rgb), 'raw': True}

    if m['transmission'] > 0.0:
        if m['thickness'] <= 0.0:
            # Thin single-sheet glass: full baseColor * transmission applied across the single sheet.
            trans_tint = np.clip(bc * float(m['transmission']), 0.0, 1.0)
            trans_param: dict[str, Any] = {'type': 'rgb', 'value': trans_tint.tolist()}
            if m['base_image'] is not None:
                ttex = np.clip(m['base_image'][..., :3] * trans_tint[None, None, :], 0.0, 1.0).astype(np.float32)
                trans_param = {'type': 'bitmap', 'bitmap': mi.Bitmap(ttex), 'raw': True}
            if m['roughness'] > 0.08:
                base = {
                    'type': 'principledthin',
                    'base_color': base_color_param,
                    'roughness': float(max(m['roughness'], 0.04)),
                    'spec_trans': float(m['transmission']),
                    'eta': float(max(m['ior'], 1.01)),
                }
            else:
                base = {
                    'type': 'thindielectric',
                    'int_ior': float(max(m['ior'], 1.01)),
                    'ext_ior': 1.0,
                    'specular_transmittance': trans_param,
                }
        else:
            # Closed volume glass: sqrt(baseColor * transmission) per interface so entry + exit = baseColor * transmission.
            iface_tint = np.sqrt(np.clip(bc * float(m['transmission']), 0.0, 1.0))
            iface_param: dict[str, Any] = {'type': 'rgb', 'value': iface_tint.tolist()}
            if m['base_image'] is not None:
                itex = np.sqrt(np.clip(m['base_image'][..., :3] * bc[None, None, :] * float(m['transmission']), 0.0, 1.0)).astype(np.float32)
                iface_param = {'type': 'bitmap', 'bitmap': mi.Bitmap(itex), 'raw': True}
            if m['roughness'] > 0.08:
                base = {
                    'type': 'roughdielectric',
                    'int_ior': float(max(m['ior'], 1.01)),
                    'ext_ior': 1.0,
                    'alpha': float(max(m['roughness'] ** 2, 0.002)),
                    'specular_transmittance': iface_param,
                }
            else:
                base = {
                    'type': 'dielectric',
                    'int_ior': float(max(m['ior'], 1.01)),
                    'ext_ior': 1.0,
                    'specular_transmittance': iface_param,
                }
    elif m['diffuse_transmission'] > 0.0:
        base = {
            'type': 'principledthin',
            'base_color': base_color_param,
            'roughness': float(max(m['roughness'], 0.1)),
            'diff_trans': float(min(m['diffuse_transmission'] * 2.0, 2.0)),
        }
    else:
        is_matte_lambert = (
            m['mr_image'] is None
            and float(m['metallic']) <= 0.01
            and float(m['roughness']) >= 0.70
            and float(m['clearcoat']) <= 0.0
            and float(m['anisotropy']) <= 0.0
            and float(m['specular_weight']) >= 0.99
            and abs(float(m['ior']) - 1.5) <= 0.05
        )
        if is_matte_lambert:
            # glTF 2.0 uses energy-conserving Lambertian diffuse; Mitsuba `principled` uses Disney Burley 2012
            # retro-reflection (FD90) which violates energy conservation by +5.2% per bounce (+25% in Cornell multi-bounce).
            base = {'type': 'diffuse', 'reflectance': base_color_param}
        else:
            rough_param: Any = float(max(m['roughness'], 0.03))
            metal_param: Any = float(m['metallic'])
            if m['mr_image'] is not None:
                r_tex = np.clip(m['mr_image'][..., 1:2] * float(m['roughness']), 0.03, 1.0).astype(np.float32)
                m_tex = np.clip(m['mr_image'][..., 2:3] * float(m['metallic']), 0.0, 1.0).astype(np.float32)
                rough_param = {'type': 'bitmap', 'bitmap': mi.Bitmap(r_tex), 'raw': True}
                metal_param = {'type': 'bitmap', 'bitmap': mi.Bitmap(m_tex), 'raw': True}

            base = {
                'type': 'principled',
                'base_color': base_color_param,
                'metallic': metal_param,
                'roughness': rough_param,
                'anisotropic': float(m['anisotropy']),
                'clearcoat': float(m['clearcoat']),
                'clearcoat_gloss': float(max(1.0 - m['clearcoat_roughness'], 0.0)),
            }
            # Match glTF KHR_materials_ior + KHR_materials_specular dielectric F0.
            ior = float(m['ior'])
            spec_w = float(m['specular_weight'])
            if ior <= 0.0 or spec_w <= 0.0:
                base['specular'] = 0.0
            else:
                diel_f0 = ((max(ior, 1.001) - 1.0) / (max(ior, 1.001) + 1.0)) ** 2
                eff_f0 = min(diel_f0 * spec_w * float(np.mean(m['specular_color'])), 0.999)
                eff_eta = (1.0 + math.sqrt(eff_f0)) / max(1.0 - math.sqrt(eff_f0), 1e-4)
                base['eta'] = float(max(eff_eta, 1.001))

    if enable_normal_maps and m.get('normal_image') is not None:
        nrm = m['normal_image'][..., :3].astype(np.float32).copy()
        nscale = float(m.get('normal_scale', 1.0))
        if abs(nscale - 1.0) > 1e-5:
            xyz = nrm * 2.0 - 1.0
            xyz[..., 0] *= nscale
            xyz[..., 1] *= nscale
            xyz /= np.maximum(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8)
            nrm = np.clip(xyz * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
        base = {
            'type': 'normalmap',
            'normalmap': {'type': 'bitmap', 'bitmap': mi.Bitmap(nrm), 'raw': True},
            'bsdf': base,
        }

    # Wrap opaque surfaces with twosided when double_sided=True (transmissive / principledthin BSDFs are already two-sided)
    if m['double_sided'] and m['transmission'] <= 0.0 and m['diffuse_transmission'] <= 0.0:
        base = {'type': 'twosided', 'bsdf': base}

    if m['alpha_mode'] == 'MASK' and m['base_image'] is not None:
        alpha_tex = (m['base_image'][..., 3] * m['alpha'] >= m['alpha_cutoff']).astype(np.float32)[..., None]
        return {
            'type': 'mask',
            'opacity': {'type': 'bitmap', 'bitmap': mi.Bitmap(alpha_tex), 'raw': True},
            'bsdf': base,
        }
    if m['alpha_mode'] == 'BLEND' and m['transmission'] <= 0.0:
        # Use `mask` (with volpath integrator) instead of `blendbsdf(null, base)` so alpha=0 regions
        # transmit NEE direct-light shadow rays cleanly instead of casting opaque square shadows.
        if m['base_image'] is not None:
            w_tex = np.clip(m['base_image'][..., 3:4] * float(m['alpha']), 0.0, 1.0).astype(np.float32)
            opacity_param: Any = {'type': 'bitmap', 'bitmap': mi.Bitmap(w_tex), 'raw': True}
        else:
            opacity_param = float(np.clip(m['alpha'], 0.0, 1.0))
        return {
            'type': 'mask',
            'opacity': opacity_param,
            'bsdf': base,
        }
    return base


def render_mitsuba_reference(
    gltf_path: Path | str,
    setup: dict[str, Any],
    *,
    width: int,
    height: int,
    spp: int = 256,
    max_depth: int = 8,
    skip_nodes: set[str] | None = None,
) -> np.ndarray:
    """Render an independent converged CUDA Mitsuba 3 linear RGB float32 reference [H, W, 3]."""
    mi = setup_mitsuba('cuda')
    primitives, _, _norm = load_gltf_primitives(gltf_path)
    skip = skip_nodes or set()

    needs_volpath = False
    scene_dict: dict[str, Any] = {'type': 'scene'}

    cam = setup['camera']
    eye = np.asarray(cam['eye'], dtype=np.float64)
    target = np.asarray(cam['target'], dtype=np.float64)
    vfov = float(cam['verticalFovDegrees'])
    aspect = float(width) / float(height)
    hfov = math.degrees(2.0 * math.atan(math.tan(math.radians(vfov) * 0.5) * aspect))

    # Use StratifiedSampler for exact square power-of-two sample counts (e.g. 64, 256, 1024) for lower variance.
    spp_int = int(spp)
    root = int(round(math.sqrt(spp_int)))
    is_sq_pow2 = (root * root == spp_int) and (spp_int & (spp_int - 1) == 0)
    sampler_type = 'stratified' if is_sq_pow2 else 'independent'

    scene_dict['sensor'] = {
        'type': 'perspective',
        'fov': hfov,
        'fov_axis': 'x',
        'near_clip': float(cam.get('nearPlane', 1e-4)),
        'far_clip': float(cam.get('farPlane', 100.0)),
        'to_world': mi.ScalarTransform4f().look_at(
            origin=eye.tolist(),
            target=target.tolist(),
            up=[0.0, 1.0, 0.0],
        ),
        'film': {
            'type': 'hdrfilm',
            'width': int(width),
            'height': int(height),
            'pixel_format': 'rgb',
            'rfilter': {'type': 'box'},
        },
        'sampler': {'type': sampler_type, 'sample_count': spp_int},
    }

    for li, entry in enumerate(setup['rendering'].get('lights', [])):
        light = entry['light']
        if not light.get('enabled', True) or light.get('intensity', 0.0) <= 0.0:
            continue
        col = np.asarray(light['color'], dtype=np.float64) * float(light['intensity'])
        ltype = int(light['type'])
        if ltype == 0:
            d = np.asarray(light['direction'], dtype=np.float64)
            d /= max(float(np.linalg.norm(d)), 1e-12)
            scene_dict[f'light_{li}'] = {
                'type': 'directional',
                'direction': d.tolist(),
                'irradiance': {'type': 'rgb', 'value': col.tolist()},
            }
        elif ltype == 1:
            scene_dict[f'light_{li}'] = {
                'type': 'point',
                'position': [float(v) for v in light['position']],
                'intensity': {'type': 'rgb', 'value': col.tolist()},
            }
        elif ltype == 2:
            pos = np.asarray(light['position'], dtype=np.float64)
            d = np.asarray(light['direction'], dtype=np.float64)
            d /= max(float(np.linalg.norm(d)), 1e-12)
            up = [0.0, 1.0, 0.0] if abs(d[1]) < 0.95 else [0.0, 0.0, 1.0]
            scene_dict[f'light_{li}'] = {
                'type': 'spot',
                'to_world': mi.ScalarTransform4f().look_at(
                    origin=pos.tolist(),
                    target=(pos + d).tolist(),
                    up=up,
                ),
                'intensity': {'type': 'rgb', 'value': col.tolist()},
                'cutoff_angle': float(light.get('outerAngleDegrees', 45.0)),
                'beam_width': float(light.get('innerAngleDegrees', 25.0)),
            }

    env = setup['rendering'].get('environment', {})
    if env.get('lighting', False) and env.get('intensity', 0.0) > 0.0:
        env_path = Path(env['texturePath'])
        rot_deg = float(env.get('rotationDegrees', 0.0))
        scale = float(env['intensity'])
        if env_path.is_file() and env_path.suffix.lower() == '.ktx':
            equirect = _ktx_to_mitsuba_equirect(env_path, rotation_deg=rot_deg, width=512)
            scene_dict['env'] = {
                'type': 'envmap',
                'bitmap': mi.Bitmap(equirect),
                'scale': scale,
            }
        elif env_path.is_file() and env_path.suffix.lower() in ('.hdr', '.exr', '.png', '.jpg'):
            # Align ZenEngine's atan2(z, x) + 0.5 panorama longitude & EnvironmentDirection(rot_deg)
            # with Mitsuba's envmap (+X -> u=0.50, +Z -> u=0.75, -X -> u=0.00, -Z -> u=0.25).
            scene_dict['env'] = {
                'type': 'envmap',
                'filename': str(env_path),
                'scale': scale,
                'to_world': mi.ScalarTransform4f().rotate([0.0, 1.0, 0.0], 90.0 + rot_deg),
            }

    enable_normal_maps = bool(setup['rendering'].get('normalMaps', True))
    norm_scale = float(_norm['scale'])
    for idx, p in enumerate(primitives):
        if p['node_name'] in skip:
            continue
        m = p['material']
        if m is not None and m['alpha_mode'] in ('MASK', 'BLEND'):
            needs_volpath = True
        vcol_mean = p['vertex_color'].mean(axis=0) if p.get('vertex_color') is not None else None
        props = mi.Properties()
        props['bsdf'] = mi.load_dict(_mitsuba_bsdf(mi, m, enable_normal_maps=enable_normal_maps, vertex_color_mean=vcol_mean))
        if m is not None and not m.get('unlit') and np.any(m['emissive'] > 0.0):
            if m.get('emissive_image') is not None:
                em_tex = np.maximum(m['emissive_image'][..., :3] * m['emissive'][None, None, :], 0.0).astype(np.float32)
                props['emitter'] = mi.load_dict({
                    'type': 'area',
                    'radiance': {'type': 'bitmap', 'bitmap': mi.Bitmap(em_tex), 'raw': True},
                })
            else:
                props['emitter'] = mi.load_dict({'type': 'area', 'radiance': {'type': 'rgb', 'value': m['emissive'].tolist()}})
        # Attach Beer-Lambert homogeneous absorption interior medium for closed KHR_materials_volume meshes.
        if (
            m is not None
            and m['transmission'] > 0.0
            and m['thickness'] > 0.0
            and math.isfinite(m['attenuation_distance'])
            and m['attenuation_distance'] > 0.0
            and np.any(m['attenuation_color'] < 0.9999)
        ):
            att_dist_norm = float(m['attenuation_distance']) * norm_scale
            # Keep every RGB channel of sigma_t strictly positive so Mitsuba volpath spectral tracking never divides 0/0.
            att_col = np.clip(m['attenuation_color'], 1e-6, 0.9995)
            sigma_t = -np.log(att_col) / max(att_dist_norm, 1e-6)
            max_s = float(np.max(sigma_t))
            if max_s > 1e-6:
                sig_norm = np.maximum(sigma_t / max_s, 1e-4)
                props['interior'] = mi.load_dict({
                    'type': 'homogeneous',
                    'sigma_t': {'type': 'rgb', 'value': sig_norm.tolist()},
                    'scale': max_s,
                    'albedo': {'type': 'rgb', 'value': [0.0, 0.0, 0.0]},
                })
                needs_volpath = True
        has_normals = p['normals'] is not None
        mesh = mi.Mesh(f'm_{idx}', vertex_count=len(p['positions']), face_count=len(p['faces']),
                       props=props, has_vertex_normals=has_normals, has_vertex_texcoords=True)
        params = mi.traverse(mesh)
        params['vertex_positions'] = p['positions'].astype(np.float32).ravel()
        if has_normals:
            params['vertex_normals'] = p['normals'].astype(np.float32).ravel()
        params['vertex_texcoords'] = p['uv'].astype(np.float32).ravel()
        params['faces'] = p['faces'].astype(np.uint32).ravel()
        params.update()
        scene_dict[f'm_{idx}'] = mesh

    scene_dict['integrator'] = {
        'type': 'volpath' if needs_volpath else 'path',
        'max_depth': int(max_depth),
    }
    scene = mi.load_dict(scene_dict)
    rendered = mi.render(scene, spp=int(spp))
    return np.asarray(rendered, dtype=np.float32)


def render_zenapp_golden_reference(
    setup: dict[str, Any],
    work_dir: Path,
    *,
    width: int,
    height: int,
    supersample: int = 2,
    frames: int = 96,
    exe: Path = DEFAULT_ZENAPP,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Render a Tier-B supersampled, temporally-settled ZenApp screen-probes golden reference.

    Renders at (width*supersample x height*supersample) for `frames` frames and box-downsamples
    linear RGB back to (width x height) to suppress aliasing and stochastic noise while retaining
    exact glTF extension, WorldRadianceCache, and 2nd-bounce mirror shader semantics.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    rw, rh = int(width) * int(supersample), int(height) * int(supersample)
    ref_setup = copy.deepcopy(setup)
    ref_setup['run'].update(
        windowWidth=min(rw, 1920),
        windowHeight=min(rh, 1080),
        renderWidth=rw,
        renderHeight=rh,
        fullscreen=False,
        followWindow=False,
        vsync=False,
    )
    ref_setup['camera']['aspect'] = float(width) / float(height)
    setup_path = work_dir / 'golden_setup.zenrender'
    write_json(setup_path, ref_setup)
    prefix = work_dir / 'golden_capture'
    run_zenapp(
        [
            f'--setup={setup_path}',
            '--fixed-step',
            '--windowed',
            f'--width={rw}',
            f'--height={rh}',
            '--backend=hardware',
            '--gi-method=screen-probes',
            '--no-ui',
            '--vsync=0',
            '--async-compute=0',
            '--warmup-frames=0',
            '--capture-linear-rgb',
            f'--frames={frames}',
            f'--capture={prefix}',
            f'--capture-frames={frames}',
        ],
        work_dir / 'zenapp_golden.log',
        exe=exe,
    )
    ppm = Path(f'{prefix}.frame-{frames}.ppm')
    srgb_hi, linear_hi, meta = load_capture_pair(ppm)
    if linear_hi is None:
        raise RuntimeError(f'Golden ZenApp reference missing linear RGB beside {ppm}')
    if supersample > 1:
        linear = linear_hi.reshape(height, supersample, width, supersample, 3).mean(axis=(1, 3)).astype(np.float32)
        srgb_u8 = np.asarray(
            Image.fromarray(srgb_hi, mode='RGB').resize((width, height), Image.Resampling.BOX), dtype=np.uint8
        )
    else:
        linear = linear_hi.astype(np.float32)
        srgb_u8 = srgb_hi
    return srgb_u8, linear, meta


def render_zenapp_converged_reference(
    setup: dict[str, Any],
    work_dir: Path,
    *,
    width: int,
    height: int,
    reference_samples: int = 128,
    frames: int = 16,
    exe: Path = DEFAULT_ZENAPP,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Render a Tier-B converged brute-force pixel-gather ZenApp reference (full-res, no spatial filter)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    ref_setup = copy.deepcopy(setup)
    ref_setup['run'].update(
        windowWidth=int(width),
        windowHeight=int(height),
        renderWidth=int(width),
        renderHeight=int(height),
        fullscreen=False,
        followWindow=False,
        vsync=False,
    )
    ref_setup['camera']['aspect'] = float(width) / float(height)
    cone = ref_setup['rendering']['gi']['cone']
    cone.update(
        rayProvider=2,
        rayTracingPipeline=True,
        screenProbeGI=False,
        pixelResolutionDivisor=1,
        referenceSamples=int(reference_samples),
        temporal=True,
        filter=False,
        restirSpatial=False,
    )
    setup_path = work_dir / 'ref_setup.zenrender'
    write_json(setup_path, ref_setup)
    prefix = work_dir / 'ref_capture'
    run_zenapp(
        [
            f'--setup={setup_path}',
            '--fixed-step',
            '--windowed',
            f'--width={width}',
            f'--height={height}',
            '--backend=hardware',
            '--gi-method=pixel-gather',
            '--gi-pixel-resolution-divisor=1',
            '--gi-denoiser=temporal',
            '--no-ui',
            '--vsync=0',
            '--async-compute=0',
            '--warmup-frames=0',
            '--capture-linear-rgb',
            f'--frames={frames}',
            f'--capture={prefix}',
            f'--capture-frames={frames}',
        ],
        work_dir / 'zenapp_ref.log',
        exe=exe,
    )
    ppm = Path(f'{prefix}.frame-{frames}.ppm')
    srgb_u8, linear, meta = load_capture_pair(ppm)
    if linear is None:
        raise RuntimeError(f'Converged ZenApp reference missing linear RGB file beside {ppm}')
    return srgb_u8, linear, meta


def reference_entry_dir(cache_root: Path, playground_id: str, view_id: str, env_id: str, tier: str) -> Path:
    return Path(cache_root) / playground_id / f'{view_id}__{env_id}__{tier}'


def compute_reference_key(gltf_path: Path, setup: dict[str, Any], tier: str, spp: int, width: int, height: int) -> dict[str, Any]:
    env_p = Path(setup['rendering']['environment']['texturePath']) if setup['rendering']['environment'].get('texturePath') else None
    bin_p = Path(gltf_path).with_suffix('.bin')
    # Strip machine-specific absolute paths from setup hash while preserving all lighting/camera/GI parameters
    canonical_setup = {
        'camera': setup['camera'],
        'lights': setup['rendering']['lights'],
        'environment': {
            k: v for k, v in setup['rendering']['environment'].items() if k != 'texturePath'
        },
        'normalMaps': setup['rendering'].get('normalMaps', True),
    }
    key = {
        'schemaVersion': SCHEMA_VERSION,
        'tier': tier,
        'spp': int(spp),
        'width': int(width),
        'height': int(height),
        'gltfSHA256': file_sha256(gltf_path),
        'binSHA256': file_sha256(bin_p) if bin_p.is_file() else None,
        'envSHA256': file_sha256(env_p) if env_p and env_p.is_file() else None,
        'setupKeySHA256': json_sha256(canonical_setup),
    }
    if tier == 'mitsuba':
        key['mitsubaExporterVersion'] = 6
    return key


def get_or_build_reference(
    *,
    cache_root: Path = DEFAULT_REFERENCE_CACHE,
    playground_id: str,
    view_id: str,
    env_id: str,
    tier: str,
    gltf_path: Path,
    setup: dict[str, Any],
    width: int,
    height: int,
    spp: int = 256,
    force: bool = False,
    skip_nodes: set[str] | None = None,
    exe: Path = DEFAULT_ZENAPP,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load a hash-verified cached reference or build it via Mitsuba CUDA (tier='mitsuba') or ZenApp (tier='engine')."""
    entry_dir = reference_entry_dir(cache_root, playground_id, view_id, env_id, tier)
    meta_path = entry_dir / 'meta.json'
    lin_path = entry_dir / 'ref_linear.npy'
    png_path = entry_dir / 'ref_srgb.png'
    expected_key = compute_reference_key(gltf_path, setup, tier, spp, width, height)

    if not force and meta_path.is_file() and lin_path.is_file() and png_path.is_file():
        try:
            meta = read_json(meta_path)
            if meta.get('key') == expected_key:
                lin = np.load(lin_path).astype(np.float32)
                with Image.open(png_path) as img:
                    srgb = np.asarray(img.convert('RGB'), dtype=np.uint8)
                return srgb, lin, meta
        except Exception:
            pass

    entry_dir.mkdir(parents=True, exist_ok=True)
    if tier == 'mitsuba':
        linear = render_mitsuba_reference(
            gltf_path, setup, width=width, height=height, spp=spp, max_depth=12, skip_nodes=skip_nodes
        )
        srgb_u8 = reinhard_to_srgb_u8(linear)
        extra_meta: dict[str, Any] = {'oracle': 'mitsuba_cuda', 'spp': int(spp)}
    elif tier == 'golden':
        srgb_u8, linear, cap_meta = render_zenapp_golden_reference(
            setup,
            entry_dir / 'zenapp_golden',
            width=width,
            height=height,
            supersample=1,
            frames=int(spp),
            exe=exe,
        )
        extra_meta = {
            'oracle': 'zenapp_golden',
            'frames': int(spp),
            'projectionViewBits': cap_meta.get('projectionViewBits'),
            'giMethod': cap_meta.get('giMethod'),
        }
    elif tier == 'engine':
        srgb_u8, linear, cap_meta = render_zenapp_converged_reference(
            setup,
            entry_dir / 'zenapp_build',
            width=width,
            height=height,
            reference_samples=spp,
            frames=16,
            exe=exe,
        )
        extra_meta = {
            'oracle': 'zenapp_pixel_gather',
            'referenceSamples': int(spp),
            'projectionViewBits': cap_meta.get('projectionViewBits'),
            'giMethod': cap_meta.get('giMethod'),
        }
    else:
        raise ValueError(f'Unknown reference tier: {tier!r}')

    np.save(lin_path, linear.astype(np.float32))
    Image.fromarray(srgb_u8, mode='RGB').save(png_path)
    meta = {'key': expected_key, **extra_meta}
    write_json(meta_path, meta)
    return srgb_u8, linear, meta
