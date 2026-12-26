"""Mitsuba 3 CUDA physical ground-truth reference engine."""
from __future__ import annotations

import base64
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
    SCHEMA_VERSION,
    file_sha256,
    json_sha256,
    read_json,
    read_ktx_cubemap,
    reinhard_to_srgb_u8,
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


def _tex_slot_info(tex_info: dict[str, Any] | None) -> dict[str, Any] | None:
    if not tex_info:
        return None
    tr = tex_info.get('extensions', {}).get('KHR_texture_transform', {})
    return {
        'uv_set': int(tr.get('texCoord', tex_info.get('texCoord', 0))),
        'scale': [float(v) for v in tr.get('scale', [1.0, 1.0])],
        'offset': [float(v) for v in tr.get('offset', [0.0, 0.0])],
        'rotation': float(tr.get('rotation', 0.0)),
    }


def _generate_smooth_tangents(
    positions: np.ndarray,
    normals: np.ndarray | None,
    uv: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate angle-weighted smooth glTF tangents and bitangents matching SurfaceGeometry.cpp."""
    n_verts = len(positions)
    nrms = normals if normals is not None else np.zeros((n_verts, 3), dtype=np.float64)
    if normals is None:
        # Compute area-weighted vertex normals if absent
        v0, v1, v2 = positions[faces[:, 0]], positions[faces[:, 1]], positions[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        for k in range(3):
            np.add.at(nrms, faces[:, k], fn)
        nrms /= np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-12)

    accum_t = np.zeros((n_verts, 3), dtype=np.float64)
    accum_b = np.zeros((n_verts, 3), dtype=np.float64)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    p0, p1, p2 = positions[i0], positions[i1], positions[i2]
    uv0, uv1, uv2 = uv[i0], uv[i1], uv[i2]

    e1 = p1 - p0
    e2 = p2 - p0
    duv1 = uv1 - uv0
    duv2 = uv2 - uv0
    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    valid = np.abs(det) > 1e-12
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
    tri_t = (e1 * duv2[:, 1:2] - e2 * duv1[:, 1:2]) * inv_det[:, None]
    tri_b = (e2 * duv1[:, 0:1] - e1 * duv2[:, 0:1]) * inv_det[:, None]
    t_len = np.linalg.norm(tri_t, axis=1, keepdims=True)
    b_len = np.linalg.norm(tri_b, axis=1, keepdims=True)
    ok = valid & (t_len[:, 0] > 1e-12) & (b_len[:, 0] > 1e-12)
    tri_t = np.where(ok[:, None], tri_t / np.maximum(t_len, 1e-12), 0.0)
    tri_b = np.where(ok[:, None], tri_b / np.maximum(b_len, 1e-12), 0.0)

    corners = [
        (i0, p1 - p0, p2 - p0),
        (i1, p2 - p1, p0 - p1),
        (i2, p0 - p2, p1 - p2),
    ]
    for ci, ea, eb in corners:
        denom = np.linalg.norm(ea, axis=1) * np.linalg.norm(eb, axis=1)
        cos_a = np.clip(np.sum(ea * eb, axis=1) / np.maximum(denom, 1e-12), -1.0, 1.0)
        ang = np.where(denom > 1e-12, np.arccos(cos_a), 1.0)[:, None]
        np.add.at(accum_t, ci, tri_t * ang)
        np.add.at(accum_b, ci, tri_b * ang)

    t_proj = accum_t - nrms * np.sum(nrms * accum_t, axis=1, keepdims=True)
    tp_len = np.linalg.norm(t_proj, axis=1, keepdims=True)
    # Fallback axis matching material_surface.glsl:64
    axis = np.where(np.abs(nrms[:, 2:3]) < 0.999, np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]]))
    fallback_t = np.cross(axis, nrms)
    fallback_t /= np.maximum(np.linalg.norm(fallback_t, axis=1, keepdims=True), 1e-12)
    t_out = np.where(tp_len > 1e-12, t_proj / np.maximum(tp_len, 1e-12), fallback_t)
    b_cross = np.cross(nrms, t_out)
    handed = np.where(np.sum(b_cross * accum_b, axis=1, keepdims=True) < 0.0, -1.0, 1.0)
    b_out = b_cross * handed
    return t_out, b_out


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
        irid_ext = ext.get('KHR_materials_iridescence', {})
        em_str = ext.get('KHR_materials_emissive_strength', {}).get('emissiveStrength', 1.0)
        normal_tex = m.get('normalTexture')
        occ_tex = m.get('occlusionTexture')
        sg_tex = sg.get('specularGlossinessTexture') if sg else None
        materials.append(dict(
            index=idx,
            name=m.get('name', f'mat_{idx}'),
            alpha_mode=m.get('alphaMode', 'OPAQUE'),
            alpha_cutoff=float(m.get('alphaCutoff', 0.5)),
            double_sided=bool(m.get('doubleSided', False)),
            unlit='KHR_materials_unlit' in ext,
            is_spec_gloss=sg is not None,
            sg_specular_factor=np.asarray(sg.get('specularFactor', [1.0, 1.0, 1.0]), dtype=np.float64) if sg else np.zeros(3, dtype=np.float64),
            sg_glossiness_factor=float(sg.get('glossinessFactor', 1.0)) if sg else 1.0,
            sg_slot=_tex_slot_info(sg_tex),
            sg_image=load_image(sg_tex, srgb=True),
            base_color=np.asarray(base_factor[:3], dtype=np.float64),
            alpha=float(base_factor[3]),
            metallic=0.0 if sg else float(pbr.get('metallicFactor', 1.0)),
            roughness=(1.0 - float(sg.get('glossinessFactor', 1.0))) if sg else float(pbr.get('roughnessFactor', 1.0)),
            emissive=np.asarray(m.get('emissiveFactor', [0, 0, 0]), dtype=np.float64) * float(em_str),
            emissive_tex_info=m.get('emissiveTexture'),
            emissive_slot=_tex_slot_info(m.get('emissiveTexture')),
            emissive_image=load_image(m.get('emissiveTexture'), srgb=True),
            ior=float(ext.get('KHR_materials_ior', {}).get('ior', 1.5)),
            has_specular_ext='KHR_materials_specular' in ext,
            specular_weight=float(spec_ext.get('specularFactor', 1.0)),
            specular_color=np.asarray(spec_ext.get('specularColorFactor', [1, 1, 1]), dtype=np.float64),
            specular_slot=_tex_slot_info(spec_ext.get('specularTexture')),
            specular_image=load_image(spec_ext.get('specularTexture'), srgb=False),
            specular_color_slot=_tex_slot_info(spec_ext.get('specularColorTexture')),
            specular_color_image=load_image(spec_ext.get('specularColorTexture'), srgb=True),
            iridescence=float(irid_ext.get('iridescenceFactor', 0.0)),
            iridescence_ior=float(irid_ext.get('iridescenceIor', 1.3)),
            iridescence_thickness_min=float(irid_ext.get('iridescenceThicknessMinimum', 100.0)),
            iridescence_thickness_max=float(irid_ext.get('iridescenceThicknessMaximum', 400.0)),
            iridescence_slot=_tex_slot_info(irid_ext.get('iridescenceTexture')),
            iridescence_image=load_image(irid_ext.get('iridescenceTexture'), srgb=False),
            iridescence_thickness_slot=_tex_slot_info(irid_ext.get('iridescenceThicknessTexture')),
            iridescence_thickness_image=load_image(irid_ext.get('iridescenceThicknessTexture'), srgb=False),
            transmission=float(trans_ext.get('transmissionFactor', 0.0)),
            thickness=float(vol_ext.get('thicknessFactor', 0.0)),
            attenuation_distance=float(vol_ext.get('attenuationDistance', float('inf'))),
            attenuation_color=np.asarray(vol_ext.get('attenuationColor', [1, 1, 1]), dtype=np.float64),
            clearcoat=float(cc_ext.get('clearcoatFactor', 0.0)),
            clearcoat_roughness=float(cc_ext.get('clearcoatRoughnessFactor', 0.0)),
            coat_slot=_tex_slot_info(cc_ext.get('clearcoatTexture')),
            coat_image=load_image(cc_ext.get('clearcoatTexture'), srgb=False),
            coat_rough_slot=_tex_slot_info(cc_ext.get('clearcoatRoughnessTexture')),
            coat_rough_image=load_image(cc_ext.get('clearcoatRoughnessTexture'), srgb=False),
            coat_normal_slot=_tex_slot_info(cc_ext.get('clearcoatNormalTexture')),
            coat_normal_image=load_image(cc_ext.get('clearcoatNormalTexture'), srgb=False),
            coat_normal_scale=float(cc_ext.get('clearcoatNormalTexture', {}).get('scale', 1.0)),
            anisotropy=float(aniso_ext.get('anisotropyStrength', 0.0)),
            anisotropy_rotation=float(aniso_ext.get('anisotropyRotation', 0.0)),
            anisotropy_slot=_tex_slot_info(aniso_ext.get('anisotropyTexture')),
            anisotropy_image=load_image(aniso_ext.get('anisotropyTexture'), srgb=False),
            diffuse_transmission=float(dt_ext.get('diffuseTransmissionFactor', 0.0)),
            diffuse_transmission_color=np.asarray(dt_ext.get('diffuseTransmissionColorFactor', [1, 1, 1]), dtype=np.float64),
            diffuse_transmission_slot=_tex_slot_info(dt_ext.get('diffuseTransmissionTexture')),
            diffuse_transmission_image=load_image(dt_ext.get('diffuseTransmissionTexture'), srgb=False),
            diffuse_transmission_color_slot=_tex_slot_info(dt_ext.get('diffuseTransmissionColorTexture')),
            diffuse_transmission_color_image=load_image(dt_ext.get('diffuseTransmissionColorTexture'), srgb=True),
            base_tex_info=base_tex,
            base_slot=_tex_slot_info(base_tex),
            base_image=load_image(base_tex, srgb=True),
            trans_tex_info=trans_ext.get('transmissionTexture'),
            trans_image=load_image(trans_ext.get('transmissionTexture'), srgb=False),
            mr_tex_info=pbr.get('metallicRoughnessTexture'),
            mr_slot=_tex_slot_info(pbr.get('metallicRoughnessTexture')),
            mr_image=load_image(pbr.get('metallicRoughnessTexture'), srgb=False),
            normal_tex_info=normal_tex,
            normal_slot=_tex_slot_info(normal_tex),
            normal_image=load_image(normal_tex, srgb=False),
            normal_scale=float(normal_tex.get('scale', 1.0)) if normal_tex else 1.0,
            occlusion_slot=_tex_slot_info(occ_tex),
            occlusion_image=load_image(occ_tex, srgb=False),
            occlusion_strength=float(occ_tex.get('strength', 1.0)) if occ_tex else 0.0,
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
                uv0 = accessor(attrs['TEXCOORD_0']) if 'TEXCOORD_0' in attrs else np.zeros((len(pos), 2), dtype=np.float64)
                has_uv1 = 'TEXCOORD_1' in attrs
                uv1 = accessor(attrs['TEXCOORD_1']) if has_uv1 else uv0.copy()
                trans_uv = extract_uv(mat['trans_tex_info'] if mat else None, attrs, len(pos))
                has_vcol = 'COLOR_0' in attrs
                vcol = np.ones((len(pos), 4), dtype=np.float64)
                if has_vcol:
                    c = accessor(attrs['COLOR_0'])
                    vcol[:, :c.shape[1]] = c

                # Authored glTF TANGENT or smooth generated glTF tangents matching SurfaceGeometry.cpp
                if 'TANGENT' in attrs:
                    raw_t = accessor(attrs['TANGENT'])
                    t_xyz = raw_t[:, :3] @ lin.T
                    n_ref = normals if normals is not None else np.tile([0.0, 0.0, 1.0], (len(pos), 1))
                    t_xyz = t_xyz - n_ref * np.sum(n_ref * t_xyz, axis=1, keepdims=True)
                    t_xyz /= np.maximum(np.linalg.norm(t_xyz, axis=1, keepdims=True), 1e-12)
                    t_w = raw_t[:, 3:4] * (-1.0 if flip else 1.0)
                    tangents = t_xyz
                    bitangents = np.cross(n_ref, tangents) * np.where(t_w < 0.0, -1.0, 1.0)
                else:
                    tangents, bitangents = _generate_smooth_tangents(pos, normals, uv0, faces)

                primitives.append(dict(
                    node_name=node.get('name', f'node_{node_index}'),
                    mesh=node['mesh'],
                    primitive=prim_idx,
                    material_index=mat_idx,
                    material=mat,
                    positions=pos,
                    normals=normals,
                    tangents=tangents,
                    bitangents=bitangents,
                    faces=faces,
                    uv=uv0,
                    uv1=uv1,
                    has_uv1=has_uv1,
                    trans_uv=trans_uv,
                    vertex_color=vcol,
                    has_vcol=has_vcol,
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


def _slot_needs_custom_uv(slot: dict[str, Any] | None) -> bool:
    if not slot:
        return False
    return (
        slot['uv_set'] != 0
        or abs(slot['rotation']) > 1e-6
        or abs(slot['scale'][0] - 1.0) > 1e-6
        or abs(slot['scale'][1] - 1.0) > 1e-6
        or abs(slot['offset'][0]) > 1e-6
        or abs(slot['offset'][1]) > 1e-6
    )


def _make_rgb_tex(
    mi,
    factor_rgb: np.ndarray,
    image: np.ndarray | None,
    slot: dict[str, Any] | None,
    *,
    use_vcol: bool = False,
    sqrt_result: bool = False,
) -> dict[str, Any]:
    fac = np.clip(np.asarray(factor_rgb, dtype=np.float64), 0.0, 1.0)
    if sqrt_result:
        fac = np.sqrt(fac)
    if image is None and not use_vcol:
        return {'type': 'rgb', 'value': fac.tolist()}
    if image is not None and not _slot_needs_custom_uv(slot) and not use_vcol:
        arr = image[..., :3].astype(np.float64) * fac[None, None, :]
        if sqrt_result:
            arr = np.sqrt(np.clip(image[..., :3].astype(np.float64) * np.clip(np.asarray(factor_rgb, dtype=np.float64), 0.0, 1.0)[None, None, :], 0.0, 1.0))
        return {'type': 'bitmap', 'bitmap': mi.Bitmap(np.clip(arr, 0.0, 1.0).astype(np.float32)), 'raw': True}
    d: dict[str, Any] = {
        'type': 'gltf_uv_bitmap',
        'factor': mi.ScalarColor3f(*fac.tolist()),
        'use_vertex_color': bool(use_vcol),
    }
    if image is not None:
        arr = np.sqrt(np.clip(image[..., :3], 0.0, 1.0)) if sqrt_result else np.clip(image[..., :3], 0.0, 1.0)
        d['bitmap'] = {'type': 'bitmap', 'bitmap': mi.Bitmap(arr.astype(np.float32)), 'raw': True}
    if slot is not None:
        d['uv_set'] = int(slot['uv_set'])
        d['scale_u'] = float(slot['scale'][0])
        d['scale_v'] = float(slot['scale'][1])
        d['offset_u'] = float(slot['offset'][0])
        d['offset_v'] = float(slot['offset'][1])
        d['rotation'] = float(slot['rotation'])
    return d


def _make_scalar_tex(
    mi,
    factor: float,
    image: np.ndarray | None,
    slot: dict[str, Any] | None,
    *,
    channel_idx: int = 0,
    clamp_min: float = 0.0,
    clamp_max: float = 1.0,
) -> Any:
    if image is None:
        return float(np.clip(factor, clamp_min, clamp_max))
    ch_arr = np.clip(image[..., channel_idx:channel_idx + 1].astype(np.float32) * float(factor), clamp_min, clamp_max)
    if not _slot_needs_custom_uv(slot):
        return {'type': 'bitmap', 'bitmap': mi.Bitmap(ch_arr), 'raw': True}
    rgb_arr = np.repeat(ch_arr, 3, axis=-1)
    return {
        'type': 'gltf_uv_bitmap',
        'bitmap': {'type': 'bitmap', 'bitmap': mi.Bitmap(rgb_arr), 'raw': True},
        'factor': mi.ScalarColor3f(1.0, 1.0, 1.0),
        'channel': 0,
        'uv_set': int(slot['uv_set']) if slot else 0,
        'scale_u': float(slot['scale'][0]) if slot else 1.0,
        'scale_v': float(slot['scale'][1]) if slot else 1.0,
        'offset_u': float(slot['offset'][0]) if slot else 0.0,
        'offset_v': float(slot['offset'][1]) if slot else 0.0,
        'rotation': float(slot['rotation']) if slot else 0.0,
    }


def _find_resting_decals(primitives: list[dict[str, Any]], norm_scale: float) -> set[int]:
    """Identify coplanar resting BLEND decals matching RenderSceneGeometry.cpp:FindRestingDecals."""
    max_dist = min(0.05 * float(norm_scale), 0.005)
    opaque_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for p in primitives:
        m = p['material']
        if m is None:
            continue
        if m['alpha_mode'] == 'OPAQUE' and m['transmission'] <= 0.0 and m['diffuse_transmission'] <= 0.0:
            pos = p['positions']
            f = p['faces']
            v0, v1, v2 = pos[f[:, 0]], pos[f[:, 1]], pos[f[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            ok = fn_len[:, 0] > 1e-12
            if not np.any(ok):
                continue
            v0, v1, v2, fn = v0[ok], v1[ok], v2[ok], fn[ok] / fn_len[ok]
            lo = np.minimum(np.minimum(v0, v1), v2) - max_dist
            hi = np.maximum(np.maximum(v0, v1), v2) + max_dist
            opaque_tris.append((v0, fn, lo, hi, p['positions'].min(axis=0) - max_dist))

    resting: set[int] = set()
    for idx, p in enumerate(primitives):
        m = p['material']
        if m is None or m['alpha_mode'] != 'BLEND' or m['transmission'] > 0.0 or m['diffuse_transmission'] > 0.0:
            continue
        pos = p['positions']
        if len(pos) == 0:
            continue
        plo, phi = pos.min(axis=0), pos.max(axis=0)
        # Approximate candidate plane normal from first valid triangle
        f0 = p['faces'][0]
        dn = np.cross(pos[f0[1]] - pos[f0[0]], pos[f0[2]] - pos[f0[0]])
        dn_len = float(np.linalg.norm(dn))
        if dn_len < 1e-12:
            continue
        dn /= dn_len
        is_resting = True
        for v in pos:
            found_support = False
            for v0, fn, lo, hi, _ in opaque_tris:
                in_box = np.all((v >= lo) & (v <= hi), axis=1)
                if not np.any(in_box):
                    continue
                aligned = np.abs(fn[in_box] @ dn) > 0.95
                if not np.any(aligned):
                    continue
                dists = np.abs(np.sum((v - v0[in_box][aligned]) * fn[in_box][aligned], axis=1))
                if float(dists.min()) <= max_dist:
                    found_support = True
                    break
            if not found_support:
                is_resting = False
                break
        if is_resting:
            resting.add(idx)
    return resting


def _find_light_enclosures(primitives: list[dict[str, Any]], setup: dict[str, Any]) -> set[int]:
    """Identify closed opaque emissive meshes enclosing a scene point light (matching RenderScene.cpp)."""
    point_positions = [
        np.asarray(e['light']['position'], dtype=np.float64)
        for e in setup['rendering'].get('lights', [])
        if e['light'].get('enabled', True) and e['light'].get('intensity', 0.0) > 0.0 and int(e['light']['type']) == 1
    ]
    if not point_positions:
        return set()
    enclosures: set[int] = set()
    for idx, p in enumerate(primitives):
        m = p['material']
        if m is None or m['transmission'] > 0.0 or m['alpha_mode'] != 'OPAQUE':
            continue
        if not np.any(m['emissive'] > 0.0):
            continue
        lo, hi = p['positions'].min(axis=0), p['positions'].max(axis=0)
        for lp in point_positions:
            if np.all(lp >= lo - 1e-4) and np.all(lp <= hi + 1e-4):
                enclosures.add(idx)
                break
    return enclosures


def _opaque_gltf_bsdf(mi, m: dict[str, Any], base_color_param: Any) -> dict[str, Any]:
    # Exact glTF 2.0 metallic-roughness + KHR_materials_specular/anisotropy/diffuse_transmission/iridescence/spec-gloss
    # with energy-conserving Lambertian diffuse, dielectric F0=0.04 Fresnel, and Turquin multiscatter GGX.
    rough_param = _make_scalar_tex(mi, m['roughness'], m['mr_image'], m['mr_slot'], channel_idx=1, clamp_min=0.02)
    metal_param = _make_scalar_tex(mi, m['metallic'], m['mr_image'], m['mr_slot'], channel_idx=2, clamp_min=0.0)
    base = {
        'type': 'gltf_pbr',
        'base_color': base_color_param,
        'metallic': metal_param if isinstance(metal_param, dict) else {'type': 'uniform', 'value': float(metal_param)},
        'roughness': rough_param if isinstance(rough_param, dict) else {'type': 'uniform', 'value': float(rough_param)},
        'ior': float(m['ior']),
    }
    if m.get('is_spec_gloss'):
        base['is_spec_gloss'] = True
        base['sg_specular'] = _make_rgb_tex(mi, m['sg_specular_factor'], m['sg_image'], m['sg_slot'])
        sg_g = _make_scalar_tex(mi, m['sg_glossiness_factor'], m['sg_image'], m['sg_slot'], channel_idx=3)
        base['sg_glossiness'] = sg_g if isinstance(sg_g, dict) else {'type': 'uniform', 'value': float(sg_g)}
    if m.get('has_specular_ext'):
        sf_param = _make_scalar_tex(mi, m['specular_weight'], m['specular_image'], m['specular_slot'], channel_idx=3)
        base['specular_factor'] = sf_param if isinstance(sf_param, dict) else {'type': 'uniform', 'value': float(sf_param)}
        base['specular_color'] = _make_rgb_tex(mi, m['specular_color'], m['specular_color_image'], m['specular_color_slot'])
    if m.get('iridescence', 0.0) > 0.0:
        base['has_iridescence'] = True
        ir_f = _make_scalar_tex(mi, m['iridescence'], m['iridescence_image'], m['iridescence_slot'], channel_idx=0)
        base['irid_factor'] = ir_f if isinstance(ir_f, dict) else {'type': 'uniform', 'value': float(ir_f)}
        base['irid_ior'] = float(max(m['iridescence_ior'], 1.0))
        base['irid_thick_min'] = float(m['iridescence_thickness_min'])
        base['irid_thick_max'] = float(m['iridescence_thickness_max'])
        if m['iridescence_thickness_image'] is not None:
            ir_t = _make_scalar_tex(mi, 1.0, m['iridescence_thickness_image'], m['iridescence_thickness_slot'], channel_idx=1)
            base['irid_thick_tex'] = ir_t if isinstance(ir_t, dict) else {'type': 'uniform', 'value': float(ir_t)}
    if m['anisotropy'] > 0.0:
        base['anisotropy'] = float(m['anisotropy'])
        base['anisotropy_rotation'] = float(m['anisotropy_rotation'])
        base['has_tangent_attr'] = True
        if m['anisotropy_image'] is not None:
            base['anisotropy_tex'] = _make_rgb_tex(mi, np.ones(3), m['anisotropy_image'], m['anisotropy_slot'])
    if m['diffuse_transmission'] > 0.0:
        base['has_diff_trans'] = True
        dt_f = _make_scalar_tex(
            mi, m['diffuse_transmission'], m['diffuse_transmission_image'], m['diffuse_transmission_slot'], channel_idx=3
        )
        base['diff_trans_factor'] = dt_f if isinstance(dt_f, dict) else {'type': 'uniform', 'value': float(dt_f)}
        base['diff_trans_color'] = _make_rgb_tex(
            mi, m['diffuse_transmission_color'], m['diffuse_transmission_color_image'], m['diffuse_transmission_color_slot']
        )
    return base


def _mitsuba_bsdf(
    mi,
    m: dict[str, Any] | None,
    *,
    enable_normal_maps: bool = True,
    use_vcol: bool = False,
    flip_normal_g: bool = False,
    is_resting_decal: bool = False,
    is_light_enclosure: bool = False,
    ext_ior: float = 1.0,
) -> dict[str, Any]:
    if m is None:
        return {'type': 'diffuse', 'reflectance': {'type': 'rgb', 'value': [0.5, 0.5, 0.5]}}
    if m.get('unlit'):
        return {
            'type': 'gltf_unlit',
            'color': _make_rgb_tex(mi, m['base_color'], m['base_image'], m['base_slot'], use_vcol=use_vcol),
        }

    bc = np.asarray(m['base_color'], dtype=np.float64)
    base_color_param = _make_rgb_tex(mi, bc, m['base_image'], m['base_slot'], use_vcol=use_vcol)

    if m['transmission'] > 0.0:
        int_ior = float(max(m['ior'], 1.01))
        if m['thickness'] <= 0.0:
            trans_tint = np.clip(bc, 0.0, 1.0)
            trans_param = _make_rgb_tex(mi, trans_tint, m['base_image'], m['base_slot'], use_vcol=use_vcol)
            if m['roughness'] > 0.08:
                # Smooth rough thin glass already transmits delta lights via NEE through its BTDF;
                # wrapping it in GltfGlassShadowBSDF would double-count direct lighting.
                base: dict[str, Any] = {
                    'type': 'principledthin',
                    'base_color': base_color_param,
                    'roughness': float(max(m['roughness'], 0.04)),
                    'spec_trans': 1.0,
                    'eta': int_ior,
                }
            else:
                base = {
                    'type': 'thindielectric',
                    'int_ior': int_ior,
                    'ext_ior': 1.0,
                    'specular_transmittance': trans_param,
                }
        else:
            iface_param = _make_rgb_tex(
                mi, bc, m['base_image'], m['base_slot'], use_vcol=use_vcol, sqrt_result=True
            )
            if abs(int_ior - ext_ior) < 1e-4 and m['roughness'] <= 0.08 and m['base_image'] is None and not use_vcol and np.all(bc >= 0.999):
                # Index-matched nested dielectric boundary (e.g., ior 1.5 inside ior 1.5): pure medium transition.
                base = {'type': 'null'}
            elif m['roughness'] > 0.08:
                base = {
                    'type': 'roughdielectric',
                    'int_ior': int_ior,
                    'ext_ior': float(ext_ior),
                    'alpha': float(max(m['roughness'] ** 2, 0.002)),
                    'specular_transmittance': iface_param,
                }
            else:
                inner_glass = {
                    'type': 'dielectric',
                    'int_ior': int_ior,
                    'ext_ior': float(ext_ior),
                    'specular_transmittance': iface_param,
                }
                base = {
                    'type': 'gltf_glass_shadow',
                    'eta': int_ior / max(float(ext_ior), 1.0),
                    'is_thin': False,
                    'shadow_tint': iface_param,
                    'bsdf': inner_glass,
                }
        if m['trans_image'] is not None or m['transmission'] < 1.0:
            # Transmission mixes the opaque and dielectric responses independently of alpha coverage.
            weight = _make_scalar_tex(mi, m['transmission'], m['trans_image'], _tex_slot_info(m['trans_tex_info']), channel_idx=0)
            opaque = _opaque_gltf_bsdf(mi, m, base_color_param)
            if m['double_sided']:
                opaque = {'type': 'twosided', 'bsdf': opaque}
            base = {'type': 'blendbsdf', 'weight': weight, 'bsdf_0': opaque, 'bsdf_1': base}
    else:
        base = _opaque_gltf_bsdf(mi, m, base_color_param)
    if enable_normal_maps and m.get('normal_image') is not None:
        nrm = m['normal_image'][..., :3].astype(np.float32).copy()
        if flip_normal_g:
            nrm[..., 1] = 1.0 - nrm[..., 1]
        nscale = float(m.get('normal_scale', 1.0))
        if abs(nscale - 1.0) > 1e-5:
            xyz = nrm * 2.0 - 1.0
            xyz[..., 0] *= nscale
            xyz[..., 1] *= nscale
            xyz /= np.maximum(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8)
            nrm = np.clip(xyz * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
        base = {
            'type': 'normalmap',
            'normalmap': _make_rgb_tex(mi, np.ones(3), nrm, m['normal_slot']),
            'bsdf': base,
        }

    if m['clearcoat'] > 0.0:
        strength = _make_scalar_tex(mi, m['clearcoat'], m['coat_image'], m['coat_slot'], channel_idx=0)
        roughness = _make_scalar_tex(mi, m['clearcoat_roughness'], m['coat_rough_image'], m['coat_rough_slot'], channel_idx=1)
        weight = {'type': 'gltf_coat_weight', 'strength': strength}
        coat = {'type': 'roughconductor', 'material': 'none', 'distribution': 'ggx',
                'alpha': {'type': 'gltf_ggx_alpha', 'roughness': roughness}}
        if enable_normal_maps and m['coat_normal_image'] is not None:
            normal = mi.load_dict({'type': 'gltf_tangent_normal', 'scale': m['coat_normal_scale'],
                                   'map': _make_rgb_tex(mi, np.ones(3), m['coat_normal_image'], m['coat_normal_slot'])})
            weight['normal'] = normal
            coat = {'type': 'normalmap', 'normalmap': normal, 'bsdf': coat}
        base = {'type': 'blendbsdf', 'weight': weight, 'bsdf_0': base, 'bsdf_1': coat}

    # Opaque/cutout/blend surfaces: two-sided wraps with `twosided`; single-sided backfaces pass through on view/bounce rays.
    if m['transmission'] <= 0.0 and m['diffuse_transmission'] <= 0.0:
        if m['double_sided']:
            base = {'type': 'twosided', 'bsdf': base}
        else:
            base = {'type': 'gltf_single_sided', 'bsdf': base}

    if m['alpha_mode'] == 'MASK' and m['base_image'] is not None:
        alpha_tex = (m['base_image'][..., 3:4] * m['alpha'] >= m['alpha_cutoff']).astype(np.float32)
        op_param = _make_scalar_tex(mi, 1.0, alpha_tex, m['base_slot'], channel_idx=0)
        base = {
            'type': 'mask',
            'opacity': op_param,
            'bsdf': base,
        }
    elif m['alpha_mode'] == 'BLEND' and m['transmission'] <= 0.0:
        op_param = _make_scalar_tex(mi, m['alpha'], m['base_image'], m['base_slot'], channel_idx=3)
        if is_resting_decal:
            base = {
                'type': 'gltf_resting_decal',
                'opacity': op_param if isinstance(op_param, dict) else {'type': 'uniform', 'value': float(op_param)},
                'bsdf': base,
            }
        else:
            base = {
                'type': 'mask',
                'opacity': op_param,
                'bsdf': base,
            }

    if is_light_enclosure:
        base = {'type': 'gltf_light_enclosure', 'bsdf': base}
    return base


def render_mitsuba_reference(
    gltf_path: Path | str,
    setup: dict[str, Any],
    *,
    width: int,
    height: int,
    spp: int = 1024,
    max_depth: int = 12,
    terminal_delta_lights: bool = False,
    skip_nodes: set[str] | None = None,
) -> np.ndarray:
    """Render an independent converged CUDA Mitsuba 3 linear RGB float32 reference [H, W, 3]."""
    mi = setup_mitsuba('cuda')
    from mitsuba_gltf import register_gltf_plugins
    register_gltf_plugins()

    primitives, _, _norm = load_gltf_primitives(gltf_path)
    skip = skip_nodes or set()
    norm_scale = float(_norm['scale'])
    resting_decals = _find_resting_decals(primitives, norm_scale)
    light_enclosures = _find_light_enclosures(primitives, setup)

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
            scene_dict[f'light_{li}'] = {
                'type': 'gltf_spot', 'axis': mi.ScalarVector3f(d.tolist()),
                'inner': float(light.get('innerAngleDegrees', 25.0)),
                'outer': float(light.get('outerAngleDegrees', 45.0)),
                'point': {'type': 'point', 'position': pos.tolist(), 'intensity': {'type': 'rgb', 'value': col.tolist()}},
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

    # Identify enclosed solid dielectric volumes so nested boundaries use the enclosing medium's IOR and exterior medium.
    solid_aabbs: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for idx, p in enumerate(primitives):
        if p['node_name'] in skip:
            continue
        m = p['material']
        if m is not None and m['transmission'] > 0.0 and m['thickness'] > 0.0 and len(p['positions']) > 0:
            lo = p['positions'].min(axis=0)
            hi = p['positions'].max(axis=0)
            solid_aabbs[idx] = (lo, hi, float(np.prod(np.maximum(hi - lo, 0.0))))
    enclosing_volume: dict[int, int] = {}
    for idx, (lo_i, hi_i, _) in solid_aabbs.items():
        best_parent: int | None = None
        best_vol = float('inf')
        for j, (lo_j, hi_j, vol_j) in solid_aabbs.items():
            if j == idx:
                continue
            if np.all(lo_j <= lo_i - 1e-5) and np.all(hi_j >= hi_i + 1e-5) and vol_j < best_vol:
                best_vol = vol_j
                best_parent = j
        if best_parent is not None:
            enclosing_volume[idx] = best_parent

    def _build_interior_medium(m_vol: dict[str, Any] | None):
        if (
            m_vol is not None
            and m_vol['transmission'] > 0.0
            and m_vol['thickness'] > 0.0
            and math.isfinite(m_vol['attenuation_distance'])
            and m_vol['attenuation_distance'] > 0.0
            and np.any(m_vol['attenuation_color'] < 0.9999)
        ):
            att_dist_norm = float(m_vol['attenuation_distance']) * norm_scale
            att_col = np.clip(m_vol['attenuation_color'], 1e-6, 0.9995)
            sigma_t = -np.log(att_col) / max(att_dist_norm, 1e-6)
            max_s = float(np.max(sigma_t))
            if max_s > 1e-6:
                sig_norm = np.maximum(sigma_t / max_s, 1e-4)
                return mi.load_dict({
                    'type': 'homogeneous',
                    'sigma_t': {'type': 'rgb', 'value': sig_norm.tolist()},
                    'scale': max_s,
                    'albedo': {'type': 'rgb', 'value': [0.0, 0.0, 0.0]},
                })
        return None

    interior_media: dict[int, Any] = {idx: _build_interior_medium(primitives[idx]['material']) for idx in solid_aabbs}

    enable_normal_maps = bool(setup['rendering'].get('normalMaps', True))
    for idx, p in enumerate(primitives):
        if p['node_name'] in skip:
            continue
        m = p['material']
        parent_idx = enclosing_volume.get(idx)
        ext_ior = float(max(primitives[parent_idx]['material']['ior'], 1.01)) if parent_idx is not None else 1.0
        use_vcol = bool(p.get('has_vcol')) and np.any(np.abs(p['vertex_color'][:, :3] - 1.0) > 1e-4)
        flip_normal_g = False
        if enable_normal_maps and m is not None and m.get('normal_image') is not None:
            n_ref = p['normals'] if p['normals'] is not None else np.tile([0.0, 0.0, 1.0], (len(p['positions']), 1))
            handed = np.sum(np.cross(n_ref, p['tangents']) * p['bitangents'], axis=1)
            flip_normal_g = float(np.mean(handed)) < 0.0
        props = mi.Properties()
        props['bsdf'] = mi.load_dict(_mitsuba_bsdf(
            mi,
            m,
            enable_normal_maps=enable_normal_maps,
            use_vcol=use_vcol,
            flip_normal_g=flip_normal_g,
            is_resting_decal=(idx in resting_decals),
            is_light_enclosure=(idx in light_enclosures),
            ext_ior=ext_ior,
        ))
        if m is not None and not m.get('unlit') and np.any(m['emissive'] > 0.0):
            if m.get('emissive_image') is not None:
                em_tex = np.maximum(m['emissive_image'][..., :3] * m['emissive'][None, None, :], 0.0).astype(np.float32)
                props['emitter'] = mi.load_dict({
                    'type': 'area',
                    'radiance': {'type': 'bitmap', 'bitmap': mi.Bitmap(em_tex), 'raw': True},
                })
            else:
                props['emitter'] = mi.load_dict({'type': 'area', 'radiance': {'type': 'rgb', 'value': m['emissive'].tolist()}})
        # Attach Beer-Lambert homogeneous absorption interior (and exterior for nested volumes) medium.
        if interior_media.get(idx) is not None:
            props['interior'] = interior_media[idx]
        if parent_idx is not None and interior_media.get(parent_idx) is not None:
            props['exterior'] = interior_media[parent_idx]
        has_normals = p['normals'] is not None
        mesh = mi.Mesh(f'm_{idx}', vertex_count=len(p['positions']), face_count=len(p['faces']),
                       props=props, has_vertex_normals=has_normals, has_vertex_texcoords=True)
        if m is not None and m['occlusion_image'] is not None and m['occlusion_strength'] > 0.0:
            # The red channel is linear. Strength blends the attenuation toward one.
            occlusion = 1.0 - m['occlusion_strength'] * (1.0 - m['occlusion_image'][..., :1])
            tex = _make_scalar_tex(mi, 1.0, occlusion, m['occlusion_slot'], channel_idx=0)
            mesh.add_texture_attribute('gltf_occlusion', mi.load_dict(tex))
        if use_vcol:
            mesh.add_attribute('vertex_color', 3, p['vertex_color'][:, :3].astype(np.float32).ravel().tolist())
        if p.get('has_uv1'):
            uv1_3 = np.concatenate([p['uv1'], np.zeros((len(p['positions']), 1), dtype=np.float64)], axis=-1)
            mesh.add_attribute('vertex_uv1', 3, uv1_3.astype(np.float32).ravel().tolist())
        needs_tb = m is not None and (m['anisotropy'] > 0.0 or m['coat_normal_image'] is not None)
        if needs_tb:
            mesh.add_attribute('vertex_tangent', 3, p['tangents'].astype(np.float32).ravel().tolist())
            mesh.add_attribute('vertex_bitangent', 3, p['bitangents'].astype(np.float32).ravel().tolist())
        params = mi.traverse(mesh)
        params['vertex_positions'] = p['positions'].astype(np.float32).ravel()
        if has_normals:
            params['vertex_normals'] = p['normals'].astype(np.float32).ravel()
        params['vertex_texcoords'] = p['uv'].astype(np.float32).ravel()
        params['faces'] = p['faces'].astype(np.uint32).ravel()
        params.update()
        scene_dict[f'm_{idx}'] = mesh

    scene_dict['integrator'] = {
        'type': 'gltf_volpath',
        'max_depth': int(max_depth),
        'terminal_delta_lights': terminal_delta_lights,
    }
    scene = mi.load_dict(scene_dict)
    rendered = mi.render(scene, spp=int(spp))
    linear = np.maximum(np.asarray(rendered, dtype=np.float32), 0.0)
    if hasattr(mi, 'OptixDenoiser'):
        denoiser = mi.OptixDenoiser(input_size=(int(width), int(height)), albedo=False, normals=False, temporal=False)
        linear = np.maximum(np.asarray(denoiser(mi.TensorXf(linear)), dtype=np.float32), 0.0)
    return linear


def reference_entry_dir(cache_root: Path, playground_id: str, view_id: str, env_id: str) -> Path:
    return Path(cache_root) / playground_id / f'{view_id}__{env_id}__mitsuba'


def compute_reference_key(gltf_path: Path, setup: dict[str, Any], spp: int, width: int, height: int) -> dict[str, Any]:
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
    return {
        'schemaVersion': SCHEMA_VERSION,
        'tier': 'mitsuba',
        'spp': int(spp),
        'width': int(width),
        'height': int(height),
        'gltfSHA256': file_sha256(gltf_path),
        'binSHA256': file_sha256(bin_p) if bin_p.is_file() else None,
        'envSHA256': file_sha256(env_p) if env_p and env_p.is_file() else None,
        'setupKeySHA256': json_sha256(canonical_setup),
        'mitsubaExporterVersion': 17,
    }


def get_or_build_reference(
    *,
    cache_root: Path = DEFAULT_REFERENCE_CACHE,
    playground_id: str,
    view_id: str,
    env_id: str,
    gltf_path: Path,
    setup: dict[str, Any],
    width: int,
    height: int,
    spp: int = 1024,
    max_depth: int = 12,
    terminal_delta_lights: bool = False,
    force: bool = False,
    skip_nodes: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load a hash-verified cached Mitsuba 3 CUDA ground-truth reference or render and cache it."""
    entry_dir = reference_entry_dir(cache_root, playground_id, view_id, env_id)
    meta_path = entry_dir / 'meta.json'
    lin_path = entry_dir / 'ref_linear.npy'
    png_path = entry_dir / 'ref_srgb.png'
    expected_key = compute_reference_key(gltf_path, setup, spp, width, height)
    if max_depth != 12 or terminal_delta_lights:
        expected_key.update(maxDepth=max_depth, terminalDeltaLights=terminal_delta_lights)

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
    linear = render_mitsuba_reference(
        gltf_path, setup, width=width, height=height, spp=spp, max_depth=max_depth,
        terminal_delta_lights=terminal_delta_lights, skip_nodes=skip_nodes,
    )
    srgb_u8 = reinhard_to_srgb_u8(linear)
    extra_meta: dict[str, Any] = {'oracle': 'mitsuba_cuda', 'spp': int(spp)}

    np.save(lin_path, linear.astype(np.float32))
    Image.fromarray(srgb_u8, mode='RGB').save(png_path)
    meta = {'key': expected_key, **extra_meta}
    write_json(meta_path, meta)
    return srgb_u8, linear, meta
