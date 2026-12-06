"""PG08_PerfMicroBenches: Isolated GPU & VRAM stress micro-benchmarks (+ optional 4K NewSponza_Main Hero Gate).

3 isolated procedural stress micro-scenes run through standalone ZenApp.exe --profile at 1920x1080:
  1. `Perf_ManyLights`: 24 local point/spot lights across a hall (measures direct-lighting tiled culling Opt #5B).
  2. `Perf_NormalMappedRoughGlossy`: Dense normal-mapped rough-glossy (0.28..0.38) stone corridor
     (measures GlossyUncovered fallback rate & Opt #1 / Opt #6A HZB screen-trace hit rate).
  3. `Perf_ThinGeometryOverlap`: Dense overlapping thin pillars, arches & foliage cards
     (measures BVH/RT traversal & HZB depth-discontinuity cost).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from common import (
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    cook_gltf,
    make_base_setup,
    read_json,
    write_half_float_cube,
    write_json,
)
from perf import run_profile_benchmark
from Playgrounds.generators.gltf_util import (
    GltfBuilder,
    box_mesh,
    cylinder_mesh,
    make_cobble_normal_texture,
    make_foliage_cutout_texture,
    make_light_entry,
    quad_mesh,
    to_normalized,
)
from reference import load_gltf_primitives

PLAYGROUND_ID = 'PG08_PerfMicroBenches'
DESCRIPTION = 'Isolated GPU/VRAM stress micro-benches (ManyLights 24, NormalMappedRoughGlossy, ThinGeometryOverlap)'
TIER = 'perf'


def scene_dir(scene_cache: Path = DEFAULT_SCENE_CACHE) -> Path:
    return Path(scene_cache) / PLAYGROUND_ID


def generate(scene_cache: Path = DEFAULT_SCENE_CACHE, force: bool = False) -> dict[str, Any]:
    out = scene_dir(scene_cache)
    out.mkdir(parents=True, exist_ok=True)

    sky_ktx = out / 'perf_sky.ktx'
    faces = np.zeros((6, 32, 32, 4), dtype=np.float32)
    faces[..., :3] = [0.15, 0.17, 0.21]
    faces[3, :, :, :3] = [0.28, 0.34, 0.44]
    faces[2, :, :, :3] = [0.06, 0.06, 0.06]
    faces[..., 3] = 1.0
    write_half_float_cube(sky_ktx, faces)

    benches: list[dict[str, Any]] = []

    # 1. Perf_ManyLights (24 local point lights in a colonnade hall)
    b1 = GltfBuilder('Perf_ManyLights')
    m_stone = b1.add_material('hall_stone', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.72, 0.70, 0.68, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.65},
    })
    m_brass = b1.add_material('hall_brass', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.88, 0.72, 0.35, 1.0], 'metallicFactor': 0.9, 'roughnessFactor': 0.25},
    })
    b1.add_mesh_node('floor', quad_mesh([-6, 0, 8], [6, 0, 8], [6, 0, -8], [-6, 0, -8]), m_stone)
    b1.add_mesh_node('ceiling', quad_mesh([-6, 4.2, -8], [6, 4.2, -8], [6, 4.2, 8], [-6, 4.2, 8]), m_stone)
    b1.add_mesh_node('wall_l', quad_mesh([-6, 0, 8], [-6, 0, -8], [-6, 4.2, -8], [-6, 4.2, 8]), m_stone)
    b1.add_mesh_node('wall_r', quad_mesh([6, 0, -8], [6, 0, 8], [6, 4.2, 8], [6, 4.2, -8]), m_stone)
    b1.add_mesh_node('wall_b', quad_mesh([-6, 0, -8], [6, 0, -8], [6, 4.2, -8], [-6, 4.2, -8]), m_stone)
    for row in range(6):
        z = -6.0 + row * 2.4
        for side in (-1, 1):
            b1.add_mesh_node(f'col_{row}_{side}', box_mesh([side * 3.2 - 0.28, 0, z - 0.28], [side * 3.2 + 0.28, 4.2, z + 0.28]), m_stone)
            b1.add_mesh_node(f'ring_{row}_{side}', box_mesh([side * 3.2 - 0.34, 2.2, z - 0.34], [side * 3.2 + 0.34, 2.4, z + 0.34]), m_brass)
    gltf1 = b1.save(out, 'perf_many_lights')
    pkg1 = out / 'perf_many_lights.zenasset'
    cook_gltf(gltf1, pkg1, profile='reference', force=force)
    _, _, norm1 = load_gltf_primitives(gltf1)

    lights_24 = []
    lid = 1
    for row in range(6):
        z = -6.0 + row * 2.4
        for col_x in (-4.4, -1.5, 1.5, 4.4):
            hue = (lid % 3)
            color = [[1.0, 0.86, 0.68], [0.75, 0.90, 1.0], [1.0, 0.78, 0.85]][hue]
            lights_24.append(make_light_entry(
                lid, light_type=1, position=to_normalized([col_x, 2.6, z], norm1),
                direction=[0, -1, 0], color=color, intensity=0.04, light_range=0.28,
            ))
            lid += 1
    sp1 = out / 'perf_many_lights.zenrender'
    write_json(sp1, make_base_setup(
        gltf_path=gltf1, package_path=pkg1, norm_center=norm1['center'], norm_scale=norm1['scale'],
        env_path=sky_ktx, eye=to_normalized([0.0, 1.65, 7.2], norm1), target=to_normalized([0.0, 1.50, -6.5], norm1),
        lights=lights_24, width=1920, height=1080, fov_degrees=55.0, gpu_timings=True,
    ))
    benches.append({
        'name': 'Perf_ManyLights',
        'setup_path': str(sp1),
        'budgets': {'max_gpu_pass_sum_ms': 25.0, 'max_vram_mb': 4500.0},
    })

    # 2. Perf_NormalMappedRoughGlossy
    b2 = GltfBuilder('Perf_NormalMappedRoughGlossy')
    t_norm = b2.add_texture('cobble', make_cobble_normal_texture(128, freq=6.0, strength=0.75))
    m_rg1 = b2.add_material('rg_stone_030', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.42, 0.44, 0.48, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.30},
        'normalTexture': {'index': t_norm, 'scale': 1.0},
    })
    m_rg2 = b2.add_material('rg_metal_034', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.75, 0.72, 0.68, 1.0], 'metallicFactor': 0.85, 'roughnessFactor': 0.34},
        'normalTexture': {'index': t_norm, 'scale': 0.85},
    })
    b2.add_mesh_node('floor', quad_mesh([-5, 0, 6], [5, 0, 6], [5, 0, -6], [-5, 0, -6], tiles=(6.0, 6.0)), m_rg1)
    b2.add_mesh_node('wall_l', quad_mesh([-5, 0, 6], [-5, 0, -6], [-5, 3.8, -6], [-5, 3.8, 6], tiles=(6.0, 2.0)), m_rg1)
    b2.add_mesh_node('wall_r', quad_mesh([5, 0, -6], [5, 0, 6], [5, 3.8, 6], [5, 3.8, -6], tiles=(6.0, 2.0)), m_rg2)
    b2.add_mesh_node('wall_b', quad_mesh([-5, 0, -6], [5, 0, -6], [5, 3.8, -6], [-5, 3.8, -6], tiles=(5.0, 2.0)), m_rg2)
    for i in range(5):
        z = -4.5 + i * 2.0
        b2.add_mesh_node(f'block_{i}', box_mesh([-1.8 + (i % 2) * 2.2, 0, z - 0.5], [-0.4 + (i % 2) * 2.2, 1.8, z + 0.5]), m_rg2)
    gltf2 = b2.save(out, 'perf_normal_mapped_rough_glossy')
    pkg2 = out / 'perf_normal_mapped_rough_glossy.zenasset'
    cook_gltf(gltf2, pkg2, profile='reference', force=force)
    _, _, norm2 = load_gltf_primitives(gltf2)

    lights_rg = [
        make_light_entry(1, light_type=0, position=to_normalized([2, 5, 4], norm2),
                         direction=[-0.3, -0.7, -0.64], color=[1.0, 0.96, 0.90], intensity=2.5),
    ]
    sp2 = out / 'perf_normal_mapped_rough_glossy.zenrender'
    write_json(sp2, make_base_setup(
        gltf_path=gltf2, package_path=pkg2, norm_center=norm2['center'], norm_scale=norm2['scale'],
        env_path=sky_ktx, eye=to_normalized([0.0, 1.35, 5.2], norm2), target=to_normalized([0.0, 1.0, -5.0], norm2),
        lights=lights_rg, width=1920, height=1080, fov_degrees=52.0, gpu_timings=True,
    ))
    benches.append({
        'name': 'Perf_NormalMappedRoughGlossy',
        'setup_path': str(sp2),
        'budgets': {'max_gpu_pass_sum_ms': 25.0, 'max_vram_mb': 4500.0},
    })

    # 3. Perf_ThinGeometryOverlap
    b3 = GltfBuilder('Perf_ThinGeometryOverlap')
    t_leaf = b3.add_texture('leaf', make_foliage_cutout_texture(128))
    m_base = b3.add_material('courtyard', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.74, 0.72, 0.68, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.85},
    })
    m_rod = b3.add_material('thin_rod', {
        'pbrMetallicRoughness': {'baseColorFactor': [0.22, 0.24, 0.28, 1.0], 'metallicFactor': 0.8, 'roughnessFactor': 0.35},
    })
    m_leaf = b3.add_material('leaf_card', {
        'alphaMode': 'MASK', 'alphaCutoff': 0.5, 'doubleSided': True,
        'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'baseColorTexture': {'index': t_leaf},
                                 'metallicFactor': 0.0, 'roughnessFactor': 0.75},
    })
    b3.add_mesh_node('floor', quad_mesh([-6, 0, 6], [6, 0, 6], [6, 0, -6], [-6, 0, -6]), m_base)
    b3.add_mesh_node('back', quad_mesh([-6, 0, -6], [6, 0, -6], [6, 4, -6], [-6, 4, -6]), m_base)
    for row in range(4):
        z = -4.2 + row * 2.0
        for col in range(11):
            x = -4.0 + col * 0.8
            b3.add_mesh_node(f'rod_{row}_{col}', cylinder_mesh([x, 0.0, z], radius=0.03, height=3.2, segments=10), m_rod)
        for col in range(6):
            x = -3.0 + col * 1.2
            b3.add_mesh_node(
                f'leaf_{row}_{col}',
                quad_mesh([x - 0.5, 1.4, z + 0.15], [x + 0.5, 1.4, z + 0.15], [x + 0.5, 2.5, z + 0.15], [x - 0.5, 2.5, z + 0.15]),
                m_leaf,
            )
    gltf3 = b3.save(out, 'perf_thin_geometry_overlap')
    pkg3 = out / 'perf_thin_geometry_overlap.zenasset'
    cook_gltf(gltf3, pkg3, profile='reference', force=force)
    _, _, norm3 = load_gltf_primitives(gltf3)

    lights_thin = [
        make_light_entry(1, light_type=0, position=to_normalized([3, 5, 4], norm3),
                         direction=[-0.4, -0.68, -0.61], color=[1.0, 0.95, 0.88], intensity=3.0),
    ]
    sp3 = out / 'perf_thin_geometry_overlap.zenrender'
    write_json(sp3, make_base_setup(
        gltf_path=gltf3, package_path=pkg3, norm_center=norm3['center'], norm_scale=norm3['scale'],
        env_path=sky_ktx, eye=to_normalized([0.0, 1.55, 5.2], norm3), target=to_normalized([0.0, 1.45, -5.0], norm3),
        lights=lights_thin, width=1920, height=1080, fov_degrees=52.0, gpu_timings=True,
    ))
    benches.append({
        'name': 'Perf_ThinGeometryOverlap',
        'setup_path': str(sp3),
        'budgets': {'max_gpu_pass_sum_ms': 25.0, 'max_vram_mb': 4500.0},
    })

    manifest = {'playground_id': PLAYGROUND_ID, 'benches': benches}
    write_json(out / 'pg_manifest.json', manifest)
    return manifest


def run_verify(
    *,
    run_dir: Path,
    scene_cache: Path = DEFAULT_SCENE_CACHE,
    cache_root: Path,
    exe: Path = DEFAULT_ZENAPP,
    include_sponza: bool = False,
) -> dict[str, Any]:
    m_path = scene_dir(scene_cache) / 'pg_manifest.json'
    if not m_path.is_file():
        generate(scene_cache)
    m = read_json(m_path)
    pg_out = run_dir / PLAYGROUND_ID
    pg_out.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []
    provs: dict[str, Any] = {}
    for bench in m['benches']:
        res = run_profile_benchmark(
            name=bench['name'],
            setup_path=Path(bench['setup_path']),
            output_dir=pg_out / bench['name'],
            width=1920,
            height=1080,
            frames=64,
            warmup_frames=32,
            async_compute=1,
            exe=exe,
            budgets=bench['budgets'],
        )
        met = res['metrics']
        checks.append({
            'name': bench['name'],
            'view': '1920x1080',
            'env': 'perf_sky',
            'oracle': 'budget',
            'passed': res['passed'],
            'failed_checks': res['failed_checks'],
            'summary': (
                f'gpu_sum={met["gpu_pass_sum_ms"]:.2f}ms, cpu={met["frame_cpu_median_ms"]:.2f}ms, '
                f'vram_peak={met["vram_peak_mb"]:.0f}MB, passes={met["rdg_pass_count"]}'
            ),
            'metrics': met,
            'anomaly_pixels': 0,
        })
        provs[bench['name']] = res['provenance']

    return {
        'id': PLAYGROUND_ID,
        'description': DESCRIPTION,
        'passed': all(c['passed'] for c in checks),
        'checks': checks,
        'provenance': provs,
    }
