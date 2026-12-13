"""Shared paths, provenance, asset cooking, ZenApp invocation, and display-transform helpers."""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image

RUNNER_DIR = Path(__file__).resolve().parent
ZEN_TEST_ROOT = RUNNER_DIR.parent
ZEN_ENGINE_ROOT = ZEN_TEST_ROOT.parent

DEFAULT_BUILD_DIR = ZEN_ENGINE_ROOT / 'build' / 'x64-windows-msvc-release'
DEFAULT_ZENAPP = DEFAULT_BUILD_DIR / 'bin' / 'ZenApp.exe'
DEFAULT_ZENASSETC = DEFAULT_BUILD_DIR / 'bin' / 'zenassetc.exe'
DEFAULT_VENV_PYTHON = ZEN_ENGINE_ROOT / 'build' / 'venv' / 'Scripts' / 'python.exe'
DEFAULT_SCENE_CACHE = ZEN_ENGINE_ROOT / 'Cache' / 'ZenTestScenes'
DEFAULT_REFERENCE_CACHE = ZEN_ENGINE_ROOT / 'Cache' / 'ZenTestReferences' / 'v1'
DEFAULT_RUN_OUTPUT = ZEN_ENGINE_ROOT / 'build' / 'checks' / 'zentest'
MATERIAL_PLAYGROUND_DIR = ZEN_TEST_ROOT / 'Playgrounds' / 'PG03_MaterialPlayground' / 'Assets'
KLOOFENDAL_HDR = ZEN_ENGINE_ROOT / 'Data' / 'Textures' / 'Environments' / 'kloofendal_48d_partly_cloudy_puresky_1k.hdr'
STUDIO_HDR = ZEN_ENGINE_ROOT / 'Data' / 'Textures' / 'Environments' / 'studio_small_09_1k.hdr'
SCHEMA_VERSION = 1

FATAL_LOG_TOKENS = (
    'VUID-',
    'SYNC-HAZARD',
    'TARGET ERROR:',
    'Using GI defaults after rejected configuration',
    'MEMORY LEAK DETECTED',
)


def timestamp_id() -> str:
    return datetime.datetime.now().strftime('%Y%m%d-%H%M%S')


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path: Path | str, payload: Any) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return dest


def file_sha256(path: Path | str) -> str:
    p = Path(path)
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def shaders_sha256() -> tuple[str, int]:
    spv_root = ZEN_ENGINE_ROOT / 'Data' / 'SpvShaders'
    files = sorted(spv_root.rglob('*.spv')) if spv_root.exists() else []
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(ZEN_ENGINE_ROOT).as_posix().encode('utf-8'))
        h.update(file_sha256(p).encode('ascii'))
    return h.hexdigest(), len(files)


def git_revisions() -> dict[str, dict[str, str]]:
    repos = {
        'ZenEngine': ZEN_ENGINE_ROOT,
        'ZenTest': ZEN_TEST_ROOT,
        'ZenRHI': ZEN_ENGINE_ROOT / 'ZenRHI',
        'ZenRender': ZEN_ENGINE_ROOT / 'ZenRender',
        'ZenFoundation': ZEN_ENGINE_ROOT / 'ZenFoundation',
        'ZenAssetProcessor': ZEN_ENGINE_ROOT / 'ZenAssetProcessor',
    }
    info: dict[str, dict[str, str]] = {}
    for name, repo_dir in repos.items():
        if not (repo_dir / '.git').exists():
            continue
        try:
            sha = subprocess.check_output(['git', 'rev-parse', '--short=12', 'HEAD'], cwd=repo_dir, text=True).strip()
            dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo_dir, text=True).strip())
            info[name] = {'commit': sha, 'state': 'dirty' if dirty else 'clean'}
        except (OSError, subprocess.SubprocessError):
            info[name] = {'commit': 'unknown', 'state': 'unknown'}
    return info


def project_relpath(path: Path | str) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ZEN_ENGINE_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def write_half_float_cube(path: Path | str, faces: np.ndarray) -> Path:
    """Write a 6-face RGBA16F KTX1 cubemap (faces shape: [6, S, S, 4], dtype float16)."""
    arr = np.ascontiguousarray(faces, dtype='<f2')
    if arr.ndim != 4 or arr.shape[0] != 6 or arr.shape[1] != arr.shape[2] or arr.shape[3] != 4:
        raise ValueError(f'Expected [6, S, S, 4] cubemap faces, got {arr.shape}')
    side = int(arr.shape[1])
    header = struct.pack('<13I', 0x04030201, 0x140B, 2, 0x1908, 0x881A, 0x1908, side, side, 0, 0, 6, 1, 0)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(
        bytes.fromhex('AB4B5458203131BB0D0A1A0A') + header + struct.pack('<I', arr[0].nbytes) + arr.tobytes()
    )
    return out


def read_ktx_cubemap(path: Path | str) -> np.ndarray:
    """Read an RGBA16F or RGBA32F KTX1 cubemap into float32 [6, S, S, 4]."""
    raw = Path(path).read_bytes()
    if len(raw) < 68 or raw[:12] != bytes.fromhex('AB4B5458203131BB0D0A1A0A'):
        raise ValueError(f'Not a KTX1 file: {path}')
    endian, gl_type, _tsize, _fmt, gl_int_fmt, _base_fmt, width, height, _depth, _arr, faces, _mips, kv_bytes = (
        struct.unpack_from('<13I', raw, 12)
    )
    if endian != 0x04030201 or faces != 6 or width != height:
        raise ValueError(f'Unsupported KTX cubemap header in {path}: faces={faces}, {width}x{height}')
    offset = 64 + kv_bytes
    (image_size,) = struct.unpack_from('<I', raw, offset)
    offset += 4
    if gl_int_fmt == 0x881A or gl_type == 0x140B:
        dtype = np.dtype('<f2')
    elif gl_int_fmt == 0x8814 or gl_type == 0x1406:
        dtype = np.dtype('<f4')
    else:
        raise ValueError(f'Unsupported KTX internal format 0x{gl_int_fmt:x} in {path}')
    face_elems = width * height * 4
    face_bytes = face_elems * dtype.itemsize
    if image_size not in (face_bytes, face_bytes * 6):
        raise ValueError(f'Unexpected KTX imageSize={image_size} (expected {face_bytes} or {face_bytes * 6})')
    data = np.frombuffer(raw, dtype=dtype, count=6 * face_elems, offset=offset).reshape(6, height, width, 4)
    return data.astype(np.float32)


def linear_to_srgb(linear_rgb: np.ndarray) -> np.ndarray:
    """Exact IEC sRGB transfer matching ZenRender/Shaders/Common/linear_to_srgb.glsl."""
    v = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 1e-12), 1.0 / 2.4) - 0.055)


def srgb_to_linear(srgb_01: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(srgb_01, dtype=np.float32), 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def reinhard_to_srgb_u8(linear_rgb: np.ndarray) -> np.ndarray:
    """Exact display transform matching ZenRender/Shaders/SceneRenderer/forward_tonemap.frag."""
    v = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    mapped = v / (v + 1.0)
    srgb = np.clip(linear_to_srgb(mapped), 0.0, 1.0)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def reinhard_to_srgb_01(linear_rgb: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    return np.clip(linear_to_srgb(v / (v + 1.0)), 0.0, 1.0)


def engine_cfg_template() -> str:
    template = (ZEN_ENGINE_ROOT / 'Data' / 'engine.example.cfg').read_text(encoding='utf-8')
    return '\n'.join(line for line in template.splitlines() if not line.startswith('model_base_path=')) + '\n'


def cook_gltf(gltf_path: Path, package_path: Path, profile: str = 'reference',
              zenassetc: Path = DEFAULT_ZENASSETC, force: bool = False) -> Path:
    """Cook a glTF into a .zenasset package via zenassetc.exe, skipping if source hashes match."""
    gltf_path = Path(gltf_path).resolve()
    package_path = Path(package_path).resolve()
    zenassetc = Path(zenassetc).resolve()
    if not zenassetc.is_file():
        raise FileNotFoundError(f'zenassetc.exe not found at {zenassetc}')

    source_hashes = {'gltf': file_sha256(gltf_path), 'profile': profile, 'zenassetc': file_sha256(zenassetc)}
    bin_path = gltf_path.with_suffix('.bin')
    if bin_path.is_file():
        source_hashes['bin'] = file_sha256(bin_path)
    stamp_path = package_path.with_suffix('.cook.json')

    if not force and package_path.is_file() and stamp_path.is_file():
        try:
            if read_json(stamp_path) == source_hashes:
                return package_path
        except Exception:
            pass

    package_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [str(zenassetc), 'cook', str(gltf_path), '--output', str(package_path), '--profile', profile],
        cwd=ZEN_ENGINE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f'zenassetc cook failed ({result.returncode}) for {gltf_path}:\n{result.stdout}\n{result.stderr}'
        )
    write_json(stamp_path, source_hashes)
    return package_path


def run_zenapp(arguments: list[str], log_path: Path, exe: Path = DEFAULT_ZENAPP,
               timeout: int = 600, check_log_errors: bool = True) -> list[str]:
    """Run canonical ZenApp.exe with deterministic RTSS-disabled environment and log validation."""
    executable = Path(exe).resolve()
    if executable.name.casefold() != 'zenapp.exe':
        raise ValueError(f'Visual/perf validation requires standalone ZenApp.exe, got {executable}')
    if not executable.is_file():
        raise FileNotFoundError(f'ZenApp.exe not found at {executable}')

    command = [str(executable), *arguments]
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(str(log_path) + '.command.json', command)

    env = dict(os.environ, DISABLE_RTSS_LAYER='1', VK_LOADER_LAYERS_DISABLE='VK_LAYER_RTSS')
    with log_path.open('w', encoding='utf-8', errors='replace') as stream:
        proc = subprocess.run(
            command,
            cwd=ZEN_ENGINE_ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    log_text = log_path.read_text(encoding='utf-8', errors='replace')
    if proc.returncode != 0:
        tail = '\n'.join(log_text.splitlines()[-40:])
        raise RuntimeError(f'ZenApp exited with code {proc.returncode}; see {log_path}\n{tail}')
    if check_log_errors:
        bad_lines = [line for line in log_text.splitlines() if any(tok in line for tok in FATAL_LOG_TOKENS)]
        if bad_lines:
            raise RuntimeError(f'ZenApp reported fatal validation/runtime errors in {log_path}:\n' + '\n'.join(bad_lines[:10]))
    return command


def load_capture_pair(ppm_path: Path | str) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Load ZenApp capture (.ppm sRGB uint8, optional .rgb.f32 linear HDR float32, .json metadata)."""
    ppm = Path(ppm_path)
    meta_path = Path(str(ppm) + '.json')
    meta = read_json(meta_path)
    with Image.open(ppm) as img:
        srgb_u8 = np.asarray(img.convert('RGB'), dtype=np.uint8)
    rgb_path = Path(str(ppm) + '.rgb.f32')
    linear = None
    if rgb_path.is_file():
        w, h = int(meta['width']), int(meta['height'])
        linear = np.fromfile(rgb_path, dtype=np.float32).reshape(h, w, 3).copy()
    return srgb_u8, linear, meta


def make_base_setup(
    *,
    gltf_path: Path,
    package_path: Path,
    norm_center: list[float],
    norm_scale: float,
    env_path: Path | str,
    eye: list[float],
    target: list[float],
    lights: list[dict[str, Any]],
    width: int = 960,
    height: int = 540,
    fov_degrees: float = 50.0,
    env_intensity: float = 1.0,
    env_lighting: bool = True,
    env_skybox: bool = True,
    normal_maps: bool = True,
    gpu_timings: bool = False,
) -> dict[str, Any]:
    """Construct a canonical ZenApp .zenrender dictionary without touching Data/engine.cfg."""
    env_str = str(Path(env_path).resolve()) if env_path else ''
    return {
        'version': 1,
        'packagePath': str(Path(package_path).resolve()),
        'sourcePath': str(Path(gltf_path).resolve()),
        'processingProfile': 'reference',
        'engineConfiguration': engine_cfg_template(),
        'configurationDirectory': str((ZEN_ENGINE_ROOT / 'Data').resolve()),
        'defaultEnvironment': env_str,
        'rendering': {
            'scenePath': str(Path(gltf_path).resolve()),
            'normalizationCenter': [float(v) for v in norm_center],
            'normalizationScale': float(norm_scale),
            'algorithm': 1,
            'lights': copy.deepcopy(lights),
            'cameraLight': {
                'enabled': False,
                'color': [1.0, 1.0, 1.0],
                'intensity': 0.0025,
                'range': 0.12,
                'radius': 0.005,
                'followDistance': 0.08,
                'followCamera': True,
                'position': [0.0, 0.0, 0.0],
            },
            'environment': {
                'texturePath': env_str,
                'intensity': float(env_intensity),
                'rotationDegrees': 0.0,
                'lighting': bool(env_lighting),
                'skybox': bool(env_skybox),
            },
            'gi': {
                'resolution': 128,
                'cone': {
                    'rayProvider': 2,
                    'samples': 4,
                    'accelerationStructureBudgetMB': 0,
                    'referenceSamples': 0,
                    'historyFrames': 16,
                    'temporal': True,
                    'filter': True,
                    'indirectDiffuse': True,
                    'specularOcclusion': True,
                    'reflections': 2,
                    'fieldResolution': 64,
                    'indirectIntensity': 1.0,
                    'normalBiasVoxels': 1.5,
                    'shadows': True,
                    'rtShadows': True,
                    'analyticLighting': True,
                    'environmentLighting': bool(env_lighting),
                    'emissiveLighting': True,
                    'restirGI': True,
                    'restirSpatial': True,
                    'restirSpecular': True,
                    'pixelResolutionDivisor': 2,
                    'rayTracingPipeline': True,
                    'referenceTileStride': 1,
                    'worldRadianceCache': True,
                    'nativeProbeBenchmark': False,
                    'radianceCache': False,
                    'localHistoryResponse': True,
                    'samplingPhase': 0,
                    'screenProbeGI': True,
                    'anchoredProbeHistoryFrames': 16,
                    'anchoredJunctionPlaneDiagnostic': False,
                    'anchoredJunctionStart': [0.0, 0.0, 0.0],
                    'anchoredJunctionEnd': [0.0, 0.0, 0.0],
                },
                'asyncCompute': 0,
                'averagedReflectance': False,
                'reflectanceBudgetBytes': 0,
                'shadowMapResolution': 1024,
                'optimal': False,
            },
            'debug': {
                'output': 0,
                'linearDepth': True,
                'minimum': 0.0,
                'maximum': 10.0,
                'lightId': 1,
                'face': 0,
                'axis': 2,
                'slice': 0,
                'mip': 0,
            },
            'lightMarkers': False,
            'lightMarkerSize': 0.02,
            'normalMaps': bool(normal_maps),
            'includeLampShadesInGI': True,
        },
        'camera': {
            'eye': [float(v) for v in eye],
            'target': [float(v) for v in target],
            'sceneScale': 1.0,
            'aspect': float(width) / float(height),
            'verticalFovDegrees': float(fov_degrees),
            'nearPlane': 0.001,
            'farPlane': 20.0,
            'orthographic': False,
        },
        'run': {
            'windowWidth': int(width),
            'windowHeight': int(height),
            'renderWidth': int(width),
            'renderHeight': int(height),
            'fullscreen': False,
            'followWindow': False,
            'vsync': False,
            'presentMode': 0,
            'rhiMode': 1,
            'validation': False,
            'gpuTimings': bool(gpu_timings),
            'cameraMoveSpeed': 1.0,
            'framesInFlight': 2,
            'workerThreads': 8,
            'shadowDepthBias': 1.25,
            'shadowSlopeBias': 1.75,
        },
        'animationEnabled': False,
        'animationClip': 0,
        'animationLoop': True,
    }


def build_provenance(exe: Path, setup_path: Path, commands: list[list[str]],
                     capture_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    spv_hash, spv_count = shaders_sha256()
    setup = read_json(setup_path)
    src = Path(setup['sourcePath'])
    pkg = Path(setup['packagePath'])
    env_p = Path(setup['rendering']['environment']['texturePath']) if setup['rendering']['environment'].get('texturePath') else None
    entry: dict[str, Any] = {
        'schemaVersion': SCHEMA_VERSION,
        'executable': str(Path(exe).resolve()),
        'executableSHA256': file_sha256(exe) if Path(exe).is_file() else None,
        'shadersSHA256': spv_hash,
        'shaderCount': spv_count,
        'git': git_revisions(),
        'setupPath': str(Path(setup_path).resolve()),
        'setupSHA256': file_sha256(setup_path),
        'sceneSHA256': file_sha256(src) if src.is_file() else None,
        'packageSHA256': file_sha256(pkg) if pkg.is_file() else None,
        'environmentSHA256': file_sha256(env_p) if env_p and env_p.is_file() else None,
        'commands': commands,
    }
    if capture_meta is not None:
        entry['capture'] = {
            k: capture_meta.get(k)
            for k in (
                'width', 'height', 'framebufferWidth', 'framebufferHeight', 'fullscreen',
                'backend', 'giMethod', 'rayTracingPipeline', 'asyncCompute', 'tierFallback',
                'giWidth', 'giHeight', 'screenProbeCount', 'worldCacheCapacity',
            )
            if k in capture_meta
        }
    return entry
