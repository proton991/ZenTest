"""Performance & VRAM profiling harness built around standalone ZenApp.exe --profile and Nsight GPU Trace."""
from __future__ import annotations

from pathlib import Path
import re
import statistics
from typing import Any

from common import (
    DEFAULT_ZENAPP,
    ZEN_ENGINE_ROOT,
    build_provenance,
    read_json,
    run_zenapp,
    write_json,
)

SCENE_FRAME_RE = re.compile(
    r'scene_frame=(\d+).*?frame_cpu_ms=([0-9.]+).*?gi_active=(\d).*?'
    r'gpu_allocated_bytes=(\d+)\s+gpu_peak_allocated_bytes=(\d+)'
)
RDG_NODE_RE = re.compile(
    r'^\s+node=\d+\s+order=\d+\s+name="([^"]+)".*?gpu_status=(\w+)\s+gpu_us=([0-9.]+|unavailable)',
    re.MULTILINE,
)
RDG_HEADER_RE = re.compile(
    r'^\[RDG metrics\]\s+graph="([^"]+)"\s+stream=(\w+)\s+execution=(\d+).*?'
    r'sample\(nodes=(\d+),.*?cpu_us\(compile=([0-9.]+),execute=([0-9.]+)\)',
    re.MULTILINE,
)


def parse_rdg_profile_log(log_path: Path) -> dict[str, Any]:
    """Parse ZenApp's <prefix>.rdg.log into steady-state CPU/GPU timings, pass counts, and VRAM metrics."""
    text = Path(log_path).read_text(encoding='utf-8', errors='replace')
    frame_cpu_ms: list[float] = []
    vram_bytes: list[int] = []
    peak_vram_bytes = 0
    for m in SCENE_FRAME_RE.finditer(text):
        gi_active = int(m.group(3))
        if gi_active == 1:
            frame_cpu_ms.append(float(m.group(2)))
            vram_bytes.append(int(m.group(4)))
            peak_vram_bytes = max(peak_vram_bytes, int(m.group(5)))

    # Skip first 8 warm frames if we have plenty of samples
    steady_cpu = frame_cpu_ms[8:] if len(frame_cpu_ms) > 16 else frame_cpu_ms
    steady_vram = vram_bytes[8:] if len(vram_bytes) > 16 else vram_bytes

    # Parse [RDG metrics] blocks individually so one-shot graphs (e.g. EnvironmentPreprocess)
    # and first-frame initializations never pollute steady-state frame_rdg timings.
    headers = list(RDG_HEADER_RE.finditer(text))
    frame_blocks: list[dict[str, Any]] = []
    for idx, hm in enumerate(headers):
        graph_name = hm.group(1)
        stream = hm.group(2)
        if graph_name != 'frame_rdg' or stream != 'frame':
            continue
        block_start = hm.end()
        block_end = headers[idx + 1].start() if idx + 1 < len(headers) else len(text)
        block_text = text[block_start:block_end]

        per_pass_ms: dict[str, float] = {}
        frame_gpu_sum = 0.0
        for nm in RDG_NODE_RE.finditer(block_text):
            name, status, val = nm.group(1), nm.group(2), nm.group(3)
            if status == 'available' and val != 'unavailable':
                ms = float(val) / 1000.0
                per_pass_ms[name] = per_pass_ms.get(name, 0.0) + ms
                frame_gpu_sum += ms

        frame_blocks.append(
            {
                'execution': int(hm.group(3)),
                'nodes': int(hm.group(4)),
                'compile_us': float(hm.group(5)),
                'execute_us': float(hm.group(6)),
                'gpu_sum_ms': frame_gpu_sum,
                'passes': per_pass_ms,
            }
        )

    steady_blocks = frame_blocks[8:] if len(frame_blocks) > 16 else frame_blocks
    compile_us = [b['compile_us'] for b in steady_blocks]
    execute_us = [b['execute_us'] for b in steady_blocks]
    node_counts = [b['nodes'] for b in steady_blocks]
    gpu_sums = [b['gpu_sum_ms'] for b in steady_blocks if b['gpu_sum_ms'] > 0.0]

    pass_samples: dict[str, list[float]] = {}
    for b in steady_blocks:
        for name, ms in b['passes'].items():
            pass_samples.setdefault(name, []).append(ms)

    passes_summary: dict[str, dict[str, float]] = {}
    for name, vals in pass_samples.items():
        passes_summary[name] = {
            'median_ms': statistics.median(vals),
            'mean_ms': statistics.mean(vals),
            'samples': len(vals),
        }
    passes_sorted = dict(sorted(passes_summary.items(), key=lambda kv: -kv[1]['median_ms']))
    total_gpu_sum_ms = statistics.median(gpu_sums) if gpu_sums else 0.0

    def pct(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        s = sorted(values)
        return s[int(p * (len(s) - 1))]

    return {
        'gi_frames': len(frame_cpu_ms),
        'steady_frames': len(steady_cpu),
        'frame_cpu_median_ms': statistics.median(steady_cpu) if steady_cpu else 0.0,
        'frame_cpu_p95_ms': pct(steady_cpu, 0.95),
        'rdg_compile_median_us': statistics.median(compile_us) if compile_us else 0.0,
        'rdg_execute_median_us': statistics.median(execute_us) if execute_us else 0.0,
        'rdg_pass_count': int(statistics.median(node_counts)) if node_counts else 0,
        'vram_steady_mb': (statistics.median(steady_vram) / (1024.0 * 1024.0)) if steady_vram else 0.0,
        'vram_peak_mb': peak_vram_bytes / (1024.0 * 1024.0),
        'gpu_pass_sum_ms': total_gpu_sum_ms,
        'passes': passes_sorted,
    }


def run_profile_benchmark(
    *,
    name: str,
    setup_path: Path,
    output_dir: Path,
    width: int = 1920,
    height: int = 1080,
    frames: int = 64,
    warmup_frames: int = 32,
    async_compute: int = 1,
    exe: Path = DEFAULT_ZENAPP,
    budgets: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Profile one .zenrender via canonical ZenApp.exe --profile and check optional latency/VRAM budgets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Enable gpuTimings in a derived copy in output_dir without mutating original setup
    setup = read_json(setup_path)
    setup['run'].update(
        windowWidth=int(width),
        windowHeight=int(height),
        renderWidth=int(width),
        renderHeight=int(height),
        fullscreen=False,
        followWindow=False,
        vsync=False,
        gpuTimings=True,
    )
    setup['camera']['aspect'] = float(width) / float(height)
    derived_setup = output_dir / f'{name}.zenrender'
    write_json(derived_setup, setup)

    profile_prefix = output_dir / name
    cmd = run_zenapp(
        [
            f'--setup={derived_setup}',
            '--fixed-step',
            '--windowed',
            f'--width={width}',
            f'--height={height}',
            '--backend=hardware',
            '--rhi=threaded',
            f'--async-compute={async_compute}',
            '--vsync=0',
            '--validation=0',
            '--no-ui',
            f'--warmup-frames={warmup_frames}',
            f'--frames={frames}',
            f'--profile={profile_prefix}',
        ],
        output_dir / f'{name}.zenapp.log',
        exe=exe,
    )
    summary_meta = read_json(f'{profile_prefix}.summary.json')
    parsed = parse_rdg_profile_log(Path(f'{profile_prefix}.rdg.log'))

    failed: list[str] = []
    if summary_meta.get('backend') != 'hardware' or summary_meta.get('tierFallback'):
        failed.append(f'backend_or_fallback={summary_meta.get("backend")}/{summary_meta.get("tierFallback")}')
    if (summary_meta.get('width'), summary_meta.get('height')) != (width, height):
        failed.append(f'extent_mismatch={summary_meta.get("width")}x{summary_meta.get("height")}')

    if budgets:
        if 'max_gpu_pass_sum_ms' in budgets and parsed['gpu_pass_sum_ms'] > budgets['max_gpu_pass_sum_ms']:
            failed.append(f'gpu_pass_sum_ms={parsed["gpu_pass_sum_ms"]:.2f}>{budgets["max_gpu_pass_sum_ms"]:.2f}')
        if 'max_frame_cpu_ms' in budgets and parsed['frame_cpu_median_ms'] > budgets['max_frame_cpu_ms']:
            failed.append(f'frame_cpu_ms={parsed["frame_cpu_median_ms"]:.2f}>{budgets["max_frame_cpu_ms"]:.2f}')
        if 'max_vram_mb' in budgets and parsed['vram_peak_mb'] > budgets['max_vram_mb']:
            failed.append(f'vram_peak_mb={parsed["vram_peak_mb"]:.1f}>{budgets["max_vram_mb"]:.1f}')

    report = {
        'name': name,
        'passed': len(failed) == 0,
        'failed_checks': failed,
        'metrics': parsed,
        'budgets': budgets or {},
        'provenance': build_provenance(exe, derived_setup, [cmd], summary_meta),
    }
    write_json(output_dir / f'{name}.perf.json', report)
    return report
