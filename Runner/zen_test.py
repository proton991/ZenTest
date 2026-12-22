"""Unified ZenTest CLI orchestrator.

Examples:
    zen_test.py list
    zen_test.py generate --playground all
    zen_test.py build-references --playground PG03
    zen_test.py run --tier visual --playground PG03
    zen_test.py run --tier unit
    zen_test.py run --tier gpu
    zen_test.py run --tier perf
    zen_test.py run --tier pr --skip-debug
    zen_test.py check-policy
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

RUNNER_DIR = Path(__file__).resolve().parent
ZEN_TEST_ROOT = RUNNER_DIR.parent
ZEN_ENGINE_ROOT = ZEN_TEST_ROOT.parent
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))
if str(ZEN_TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(ZEN_TEST_ROOT))

from common import (  # noqa: E402
    DEFAULT_BUILD_DIR,
    DEFAULT_REFERENCE_CACHE,
    DEFAULT_RUN_OUTPUT,
    DEFAULT_SCENE_CACHE,
    DEFAULT_ZENAPP,
    timestamp_id,
    write_json,
)
from metrics import apply_image_error_gate  # noqa: E402
from reference import cleanup_drjit  # noqa: E402
from report import write_visual_reports  # noqa: E402


PLAYGROUND_MODULES = [
    'Playgrounds.PG01_FurnaceEnergy.spec',
    'Playgrounds.PG02_CornellMultiBounce.spec',
    'Playgrounds.PG03_MaterialPlayground.spec',
    'Playgrounds.PG04_SpecularReflections.spec',
    'Playgrounds.PG05_HDRSunAndShadows.spec',
    'Playgrounds.PG06_DynamicTemporal.spec',
    'Playgrounds.PG07_TransmissionAndMedia.spec',
    'Playgrounds.PG08_PerfMicroBenches.spec',
]


def discover_playgrounds() -> dict[str, Any]:
    """Import all available playground spec modules in sorted ID order."""
    registry: dict[str, Any] = {}
    for mod_name in PLAYGROUND_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        registry[mod.PLAYGROUND_ID] = mod
    return registry


def resolve_playgrounds(registry: dict[str, Any], selector: str | None, tier: str | None = None) -> list[Any]:
    if not selector or selector.lower() == 'all':
        mods = list(registry.values())
        if tier in ('visual', 'perf'):
            mods = [m for m in mods if getattr(m, 'TIER', 'visual') == tier]
        return mods
    wanted = [tok.strip().lower() for tok in selector.split(',') if tok.strip()]
    selected = []
    for pid, mod in registry.items():
        if any(pid.lower() == w or pid.lower().startswith(w) for w in wanted):
            selected.append(mod)
    if not selected:
        raise SystemExit(f'No playgrounds matched {selector!r}. Available: {", ".join(registry.keys())}')
    return selected


def run_policy_checks() -> None:
    tools_dir = ZEN_ENGINE_ROOT / 'Tools'
    for script in ('normalize_line_endings.py', 'check_no_exceptions.py'):
        path = tools_dir / script
        if not path.is_file():
            continue
        args = [sys.executable, str(path)]
        if script == 'normalize_line_endings.py':
            args.append('--check')
        print(f'[policy] running {script}...', flush=True)
        res = subprocess.run(args, cwd=ZEN_ENGINE_ROOT, check=False)
        if res.returncode != 0:
            raise SystemExit(f'Policy check failed: {script}')
    print('[policy] all policy checks passed.', flush=True)


def run_ctest_label(build_dir: Path, label: str, log_path: Path) -> None:
    cmd = ['ctest', '--test-dir', str(build_dir), '-L', label, '--output-on-failure']
    print(f'[ctest] running label={label} in {build_dir}...', flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', encoding='utf-8', errors='replace') as stream:
        proc = subprocess.run(cmd, cwd=ZEN_ENGINE_ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    output = log_path.read_text(encoding='utf-8', errors='replace')
    print(output[-3000:] if len(output) > 3000 else output, flush=True)
    if proc.returncode != 0 or 'MEMORY LEAK DETECTED' in output:
        raise SystemExit(f'CTest label={label} failed; see {log_path}')


def cmd_list(_args: argparse.Namespace) -> int:
    registry = discover_playgrounds()
    print('Registered ZenTest Playgrounds:')
    for pid, mod in registry.items():
        print(f'  {pid:28s} [{getattr(mod, "TIER", "visual"):6s}]  {getattr(mod, "DESCRIPTION", "")}')
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    registry = discover_playgrounds()
    mods = resolve_playgrounds(registry, args.playground)
    for mod in mods:
        print(f'[generate] {mod.PLAYGROUND_ID}...', flush=True)
        mod.generate(scene_cache=args.scene_cache, force=args.force)
    return 0


def cmd_build_references(args: argparse.Namespace) -> int:
    registry = discover_playgrounds()
    mods = resolve_playgrounds(registry, args.playground, tier='visual')
    t0 = time.perf_counter()
    for mod in mods:
        if not hasattr(mod, 'build_references'):
            continue
        print(f'[build-references] {mod.PLAYGROUND_ID}...', flush=True)
        mod.generate(scene_cache=args.scene_cache, force=False)
        built = mod.build_references(
            scene_cache=args.scene_cache,
            cache_root=args.cache_dir,
            force=args.force,
            mitsuba_spp=args.mitsuba_spp,
        )
        print(f'  cached {len(built)} references for {mod.PLAYGROUND_ID}', flush=True)
    print(f'[build-references] completed in {time.perf_counter() - t0:.1f}s', flush=True)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if args.image_error_percent is not None:
        if args.tier != 'visual' or not 0 < args.image_error_percent <= 100:
            raise SystemExit('--image-error-percent requires --tier visual and a percentage in (0, 100].')
        print(f'[visual] Mitsuba image error allowance {args.image_error_percent:g}%', flush=True)
    registry = discover_playgrounds()
    run_dir = (args.output or (DEFAULT_RUN_OUTPUT / f'{args.tier}-{timestamp_id()}')).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.tier == 'unit':
        run_policy_checks()
        run_ctest_label(args.build_dir, 'unit', run_dir / 'ctest-unit.log')
        return 0

    if args.tier == 'gpu':
        run_ctest_label(args.build_dir, 'gpu', run_dir / 'ctest-gpu.log')
        return 0

    if args.tier in ('visual', 'perf'):
        mods = resolve_playgrounds(registry, args.playground, tier=args.tier)
        pg_results: list[dict[str, Any]] = []
        for mod in mods:
            pg_t0 = time.perf_counter()
            print(f'[{args.tier}] {mod.PLAYGROUND_ID}...', flush=True)
            mod.generate(scene_cache=args.scene_cache, force=False)
            kwargs: dict[str, Any] = dict(
                run_dir=run_dir,
                scene_cache=args.scene_cache,
                cache_root=args.cache_dir,
                exe=args.exe,
            )
            if args.tier == 'visual':
                kwargs['rebuild_reference'] = args.rebuild_references
                kwargs['save_all_sheets'] = args.save_all_sheets
                if args.view_filter:
                    kwargs['view_filter'] = args.view_filter
            elif args.tier == 'perf' and args.include_sponza:
                kwargs['include_sponza'] = True
            res = mod.run_verify(**kwargs)
            if args.image_error_percent is not None:
                apply_image_error_gate(res, args.image_error_percent)
            res['elapsed_seconds'] = time.perf_counter() - pg_t0
            pg_results.append(res)

            n_checks = len(res.get('checks', []))
            n_fail = sum(1 for c in res.get('checks', []) if not c['passed'])
            status = 'PASS' if res['passed'] else 'FAIL'
            print(
                f'  {status} {mod.PLAYGROUND_ID}: {n_checks - n_fail}/{n_checks} checks passed '
                f'({res["elapsed_seconds"]:.1f}s)',
                flush=True,
            )
            for c in res.get('checks', []):
                if not c['passed']:
                    print(
                        f'    FAIL [{c.get("oracle","")}] {c.get("view","")}/{c.get("env","")}/{c.get("name","")}: '
                        f'{", ".join(c.get("failed_checks", []))}',
                        flush=True,
                    )

        elapsed = time.perf_counter() - t0
        overall = all(r['passed'] for r in pg_results)
        summary = {
            'tier': args.tier,
            'passed': overall,
            'elapsed_seconds': elapsed,
            'playgrounds': pg_results,
        }
        if args.image_error_percent is not None:
            summary['image_error_percent'] = args.image_error_percent
        json_path, html_path = write_visual_reports(run_dir, summary)
        print(f'\n[{args.tier}] {"PASSED" if overall else "FAILED"} in {elapsed:.1f}s', flush=True)
        print(f'  JSON report: {json_path}', flush=True)
        print(f'  HTML report: {html_path}', flush=True)
        return 0 if overall else 1

    if args.tier == 'pr':
        run_policy_checks()
        run_ctest_label(args.build_dir, 'unit', run_dir / 'ctest-unit.log')
        run_ctest_label(args.build_dir, 'gpu', run_dir / 'ctest-gpu.log')
        vis_args = argparse.Namespace(**vars(args))
        vis_args.tier = 'visual'
        vis_args.output = run_dir / 'visual'
        rc = cmd_run(vis_args)
        write_json(run_dir / 'pr_summary.json', {'passed': rc == 0, 'elapsed_seconds': time.perf_counter() - t0})
        return rc

    raise SystemExit(f'Unsupported tier: {args.tier}')


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    sub.add_parser('list', help='List registered playgrounds')
    sub.add_parser('check-policy', help='Run repository policy checks (line endings, no-exceptions)')

    g = sub.add_parser('generate', help='Generate & cook procedural playground scenes')
    g.add_argument('--playground', default='all', help='Comma-separated playground IDs/prefixes or "all"')
    g.add_argument('--scene-cache', type=Path, default=DEFAULT_SCENE_CACHE)
    g.add_argument('--force', action='store_true')

    b = sub.add_parser('build-references', help='Build or refresh cached Mitsuba 3 CUDA ground-truth references')
    b.add_argument('--playground', default='all')
    b.add_argument('--scene-cache', type=Path, default=DEFAULT_SCENE_CACHE)
    b.add_argument('--cache-dir', type=Path, default=DEFAULT_REFERENCE_CACHE)
    b.add_argument('--mitsuba-spp', type=int, default=1024)
    b.add_argument('--force', action='store_true')

    r = sub.add_parser('run', help='Execute a ZenTest tier (unit, gpu, visual, perf, pr)')
    r.add_argument('--tier', choices=('unit', 'gpu', 'visual', 'perf', 'pr'), default='visual')
    r.add_argument('--playground', default='all')
    r.add_argument('--view-filter', default=None)
    r.add_argument('--image-error-percent', type=float,
                   help='Allow this percentage of image error for visual Mitsuba comparisons only')
    r.add_argument('--build-dir', type=Path, default=DEFAULT_BUILD_DIR)
    r.add_argument('--scene-cache', type=Path, default=DEFAULT_SCENE_CACHE)
    r.add_argument('--cache-dir', type=Path, default=DEFAULT_REFERENCE_CACHE)
    r.add_argument('--output', type=Path, default=None)
    r.add_argument('--exe', type=Path, default=DEFAULT_ZENAPP)
    r.add_argument('--rebuild-references', action='store_true')
    r.add_argument('--save-all-sheets', action='store_true')
    r.add_argument('--include-sponza', action='store_true')
    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.cmd == 'list':
            return cmd_list(args)
        if args.cmd == 'check-policy':
            run_policy_checks()
            return 0
        if args.cmd == 'generate':
            return cmd_generate(args)
        if args.cmd == 'build-references':
            return cmd_build_references(args)
        if args.cmd == 'run':
            return cmd_run(args)
        return 2
    finally:
        cleanup_drjit()


if __name__ == '__main__':
    raise SystemExit(main())
