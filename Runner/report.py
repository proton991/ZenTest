"""JSON provenance report and interactive self-contained HTML visual diff report generator."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from common import write_json


def save_contact_sheet(
    out_path: Path,
    *,
    ref_srgb_u8: np.ndarray,
    cur_srgb_u8: np.ndarray,
    flip_magma_u8: np.ndarray,
    anomaly_map: np.ndarray,
    crop_mask: np.ndarray | None = None,
    title: str = '',
) -> Path:
    """Write a 5-panel visual diagnostic strip: Reference | Current | FLIP Heatmap | 4x Abs Diff | Anomaly Mask."""
    h, w, _ = cur_srgb_u8.shape
    y0, y1, x0, x1 = 0, h, 0, w
    if crop_mask is not None and np.any(crop_mask):
        ys, xs = np.nonzero(crop_mask)
        pad = 24
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + pad + 1)

    ref_c = ref_srgb_u8[y0:y1, x0:x1]
    cur_c = cur_srgb_u8[y0:y1, x0:x1]
    flip_c = flip_magma_u8[y0:y1, x0:x1]
    abs_diff = np.clip(np.abs(cur_c.astype(np.int16) - ref_c.astype(np.int16)) * 4, 0, 255).astype(np.uint8)

    anom_vis = (cur_c.astype(np.float32) * 0.35).astype(np.uint8)
    anom_c = anomaly_map[y0:y1, x0:x1]
    anom_vis[anom_c] = np.array([255, 32, 224], dtype=np.uint8)

    panels = [
        ('Reference', ref_c),
        ('Current', cur_c),
        ('FLIP Heatmap', flip_c),
        ('4x Abs Diff', abs_diff),
        ('Anomaly Mask', anom_vis),
    ]
    ph, pw = ref_c.shape[:2]
    # Scale thumbnails cleanly to <= 280 px tall so contact sheets stay fast and compact
    scale = min(1.0, 280.0 / max(ph, 1))
    tw, th = max(64, int(round(pw * scale))), max(48, int(round(ph * scale)))
    header_h = 24
    strip = Image.new('RGB', (tw * len(panels), th + header_h), (18, 20, 26))
    draw = ImageDraw.Draw(strip)
    for idx, (label, arr) in enumerate(panels):
        tile = Image.fromarray(arr, mode='RGB').resize((tw, th), Image.Resampling.BILINEAR)
        strip.paste(tile, (idx * tw, header_h))
        caption = f'{label} ({title})' if idx == 0 and title else label
        draw.text((idx * tw + 6, 5), caption[:42], fill=(230, 236, 245))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out_path)
    return out_path


def write_visual_reports(run_dir: Path, summary: dict[str, Any]) -> tuple[Path, Path]:
    """Write report.json and self-contained interactive report.html into `run_dir`."""
    json_path = write_json(run_dir / 'report.json', summary)

    rows: list[dict[str, Any]] = []
    for pg in summary.get('playgrounds', []):
        pg_id = pg['id']
        for check in pg.get('checks', []):
            rows.append({
                'playground': pg_id,
                'view': check.get('view', ''),
                'env': check.get('env', ''),
                'name': check.get('name', ''),
                'oracle': check.get('oracle', ''),
                'passed': bool(check.get('passed', False)),
                'oracle_failures': check.get('oracle_failed_checks', []),
                'flip_mean': check.get('flip_mean'),
                'flip_p99': check.get('flip_p99'),
                'energy_rel_err': check.get('energy_rel_err'),
                'ssim': check.get('ssim'),
                'local_block_err': check.get('local_block_err'),
                'anomaly_pixels': check.get('anomaly_pixels', 0),
                'detail': ' · '.join(filter(None, [', '.join(check.get('failed_checks', [])), check.get('summary')])),
                'sheet': check.get('contact_sheet'),
            })

    # Sort worst-first: failures on top, then descending FLIP mean
    rows.sort(key=lambda r: (r['passed'], -(r['flip_mean'] or 0.0), -(r['anomaly_pixels'] or 0)))

    total = len(rows)
    passed = sum(1 for r in rows if r['passed'])
    failed = total - passed
    overall_ok = bool(summary.get('passed', failed == 0))
    allowance_html = ''
    if 'image_error_percent' in summary:
        accepted = sum(1 for r in rows if r['passed'] and r['oracle_failures'])
        allowance_html = (
            f'<p>Mitsuba image error allowance <strong>{summary["image_error_percent"]:g}%</strong>. '
            f'{accepted} checks marked PASS* exceeded the original limits. '
            'Temporal, physical, anomaly and performance checks retain their original limits.</p>'
        )

    def fmt_num(val: Any, fmt: str) -> str:
        return '—' if val is None else format(val, fmt)

    table_rows_html = []
    for r in rows:
        status_cls = 'pass' if r['passed'] else 'fail'
        status_txt = 'PASS' if r['passed'] else 'FAIL'
        detail = r['detail']
        if r['passed'] and r['oracle_failures']:
            status_txt = 'PASS*'
            detail = 'Original comparison failed on ' + ', '.join(r['oracle_failures'])
        sheet_html = ''
        if r['sheet']:
            rel = Path(r['sheet']).as_posix()
            sheet_html = (
                f'<details{" open" if not r["passed"] else ""}><summary>Diff Strip</summary>'
                f'<img src="{html.escape(rel)}" loading="lazy" alt="diff strip"/></details>'
            )
        table_rows_html.append(
            f'<tr class="{status_cls}">'
            f'<td><span class="badge {status_cls}">{status_txt}</span></td>'
            f'<td>{html.escape(r["playground"])}</td>'
            f'<td>{html.escape(r["view"])}</td>'
            f'<td>{html.escape(r["env"])}</td>'
            f'<td><code>{html.escape(r["name"])}</code></td>'
            f'<td>{html.escape(r["oracle"])}</td>'
            f'<td class="num">{fmt_num(r["flip_mean"], ".4f")}</td>'
            f'<td class="num">{fmt_num(r["flip_p99"], ".4f")}</td>'
            f'<td class="num">{fmt_num(r["energy_rel_err"], ".3f")}</td>'
            f'<td class="num">{fmt_num(r["ssim"], ".4f")}</td>'
            f'<td class="num">{fmt_num(r["local_block_err"], ".3f")}</td>'
            f'<td class="num">{r["anomaly_pixels"]}</td>'
            f'<td>{html.escape(detail)}{sheet_html}</td>'
            f'</tr>'
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ZenTest Visual &amp; GI Validation Report</title>
<style>
  :root {{ --bg:#0f1218; --panel:#171c25; --border:#273041; --fg:#e5ebf5; --muted:#9aa6ba; --pass:#2ec27e; --fail:#ff5f6d; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif; }}
  h1 {{ margin:0 0 8px; font-size:22px; }}
  .cards {{ display:flex; gap:14px; flex-wrap:wrap; margin:16px 0 22px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px 18px; min-width:140px; }}
  .card .label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.05em; }}
  .card .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .pass-txt {{ color:var(--pass); }} .fail-txt {{ color:var(--fail); }}
  .controls {{ margin-bottom:12px; display:flex; gap:12px; align-items:center; }}
  input[type=search] {{ background:var(--panel); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 10px; width:280px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); border-radius:8px; overflow:hidden; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; vertical-align:top; }}
  th {{ background:#1d2431; color:var(--muted); font-size:12px; text-transform:uppercase; position:sticky; top:0; }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-weight:700; font-size:11px; }}
  .badge.pass {{ background:rgba(46,194,126,.16); color:var(--pass); }}
  .badge.fail {{ background:rgba(255,95,109,.18); color:var(--fail); }}
  tr.fail {{ background:rgba(255,95,109,.06); }}
  details {{ margin-top:6px; }}
  summary {{ cursor:pointer; color:#7cc4ff; font-size:12px; }}
  img {{ margin-top:6px; max-width:960px; border:1px solid var(--border); border-radius:4px; display:block; }}
</style>
</head>
<body>
<h1>ZenTest Visual &amp; GI Validation Report</h1>
<div style="color:var(--muted)">Tier: <strong>{html.escape(str(summary.get('tier', 'visual')))}</strong> &middot;
Duration: <strong>{summary.get('elapsed_seconds', 0.0):.1f}s</strong> &middot;
Status: <strong class="{'pass-txt' if overall_ok else 'fail-txt'}">{'PASSED' if overall_ok else 'FAILED'}</strong></div>
{allowance_html}
<div class="cards">
  <div class="card"><div class="label">Total Checks</div><div class="val">{total}</div></div>
  <div class="card"><div class="label">Passed</div><div class="val pass-txt">{passed}</div></div>
  <div class="card"><div class="label">Failed</div><div class="val fail-txt">{failed}</div></div>
  <div class="card"><div class="label">Playgrounds</div><div class="val">{len(summary.get('playgrounds', []))}</div></div>
</div>
<div class="controls">
  <input id="q" type="search" placeholder="Filter playground, view, specimen..."/>
  <label><input id="onlyFail" type="checkbox"/> Show failures only</label>
</div>
<table id="tbl">
<thead><tr>
  <th>Status</th><th>Playground</th><th>View</th><th>Env</th><th>Region / Specimen</th><th>Oracle</th>
  <th>FLIP Mean</th><th>FLIP p99</th><th>Energy</th><th>SSIM</th><th>Local Err</th><th>Anom px</th><th>Details / Diff</th>
</tr></thead>
<tbody>
{''.join(table_rows_html)}
</tbody>
</table>
<script>
const q = document.getElementById('q'), onlyFail = document.getElementById('onlyFail');
function apply() {{
  const term = q.value.toLowerCase();
  for (const tr of document.querySelectorAll('#tbl tbody tr')) {{
    const matchText = !term || tr.textContent.toLowerCase().includes(term);
    const matchFail = !onlyFail.checked || tr.classList.contains('fail');
    tr.style.display = (matchText && matchFail) ? '' : 'none';
  }}
}}
q.addEventListener('input', apply);
onlyFail.addEventListener('change', apply);
</script>
</body>
</html>
"""
    html_path = run_dir / 'report.html'
    html_path.write_text(html_doc, encoding='utf-8')
    return json_path, html_path
