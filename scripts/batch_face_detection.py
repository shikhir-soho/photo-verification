#!/usr/bin/env python3
"""Run every image in a folder through POST /face_detection and write an HTML report.

Usage (with the API running locally: python3 server.py):
    python3 scripts/batch_face_detection.py
    python3 scripts/batch_face_detection.py --images ~/Downloads/seed/variants --output reports/run1.html

Sub-folders are walked recursively; each image's sub-folder is shown as its "Folder" column
(e.g. blur/, sunglasses/), with a summary per folder at the top of the report.

The report embeds a small preview of every image. Use only consented or public test images,
never real member or employee photos, and don't share the report outside the team.

Only the Python standard library is needed. Pillow (installed with requirements.txt) makes the
previews smaller; without it the original image is embedded.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

# =====================================================================================
# CONFIGURATION - change as required (command-line flags override the first block)
# =====================================================================================
API_URL = "http://127.0.0.1:3000/face_detection"
IMAGES_DIR = "~/Downloads/seed/variants"
OUTPUT_HTML = "reports/face_detection_report_{timestamp}.html"   # relative to the repository root
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}   # tiff = unsupported-format test
WORKERS = 4                 # parallel requests (the API processes them one at a time internally)
TIMEOUT_SECONDS = 60
PREVIEW_SIZE_PX = 96        # longest side of the preview in the report

# Threshold overrides sent with every request. None = not sent, so the API uses its own
# etl/config.ini value (shown in the comment). Set a number to override it for this run.
OVERRIDES: dict[str, float | int | None] = {
    # ---- Stage 1: image checks ----
    "max_working_side_px": None,        # 1280
    "image_min_width_px": 200,         # 600
    "image_min_height_px": 200,        # 600
    "image_min_megapixels": 0.04,       # 0.36   (image_resolution needs width, height AND megapixels)
    "print_width_mm": None,             # 35.0   (0 turns the effective_ppi check off)
    "effective_ppi_min": 180,          # 300.0
    "embedded_ppi_min": 4,           # 72.0   (0 turns the check off; files without PPI metadata fail it)
    "image_brightness_min": None,       # 30.0
    "image_brightness_max": None,       # 230.0
    "image_contrast_min": None,         # 20.0
    "image_sharpness_min": None,        # 20.0
    "image_noise_max": None,            # 12.0
    "colourfulness_min": None,          # 8.0
    # ---- Stage 2: face checks ----
    "detector_score_min": None,         # 0.90
    "significant_face_ratio": None,     # 0.25
    "primary_dominance_min": None,      # 2.0
    "face_min_side_px": None,           # 160
    "eye_distance_min_px": None,        # 60
    "detail_eye_distance_min_px": None, # 40
    "face_area_ratio_min": None,        # 0.08
    "face_area_ratio_max": None,        # 0.65
    "face_center_offset_max": None,     # 0.25
    "face_edge_margin_min": None,       # 0.02
    "landmarks_inside_min": None,       # 0.98
    "eye_open_ratio_min": None,         # 0.18
    "eye_uncertain_ratio": None,        # 0.25
    "eye_white_share_min": None,        # 0.10
    "sunglasses_certain_ratio": None,   # 0.35
    "sunglasses_dark_ratio": None,      # 0.50
    "forehead_skin_min": None,          # 0.40
    "skin_colour_distance": None,       # 18.0
    "roll_max_deg": None,               # 15.0
    "yaw_asymmetry_max": None,          # 0.25
    "pitch_ratio_min": None,            # 0.30
    "pitch_ratio_max": None,            # 0.75
    "face_sharpness_min": None,         # 60.0
    "face_brightness_min": None,        # 70.0
    "face_brightness_max": None,        # 200.0
    "face_contrast_min": None,          # 30.0
    "clipped_pct_max": None,            # 8.0
    "lighting_balance_max": None,       # 0.35
}
# =====================================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---- API call ------------------------------------------------------------------------
def _multipart(image: Path, fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for name, value in fields.items():
        out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    ctype = mimetypes.guess_type(image.name)[0] or "application/octet-stream"
    out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{image.name}"\r\n'
              f"Content-Type: {ctype}\r\n\r\n".encode())
    out.write(image.read_bytes())
    out.write(f"\r\n--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def check_image(image: Path, url: str, fields: dict[str, str], timeout: int) -> dict:
    body, ctype = _multipart(image, fields)
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        return {"status": "ERROR", "error": f"HTTP {e.code}: {detail}"}
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return {"status": "ERROR", "error": f"Request failed: {e}"}


# ---- previews --------------------------------------------------------------------------
def preview_data_uri(image: Path, size: int) -> str:
    try:
        from PIL import Image, ImageOps
        with Image.open(image) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((size * 2, size * 2))              # 2x for sharp previews on retina screens
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
            data, ctype = buf.getvalue(), "image/jpeg"
    except Exception:                                       # no Pillow / unreadable: embed as-is
        data, ctype = image.read_bytes(), mimetypes.guess_type(image.name)[0] or "image/jpeg"
    return f"data:{ctype};base64,{base64.b64encode(data).decode()}"


# ---- report ----------------------------------------------------------------------------
def _esc(v) -> str:
    return html.escape("" if v is None else str(v))


def _cell(check: dict | None) -> str:
    if check is None:
        return '<td class="na" title="Not run">–</td>'
    ok, sev = check["passed"], check["severity"]
    cls = "pass" if ok else {"blocking": "fail", "alert": "alert"}.get(sev, "warn")
    mark = "✓" if ok else "✗"
    tip = f'{check["name"]} ({sev})\nvalue: {check.get("value")}\nrequired: {check.get("requirement")}'
    if not ok and check.get("message"):
        tip += f'\n{check["message"]}'
    return f'<td class="{cls}" title="{_esc(tip)}">{mark} <span class="v">{_esc(check.get("value"))}</span></td>'


def build_html(rows: list[dict], check_names: list[str], meta: dict) -> str:
    status_counts = Counter(r["status"] for r in rows)
    by_folder: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_folder[r["folder"]][r["status"]] += 1
    fail_counts = Counter(name for r in rows for name, c in r["checks"].items() if not c["passed"])

    folder_rows = "".join(
        f'<tr><td><a href="#" data-folder="{_esc(f)}">{_esc(f)}</a></td><td>{sum(c.values())}</td>'
        f'<td class="pass">{c["VALID"]}</td><td class="fail">{c["INVALID"]}</td><td>{c["ERROR"]}</td></tr>'
        for f, c in sorted(by_folder.items()))
    labelled = [r for r in rows if r.get("expected")]
    agree = sum(r["status"] == r["expected"] for r in labelled)
    expected_card = (f'<div class="card">Matched expected<b>{agree}/{len(labelled)}</b></div>' if labelled else "")
    overrides = meta["overrides"]
    ignored_html = ('<div class="card fail" style="margin-bottom:12px">The API ignored these overrides - it is '
                    'running older code. Restart it from the latest repository version and run again.</div>'
                    if meta.get("overrides_ignored") else "")
    overrides_html = ", ".join(f"<code>{_esc(k)}={_esc(v)}</code>" for k, v in overrides.items()) or "none (config.ini values)"

    head_checks = "".join(f'<th class="chk" title="failed on {fail_counts[n]} image(s)"><div>{_esc(n)}</div>'
                          f'<small>{fail_counts[n]} ✗</small></th>' for n in check_names)
    def expected_cells(r):
        if not r.get("expected"):
            return "<td></td><td></td>"
        ok = r["status"] == r["expected"]
        return (f'<td class="{"pass" if ok else "fail"}">{"✓" if ok else "✗"} {_esc(r["expected"])}</td>'
                f'<td>{_esc(r.get("target_check") or "")}</td>')

    body = []
    for r in rows:
        status_cls = {"VALID": "pass", "INVALID": "fail"}.get(r["status"], "err")
        reasons = "<br>".join(_esc(x) for x in (r["failures"] or ([r["error"]] if r.get("error") else [])))
        alerts = "<br>".join(_esc(x) for x in r["alerts"])
        cells = "".join(_cell(r["checks"].get(n)) for n in check_names)
        body.append(
            f'<tr data-folder="{_esc(r["folder"])}" data-status="{_esc(r["status"])}" '
            f'data-mismatch="{int(bool(r.get("expected")) and r["status"] != r["expected"])}">'
            f'<td class="sticky0"><img src="{r["preview"]}" alt="" loading="lazy"></td>'
            f'<td class="sticky1 file"><div>{_esc(r["file"])}</div><small>{_esc(r["folder"])}</small></td>'
            f'<td class="{status_cls} st">{_esc(r["status"])}</td>'
            f'<td>{_esc(r.get("failed_stage") or "")}</td>'
            f'{expected_cells(r) if labelled else ""}'
            f'<td class="txt">{reasons}</td><td class="txt">{alerts}</td>'
            f'<td>{_esc(r.get("processing_ms") or "")}</td>{cells}</tr>')

    folders_opts = "".join(f'<option>{_esc(f)}</option>' for f in sorted(by_folder))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Face detection report</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#6e6e73; --line:#e5e5ea; --head:#f5f5f7;
  --pass:#e6f4ea; --pass-fg:#1e6b34; --fail:#fde8e8; --fail-fg:#a4161a; --alert:#fff1d6; --alert-fg:#8a5300;
  --warn:#fffbe0; --warn-fg:#6b5d00; --na:#f5f5f7; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1c1c1e; --fg:#f2f2f7; --muted:#a1a1a6; --line:#38383a;
  --head:#2c2c2e; --pass:#12351f; --pass-fg:#7ee2a0; --fail:#3d1416; --fail-fg:#ff8a8a; --alert:#3a2a0a;
  --alert-fg:#ffc766; --warn:#33300d; --warn-fg:#e8d870; --na:#2c2c2e; }} }}
body {{ margin:0; padding:16px; font:13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background:var(--bg); color:var(--fg); }}
h1 {{ font-size:20px; margin:0 0 4px; }} .meta {{ color:var(--muted); margin-bottom:12px; }}
.cards {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
.card {{ border:1px solid var(--line); border-radius:8px; padding:8px 12px; min-width:90px; }}
.card b {{ display:block; font-size:20px; }}
details {{ margin-bottom:12px; }} summary {{ cursor:pointer; font-weight:600; }}
.controls {{ display:flex; flex-wrap:wrap; gap:8px; margin:8px 0; }}
.controls input, .controls select {{ padding:4px 6px; font:inherit; background:var(--bg); color:var(--fg);
  border:1px solid var(--line); border-radius:6px; }}
.wrap {{ overflow:auto; max-height:80vh; border:1px solid var(--line); border-radius:8px; }}
table {{ border-collapse:separate; border-spacing:0; }}
th, td {{ border-bottom:1px solid var(--line); padding:4px 6px; vertical-align:middle; white-space:nowrap; background:var(--bg); }}
th {{ position:sticky; top:0; background:var(--head); z-index:2; text-align:left; font-weight:600; }}
th.chk div {{ writing-mode:vertical-rl; transform:rotate(180deg); max-height:150px; }}
th small, td small {{ color:var(--muted); font-weight:normal; }}
.sticky0 {{ position:sticky; left:0; z-index:1; }} .sticky1 {{ position:sticky; left:{PREVIEW_SIZE_PX + 13}px; z-index:1; }}
th.sticky0, th.sticky1 {{ z-index:3; }}
img {{ width:{PREVIEW_SIZE_PX}px; height:{PREVIEW_SIZE_PX}px; object-fit:cover; border-radius:4px; display:block; }}
.file div {{ max-width:220px; overflow:hidden; text-overflow:ellipsis; }}
.txt {{ white-space:normal; min-width:180px; max-width:260px; }}
.pass {{ background:var(--pass); color:var(--pass-fg); }} .fail {{ background:var(--fail); color:var(--fail-fg); }}
.alert {{ background:var(--alert); color:var(--alert-fg); }} .warn {{ background:var(--warn); color:var(--warn-fg); }}
.na {{ background:var(--na); color:var(--muted); text-align:center; }} .err {{ color:var(--fail-fg); }}
.st {{ font-weight:700; }} .v {{ font-size:11px; opacity:.85; }}
.legend span {{ padding:2px 6px; border-radius:4px; margin-right:6px; }}
.folders td, .folders th {{ position:static; }}
</style></head><body>
<h1>Face detection report</h1>
<div class="meta">{_esc(meta["generated"])} · API <code>{_esc(meta["api_url"])}</code> · folder <code>{_esc(meta["images_dir"])}</code> · {meta["duration_s"]} s</div>
<div class="cards">
 <div class="card">Images<b>{len(rows)}</b></div>
 <div class="card pass">VALID<b>{status_counts["VALID"]}</b></div>
 <div class="card fail">INVALID<b>{status_counts["INVALID"]}</b></div>
 <div class="card">ERROR<b>{status_counts["ERROR"]}</b></div>
 {expected_card}
</div>
<div class="meta">Overrides sent: {overrides_html}</div>{ignored_html}
<div class="legend meta"><span class="pass">✓ passed</span><span class="fail">✗ blocking</span><span class="alert">✗ alert</span><span class="warn">✗ warning</span><span class="na">– not run</span> Hover a cell for the value, requirement and message.</div>
<details><summary>Results by folder</summary>
<table class="folders"><tr><th>Folder</th><th>Images</th><th>VALID</th><th>INVALID</th><th>ERROR</th></tr>{folder_rows}</table>
</details>
<div class="controls">
 <input id="q" type="search" placeholder="Search file name…">
 <select id="folder"><option value="">All folders</option>{folders_opts}</select>
 <select id="status"><option value="">All statuses</option><option>VALID</option><option>INVALID</option><option>ERROR</option></select>
 <label class="meta"><input id="mismatch" type="checkbox"> Only not matching expected</label>
 <span id="count" class="meta"></span>
</div>
<div class="wrap"><table id="results">
<thead><tr><th class="sticky0">Preview</th><th class="sticky1">File</th><th>Status</th><th>Failed stage</th>
{'<th>Expected</th><th>Target check</th>' if labelled else ''}<th>Failures</th><th>Alerts</th><th>ms</th>{head_checks}</tr></thead>
<tbody>{"".join(body)}</tbody></table></div>
<script>
const q=document.getElementById('q'), f=document.getElementById('folder'), s=document.getElementById('status'),
      mm=document.getElementById('mismatch'),
      rows=[...document.querySelectorAll('#results tbody tr')], count=document.getElementById('count');
function apply(){{ let n=0; const t=q.value.toLowerCase();
  rows.forEach(r=>{{ const show=(!f.value||r.dataset.folder===f.value)&&(!s.value||r.dataset.status===s.value)
      &&(!t||r.textContent.toLowerCase().includes(t))&&(!mm.checked||r.dataset.mismatch==='1'); r.style.display=show?'':'none'; n+=show; }});
  count.textContent=n+' of '+rows.length+' shown'; }}
[q,f,s,mm].forEach(e=>e.addEventListener('input',apply));
document.querySelectorAll('a[data-folder]').forEach(a=>a.addEventListener('click',e=>{{e.preventDefault();
  f.value=a.dataset.folder; apply(); document.getElementById('results').scrollIntoView();}}));
apply();
</script></body></html>"""


# ---- main ------------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--images", default=IMAGES_DIR, help=f"folder of images (default: {IMAGES_DIR})")
    p.add_argument("--url", default=API_URL, help=f"face_detection endpoint (default: {API_URL})")
    p.add_argument("--output", default=OUTPUT_HTML, help="HTML report path")
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    args = p.parse_args()

    images_dir = Path(os.path.expanduser(args.images)).resolve()
    if not images_dir.is_dir():
        print(f"Images folder not found: {images_dir}", file=sys.stderr)
        return 2
    images = sorted(x for x in images_dir.rglob("*") if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"No images found in {images_dir}", file=sys.stderr)
        return 2

    manifest = {}
    if (images_dir / "manifest.csv").is_file():       # written by scripts/generate_test_set.py
        with open(images_dir / "manifest.csv", newline="") as fh:
            manifest = {row["file"]: row for row in csv.DictReader(fh)}
        print(f"Using manifest.csv: expected results for {len(manifest)} image(s)")

    fields = {k: str(v) for k, v in OVERRIDES.items() if v is not None}
    print(f"Checking {len(images)} image(s) against {args.url} "
          f"({len(fields)} override(s), {args.workers} worker(s))")

    start = time.perf_counter()
    done = 0

    def run(img: Path) -> dict:
        nonlocal done
        res = check_image(img, args.url, fields, TIMEOUT_SECONDS)
        done += 1
        if done % 25 == 0 or done == len(images):
            print(f"  {done}/{len(images)}", flush=True)
        return res

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(run, images))

    if all(r["status"] == "ERROR" for r in results):
        print(f"Every request failed - is the API running at {args.url}?\n  {results[0].get('error')}",
              file=sys.stderr)
    ignored = bool(fields) and any(r.get("status") != "ERROR" and "config_overrides" not in r for r in results)
    if ignored:
        print("WARNING: the API ignored the overrides (no 'config_overrides' in its responses). It is running "
              "older code - restart it (python3 server.py) from the latest repository version.", file=sys.stderr)

    rows, check_names = [], []
    for img, res in zip(images, results):
        checks = {c["name"]: c for c in res.get("image_checks", []) + res.get("face_checks", [])}
        for name in checks:
            if name not in check_names:
                check_names.append(name)
        folder = str(img.parent.relative_to(images_dir)) if img.parent != images_dir else "."
        m = manifest.get(img.relative_to(images_dir).as_posix(), {})
        rows.append({"file": img.name, "folder": folder, "status": res.get("status", "ERROR"),
                     "expected": m.get("expected_status"), "target_check": m.get("target_check"),
                     "failed_stage": res.get("failed_stage"), "failures": res.get("failures", []),
                     "alerts": res.get("alerts", []), "error": res.get("error"),
                     "processing_ms": res.get("processing_ms"), "checks": checks,
                     "preview": preview_data_uri(img, PREVIEW_SIZE_PX)})

    out = Path(args.output.format(timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")))
    out = out if out.is_absolute() else REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"generated": datetime.now().strftime("%d/%m/%Y %H:%M"), "api_url": args.url,
            "images_dir": str(images_dir), "overrides": fields, "overrides_ignored": ignored,
            "duration_s": round(time.perf_counter() - start, 1)}
    out.write_text(build_html(rows, check_names, meta), encoding="utf-8")

    c = Counter(r["status"] for r in rows)
    print(f"VALID {c['VALID']} · INVALID {c['INVALID']} · ERROR {c['ERROR']}")
    labelled = [r for r in rows if r["expected"]]
    if labelled:
        print(f"Matched expected: {sum(r['status'] == r['expected'] for r in labelled)}/{len(labelled)}")
    print(f"Report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
