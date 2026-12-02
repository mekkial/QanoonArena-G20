"""Step 4 dashboard: compare the four versions on score, tokens, speed and wrong citations.

    python -m agent.monitor.dashboard --group G20 --split dev     # writes report/dashboard_<group>_<split>.html
    python -m agent.monitor.dashboard --group G20 --latency-from report/latency_3090_D4   # fair speed chart

Reads the result CSVs in results/ (written by harness.evaluate) and, if present, the
cite_check spans in traces/ (how often the checker dropped or blocked citations).
Bars show the mean of the seeds; the black line is +/- one standard deviation across seeds.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from harness.common import ROOT, load_config
from harness.metrics import aggregate

ORDER = ["M0+A0", "M3+A0", "M0+A1", "M3+A1"]
NAMES = {"M0+A0": "V1 baseline", "M3+A0": "V2 memory", "M0+A1": "V3 training", "M3+A1": "V4 both"}
COLORS = ["#8a8f98", "#2f7ed8", "#e0892b", "#2a9d5c"]
PANELS = [("score", "Score (0-100)", 1), ("accuracy", "Accuracy", 1), ("citation_f1", "Citation F1", 1),
          ("tokens_per_turn", "Tokens per turn", 1), ("latency_p50_ms", "Latency p50 (s)", 0.001),
          ("latency_p95_ms", "Latency p95 (s)", 0.001), ("ungrounded_rate", "Ungrounded citation rate", 1)]
_FILE = re.compile(r"^(?P<g>[^_]+)_(?P<cfg>M\d\+A\d)_(?P<split>[^_]+)_s(?P<seed>\d+)\.csv$")


def _csv_rows(group, split, results_dir) -> dict[str, dict[int, list]]:
    rows: dict[str, dict[int, list]] = defaultdict(dict)
    for fp in sorted(Path(results_dir).glob("*.csv")):
        m = _FILE.match(fp.name)
        if m and m["g"] == group and m["split"] == split:
            with open(fp, encoding="utf-8") as f:
                r = list(csv.DictReader(f))
            if r:
                rows[m["cfg"]][int(m["seed"])] = r
    return rows


def load_runs(group: str, split: str, results_dir: Path, baseline_group: str | None = None) -> dict[str, dict[int, dict]]:
    """{version: {seed: summary}}, recomputed from the result CSVs like harness.summarize does:
    efficiency uses the mean M0+A0 tokens per turn of the same group and split (or of
    baseline_group, e.g. G20 for the G20EXP experiment runs). (A run's own .json
    says efficiency 1.0 when the M0+A0 file was not on that machine when it ran.)"""
    rows = _csv_rows(group, split, results_dir)
    weights = load_config()["scoring"]["weights"]
    base_rows = _csv_rows(baseline_group, split, results_dir) if baseline_group else rows
    base = None
    if "M0+A0" in base_rows:
        base = mean(aggregate(r, weights)["tokens_per_turn"] for r in base_rows["M0+A0"].values())
    return {c: {s: aggregate(r, weights, base) for s, r in by_seed.items()} for c, by_seed in rows.items()}


def mean_sd(xs: list[float]) -> tuple[float, float]:
    xs = [float(x) for x in xs]
    return mean(xs), (stdev(xs) if len(xs) > 1 else 0.0)


def checker_actions(group: str, split: str, traces_dir: Path) -> dict[str, Counter]:
    out: dict[str, Counter] = defaultdict(Counter)
    for fp in Path(traces_dir).glob(f"{group}_*_{split}_s*.jsonl"):
        cfg = fp.name.split("_")[1]
        for line in fp.open(encoding="utf-8"):
            sp = json.loads(line)
            if sp["name"] == "cite_check":
                out[cfg][sp["attributes"].get("action", "none")] += 1
    return dict(out)


def _bar_chart(title, cfgs, vals, scale) -> str:
    w, h, pad, bw = 300, 190, 30, 46
    top = max((m + s) * scale for m, s in vals) or 1
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">',
             f'<line x1="{pad}" y1="{h - pad}" x2="{w - 6}" y2="{h - pad}" class="axis"/>']
    for i, (cfg, (m, s)) in enumerate(zip(cfgs, vals)):
        x = pad + 12 + i * (bw + 16)
        bh = (h - 2 * pad) * m * scale / top
        y = h - pad - bh
        col = COLORS[ORDER.index(cfg)] if cfg in ORDER else "#666"
        parts.append(f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        if s:
            lo = h - pad - (h - 2 * pad) * (m - s) * scale / top
            hi = h - pad - (h - 2 * pad) * (m + s) * scale / top
            parts.append(f'<line x1="{x + bw / 2}" y1="{lo:.1f}" x2="{x + bw / 2}" y2="{hi:.1f}" class="err"/>')
        label = f"{m * scale:.0f}" if m * scale >= 100 else f"{m * scale:.2f}"
        parts.append(f'<text x="{x + bw / 2}" y="{y - 5:.1f}" class="val">{label}</text>')
        parts.append(f'<text x="{x + bw / 2}" y="{h - 12}" class="lab">{cfg}</text>')
    parts.append("</svg>")
    return f'<div class="card"><h2>{html.escape(title)}</h2>{"".join(parts)}</div>'


def build_html(runs, group, split, actions=None, latency_runs=None) -> str:
    """latency_runs: optional {version: {seed: summary}} from a re-run on the SAME hardware as the other
    versions. Its latency replaces the official run's latency for that version only (scores stay official)."""
    cfgs = [c for c in ORDER if c in runs] + sorted(c for c in runs if c not in ORDER)
    latency_runs = latency_runs or {}
    cards = []
    for key, title, scale in PANELS:
        use = {c: (latency_runs[c] if key.startswith("latency") and c in latency_runs else runs[c]) for c in cfgs}
        vals = [mean_sd([s.get(key, 0) for s in use[c].values()]) for c in cfgs]
        if key.startswith("latency") and latency_runs:
            title += " (" + ", ".join(sorted(latency_runs)) + ": same-hardware re-run)"
        cards.append(_bar_chart(title, cfgs, vals, scale))
    if actions:
        rate = [(100.0 * (actions.get(c) or Counter()).get("blocked", 0) / max(sum((actions.get(c) or Counter()).values()), 1), 0)
                for c in cfgs]
        cards.append(_bar_chart("Answers blocked by the citation checker (% of turns)", cfgs, rate, 1))
    rows = []
    for c in cfgs:
        seeds = sorted(runs[c])
        sc = mean_sd([runs[c][s]["score"] for s in seeds])
        act = (actions or {}).get(c, Counter())
        rows.append(f"<tr><td>{c}</td><td>{NAMES.get(c, '')}</td><td>{', '.join(map(str, seeds))}</td>"
                    f"<td>{sc[0]:.2f} &plusmn; {sc[1]:.2f}</td><td>{act.get('dropped', 0)}</td>"
                    f"<td>{act.get('blocked', 0)}</td><td>{act.get('flagged', 0)}</td></tr>")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>QanoonArena Dashboard</title>
<style>
:root{{--bg:#fafafa;--fg:#1d2330;--card:#fff;--line:#d9dce1;--muted:#5c6370}}
@media (prefers-color-scheme:dark){{:root{{--bg:#15181d;--fg:#e8eaed;--card:#1f232a;--line:#3a3f48;--muted:#a0a6b0}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:16px}}
h1{{font-size:22px;margin:4px 0}} p{{color:var(--muted);margin:4px 0 16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}}
.card h2{{font-size:14px;margin:0 0 4px}} svg{{width:100%;height:auto}}
.axis{{stroke:var(--line)}} .err{{stroke:var(--fg);stroke-width:2}}
.val,.lab{{fill:var(--fg);font-size:11px;text-anchor:middle}} .lab{{fill:var(--muted)}}
table{{border-collapse:collapse;margin-top:18px;width:100%;max-width:900px}}
td,th{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}}
</style></head><body>
<h1>QanoonArena {html.escape(group)}: four versions on the {html.escape(split)} set</h1>
<p>Mean over seeds; the black line is &plusmn; one standard deviation. Source: results/*.csv (scored like harness.summarize) and traces/ (citation checker actions).</p>
<div class="grid">{''.join(cards)}</div>
<table><tr><th>Version</th><th>Meaning</th><th>Seeds</th><th>Score</th><th>Citations dropped</th>
<th>Answers blocked</th><th>Flag only</th></tr>{''.join(rows)}</table>
</body></html>"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latency-from", default=None,
                   help="folder with a same-hardware re-run (result .csv files) used only for the latency charts")
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    runs = load_runs(a.group, a.split, ROOT / "results")
    if not runs:
        raise SystemExit(f"No results for {a.group} on {a.split}. Run harness.evaluate first.")
    out = Path(a.out or ROOT / "report" / f"dashboard_{a.group}_{a.split}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    lat = load_runs(a.group, a.split, Path(a.latency_from)) if a.latency_from else None
    out.write_text(build_html(runs, a.group, a.split, checker_actions(a.group, a.split, ROOT / "traces"), lat))
    print(f"dashboard written to {out}")


if __name__ == "__main__":
    main()
