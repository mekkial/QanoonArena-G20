"""LaTeX rows for the paper's ablation, cost and error tables (Step 6). Read only.

    python -m agent.monitor.paper_tables --group G20 --gpu-hours 5.3

  ablation : M3+A1 with memory budget 256 (group G20EXP) and with the everyday-word table off (G20EXP2)
             vs the default (group G20), practice set.
             Scores use G20's M0+A0 token baseline, so efficiency is comparable.
  cost     : latency p50 / p95 per version (mean of seeds) and training GPU-hours for the A1 versions.
  errors   : number of labelled mistakes per version and code, from ERRORS.csv.
The main 2x2 table comes from `python -m harness.summarize --group G20 --split dev --latex`.
Every cell is "mean" over the seeds found (the seed count is printed as a comment).
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

from harness.common import ROOT

from .dashboard import ORDER, load_runs

CODES = [f"E{i}" for i in range(1, 9)]


def _m(runs: dict[int, dict], key: str) -> float:
    return mean(float(s[key]) for s in runs.values())


EXPERIMENTS = (("G20EXP", "budget 256"), ("G20EXP2", "word table off"))


def ablation_rows(results_dir, group="G20", exp_group="G20EXP", config="M3+A1", split="dev",
                  exp_label="budget 256", exps=None) -> list[str]:
    """One row per experiment group, then the default (group). Scores use `group`'s M0+A0 baseline."""
    exps = exps or ((exp_group, exp_label),)
    out = []
    for label, g in [(lab, g) for g, lab in exps] + [("budget 768 (default)", group)]:
        runs = load_runs(g, split, results_dir, baseline_group=group).get(config)
        if not runs:
            out.append(f"% {label}: no {g} {config} {split} results yet")
            continue
        out.append(f"{label} & {_m(runs, 'score'):.2f} & {_m(runs, 'memory_recall'):.2f} & "
                   f"{_m(runs, 'tokens_per_turn'):.0f} \\\\  % seeds {sorted(runs)}")
    return out


def cost_rows(results_dir, group="G20", split="dev", gpu_hours: float | None = None) -> list[str]:
    runs = load_runs(group, split, results_dir)
    out = []
    for cfg in [c for c in ORDER if c in runs]:
        r = runs[cfg]
        gh = "0" if cfg.endswith("A0") else (f"{gpu_hours:.2f}" if gpu_hours is not None else "\\todo{}")
        out.append(f"{cfg} & {_m(r, 'latency_p50_ms'):.0f} & {_m(r, 'latency_p95_ms'):.0f} & {gh} \\\\")
    return out


def error_rows(errors_csv) -> list[str]:
    counts: dict[str, Counter] = {}
    with open(errors_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            counts.setdefault(r["config"], Counter())[r["code"].strip()] += 1
    cfgs = [c for c in ORDER if c in counts] + sorted(c for c in counts if c not in ORDER)
    return [f"{c} & " + " & ".join(str(counts[c][k]) for k in CODES) + " \\\\" for c in cfgs]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="G20")
    p.add_argument("--split", default="dev")
    p.add_argument("--gpu-hours", type=float, default=None, help="total training GPU-hours, incl. failed attempts")
    a = p.parse_args(argv)
    res = ROOT / "results"
    print("% --- ablation (Setting & Score & Memory recall & Tokens/turn)")
    exps = tuple((a.group + g[3:], label) for g, label in EXPERIMENTS)      # G20EXP, G20EXP2
    print("\n".join(ablation_rows(res, a.group, split=a.split, exps=exps)))
    print("% --- cost (Version & Latency p50 & Latency p95 & Training GPU-hours)")
    print("\n".join(cost_rows(res, a.group, a.split, a.gpu_hours)))
    err = ROOT / "ERRORS.csv"
    print("% --- errors (Version & E1 ... E8)")
    print("\n".join(error_rows(err)) if err.exists() else "% ERRORS.csv not found")


if __name__ == "__main__":
    main()
