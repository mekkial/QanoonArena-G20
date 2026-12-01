"""Reproducibility check: compare a re-run's answers with the official run's answers.

    python -m agent.monitor.compare_runs --rerun G20REPRO --config M0+A0 --seed 13
    python -m agent.monitor.compare_runs --rerun G20REPRO --config M3+A0 --seed 13

Matches turns by (session_id, turn) and counts how many re-run answers have identical text, and
identical citations and abstain flag, compared with results/<official group>_<config>_<split>_s<seed>.pred.jsonl.
Read only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from harness.common import ROOT, read_jsonl


def compare(results_dir, rerun_group, official_group, config, split, seed) -> dict:
    name = f"{config}_{split}_s{seed}.pred.jsonl"
    official = {(p["session_id"], p["turn"]): p["answer"]
                for p in read_jsonl(Path(results_dir) / f"{official_group}_{name}")}
    rerun = read_jsonl(Path(results_dir) / f"{rerun_group}_{name}")
    out = {"turns": 0, "same_text": 0, "same_cites": 0, "missing_in_official": 0}
    for p in rerun:
        o = official.get((p["session_id"], p["turn"]))
        if o is None:
            out["missing_in_official"] += 1
            continue
        a = p["answer"]
        out["turns"] += 1
        out["same_text"] += a["answer"] == o["answer"]
        out["same_cites"] += a["citations"] == o["citations"] and a["abstain"] == o["abstain"]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rerun", default="G20REPRO")
    p.add_argument("--official", default="G20")
    p.add_argument("--config", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)
    r = compare(ROOT / "results", a.rerun, a.official, a.config, a.split, a.seed)
    print(f"{a.config} {a.split} seed {a.seed}: {a.rerun} vs {a.official} over {r['turns']} turns -> "
          f"identical text {r['same_text']}/{r['turns']}, identical citations+abstain {r['same_cites']}/{r['turns']}"
          + (f" ({r['missing_in_official']} turns not in the official run)" if r["missing_in_official"] else ""))


if __name__ == "__main__":
    main()
