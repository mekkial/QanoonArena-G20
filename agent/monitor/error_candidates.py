"""Step 4, item 5: list failed turns with a SUGGESTED error code, to speed up labelling.

    python -m agent.monitor.error_candidates --group G20 --split dev     # writes ERRORS_candidates.csv

The suggestion is a simple rule; a person must open the trace, check each row and fix the
code before copying it into ERRORS.csv. Rules, first match wins:
  E8 output was not valid JSON          E6 answered when gold says abstain
  E7/E1 abstained when it should answer (E1 if the right document was never seen)
  E5 cited something it did not see     E3/E1 the right document was never seen (E3 if memory-dependent)
  E2 T4 turn: right section seen but wrong amendment year
  E4 T3 turn: right section seen but answer still wrong
  E5 otherwise: cited the wrong document
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from harness.common import ROOT, read_jsonl
from harness.evaluate import SPLIT_FILES


def suggest_code(row: dict, gold: dict, seen_ids: list[str]) -> tuple[str, str]:
    i = lambda k: int(row.get(k) or 0)                      # noqa: E731
    gold_ids = {g.split("@")[0] for g in gold.get("citations") or []}
    seen = {s.split("@")[0] for s in seen_ids}
    found = bool(gold_ids) and gold_ids <= seen
    mem = bool(gold.get("memory_dependent"))
    if not i("parse_ok"):
        return "E8", "model output was not valid JSON"
    if i("abstain_expected") and not i("abstained"):
        return "E6", "answered instead of saying it is not sure"
    if i("abstained") and not i("abstain_expected"):
        return ("E7", "abstained although the right document was found") if found else \
               ("E1", "abstained; the right document was never retrieved")
    if i("ungrounded_cites"):
        return "E5", "cited a document it did not see"
    if not found:
        return ("E3", "right document not found; the fact was in an earlier turn") if mem else \
               ("E1", "right document not retrieved")
    if row.get("family") == "T4":
        return "E2", "right section seen; wrong or missing amendment"
    if row.get("family") == "T3" and mem:
        return "E4", "right section seen; check whether memory gave a wrong fact"
    return "E5", "cited documents do not support the answer"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--out", default="ERRORS_candidates.csv")
    a = p.parse_args(argv)
    golds = {(s["session_id"], n): t["gold"] for s in read_jsonl(ROOT / "harness/data" / SPLIT_FILES[a.split])
             for n, t in enumerate(s["turns"], 1) if t.get("gold")}
    out = []
    for fp in sorted((ROOT / "results").glob(f"{a.group}_*_{a.split}_s*.csv")):
        preds = {(p["session_id"], p["turn"]): p for p in read_jsonl(fp.with_suffix(".pred.jsonl"))}
        for r in csv.DictReader(fp.open(encoding="utf-8")):
            bad = not int(r["correct"]) or int(r["ungrounded_cites"]) or not int(r["parse_ok"])
            if not bad:
                continue
            key = (r["session_id"], int(r["turn"]))
            pred = preds.get(key, {})
            code, why = suggest_code(r, golds.get(key, {}), pred.get("allowed_ids", []))
            out.append({"config": r["config"], "seed": r["seed"], "session_id": r["session_id"], "turn": r["turn"],
                        "code": code, "secondary_code": "", "note": f"SUGGESTED - check the trace: {why}",
                        "family": r["family"], "answer": (pred.get("answer") or {}).get("answer", "")[:200]})
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["config"])
        w.writeheader()
        w.writerows(out)
    by = {}
    for r in out:
        by[r["code"]] = by.get(r["code"], 0) + 1
    print(f"{len(out)} failed turns -> {a.out}; suggested codes: {dict(sorted(by.items()))}")


if __name__ == "__main__":
    main()
