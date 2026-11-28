"""Print everything the bot did on one turn, from the traces: for labelling ERRORS.csv and
for the two annotated traces in the paper.

    python -m agent.monitor.show_turn --config M3+A1 --seed 13 --session DEV-T4-0061 --turn 4
    python -m agent.monitor.show_turn --group G20EXP --config M3+A1 --seed 13 --session DEV-T3-0041 --turn 5

Shows: the user message, the gold record (dev only), memory read, retrieved ids, the raw model
output, the parsed answer, citation-check flags and what was written to memory. Read only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from harness.common import ROOT, read_jsonl
from harness.evaluate import SPLIT_FILES

ORDER = ["turn", "memory_read", "retrieve", "generate", "cite_check", "memory_write"]


def find_turn(traces_dir, group, config, split, seed, session, turn) -> dict | None:
    """{span name: attributes} for that turn, or None. Uses the newest matching trace file."""
    files = sorted(Path(traces_dir).glob(f"{group}_{config}_{split}_s{seed}_*.jsonl"), reverse=True)
    for fp in files:
        spans = [json.loads(line) for line in fp.read_text(encoding="utf-8").splitlines() if line.strip()]
        roots = [s for s in spans if s["name"] == "turn" and s["attributes"].get("session_id") == session
                 and int(s["attributes"].get("turn", -1)) == int(turn)]
        if roots:
            tid = roots[-1]["trace_id"]
            return {s["name"]: dict(s["attributes"], latency_ms=s.get("latency_ms"))
                    for s in spans if s["trace_id"] == tid}
    return None


def format_turn(spans: dict, gold: dict | None) -> str:
    out = []
    for name in ORDER:
        a = spans.get(name, {})
        out.append(f"===== {name} =====")
        if name == "turn":
            out.append(f"USER: {a.get('user_msg', '')}")
            out.append(f"gold: {json.dumps(gold, ensure_ascii=False) if gold else '(no gold on this turn)'}")
            ans = a.get("answer") or {}
            out.append(f"final answer (after cite_check): {json.dumps(ans, ensure_ascii=False)}")
            out.append(f"tokens in/out: {a.get('tokens_in')}/{a.get('tokens_out')}  latency_ms: {a.get('latency_ms')}"
                       f"  mem_tokens: {a.get('mem_tokens')}")
        elif name == "memory_read":
            out.append(a.get("text") or "(empty)")
        elif name == "retrieve":
            out.append(f"query: {a.get('query', '')}")
            out.append(f"doc_ids: {a.get('doc_ids')}")
        elif name == "generate":
            out.append(f"raw output: {a.get('raw_output', '')}")
            out.append(f"parse_ok: {a.get('parse_ok')}  citations: {a.get('citations')}  abstain: {a.get('abstain')}")
        else:
            out.append(json.dumps({k: v for k, v in a.items() if k != "latency_ms"}, ensure_ascii=False, indent=1))
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="G20")
    p.add_argument("--config", required=True, help="e.g. M3+A1")
    p.add_argument("--split", default="dev")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--turn", type=int, required=True)
    a = p.parse_args(argv)
    spans = find_turn(ROOT / "traces", a.group, a.config, a.split, a.seed, a.session, a.turn)
    if spans is None:
        raise SystemExit("No trace found for that turn. Are the trace files in traces/?")
    gold = None
    if a.split in SPLIT_FILES:
        for s in read_jsonl(ROOT / "harness/data" / SPLIT_FILES[a.split]):
            if s["session_id"] == a.session and a.turn <= len(s["turns"]):
                gold = s["turns"][a.turn - 1].get("gold")
    print(format_turn(spans, gold))


if __name__ == "__main__":
    main()
