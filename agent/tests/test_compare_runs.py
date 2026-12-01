import json

from agent.monitor.compare_runs import compare


def pred(d, name, rows):
    (d / name).write_text("\n".join(json.dumps(r) for r in rows))


def row(sid, turn, text, cites, abstain=False):
    return {"session_id": sid, "turn": turn, "answer": {"answer": text, "citations": cites, "abstain": abstain}}


def test_counts_identical_text_and_identical_citations(tmp_path):
    pred(tmp_path, "G20_M0+A0_dev_s13.pred.jsonl",
         [row("S1", 1, "a", ["PPC-1"]), row("S2", 1, "b", ["PPC-2"]), row("S3", 1, "c", ["PPC-3"])])
    pred(tmp_path, "G20REPRO_M0+A0_dev_s13.pred.jsonl",
         [row("S1", 1, "a", ["PPC-1"]), row("S2", 1, "b changed", ["PPC-2"])])
    r = compare(tmp_path, "G20REPRO", "G20", "M0+A0", "dev", 13)
    assert r == {"turns": 2, "same_text": 1, "same_cites": 2, "missing_in_official": 0}


def test_turn_absent_from_the_official_run_is_reported(tmp_path):
    pred(tmp_path, "G20_M0+A0_dev_s13.pred.jsonl", [row("S1", 1, "a", [])])
    pred(tmp_path, "G20REPRO_M0+A0_dev_s13.pred.jsonl", [row("S9", 1, "a", [])])
    assert compare(tmp_path, "G20REPRO", "G20", "M0+A0", "dev", 13)["missing_in_official"] == 1
