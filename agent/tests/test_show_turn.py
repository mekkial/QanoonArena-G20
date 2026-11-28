import json

from agent.monitor.show_turn import find_turn, format_turn


def span(tid, name, **attrs):
    return {"trace_id": tid, "span_id": name, "name": name, "attributes": attrs, "latency_ms": 5}


def write_trace(d):
    rows = [span("t1", "memory_read", text="FACT [turn 1]: x"), span("t1", "retrieve", doc_ids=["PPC-17"]),
            span("t1", "generate", raw_output='{"answer": "1960"}', tokens_in=900),
            span("t1", "cite_check", action="none"), span("t1", "memory_write", items=[]),
            span("t1", "turn", session_id="DEV-T4-0061", turn=4, config="M3+A1", seed=13, user_msg="Has it been amended?"),
            span("t2", "turn", session_id="DEV-T4-0061", turn=3, config="M3+A1", seed=13, user_msg="other")]
    (d / "G20_M3+A1_dev_s13_20261129-100000.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


def test_find_turn_collects_all_spans_of_that_turn(tmp_path):
    write_trace(tmp_path)
    spans = find_turn(tmp_path, "G20", "M3+A1", "dev", 13, "DEV-T4-0061", 4)
    assert sorted(spans) == ["cite_check", "generate", "memory_read", "memory_write", "retrieve", "turn"]


def test_missing_turn_returns_none(tmp_path):
    write_trace(tmp_path)
    assert find_turn(tmp_path, "G20", "M3+A1", "dev", 42, "DEV-T4-0061", 4) is None


def test_format_shows_question_gold_memory_docs_and_output(tmp_path):
    write_trace(tmp_path)
    text = format_turn(find_turn(tmp_path, "G20", "M3+A1", "dev", 13, "DEV-T4-0061", 4),
                       {"citations": ["PPC-17"], "answer_keywords": ["1960"]})
    for part in ("Has it been amended?", "PPC-17", "FACT [turn 1]: x", '"answer": "1960"', "action", "gold"):
        assert part in text
