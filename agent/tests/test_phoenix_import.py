import json

from agent.monitor.phoenix_import import load_turns, otel_attributes


def write(d, name, spans):
    (d / name).write_text("\n".join(json.dumps(s) for s in spans))


def sp(tid, sid, parent, name, **a):
    return {"trace_id": tid, "span_id": sid, "parent_id": parent, "name": name, "start_ms": 1000,
            "end_ms": 1500, "latency_ms": 500, "attributes": a}


def test_turns_are_grouped_with_the_root_first(tmp_path):
    write(tmp_path, "G20_M3+A1_dev_s13_x.jsonl", [
        sp("t1", "a", "r", "memory_read", text="FACT"), sp("t1", "r", None, "turn", user_msg="q", config="M3+A1"),
        sp("t2", "r2", None, "turn", user_msg="q2", config="M3+A1")])
    turns = load_turns(tmp_path, "G20", "dev")
    assert [t[0]["name"] for t in turns] == ["turn", "turn"]
    assert [s["name"] for s in turns[0]] == ["turn", "memory_read"]


def test_other_groups_and_splits_are_skipped(tmp_path):
    write(tmp_path, "G20_M3+A1_test_s13_x.jsonl", [sp("t", "r", None, "turn")])
    write(tmp_path, "G21_M3+A1_dev_s13_x.jsonl", [sp("t", "r", None, "turn")])
    assert load_turns(tmp_path, "G20", "dev") == []


def test_attributes_follow_openinference_names():
    a = otel_attributes(sp("t", "g", "r", "generate", tokens_in=900, tokens_out=40, raw_output='{"answer": "x"}'))
    assert a["openinference.span.kind"] == "LLM"
    assert a["llm.token_count.prompt"] == 900 and a["llm.token_count.completion"] == 40
    assert a["output.value"] == '{"answer": "x"}'
    r = otel_attributes(sp("t", "x", "r", "retrieve", query="theft", doc_ids=["PPC-378"], scores=[3.2]))
    assert r["openinference.span.kind"] == "RETRIEVER" and r["input.value"] == "theft"
    assert r["retrieval.documents.0.document.id"] == "PPC-378"
    t = otel_attributes(sp("t", "r", None, "turn", user_msg="q", answer={"answer": "a"}, tokens_in=1, extra=[1, 2]))
    assert t["openinference.span.kind"] == "CHAIN" and t["input.value"] == "q"
    assert t["qa.extra"] == "[1, 2]"            # lists and dicts become JSON text


def test_children_follow_the_graph_order_when_start_times_tie():
    from agent.monitor.phoenix_import import child_order
    spans = [sp("t", n, "r", n) for n in ("memory_write", "cite_check", "generate", "retrieve", "memory_read")]
    assert [s["name"] for s in child_order(spans)] == ["memory_read", "retrieve", "generate", "cite_check", "memory_write"]
