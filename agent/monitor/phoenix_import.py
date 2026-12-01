"""Load our saved traces (traces/*.jsonl) into Arize Phoenix (Step 4: Langfuse or Phoenix).

Every turn was traced during the runs in the shared QanoonArena format. This replays those spans
into a running Phoenix server over OpenTelemetry, keeping their original start/end times and the
parent/child structure (turn -> memory_read, retrieve, generate, cite_check, memory_write).
One Phoenix project per version, e.g. "G20 M3+A1 dev".

    pip install arize-phoenix opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
    phoenix serve                                    # UI at http://localhost:6006
    python -m agent.monitor.phoenix_import --group G20 --split dev

Reads the trace files only; nothing in traces/ or results/ is changed.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

KIND = {"turn": "CHAIN", "memory_read": "CHAIN", "retrieve": "RETRIEVER", "generate": "LLM",
        "cite_check": "GUARDRAIL", "memory_write": "CHAIN"}


GRAPH_ORDER = ["memory_read", "retrieve", "generate", "cite_check", "memory_write"]


def child_order(spans: list[dict]) -> list[dict]:
    """Children by start time; ties (same millisecond) in the agent's graph order."""
    rank = {n: i for i, n in enumerate(GRAPH_ORDER)}
    return sorted(spans, key=lambda s: (s["start_ms"], rank.get(s["name"], 99)))


def load_turns(traces_dir, group: str, split: str) -> list[list[dict]]:
    """[[root 'turn' span, child spans...], ...] for every turn of that group and split."""
    out = []
    for fp in sorted(Path(traces_dir).glob(f"{group}_M*_{split}_s*.jsonl")):
        by_trace = defaultdict(list)
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                s = json.loads(line)
                by_trace[s["trace_id"]].append(s)
        for spans in by_trace.values():
            roots = [s for s in spans if s["name"] == "turn"]
            if roots:
                out.append(roots[:1] + [s for s in spans if s is not roots[0]])
    return out


def _flat(v):
    if isinstance(v, (str, bool, int, float)):
        return v
    return json.dumps(v, ensure_ascii=False)[:8000]


def otel_attributes(span: dict) -> dict:
    a = span.get("attributes", {})
    out = {"openinference.span.kind": KIND.get(span["name"], "CHAIN")}
    for k, v in a.items():
        if v is not None:
            out[f"qa.{k}"] = _flat(v)
    name = span["name"]
    if name == "turn":
        out["input.value"] = a.get("user_msg", "")
        out["output.value"] = _flat(a.get("answer", ""))
    elif name == "memory_read":
        out["output.value"] = a.get("text", "") or "(empty)"
    elif name == "retrieve":
        out["input.value"] = a.get("query", "")
        for i, (d, sc) in enumerate(zip(a.get("doc_ids") or [], a.get("scores") or [None] * 99)):
            out[f"retrieval.documents.{i}.document.id"] = d
            if sc is not None:
                out[f"retrieval.documents.{i}.document.score"] = float(sc)
    elif name == "generate":
        out["output.value"] = a.get("raw_output", "")
        if a.get("tokens_in") is not None:
            out["llm.token_count.prompt"] = int(a["tokens_in"])
            out["llm.token_count.completion"] = int(a.get("tokens_out") or 0)
            out["llm.token_count.total"] = int(a["tokens_in"]) + int(a.get("tokens_out") or 0)
    elif name in ("cite_check", "memory_write"):
        out["output.value"] = _flat({k: v for k, v in a.items() if k not in ("memory",)})
    return out


def replay(turns, endpoint: str, group: str, split: str) -> int:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    providers, n = {}, 0
    for spans in turns:
        cfg = spans[0]["attributes"].get("config", "?")
        if cfg not in providers:
            p = TracerProvider(resource=Resource.create({
                "service.name": "qanoonarena", "openinference.project.name": f"{group} {cfg} {split}"}))
            p.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"),
                                                    max_queue_size=200_000, max_export_batch_size=512))
            providers[cfg] = p
        tracer = providers[cfg].get_tracer("qanoonarena.replay")
        root = spans[0]
        r = tracer.start_span(f"turn {root['attributes'].get('session_id', '')}#{root['attributes'].get('turn', '')}",
                              start_time=int(root["start_ms"]) * 1_000_000, attributes=otel_attributes(root))
        ctx = trace.set_span_in_context(r)
        for i, s in enumerate(child_order(spans[1:])):
            # +i microseconds keeps the graph order visible when two spans started in the same millisecond
            c = tracer.start_span(s["name"], context=ctx, start_time=int(s["start_ms"]) * 1_000_000 + i * 1000,
                                  attributes=otel_attributes(s))
            c.end(end_time=max(int(s["end_ms"]) * 1_000_000, int(s["start_ms"]) * 1_000_000 + i * 1000))
            n += 1
        r.end(end_time=int(root["end_ms"]) * 1_000_000)
        n += 1
    for p in providers.values():
        p.force_flush()
        p.shutdown()
    return n


def main(argv=None):
    from harness.common import ROOT

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", default="G20")
    p.add_argument("--split", default="dev")
    p.add_argument("--endpoint", default="http://localhost:6006")
    a = p.parse_args(argv)
    turns = load_turns(ROOT / "traces", a.group, a.split)
    if not turns:
        raise SystemExit(f"No traces for {a.group} {a.split} in traces/.")
    n = replay(turns, a.endpoint, a.group, a.split)
    print(f"sent {len(turns)} turns ({n} spans) to Phoenix at {a.endpoint}")


if __name__ == "__main__":
    main()
