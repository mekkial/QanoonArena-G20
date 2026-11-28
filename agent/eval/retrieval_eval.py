"""Does M3's retrieval hint find the right section for everyday-language problems?

    python -m agent.eval.retrieval_eval          # lay scenarios + practice T3

No model is needed: it runs memory writes and the fixed BM25 retriever.
"""
from __future__ import annotations

from pathlib import Path

from agent.memory import get_memory
from harness.common import approx_tokens, load_config, read_jsonl
from harness.retriever import BM25Retriever
from agent.memory.m3_law import get_corpus
from agent.memory.m3_extract import ACT_NAMES

FILLER = ["I have already talked to my family about it.", "Please keep your answer short."]


def hits(retriever, turns, question):
    m = get_memory("M3")
    m.reset("s")
    for i, msg in enumerate(turns, 1):
        m.write("s", i, msg, None, {})
    r = m.read("s", question, 768, approx_tokens)
    return [h.doc_id for h in retriever.search(question + " " + r.retrieval_hint)]


def main():
    retriever = BM25Retriever(get_corpus(), load_config())
    lay = read_jsonl(Path(__file__).with_name("lay_queries.jsonl"))
    at1 = at5 = 0
    missed = []
    for row in lay:
        q = f"Based on what I told you, which section of the {ACT_NAMES[row['act']]} applies?"
        ids = hits(retriever, [row["story"], *FILLER], q)
        at1 += bool(set(ids[:1]) & set(row["gold"]))
        at5 += bool(set(ids) & set(row["gold"]))
        if not set(ids) & set(row["gold"]):
            missed.append(row["gold"][0])
    print(f"lay scenarios   n={len(lay)}  gold@1={at1}  gold@5={at5}  missed={missed}")

    dev = [s for s in read_jsonl("harness/data/dev.jsonl") if s["type"] == "T3"]
    at1 = at5 = 0
    for s in dev:
        ids = hits(retriever, [t["user"] for t in s["turns"][:-1]], s["turns"][-1]["user"])
        gold = set(s["turns"][-1]["gold"]["citations"])
        at1 += bool(set(ids[:1]) & gold)
        at5 += bool(set(ids) & gold)
    print(f"practice T3     n={len(dev)}  gold@1={at1}  gold@5={at5}")


if __name__ == "__main__":
    main()
