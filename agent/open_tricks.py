"""Open-leaderboard version only (bonus). Switched on with QA_OPEN=1; run it as group G20OPEN.

The main four versions never use this file. Two rules answer some questions WITHOUT calling the
model; every other question goes to the normal generate step:

  1. Unanswerable: the question asks about "section N of the <law>" and either the law is not one
     of the seven Acts in our documents, or that section does not exist in them -> "I am not sure".
  2. Amendment history: the question asks whether a section was amended, and a section is held in
     M3 memory -> the answer is built from that section's official amendment notes (latest year,
     note text), citing the section.
Both rules were checked on the practice (dev) and training questions only (agent/tests/test_open_tricks.py).
All five trace spans are still written; the generate span records which rule answered.
"""
from __future__ import annotations

import json
import re

from harness.answer import parse_answer

from .graph import LegalAgent, TurnState
from .memory.m3_extract import ACT_NAMES, find_acts, find_sections
from .memory.m3_law import amendments, find_cases, get_corpus

_SECTION_OF = re.compile(r"\bsections?\s+(\d+(?:-?[A-Za-z])?)\s+of\s+(?:the\s+)?([^?.;]{3,90})", re.I)
_LAW_WORD = re.compile(r"\b(Act|Ordinance|Code|Order|Rules|Regulations?)\b", re.I)
_CASE_REF = re.compile(r"\sv(?:s)?\.?\s|\bversus\b", re.I)
_AMEND = re.compile(r"\bamend", re.I)
_MEM_SECTION = re.compile(r"^SECTION \[turn \d+\]: (\S+) =", re.M)


def unanswerable_reason(msg: str) -> str | None:
    if _CASE_REF.search(msg) or find_cases(msg):
        return None                                   # questions about a judgment are left to the model
    corpus = get_corpus()
    for m in _SECTION_OF.finditer(msg):
        num, law = m.group(1).replace("-", "").upper(), m.group(2)
        acts = find_acts(law)
        if acts:
            if not corpus.exists(f"{acts[0]}-{num}"):
                return f"The documents do not contain a section {num} of the {ACT_NAMES[acts[0]]}."
        elif _LAW_WORD.search(law):
            return f"The {law.strip().rstrip(',')} is not among the documents I can use."
    return None


def amendment_answer(msg: str, memory_text: str) -> tuple[str, list[str]] | None:
    if not _AMEND.search(msg):
        return None
    named = [s.doc_id for s in find_sections(msg) if get_corpus().exists(s.doc_id)]
    held = _MEM_SECTION.findall(memory_text or "")
    doc_id = (named or held or [None])[0]
    notes = [a for a in amendments(doc_id) if a.year] if doc_id else []
    if not notes:
        return None
    latest = max(notes, key=lambda a: a.year)
    doc = get_corpus().get(doc_id)
    act, sec = doc.meta.get("act", ""), doc.meta.get("section", "")
    text = (f"Yes. According to its official amendment notes, section {sec} of the {act} has been amended. "
            f"The most recent amendment is from {latest.year}: {latest.note}")
    return text, [doc_id]


class OpenLegalAgent(LegalAgent):
    def generate(self, s: TurnState) -> TurnState:
        reason = unanswerable_reason(s["user_msg"])
        amend = None if reason else amendment_answer(s["user_msg"], s.get("memory_text", ""))
        if not reason and not amend:
            return super().generate(s)
        if reason:
            out, rule = {"answer": f"I am not sure. {reason}", "citations": [], "abstain": True}, "unanswerable"
        else:
            out, rule = {"answer": amend[0], "citations": amend[1], "abstain": False}, "amendment_notes"
        raw = json.dumps(out, ensure_ascii=False)
        ans = parse_answer(raw)
        with self.tracer.span("generate", backend="rule", prompt_hash="open-rule", rule=rule) as a:
            a.update(tokens_in=0, tokens_out=0, raw_output=raw, parse_ok=ans.parse_ok,
                     citations=ans.citations, abstain=ans.abstain)
        return {"messages": [], "raw": raw, "answer": ans, "tokens_in": 0, "tokens_out": 0}
