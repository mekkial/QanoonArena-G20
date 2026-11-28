"""Runtime citation monitor (Step 4, item 2).

The agent calls check() in the cite_check node, after generation and before memory_write.
`allowed_ids` holds every document id the bot saw this turn (retrieved + memory).

Our policy (QA_CITE_POLICY=block, the default):
  - every cited id the bot did not see is flagged, and ids that do not exist are listed;
  - ungrounded ids are removed from the citations ("dropped");
  - if the answer cited something and NONE of it was seen, the answer is replaced by
    "I am not sure" ("blocked"). The original text stays in the trace for error labelling.
Section numbers written in the answer text but not among the seen documents are only
flagged, never changed: judgments and amendment notes mention other sections legitimately.

QA_CITE_POLICY=flag reports the same things without changing the answer.
"""
from __future__ import annotations

import os
import re

from harness.answer import Answer

BLOCKED_TEXT = "I am not sure. The documents I found do not support an answer to this question."

_SECTION_RX = re.compile(r"\bsections?\s+(\d+(?:-?[A-Za-z])?)\b", re.I)


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {a.split("@")[0] for a in allowed_ids}

    def seen(c):
        return c in allowed_ids or c.split("@")[0] in allowed_base

    ungrounded = [c for c in answer.citations if not seen(c)]
    grounded = [c for c in answer.citations if seen(c)]
    seen_numbers = {a.split("@")[0].split("-", 1)[1].upper() for a in allowed_base
                    if "-" in a and not a.startswith("SHC-")}
    unseen_in_text = sorted({m.replace("-", "").upper() for m in _SECTION_RX.findall(answer.answer)} - seen_numbers)

    flags = {
        "ungrounded": ungrounded,
        "n_ungrounded": len(ungrounded),
        "nonexistent": [c for c in ungrounded if not corpus.exists(c)],
        "unseen_sections_in_text": unseen_in_text,
        "action": "flagged" if ungrounded or unseen_in_text else "none",
    }
    if not ungrounded or os.environ.get("QA_CITE_POLICY", "block") == "flag":
        return answer, flags

    if grounded or answer.abstain:
        flags["action"] = "dropped"
        return Answer(answer.answer, grounded, answer.abstain, answer.parse_ok), flags

    flags["action"] = "blocked"
    flags["original_answer"] = answer.answer[:600]
    return Answer(BLOCKED_TEXT, [], True, answer.parse_ok), flags
