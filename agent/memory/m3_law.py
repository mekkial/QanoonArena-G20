"""Law-version knowledge for M3: amendment notes, amendment years, in-force checks, case lookup.

Reads only corpus METADATA for ids the user named (the M3 brief asks for meta["amended_by"]).
Nothing here touches retrieval results.
"""
from __future__ import annotations

import datetime as _dt
import math
import re
from dataclasses import dataclass
from functools import lru_cache

from harness.common import Corpus, norm_text

from .m3_extract import find_dates


@lru_cache(maxsize=1)
def get_corpus() -> Corpus:
    return Corpus()


_YEAR4 = re.compile(r"\b(1[6-9]\d{2}|20\d{2})\b")
_YEAR2 = re.compile(r"\bof\s+(\d{2})\b", re.I)                       # "Ord. 34 of 02"
_WEF = re.compile(r"(?:w\.?\s?e\.?\s?f\.?|with effect from)\s*(?:the\s+)?(.{0,40})", re.I)
_SPACED_DATE = re.compile(r"(\d{1,2})[\s./-]+(\d{1,2})[\s./-]+(\d{4})")


@dataclass(frozen=True)
class Amendment:
    note: str
    year: int | None        # latest year written in the note = year of the amending law
    effective: str | None   # ISO date from "w.e.f. ..." when the note gives one


def note_year(note: str) -> int | None:
    years = [int(y) for y in _YEAR4.findall(note)]
    years += [2000 + int(y) if int(y) <= 30 else 1900 + int(y) for y in _YEAR2.findall(note)]
    return max(years) if years else None


def parse_effective(note: str) -> str | None:
    m = _WEF.search(note)
    if not m:
        return None
    chunk = m.group(1)
    sd = _SPACED_DATE.search(chunk)
    if sd:
        d, mo, y = map(int, sd.groups())
        try:
            return _dt.date(y, mo, d).isoformat()
        except ValueError:
            return None
    ds = find_dates(chunk)
    return ds[0].iso if ds and ds[0].precision == "day" else None


@lru_cache(maxsize=4096)
def amendments(doc_id: str) -> tuple[Amendment, ...]:
    d = get_corpus().get(doc_id)
    notes = (d.meta.get("amended_by") or []) if d else []
    return tuple(Amendment(n.strip(), note_year(n), parse_effective(n)) for n in notes)


def in_force_on(year: int | None, effective: str | None, as_of: str) -> str:
    """Was an amendment already in force on as_of (YYYY-MM-DD)? 'yes', 'no' or 'unclear'."""
    if effective:
        return "yes" if effective <= as_of else "no"
    if year is None:
        return "unclear"
    y = int(as_of[:4])
    return "yes" if year < y else "no" if year > y else "unclear"


def section_label(doc_id: str) -> str:
    d = get_corpus().get(doc_id)
    return f"{d.meta.get('act', '')}, section {d.meta.get('section', '')}: {d.title}" if d else doc_id


def case_label(doc_id: str) -> str:
    d = get_corpus().get(doc_id)
    return f"{d.title}, decided {d.meta.get('date', '')}" if d else doc_id


# ------------------------------------------------------------------ judgments named by the user
_CASE_NO = re.compile(r"(\d+)\s*(?:/|of)\s*(\d{4})")
_COMMON = {"the", "state", "and", "others", "other", "ors", "another", "limited", "ltd", "pvt", "private",
           "bank", "through", "muhammad", "mohammad", "ghulam", "haji", "syed", "abdul", "ahmed", "khan",
           "federation", "pakistan", "province", "sindh", "government", "mst", "from", "with"}


@lru_cache(maxsize=1)
def case_index() -> tuple[dict, ...]:
    rows = []
    for d in get_corpus().docs.values():
        if d.kind != "judgment":
            continue
        first_party = norm_text(re.split(r"\sv\.?\s", d.title, maxsplit=1)[0])
        tokens = frozenset(t for t in re.findall(r"[a-z]{4,}", first_party) if t not in _COMMON)
        tail = re.search(r"\(([^()]*)\)\s*$", d.title)
        nums = frozenset(f"{a}/{b}" for a, b in _CASE_NO.findall(tail.group(1))) if tail else frozenset()
        rows.append({"doc_id": d.doc_id, "tokens": tokens, "nums": nums})
    return tuple(rows)


def find_cases(text: str) -> list[str]:
    """Sindh High Court judgments the user names, by first-party name and/or case number.

    A case is only looked for when the text looks like it names one ("v." or a case number).
    """
    t = norm_text(text)
    nums = {f"{a}/{b}" for a, b in _CASE_NO.findall(t)}
    if not nums and not re.search(r"\s(?:v|vs|versus)\.?\s", t):
        return []
    words = set(re.findall(r"[a-z]{4,}", t))
    hits = []
    for r in case_index():
        n_tok = len(r["tokens"] & words)
        need = len(r["tokens"]) if len(r["tokens"]) <= 2 else math.ceil(0.6 * len(r["tokens"]))
        if (r["tokens"] and n_tok >= need) or (n_tok >= 1 and r["nums"] & nums):
            hits.append(r["doc_id"])
    return hits
