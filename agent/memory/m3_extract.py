"""Rule-based extractors for M3 (temporal graph memory). Pure functions, no model calls."""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass

# ------------------------------------------------------------------ dates
_MONTH_NAMES = ["january", "february", "march", "april", "may", "june", "july",
                "august", "september", "october", "november", "december"]
MONTHS = {n: i for i, n in enumerate(_MONTH_NAMES, 1)}
MONTHS.update({n[:3]: i for i, n in enumerate(_MONTH_NAMES, 1)})
MONTHS["sept"] = 9
_MON = r"(" + "|".join(_MONTH_NAMES + ["sept", "jan", "feb", "mar", "apr", "jun", "jul",
                                        "aug", "sep", "oct", "nov", "dec"]) + r")"
_ORD = r"(?:st|nd|rd|th)?"


@dataclass(frozen=True)
class DateMention:
    iso: str          # YYYY-MM-DD; month/day are 01 when the user did not give them
    precision: str    # "day" | "month" | "year"
    start: int
    end: int
    text: str         # the words exactly as the user wrote them


def _iso(y: int, m: int, d: int) -> str | None:
    try:
        return _dt.date(y, m, d).isoformat()
    except ValueError:
        return None


# Tried in this order; an earlier pattern wins an overlapping span.
# Converters return (year or None, month, day, precision); None = year not written.
_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),
     lambda g: (int(g[0]), int(g[1]), int(g[2]), "day")),
    (re.compile(rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?{_MON}\b\.?,?\s+(\d{{4}})\b", re.I),
     lambda g: (int(g[2]), MONTHS[g[1].lower()], int(g[0]), "day")),
    (re.compile(rf"\b{_MON}\b\.?\s+(\d{{1,2}}){_ORD},?\s+(\d{{4}})\b", re.I),
     lambda g: (int(g[2]), MONTHS[g[0].lower()], int(g[1]), "day")),
    (re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b"),           # day first, as in Pakistan
     lambda g: (int(g[2]), int(g[1]), int(g[0]), "day")),
    (re.compile(rf"\b{_MON}\b\.?,?\s+(\d{{4}})\b", re.I),
     lambda g: (int(g[1]), MONTHS[g[0].lower()], 1, "month")),
    (re.compile(r"\b(?:in|since|during|year)\s+((?:19|20)\d{2})\b", re.I),
     lambda g: (int(g[0]), 1, 1, "year")),
    (re.compile(rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?{_MON}\b", re.I),      # "5 March" (no year)
     lambda g: (None, MONTHS[g[1].lower()], int(g[0]), "day")),
    (re.compile(rf"\b{_MON}\s+(\d{{1,2}}){_ORD}\b", re.I),                # "March 5" (no year)
     lambda g: (None, MONTHS[g[0].lower()], int(g[1]), "day")),
]


def find_dates(text: str, default_year: int | None = None) -> list[DateMention]:
    """All dates in text, in reading order. A date without a year uses default_year (skipped if None)."""
    found: list[DateMention] = []
    taken: list[tuple[int, int]] = []
    for rx, conv in _DATE_PATTERNS:
        for m in rx.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            y, mo, d, prec = conv(m.groups())
            y = default_year if y is None else y
            iso = _iso(y, mo, d) if y else None
            if iso:
                found.append(DateMention(iso, prec, m.start(), m.end(), m.group(0)))
    return sorted(found, key=lambda x: x.start)


# ------------------------------------------------------------------ negation / correction
_NEG_RX = re.compile(r"\bnot\s+(?:on\s+|in\s+|the\s+|my\s+|a\s+)?$", re.I)
_CORRECTION_RX = re.compile(
    r"\b(sorry|correction|actually|i meant|i mean|my mistake|i was wrong|let me correct|instead of)\b"
    r"|,\s*not\b|\bnot\b[^.?!]{1,40}\bbut\b", re.I)


def is_negated(text: str, start: int) -> bool:
    """True when the words just before `start` are 'not ...' (e.g. 'not 3 March', 'not my neighbour')."""
    return bool(_NEG_RX.search(text[max(0, start - 14):start]))


def is_correction(text: str) -> bool:
    return bool(_CORRECTION_RX.search(text))


# ------------------------------------------------------------------ Acts and sections
ACT_NAMES = {"PPC": "Pakistan Penal Code, 1860", "CPC": "Code of Civil Procedure, 1908",
             "CA": "Contract Act, 1872", "LA": "Limitation Act, 1908", "SRA": "Specific Relief Act, 1877",
             "TPA": "Transfer of Property Act, 1882", "AA": "Arms Act, 1878"}
_ACT_PATTERNS = {
    "PPC": r"pakistan penal code|penal code|\bp\.?\s?p\.?\s?c\b\.?",
    "CPC": r"code of civil procedure|civil procedure code|\bc\.?\s?p\.?\s?c\b\.?",
    "CA": r"contract act",
    "LA": r"limitation act",
    "SRA": r"specific relief act",
    "TPA": r"transfer of property act",
    "AA": r"arms act",
}
_ACT_RX = re.compile("|".join(f"(?P<{k}>{v})" for k, v in _ACT_PATTERNS.items()), re.I)
_SECTION_RX = re.compile(r"\b(?:sections?|secs?\.?|s\.)\s*((?:\d+(?:-?[A-Za-z])?\b(?:\s*(?:,|and|&|or)\s*)?)+)", re.I)
_NUM_RX = re.compile(r"(\d+)(?:-?([A-Za-z]))?\b")
_OTHER_LAW_RX = re.compile(r"cr\.?\s?p\.?\s?c|criminal procedure|constitution|ordinance|evidence|family laws|guardians", re.I)


@dataclass(frozen=True)
class SectionMention:
    act: str          # "PPC", "CPC", ...
    section: str      # "489F"
    start: int
    negated: bool

    @property
    def doc_id(self) -> str:
        return f"{self.act}-{self.section}"


def find_acts(text: str) -> list[str]:
    return [m.lastgroup for m in _ACT_RX.finditer(text)]


def _nearest_act(acts, start, end):
    after = [a for a in acts if 0 <= a[0] - end <= 60]       # "section 302 of the PPC"
    if after:
        return min(after)[2]
    before = [a for a in acts if 0 <= start - a[1] <= 25]   # "PPC section 302"
    return max(before, key=lambda a: a[1])[2] if before else None


def _other_law_follows(text, end, acts) -> bool:
    """'section 426 Cr.P.C.' or '... of the Muslim Family Laws Ordinance': a law outside our corpus."""
    o = _OTHER_LAW_RX.search(text[end:end + 70])
    if not o:
        return False
    ours = [a[0] - end for a in acts if 0 <= a[0] - end <= 70]
    return not ours or o.start() < min(ours)


def find_sections(text: str, default_act: str | None = None) -> list[SectionMention]:
    """Section references. If no Act is named next to it ('the same Act'), default_act is used."""
    acts = [(m.start(), m.end(), m.lastgroup) for m in _ACT_RX.finditer(text)]
    out: list[SectionMention] = []
    for m in _SECTION_RX.finditer(text):
        if _other_law_follows(text, m.end(), acts):
            continue
        act = _nearest_act(acts, m.start(), m.end()) or default_act
        if not act:
            continue
        neg = is_negated(text, m.start())
        for n in _NUM_RX.finditer(m.group(1)):
            out.append(SectionMention(act, n.group(1) + (n.group(2) or "").upper(), m.start(), neg))
    return out


# ------------------------------------------------------------------ parties
_ROLES = ["business partner", "neighbour", "neighbor", "husband", "wife", "brother", "sister", "son",
          "daughter", "father", "mother", "cousin", "uncle", "aunt", "friend", "partner", "landlord",
          "tenant", "employer", "employee", "supplier", "buyer", "seller", "lender", "creditor", "debtor",
          "guarantor", "builder", "shopkeeper", "customer", "agent"]
_ROLE_RX = re.compile(r"\b(" + "|".join(_ROLES) + r")s?\b", re.I)


def find_parties(text: str) -> list[tuple[str, bool]]:
    return [(m.group(1).lower().replace("neighbor", "neighbour"), is_negated(text, m.start()))
            for m in _ROLE_RX.finditer(text)]


# ------------------------------------------------------------------ sentences and importance
_ABBREV_RX = re.compile(r"\b(v|vs|Mr|Mrs|Ms|Dr|No|Nos|Rs|Ltd|Co|Cr|Art|Ord|St|s|ss|J)\.", re.I)
_FILLER_RX = re.compile(
    r"keep (your|the) answer short|simple (english|words)|show your reply|for (my|a) (file|note)"
    r"|moot court|exact citation|lawyer is away|thank|not a lawyer|explain (things|it)"
    r"|messages from that time|talked to my family", re.I)
_LEGAL_RX = re.compile(
    r"\b(stole|steal\w*|theft|took|taken|cheat\w*|fraud\w*|forg\w*|murder\w*|kill\w*|injur\w*|hurt|assault\w*"
    r"|threat\w*|loan|debt|owe[sd]?|guarantee\w*|surety|contract\w*|agreement|property|plot|land|house|shop"
    r"|rent|lease|tenan\w*|mortgag\w*|sale|sold|bought|deliver\w*|paid|payment|advance|cheque|divorce\w*"
    r"|talaq|marri\w*|custody|licen[cs]e|pistol|gun|weapon|meter|electricity|fir|police|court|suit|appeal"
    r"|convict\w*|sentence\w*|bail|arrest\w*|notice|injunction|offence|crime|accus\w*|damage\w*"
    r"|compensation|bank)\b", re.I)
_AMOUNT_RX = re.compile(r"\bRs\.?\s?[\d,]+|\b\d[\d,]*\s?(?:rupees|million|lakh|lac|crore)\b", re.I)
_STOP = set(("i me my we our you your he she it they them his her a an the and or but of to in on at for "
             "from with by is was were be been am are this that these those have has had do did does not no "
             "so as about what which who whom when where how can could would should will shall may might "
             "there here than then just also very into over under after before since until need help "
             "matter happened").split())


def split_sentences(text: str) -> list[str]:
    protected = _ABBREV_RX.sub(lambda m: m.group(0)[:-1] + "\x00", text)
    return [p.replace("\x00", ".").strip() for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]


def sentence_at(text: str, start: int, end: int) -> str:
    """The sentence that contains text[start:end]."""
    left = max(text.rfind(c, 0, start) for c in ".!?") + 1
    rights = [i for i in (text.find(c, end) for c in ".!?") if i != -1]
    return text[left:(min(rights) + 1 if rights else len(text))].strip()


_GREETING_RX = re.compile(r"^\W*(hi|hello|hey|salam|assalam\w*|good (morning|afternoon|evening))\b[\w\s]{0,20}\W*$", re.I)


def is_filler(sentence: str) -> bool:
    """Politeness, greetings and answer-style requests: never stored."""
    return bool(_FILLER_RX.search(sentence) or _GREETING_RX.search(sentence))


def importance(sentence: str) -> int:
    """0 = no scoring signal. Points: date 2, section/case reference 2, party 1, money 1, legal word 1."""
    if is_filler(sentence):
        return 0
    score = 0
    if find_dates(sentence, default_year=2000):
        score += 2
    if _SECTION_RX.search(sentence) or re.search(r"\sv\.?\s", sentence):
        score += 2
    if _ROLE_RX.search(sentence):
        score += 1
    if _AMOUNT_RX.search(sentence):
        score += 1
    if _LEGAL_RX.search(sentence):
        score += 1
    return score


def hint_words(text: str, limit: int = 20) -> str:
    words = [w for w in re.findall(r"[A-Za-z]{3,}", text) if w.lower() not in _STOP and w.lower() not in MONTHS]
    return " ".join(words[:limit])


def truncate_words(text: str, n: int) -> str:
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."
