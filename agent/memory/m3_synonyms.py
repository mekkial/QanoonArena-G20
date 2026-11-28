"""Everyday words -> the words the statutes use, for the retrieval hint only.

The fixed BM25 retriever only matches identical words, so "someone took my phone" never
reaches the section titled "Theft". These terms are added to the search query; they are
not written to memory and never appear in the prompt.
"""
from __future__ import annotations

import re

# (pattern in the user's words, words used in the corpus section titles)
_TABLE = [
    (r"\b(stole|stolen|steals?|thief|thieves|snatch\w*|pickpocket\w*)\b|\btook (my|our)\b|\btaken from (my|our)\b",
     "theft"),
    (r"\bfrom (inside )?(my|our) (house|home)\b|\bburgl\w*", "theft in dwelling house"),
    (r"\b(clerk|servant|employee|maid|driver)\b.{0,40}\b(took|stole|taken)\b", "theft by clerk or servant"),
    (r"\b(robbed|robbery|mugg\w*|at gunpoint)\b|\bwith a (knife|gun|pistol)\b", "robbery"),
    (r"\b(scam\w*|trick\w*|conned|deceiv\w*|defraud\w*|fraud\w*|cheat\w*)\b", "cheating dishonestly inducing delivery"),
    (r"\b(keep safe|safekeeping|entrust\w*|trusted (him|her|them) with)\b", "criminal breach of trust"),
    (r"\bblackmail\w*|\bdemanding money\b|\bransom\b|\bbhatta\b", "extortion"),
    (r"\b(threat\w*|intimidat\w*)\b", "criminal intimidation"),
    (r"\b(smash\w*|vandal\w*|damaged|destroyed)\b|\bbroke (the|my|our)\b(?!\s*(deal|promise|contract|agreement))", "mischief"),
    (r"\b(broke into|barged|trespass\w*|entered (my|our) (house|land|property))\b", "criminal trespass house trespass"),
    (r"\bfake (signature|document|paper)\w*|\bforg(ed|ery)\b|\bfalsified\b", "forgery"),
    (r"\b(kidnap\w*|abduct\w*)\b|\btaken away from\b", "kidnapping"),
    (r"\b(reputation|slander\w*|libel\w*)\b|\b(spreading|spread) lies\b", "defamation"),
    (r"\bstayed on\b|\boverstay\w*|\bnot (vacat|leav)\w*", "holding over lessee"),
    (r"\b(thrown out|locked me out|forced out|evicted|dispossess\w*)\b", "recovery of specific immoveable property"),
    (r"\bgo through with\b|\bforce (him|her|them) to (sell|transfer)\b|\brefus\w* to (transfer|complete)\b",
     "specific performance of contract"),
    (r"\bbroke (our|the) (deal|promise|contract|agreement)\b|\bbreach\w*", "compensation for breach of contract"),
    (r"\b(extra|more) time\b|\bextension\b", "discharge of surety creditor promises to give time"),
    (r"\b(forced|pressur\w*|against my will)\b.{0,40}\b(sign|deal|contract|agreement)\w*", "free consent coercion voidability"),
]
_RULES = [(re.compile(rx, re.I), terms) for rx, terms in _TABLE]


def legal_terms(text: str) -> str:
    """Statute words suggested by everyday words in text ('' if none), without repeats."""
    found: list[str] = []
    for rx, terms in _RULES:
        if rx.search(text) and terms not in found:
            found.append(terms)
    return " ".join(found)
