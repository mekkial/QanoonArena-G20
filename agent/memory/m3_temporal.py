"""M3: Temporal graph memory — group G20. The rules are written down in MEMORY.md.

Per conversation we keep a small NetworkX graph:

    (matter) --occurred_on-------> (date:2025-03-03)
    (matter) --involves----------> (party:neighbour)
    (matter) --concerns_section--> (sec:PPC-489F) --amended_by--> (amd:PPC-489F:0) year=2002
    (matter) --concerns_case-----> (case:SHC-139220)
    (matter) --stated------------> (fact:1:1) "Someone took my phone ..." (score, primary)

Only what the USER says is written. The bot's answer, the retrieved documents and the
raw model output are never written. A correction retires the old edge (active=False)
instead of deleting it, so the trace shows what changed. No model calls: extraction is
rule-based (m3_extract.py), law versions come from corpus metadata (m3_law.py).
"""
from __future__ import annotations

import os

import networkx as nx

from .base import Memory, MemoryRead
from .m3_extract import (ACT_NAMES, find_acts, find_dates, find_parties, find_sections, hint_words,
                         importance, is_correction, is_filler, is_negated, sentence_at, split_sentences,
                         truncate_words)
from .m3_law import amendments, case_label, find_cases, get_corpus, in_force_on, section_label
from .m3_synonyms import legal_terms


class TemporalGraphMemory(Memory):
    code = "M3"
    backend = None   # set by the agent; M3 does not call the model
    seed = 13

    def __init__(self):
        self.graphs: dict[str, nx.MultiDiGraph] = {}
        self.synonyms = os.environ.get("QA_M3_SYNONYMS", "1") != "0"
        # Step 5 experiment knobs; the defaults are the submitted M3
        self.budget_cap = int(os.environ.get("QA_M3_BUDGET", "0")) or None
        self.temporal = os.environ.get("QA_M3_TEMPORAL", "1") != "0"

    # ================================================================ graph helpers
    @staticmethod
    def _new_graph() -> nx.MultiDiGraph:
        g = nx.MultiDiGraph(last_act=None, n_facts=0)
        g.add_node("matter", kind="matter")
        return g

    def _graph(self, sid: str) -> nx.MultiDiGraph:
        if self.graphs.get(sid) is None:
            self.graphs[sid] = self._new_graph()
        return self.graphs[sid]

    @staticmethod
    def _edges(g, rel, active=True):
        """[(node, edge_data)] for matter --rel--> node, oldest first."""
        rows = [(v, d) for _, v, d in g.out_edges("matter", data=True)
                if d["rel"] == rel and d["active"] == active]
        return sorted(rows, key=lambda r: r[1]["turn"])

    @staticmethod
    def _link(g, node, rel, turn, written, attrs) -> bool:
        """Add matter --rel--> node, or re-activate it. True if the edge is new."""
        g.add_node(node, **attrs)
        for _, v, d in g.out_edges("matter", data=True):
            if v == node and d["rel"] == rel:
                if not d["active"]:
                    d.update(active=True, turn=turn, replaced_by=None)
                    written.append({"op": "reactivate", "rel": rel, "node": node, "turn": turn})
                return False
        g.add_edge("matter", node, rel=rel, turn=turn, active=True)
        written.append({"op": "add", "rel": rel, "node": node, "turn": turn})
        return True

    @staticmethod
    def _retire(g, node, rel, turn, written, by) -> bool:
        for _, v, d in g.out_edges("matter", data=True):
            if v == node and d["rel"] == rel and d["active"]:
                d.update(active=False, retired_turn=turn, replaced_by=by)
                written.append({"op": "retire", "rel": rel, "node": node, "turn": turn, "replaced_by": by})
                return True
        return False

    def _update(self, g, rel, new, negated, corr, turn, written):
        """The one correction rule, shared by dates, parties and sections.

        new: [(node, attrs)] stated now; negated: nodes the user said 'not ...' about.
          1. every negated node is retired (replaced by the first new node);
          2. in a correction message with a new item but no explicit 'not X', the newest
             active item of the same kind is retired;
          3. new items are linked.
        Returns (added_nodes, retired_nodes).
        """
        by = new[0][0] if new else None
        new_nodes = {n for n, _ in new}
        retired = [n for n in negated if self._retire(g, n, rel, turn, written, by)]
        if corr and new and not negated:
            current = [v for v, _ in self._edges(g, rel) if v not in new_nodes]
            if current and self._retire(g, current[-1], rel, turn, written, by):
                retired.append(current[-1])
        added = [n for n, a in new if self._link(g, n, rel, turn, written, a)]
        return added, retired

    @staticmethod
    def _flag_facts(g, surface, turn):
        """Old fact sentences that mention a corrected value get a visible note."""
        for _, d in g.nodes(data=True):
            if d.get("kind") == "fact" and surface and surface.lower() in d["text"].lower():
                d["note"] = f"(corrected by the user in turn {turn})"

    # ================================================================ write
    def reset(self, session_id):
        self.graphs[session_id] = self._new_graph()

    def write(self, session_id, turn, user_msg, answer, state):
        # `answer` and `state` are ignored on purpose: we never store the bot's output or retrieved docs.
        g = self._graph(session_id)
        written: list[dict] = []
        corr = is_correction(user_msg)
        corpus = get_corpus()

        # ---- dates (a date without a year takes the year of the newest stored date)
        known = self._edges(g, "occurred_on")
        default_year = int(g.nodes[known[-1][0]]["iso"][:4]) if known else None
        dates = find_dates(user_msg, default_year)
        new = [(f"date:{d.iso}", dict(kind="date", iso=d.iso, precision=d.precision, text=d.text,
                                       context=truncate_words(sentence_at(user_msg, d.start, d.end), 18)))
               for d in dates if not is_negated(user_msg, d.start)]
        neg = [f"date:{d.iso}" for d in dates if is_negated(user_msg, d.start)]
        _, retired = self._update(g, "occurred_on", new, neg, corr, turn, written)
        for n in retired:
            self._flag_facts(g, g.nodes[n].get("text"), turn)

        # ---- sections (only ids that exist in the corpus)
        sec_new, sec_neg = [], []
        for s in find_sections(user_msg, g.graph["last_act"]):
            if not corpus.exists(s.doc_id):
                continue
            node = f"sec:{s.doc_id}"
            if s.negated:
                sec_neg.append(node)
            else:
                sec_new.append((node, dict(kind="section", doc_id=s.doc_id, label=section_label(s.doc_id))))
        added, retired = self._update(g, "concerns_section", sec_new, sec_neg, corr, turn, written)
        for node in added:
            doc_id = g.nodes[node]["doc_id"]
            for i, a in enumerate(amendments(doc_id)):
                an = f"amd:{doc_id}:{i}"
                g.add_node(an, kind="amendment", year=a.year, effective=a.effective, note=a.note)
                g.add_edge(node, an, rel="amended_by")
            written.append({"op": "law_versions", "node": node, "n_amendments": len(amendments(doc_id))})
        for n in retired:
            self._flag_facts(g, "section " + g.nodes[n]["doc_id"].split("-", 1)[1], turn)
        acts = find_acts(user_msg)
        if acts:
            g.graph["last_act"] = acts[-1]

        # ---- judgments the user names
        cases = [(f"case:{c}", dict(kind="case", doc_id=c, label=case_label(c))) for c in find_cases(user_msg)]
        self._update(g, "concerns_case", cases, [], False, turn, written)

        # ---- parties
        ps = find_parties(user_msg)
        _, retired = self._update(g, "involves", [(f"party:{r}", dict(kind="party", role=r)) for r, n in ps if not n],
                                  [f"party:{r}" for r, n in ps if n], corr, turn, written)
        for n in retired:
            self._flag_facts(g, g.nodes[n]["role"], turn)

        # ---- fact sentences: statements with importance >= 1, plus the opening statement.
        # The user's first real statement is "the matter" and is kept whatever words it uses.
        for sent in split_sentences(user_msg):
            score = importance(sent)
            if not is_filler(sent) and legal_terms(sent):
                score += 1                      # everyday wording of a legal matter
            primary = g.graph["n_facts"] == 0
            if sent.rstrip().endswith("?") or is_filler(sent):
                continue
            if score < 1 and not (primary and len(sent.split()) >= 4):
                continue
            g.graph["n_facts"] += 1
            node = f"fact:{turn}:{g.graph['n_facts']}"
            g.add_node(node, kind="fact", text=truncate_words(sent, 45), score=score, turn=turn,
                       primary=primary, note="")
            g.add_edge("matter", node, rel="stated", turn=turn, active=True)
            written.append({"op": "add", "rel": "stated", "node": node, "turn": turn, "score": score,
                            "primary": primary, "text": g.nodes[node]["text"]})
        return written

    # ================================================================ read
    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        g = self.graphs.get(session_id)
        if g is None or g.number_of_edges() == 0:
            return MemoryRead()
        budget = min(budget_tokens, self.budget_cap) if self.budget_cap else budget_tokens
        cands: list[tuple[float, int, str, dict]] = []      # (priority, display order, line, trace item)

        def add(priority, line, **item):
            cands.append((priority, len(cands), line, item))

        for node, e in self._edges(g, "stated"):
            d = g.nodes[node]
            pri = 100 if d["primary"] else 40 + 5 * d["score"] + e["turn"] / 100
            add(pri, f"FACT [turn {d['turn']}]: {d['text']} {d['note']}".rstrip(), kind="fact", node=node)

        dates = self._edges(g, "occurred_on")
        for node, e in dates:
            d = g.nodes[node]
            add(94, f"DATE [turn {e['turn']}]: {d['iso']} ({d['precision']}) - \"{d['context']}\"",
                kind="date", iso=d["iso"])
        for node, e in self._edges(g, "occurred_on", active=False):
            new = (e.get("replaced_by") or "").removeprefix("date:") or "the newer date"
            add(88, f"CORRECTED [turn {e['retired_turn']}]: the earlier date {g.nodes[node]['iso']} is wrong; use {new}.",
                kind="corrected", node=node)

        roles = [g.nodes[n]["role"] for n, _ in self._edges(g, "involves")]
        if roles:
            add(60, "PARTIES: " + ", ".join(roles), kind="parties", roles=roles)
        for node, e in self._edges(g, "involves", active=False):
            add(87, f"CORRECTED [turn {e['retired_turn']}]: the other party is not the {g.nodes[node]['role']}.",
                kind="corrected", node=node)

        for node, e in self._edges(g, "concerns_section"):
            doc_id = g.nodes[node]["doc_id"]
            add(98, f"SECTION [turn {e['turn']}]: {doc_id} = {g.nodes[node]['label']}", kind="section", doc_id=doc_id)
            if self.temporal:
                self._law_lines(g, node, doc_id, dates, add)
        for node, e in self._edges(g, "concerns_section", active=False):
            add(86, f"CORRECTED [turn {e['retired_turn']}]: the user no longer refers to {g.nodes[node]['doc_id']}.",
                kind="corrected", node=node)

        for node, e in self._edges(g, "concerns_case"):
            add(92, f"CASE [turn {e['turn']}]: {g.nodes[node]['doc_id']} = {g.nodes[node]['label']}",
                kind="case", doc_id=g.nodes[node]["doc_id"])

        kept, used = set(), 0
        for pri, order, line, _ in sorted(cands, key=lambda c: (-c[0], c[1])):
            t = count_tokens(line) + 1
            if used + t <= budget:
                kept.add(order)
                used += t
        lines = [c for c in cands if c[1] in kept]
        return MemoryRead(
            text="\n".join(c[2] for c in lines),
            doc_ids=sorted({c[3]["doc_id"] for c in lines if c[3].get("kind") in ("section", "case")}),
            items=[dict(c[3], priority=round(c[0], 2), kept=c[1] in kept) for c in cands],
            retrieval_hint=self._hint(g),
        )

    def _law_lines(self, g, sec_node, doc_id, dates, add):
        amends = [g.nodes[v] for _, v, d in g.out_edges(sec_node, data=True) if d["rel"] == "amended_by"]
        if not amends:
            add(96, f"LAW VERSION of {doc_id}: no amendment notes in the documents.", kind="law", doc_id=doc_id)
            return
        newest = max((a["year"] for a in amends if a["year"]), default=None)
        add(96, f"LAW VERSION of {doc_id}: {len(amends)} amendment note(s); most recent amendment year: {newest}.",
            kind="law", doc_id=doc_id, latest_year=newest)
        for node, _ in dates:
            iso = g.nodes[node]["iso"]
            status = {"yes": [], "no": [], "unclear": []}
            for a in amends:
                status[in_force_on(a["year"], a["effective"], iso)].append(str(a["year"]))
            line = (f"AS OF {iso}: amendments already in force: {', '.join(status['yes']) or 'none'}; "
                    f"not yet in force: {', '.join(status['no']) or 'none'}")
            if status["unclear"]:
                line += f"; unclear (same year): {', '.join(status['unclear'])}"
            add(90, line, kind="as_of", doc_id=doc_id, iso=iso)
        for a in sorted(amends, key=lambda a: -(a["year"] or 0))[:4]:
            wef = f", in force from {a['effective']}" if a["effective"] else ""
            add(70 + (a["year"] or 0) / 10000, f"AMENDMENT of {doc_id} [{a['year']}{wef}]: {truncate_words(a['note'], 30)}",
                kind="amendment", doc_id=doc_id, year=a["year"])

    def _hint(self, g) -> str:
        """Words added to the BM25 query: '<Act> section <N> <title>' for each section, case titles,
        statute words for the user's everyday words, and the key words of the first fact (the matter the user described)."""
        parts = []
        for node, _ in self._edges(g, "concerns_section"):
            doc_id = g.nodes[node]["doc_id"]
            act, sec = doc_id.split("-", 1)
            doc = get_corpus().get(doc_id)
            parts.append(f"{ACT_NAMES.get(act, act)} section {sec} {doc.title if doc else ''}")
        for node, _ in self._edges(g, "concerns_case"):
            parts.append(g.nodes[node]["label"])
        facts = [g.nodes[n] for n, _ in self._edges(g, "stated")]
        if self.synonyms:
            terms = legal_terms(" ".join(f["text"] for f in facts))
            if terms:
                parts.append(terms)
        primary = [f["text"] for f in facts if f["primary"]]
        if primary:
            parts.append(hint_words(primary[0], 20))
        return truncate_words(" ".join(parts), 60) if parts else ""
