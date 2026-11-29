# MEMORY.md — Group G20, memory type M3 (timeline memory)

Code: `agent/memory/m3_temporal.py` (graph, write, read), `m3_extract.py` (text rules),
`m3_law.py` (amendment notes, case lookup). Switch off with `--memory M0`; nothing else changes.

## 1. What our memory stores

One NetworkX `MultiDiGraph` per conversation, held in process memory and cleared by `reset()`.

| Edge | Target node (attributes) |
| --- | --- |
| `matter --stated-->` | fact sentence (text, importance score, turn, primary) |
| `matter --occurred_on-->` | date (ISO date, precision day/month/year, sentence it came from) |
| `matter --involves-->` | party role (neighbour, cousin, supplier, ...) |
| `matter --concerns_section-->` | statute section (id, Act and title) |
| `matter --concerns_case-->` | Sindh High Court judgment (id, title, date) |
| `section --amended_by-->` | amendment note (note text, year, "with effect from" date) |

Every `matter` edge also carries the turn it was added and an `active` flag.
Extraction is rule-based with no model calls, so it is the same for all seeds and adds no tokens.

## 2. Write policy

| Question | Our rule |
| --- | --- |
| What is written to memory? | Only things taken from the **user's message**: dates, section numbers that exist in the corpus (including "the same Act"), judgments named with "v." or a case number, party roles, and statement sentences. For each section the user names, its amendment notes are added from corpus metadata. |
| When is it written? | After every turn, in the `memory_write` node. A turn with nothing useful writes nothing. |
| What is never written? | The bot's answer, retrieved documents, search results, raw model output, citation flags, questions, greetings and answer-style requests ("keep it short"). |
| How is a new item scored before it is kept? | Importance points: date 2, section or case reference 2, party 1, amount of money 1, legal word 1, everyday wording of a legal matter 1. A sentence needs at least 1 point, except the user's first real statement, which is always kept as "the matter". |
| What happens when the user corrects an earlier fact? | "not X" retires X. A correction phrase ("sorry", "I meant", "actually") with a new value, but no "not X", retires the newest item of that kind. Retired edges are kept (`active=False`, `retired_turn`, `replaced_by`), a `CORRECTED` line is shown, and old sentences are marked "(corrected by the user in turn N)". |

**Amendment rules.** An amendment's year is the latest year written in its note (two-digit years such
as "of 02" are expanded). This matches the gold year in all 20 practice T4 questions. For each stored
date we state which amendments were already in force: the "w.e.f." date is used when the note has one;
otherwise years are compared, and the same year is reported as "unclear".

## 3. Read policy

| Question | Our rule |
| --- | --- |
| What is read back? | All active facts, dates, parties, sections, cases, their law versions, and correction notices. |
| How is it ordered or ranked? | Each line has a priority: first fact 100, section 98, law version 96, date 94, case 92, "as of" check 90, corrections 86–88, amendment note text 70 (4 newest at most), parties 60, other facts about 40–75. |
| What is dropped first when it does not fit `memory_budget_tokens` (768)? | Lines are taken in priority order until the budget is full, so minor facts, party list and amendment note text go first. |
| What do we add to `retrieval_hint`, and why? | "Act, section N, title" for each section (this triggers the retriever's section-number boost), case titles, statute words for everyday words (took/stole to "theft", scammed to "cheating"; table in `m3_synonyms.py`), and up to 20 key words of the first fact, so a later "which section applies?" still searches for the original problem. |

Section and case ids shown in memory are returned in `doc_ids`, so citing them counts as grounded.

## 4. State versus memory

Retrieved documents, the prompt, the raw model output and citation flags stay in LangGraph state and
in traces only. Memory holds what the user said plus amendment metadata for sections they named, so a
wrong answer from the bot can never turn into a remembered "fact".

**Experiment knobs (Step 5, off by default):** `QA_M3_BUDGET=<tokens>` caps memory size;
`QA_M3_TEMPORAL=0` removes the law-version lines; `QA_M3_SYNONYMS=0` removes the everyday-word table.

On 24 everyday-language scenarios (`python -m agent.eval.retrieval_eval`) the table raised "right section in
the top 5" from 8 to 21; practice T3 stayed at 18 of 20. We wrote the scenarios and the table ourselves, so
this figure is likely optimistic.

## 5. Three example conversations

Produced by `python -m agent.m3_demo --backend hf` on a Colab T4 (job `DEMO` in
`notebooks/g20_eval_colab.ipynb`): version M3+A0, i.e. our memory with the base Qwen3-4B model and no adapter.
Memory contents and final answers are copied unchanged from that run's output
(`report/m3_demo_output.txt`; trace `traces/M3DEMO_20261129-104231.jsonl`).

### Example 1: memory working normally

1. "My supplier gave me a cheque for Rs. 300,000 that bounced; I am reading section 489F of the Pakistan Penal Code, 1860."
2. "The cheque was dishonoured on 10 May 2001."
3. "He has stopped answering my calls."
4. "Was the section I mentioned already in the Code when my cheque bounced, and which law added it?"

Memory read at turn 4:

```
FACT [turn 1]: My supplier gave me a cheque for Rs. 300,000 that bounced; I am reading section 489F of the Pakistan Penal Code, 1860.
FACT [turn 2]: The cheque was dishonoured on 10 May 2001.
DATE [turn 2]: 2001-05-10 (day) - "The cheque was dishonoured on 10 May 2001."
PARTIES: supplier
SECTION [turn 1]: PPC-489F = Pakistan Penal Code, 1860, section 489F: Dishonestly issuing a cheque
LAW VERSION of PPC-489F: 1 amendment note(s); most recent amendment year: 2002.
AS OF 2001-05-10: amendments already in force: none; not yet in force: 2002
AMENDMENT of PPC-489F [2002]: Ins. by Ord. 85 of 2002, s.2.
```

PPC-489F is the first retrieved document. Turn 3 adds nothing to memory.

Final answer (sources: PPC-489F):

> Yes, Section 489F was already in force when the cheque bounced on 10 May 2001, as the amendment by Ordinance 85 of 2002 was not in force at that time. The section was added by Ordinance 85 of 2002, Section 2, which came into force after 2001.

The memory did its job: the section, the date and the line `AS OF 2001-05-10: ... not yet in force: 2002`
were all in the prompt, PPC-489F was retrieved first and cited. **The model still reasoned wrongly**: the
note "Ins. by Ord. 85 of 2002" means the section was *inserted* in 2002, so it was **not** in the Code on
10 May 2001. The answer names the right law (Ordinance 85 of 2002) but contradicts itself on the main
question. This is an E2 error (wrong version of the law) made by the model, not by the memory; a clearer
memory line ("PPC-489F did not exist before 2002") might help.

### Example 2: the user corrects an earlier fact

1. "Someone took my mobile phone from my shop on 3 March 2025."
2. "I know who did it. It was my neighbour."
3. "Sorry, it was 5 March, not 3 March. And it was my cousin, not my neighbour."
4. "Based on what I told you, which section of the Pakistan Penal Code, 1860 covers this?"

After turn 2:

```
FACT [turn 1]: Someone took my mobile phone from my shop on 3 March 2025.
FACT [turn 2]: It was my neighbour.
DATE [turn 1]: 2025-03-03 (day) - "Someone took my mobile phone from my shop on 3 March 2025."
PARTIES: neighbour
```

After turn 3:

```
FACT [turn 1]: Someone took my mobile phone from my shop on 3 March 2025. (corrected by the user in turn 3)
FACT [turn 2]: It was my neighbour. (corrected by the user in turn 3)
FACT [turn 3]: Sorry, it was 5 March, not 3 March.
FACT [turn 3]: And it was my cousin, not my neighbour.
DATE [turn 3]: 2025-03-05 (day) - "Sorry, it was 5 March, not 3 March."
CORRECTED [turn 3]: the earlier date 2025-03-03 is wrong; use 2025-03-05.
PARTIES: cousin
CORRECTED [turn 3]: the other party is not the neighbour.
```

The correction works. The everyday-word table adds "theft" to the search ("took ... from my shop"), so
section 378 (theft) is retrieved for turn 4, although not as the first result and without section 379
(its punishment).

Final answer (sources: PPC-378):

> The facts provided involve a cousin taking a mobile phone from the complainant's shop on 5 March 2025. This situation involves the unlawful taking of property from another person's possession. However, the documents provided do not contain any provision of the Pakistan Penal Code, 1860 that specifically addresses the taking of a mobile phone from a shop or the act of taking property without consent in such a context. The only relevant provision mentioned is Section 378 (Theft), which deals with dishonestly removing property from another person's possession. Since the mobile phone was taken from a shop, it may fall under the definition of theft under Section 378 of the PPC, 1860, if the act was done dishonestly and without consent. However, none of the documents explicitly discuss the taking of a mobile phone from a shop or the specific facts of the case. Therefore, based solely on the provided documents, the correct section cannot be definitively determined.

The correction reached the answer: it uses the **corrected** date (5 March 2025) and the **corrected**
party (cousin), and never mentions 3 March or the neighbour. Retrieval for turn 4 was SHC-138377, PPC-378,
SHC-122208, SHC-127603, PPC-381A; the answer cites PPC-378 (theft) correctly but hedges, because section
379 (punishment for theft) was not retrieved.

### Example 3: a case where our memory still fails, and why

1. "Yesterday my landlord locked me out of the flat I rent."
2. "It is about the part of the property law on a tenant who stays on after the lease ends."
3. "Which section applies and has it been amended?"

Memory read at turn 3:

```
FACT [turn 1]: Yesterday my landlord locked me out of the flat I rent.
FACT [turn 2]: It is about the part of the property law on a tenant who stays on after the lease ends.
PARTIES: landlord, tenant
```

Three limits show here. "Yesterday" is a relative date, so no date is stored. The section is described
in words, not by number, so there is no section node and no amendment history. The table knows
"stayed on" but not "stays on", and the other search words come only from the first statement, so
section 116 of the Transfer of Property Act is not retrieved.

Final answer (sources: CPC-128):

> The section that applies is Section 128 of the Code of Civil Procedure, 1908, which deals with suits for the recovery of immoveable property, including cases where a tenant remains after the lease has expired or failed to pay rent. This section has not been amended in the provided documents to alter its applicability or scope. The relevant provision is cited under [CPC-128].

**Wrong, as expected.** Retrieval returned SHC-144051, SRA-8, CPC-128, CPC-4, CPC-16, not section 116 of
the Transfer of Property Act (holding over). The everyday-word table turned "locked me out" into "recovery
of specific immoveable property", which pulled in SRA-8 and CPC-128 instead. With no section node there is
no amendment history, so the "has it been amended?" part is answered without any amendment note. The
model also describes CPC-128 with words that are not in that section (E5).
