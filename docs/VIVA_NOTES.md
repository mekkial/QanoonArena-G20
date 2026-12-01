# Viva notes — Group G20 (M3 + A1)

Each member is questioned **separately**, and the marks are multiplied by the viva score. Read this, then
open each file named here and follow the code yourself. Run `pytest agent/tests -q` and
`python -m agent.m3_demo` locally (no GPU needed) to see the memory work.

---

## 1. The whole bot in one picture (`agent/graph.py`, fixed by the harness)

```
user message ─► memory_read ─► retrieve ─► generate ─► cite_check ─► memory_write
                 (M3 read)      (BM25 top 5)  (Qwen3-4B)  (our policy)   (M3 write)
```
- **memory_read** calls `memory.read()` → memory text (into the prompt, max 768 tokens), `doc_ids`
  (count as "seen"), and a `retrieval_hint` (extra words added to the search query).
- **retrieve**: fixed BM25 over the law documents, top 5; +5 boost when the query says "section N".
- **generate**: fixed system prompt + DOCUMENTS + MEMORY + QUESTION, max 3,072 tokens; JSON answer.
- **cite_check**: our citation policy (section 4).
- **memory_write** calls `memory.write()` with the user message.
- Each node writes one **trace span**; `harness/tracing.py` saves them to `traces/`.

Q: *How do you switch memory off?* `--memory M0`. `agent/memory/__init__.py: get_memory()` returns the
M0 window memory; nothing else changes (tested in `agent/tests/test_m3_agent.py`).

## 2. M3 memory (`agent/memory/m3_temporal.py`)

**What it stores:** one NetworkX `MultiDiGraph` per conversation. Centre node `matter`; edges:
`stated` → fact sentence, `occurred_on` → date, `involves` → party role, `concerns_section` → section
(e.g. PPC-489F) → `amended_by` → amendment note, `concerns_case` → judgment. Every edge has `turn` and `active`.

**Write (`write()`):** reads **only the user's message**; the `answer` and `state` arguments are ignored
on purpose. Order: dates → sections (only ids in the corpus; "the same Act" uses the last Act named) →
cases → parties → fact sentences (importance ≥ 1; the first real statement is always kept as `primary`).
For a new section, its amendment notes come from corpus metadata (`m3_law.amendments`).

**Corrections (`_update()`):** one rule for dates, parties and sections:
1. "not X" → X is retired (`active=False`, `retired_turn`, `replaced_by`);
2. a correction word ("sorry", "I meant", "actually") + a new value, without "not X" → the newest item of
   that kind is retired;
3. new items are linked. Old fact sentences get "(corrected by the user in turn N)".
Q: *Why retire and not delete?* So the trace shows the history, and a corrected value can come back.

**Read (`read()`):** each item becomes a line with a priority (first fact 100, SECTION 98, LAW VERSION 96,
DATE 94, CASE 92, AS OF 90, CORRECTED 86–88, AMENDMENT 70, PARTIES 60, other facts 40–75). Lines are
taken highest priority first until the token budget is full, then printed in a fixed order.
Q: *What is dropped first?* Low-priority lines: minor facts, amendment note text, the party list.

**Retrieval hint (`_hint()`):** "Pakistan Penal Code, 1860 section 489F <title>" for each section (this
triggers BM25's section boost), case titles, statute words from `m3_synonyms.py`, and 20 key words of the
first fact. Q: *Why?* T3 asks "which section applies?" turns later; without the hint, the search only
sees that question.

**Switches (Step 5):** `QA_M3_BUDGET=256` caps the memory size (our experiment, group G20EXP);
`QA_M3_TEMPORAL=0` removes law-version lines; `QA_M3_SYNONYMS=0` removes the word table.

## 3. Helpers

- `m3_extract.py`: regexes for dates (8 formats; day-first like Pakistan; a year-less date takes the
  newest stored year), sections ("489-F" → 489F; Cr.P.C. and other laws skipped), parties, negation
  ("not …" in the 14 characters before), correction words, sentence splitting (keeps "v." together),
  `importance()` scoring, filler detection.
- `m3_law.py`: `note_year()` = the latest year in an amendment note ("of 02" → 2002);
  `parse_effective()` = the "w.e.f." date; `in_force_on()` → yes/no/unclear (same year = unclear);
  `find_cases()` matches a judgment by first-party name or case number.
- `m3_synonyms.py`: everyday words → statute words ("took my phone" → theft), used **only** in the search
  query, never in the prompt. Raised "right section in the top 5" from 8 to 21 of 24 scenarios we wrote
  ourselves (optimistic, because we wrote them).

## 4. Citation checker (`agent/cite_check.py`)

`allowed_ids` = retrieved doc ids + memory doc ids. For each cited id not in it: **flag**; remove it from
the citations (**dropped**); if the answer cited something and **none** of it was seen → replace the answer
with "I am not sure…" (**blocked**), keeping the original in the trace. Section numbers written in the
text but not seen are only flagged. `QA_CITE_POLICY=flag` reports only.
Q: *Why block?* A citation the bot never saw is unsupported (a hallucination risk for a lay user). This is
**not** because scoring directly penalises ungrounded citations — checked in `harness/metrics.py`:
`score` is only `accuracy + citation_f1 (vs gold) + abstain_f1 + memory_recall + efficiency`;
`ungrounded_cites` is recorded in the results CSV as a diagnostic only, with no weight of its own. Blocking
still lowers the score indirectly: a dropped/blocked citation can no longer match a gold citation, which
hurts `citation_f1` and `accuracy`, and a wrongful block can also cost `abstain_f1` (see the E7 rows in
`ERRORS.csv`). The real reason to block is the safety argument above, not a scoring optimisation.

## 5. Training A1 (`notebooks/g20_step3_colab.ipynb`)

- QLoRA: base model loaded in 4-bit NF4; only small LoRA matrices (r=16, alpha=32, dropout 0.05) on the
  attention and MLP projections are trained. 2 epochs, lr 2e-4 cosine, batch 1 × gradient accumulation 8.
- Data: `harness.build_sft_data` → 1,851 examples in the bot's exact prompt format; loss on the answer
  only (`completion_only_loss`). `harness.leakage_check` found no overlap with evaluation questions.
- Q: *Why cast LoRA weights to float32?* T4 has no bfloat16; with fp16 training the gradient scaler
  crashed on bf16 LoRA weights. float32 adapters are standard QLoRA; no setting changed.
- Limitations: 215 examples longer than 2,048 tokens were truncated; training prompts use M0's memory
  format, so the model never saw M3 memory lines during training.

## 6. Monitoring and evaluation (Step 4–5)

- Automatic test: `.github/workflows/regression.yml` runs the 30 smoke conversations (mock backend) on
  every push and fails if the score drops more than 2 points below `results/accepted_smoke.json`.
- `agent/monitor/dashboard.py`: four versions side by side (score, accuracy, citation F1, tokens, latency,
  ungrounded rate; mean ± SD over seeds; checker actions from traces). Scores are recomputed from the
  CSVs with the M0+A0 token baseline, like `harness.summarize`.
- `agent/monitor/error_candidates.py`: failed turns with a *suggested* E1–E8 code; a person checks each
  with `agent/monitor/show_turn.py` before it goes into ERRORS.csv.
- `harness.summarize`: mean of 3 seeds, 95% bootstrap CIs over conversations; memory effect, training
  effect, interaction = both − memory only − training only + baseline.
- `notebooks/g20_eval_colab.ipynb`: runs one job (version × seeds) at the frozen tag `runs-v1`, saves each
  seed to Drive. Q: *Why a frozen tag?* The instructor re-runs 10% of our answers from our code; they
  must match.

## 7. Open-leaderboard version (`agent/open_tricks.py`, bonus only)

Only with `QA_OPEN=1`, group G20OPEN. (1) A question about "section N of <law>" where the law is not one
of our 7 Acts, or the section doesn't exist → "I am not sure", without calling the model. (2) "Has this
section been amended?" with a section in M3 memory → answered from the official amendment notes (latest
year). Checked on practice and training questions only: 207/207 should-refuse questions caught, 0 false
alarms, 20/20 practice T4 correct. Not used in the four main versions.

## 8. Questions to be ready for

1. Walk through what happens on turn 4 of `MEMORY.md` Example 2 (the correction).
2. Why does M0 fail T3/T4 but M3 doesn't? (M0 keeps only the last 2 turns.)
3. What is never written to memory, and why? (Bot answers and retrieved docs → no self-reinforcing errors.)
4. How is the amendment year chosen, and how did you check it? (Latest year in the note; 20/20 practice T4.)
5. Example 3 in `MEMORY.md`: why does M3 fail there? (Relative date "yesterday"; section described in words.)
6. What does the interaction term mean, and what was ours? (From `harness.summarize`.)
7. What did *you* run or write? (Your contribution line in the paper.)
