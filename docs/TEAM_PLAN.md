# G20 QanoonArena: plan for everything after Steps 1–4 (Ahmed, Zarpash, mekkial)

## Context

Group G20 (memory **M3**, training **A1**). mekkial built Steps 1–3 and the Step 4 tools. Code is in the
private repo **github.com/mekkial/QanoonArena**; Ahmed (`ahmedsiddiqui90`) and Zarpash (`ZarpashNasim`)
are collaborators. Still to do: the real-model runs (Step 5), the competition on the secret test, the
open-leaderboard bonus, the Step 4 items that need real runs (ERRORS.csv, dashboard screenshot, trace
export), the paper (Step 6), submission and the viva.

**Deadline: 30 Nov 2026, 11:59 PM.** Internal target: everything submitted by **30 Nov, 10:00 PM**.
The secret test is **not released yet**; it stays open for 48 hours once released.

## Work already done by mekkial (Steps 1–4, all in the repo's git history)

| Step | What mekkial did | Where to see it |
|---|---|---|
| Setup | Set up the private GitHub repo, added you both, set the Actions variables (QA_GROUP=G20, QA_MEMORY=M3), and got the automatic GitHub check passing | github.com/mekkial/QanoonArena, Actions tab |
| **1. Test questions (10 marks)** | Wrote our 10 test conversations (2 of each type T1–T5), which pass the checker. Reviewed all of G37's questions (all accepted except one marked "fix", with a suggested correction) | `contrib/G20.jsonl`, `review/G20_review.csv` |
| **2. Memory (13 marks)** | Built the full M3 timeline memory: a graph of facts, dates, parties, sections and cases for each conversation; corrections retire old facts; law-version (amendment) history from the corpus; a fixed token budget; an everyday-word → legal-term table that raised "right section in the top 5" from 8 to 21 of 24 test scenarios; switches for the Step 5 experiment. Wrote `MEMORY.md` with the rules and 3 example conversations | `agent/memory/m3_*.py`, `MEMORY.md`, `agent/m3_demo.py`, `agent/eval/` |
| Tests | 47 automated tests (extractors, law versions, memory, corrections, agent wiring, citation checker, monitor), all passing | `agent/tests/` |
| **3. Training (12 marks)** | Built and debugged the Colab training notebook: private-repo download with a token, leakage check (1,851 examples, no overlap), fixed the T4 crash (float32 LoRA weights), Drive checkpoints every 50 steps, and saving the adapter plus all `MODEL_CARD.md` facts to Drive. Ran the QLoRA training (~3 h 20 min on a T4, loss 0.68 → ~0.19, then a disconnect). Writing `MODEL_CARD.md` | `notebooks/g20_step3_colab.ipynb`, Drive |
| **4. Monitoring (20 marks), tools** | Citation checker policy (drop ungrounded citations, block answers whose citations were all unseen); automatic 30-conversation regression test with an accepted reference score (and checked that it fails on a drop); four-version dashboard; mistake-labelling helper that suggests E1–E8 codes | `agent/cite_check.py`, `results/accepted_smoke.json`, `agent/monitor/` |

### Work division (estimate, by the marks each person's work produces)

| Part (marks) | mekkial | Ahmed | Zarpash |
|---|---|---|---|
| Step 1 questions + review (10) | 10 | – | – |
| Step 2 memory (13) | 13 | – | – |
| Step 3 training (12) | 12 | – | – |
| Step 4 citation checker (3) + automatic test (4) + dashboard tool (3) | 9 | 1 (screenshot) | – |
| Step 4 complete traces (6) | 0.5 (1 job) | 3 (4 jobs + export) | 2.5 (4 jobs) |
| Step 4 labelled mistakes (4) | – | 2 | 2 |
| Step 5 runs (8) + comparison with error bars (6) | 1 (1 job) | 7 (2 jobs + summary) | 6 (1 job + comparison text) |
| Step 5 memory experiment (6) | – | – | 6 |
| Competition test runs (10) | – | 5 (2 jobs) | 5 (2 jobs) |
| Step 6 paper (15) | – | 4.5 (tables, number check) | 10.5 (lead writer) |
| **Total of 100** | **≈ 47%** | **≈ 24%** | **≈ 29%** |

Of the **remaining** work: Ahmed ≈ 48%, Zarpash ≈ 48%, mekkial ≈ 4%. mekkial runs only one job, because the ~5 hours of GPU for training (including the run lost to a disconnect) came from their account. Ahmed also integrates and submits, and Zarpash or Ahmed runs the bonus version; neither shows up in marks. The numbers are estimates and can be adjusted.

What's left for mekkial: share the adapter (done), finish `MODEL_CARD.md`/`MEMORY.md`, and add the instructor to the repo. mekkial's free Colab GPU quota ran out after the 3.4 GPU-hours of training, so D1 and the DEMO job moved to Ahmed and Zarpash.

**Decisions already taken (from mekkial):**
- Ahmed and Zarpash do the remaining work, including ERRORS.csv, the dashboard screenshot and the trace export.
- mekkial: shares the adapter, runs 1 evaluation job on Colab (D1), and adds the instructor to the repo. Nothing else.
- **Ahmed** is the integrator and submits on Google Classroom. **Zarpash** leads the paper.
- All three use free Colab T4. GPU time is the main risk.
- The open-leaderboard bonus is in the plan, as the lowest priority.
- Full names for the paper: Zarpash collects them.

**Rules that apply to every task** (from the assignment):
- Every submitted answer comes from our code. **Never edit results, predictions or traces by hand.**
- Never use the secret test questions (or other groups' questions) to tune anything. Tune only on dev (practice).
- Never share our test answers with other groups. The law documents and the repo stay private.
- Don't change `harness/`. Only the fixed seeds 13, 42 and 2026 count. Final results use `--backend hf`.
- The instructor re-runs 10% of our answers from our code, so **all runs use the same frozen commit** (tag `runs-v1`).
- The viva tests each member separately, and everyone must understand every line.

---

## Phase P: preparation, done before any runs (28 Nov evening)

Done and pushed; the tag `runs-v1` marks the frozen code every run uses.

| # | What | Files |
|---|---|---|
| P1 | **Evaluation notebook.** Gets the code (cloning or pulling with the member's token) at tag `runs-v1` and prints the commit; mounts Drive; finds the shared folder `G20_shared`; copies the adapter locally and checks its hash; asks for `MEMBER` and `JOB`. Runs the job's seeds as **3 parallel processes** started 90 s apart (or one after another, if the timing test says so). Each process writes a log. When a seed finishes, its `results/`, `traces/` and commit files are copied to `G20_shared/runs/<JOB>/`, so a disconnect loses at most the seed in progress. Has a timing-test cell. | `notebooks/g20_eval_colab.ipynb` |
| P2 | **Dashboard fix.** Recompute scores from the result CSVs with `harness.metrics.aggregate` and the M0+A0 token baseline, as `harness.summarize` does, instead of trusting each run's `.json`. A run made where the M0+A0 file wasn't present records efficiency = 1.0 in its `.json`. With a test. | `agent/monitor/dashboard.py`, `agent/tests/test_monitor.py` |
| P3 | **Turn viewer** for labelling mistakes and for the paper's two traces. `python -m agent.monitor.show_turn --config M3+A1 --seed 13 --session DEV-T4-0061 --turn 4` prints the question, gold, memory read, retrieved ids, raw output, citation-check flags and memory write. | `agent/monitor/show_turn.py` |
| P4 | **Paper tables.** `python -m agent.monitor.paper_tables --group G20` prints LaTeX rows for: ablation (G20 M3+A1 vs G20EXP), cost (latency p50/p95 per version plus training GPU-hours from `train_info.json`), and errors per version (from `ERRORS.csv`). Reuses `harness.metrics.aggregate`. | `agent/monitor/paper_tables.py` |
| P5 | **Open-leaderboard version** (bonus), switched on only by `QA_OPEN=1` and run under group `G20OPEN`; the main versions are untouched. Two rules, each tested on dev only: (a) the question names a section that **doesn't exist** in the corpus and the memory holds no other section → answer "I am not sure" without calling the model. (b) An amendment question about a section held in memory → answer from the official amendment notes (latest year, note text, citing the section) without calling the model. All five trace spans are still written. | `agent/open_tricks.py`, `agent/__init__.py`, `agent/tests/test_open_tricks.py` |
| P6 | **DEVIATIONS.md**: fixed controls unchanged ("None"). Notes: LoRA weights kept in float32 for fp16 training on T4 (no setting changed); 215 of 1,851 training examples are longer than 2,048 tokens and were cut by the fixed max_seq_len; G20EXP and G20OPEN are separate experiment groups; the `QA_M3_BUDGET` and `QA_OPEN` switches. | `DEVIATIONS.md` |
| P7 | **Paper skeleton**: copy the template to `report/section.tex`, set G20 / M3 / A1, and draft the three Method subsections from `MEMORY.md` and the code. Numbers, analysis, traces and names stay as `\todo{}` for Zarpash. | `report/section.tex` |
| P8 | **Viva notes**: one page per module (memory, extractors, law versions, synonyms, citation checker, monitor scripts, training notebook) with likely questions and answers. | `docs/VIVA_NOTES.md` |
| P9 | `.gitignore`: add `secret_test_questions.jsonl` and `G20_shared/`. Run all tests and the mock smoke gate, push, set tag `runs-v1`, and check the GitHub check passes. | `.gitignore` |

---

## Phase 0: setup by each person (29 Nov, first thing, ~20 min)

**mekkial (agreed):**
1. When training finishes, check that Drive `qanoonarena/` has `G20_A1/`, `train_info.json`, `sft_loss.png`, `leakage_output.txt` and `m3_demo_output.txt`.
2. Create a Drive folder **`G20_shared`** and share it with Ahmed and Zarpash as **Editor**. Copy `G20_A1/` and the five files above into it.
3. Make a **view-only "anyone with the link"** link to `G20_shared/G20_A1` for `MODEL_CARD.md`.
4. Finish `MODEL_CARD.md` and `MEMORY.md` (your Step 3). Ahmed adds the practice-set results row later.

**Ahmed and Zarpash, each:**
1. Accept the repo invitation if one is still pending.
2. Make a **classic** GitHub token (github.com/settings/tokens → *Tokens (classic)*): scope `repo`, expiry 7 days. Fine-grained tokens can't reach a repo owned by someone else. Never put it in a notebook or chat; delete it after 30 Nov.
3. In Drive → *Shared with me* → `G20_shared` → right-click → **Organize → Add shortcut → My Drive**, so Colab can see it at `/content/drive/MyDrive/G20_shared`.
4. Locally: `git clone`, `python -m venv .venv`, `pip install -r requirements.txt pytest`, then `pytest agent/tests -q` should all pass. You need this for labelling, the dashboard and the paper. No GPU needed.
5. Read `MEMORY.md`, `agent/cite_check.py` and `docs/VIVA_NOTES.md`.

---

## Phase 1: timing test (Ahmed, 29 Nov morning, ~30 min of GPU)

In `g20_eval_colab.ipynb`, run the **timing cell** on a T4: M3+A1, dev, `--limit 5`, first as one process, then as 3 parallel processes.
Write in the group chat: seconds per turn for each, and whether 3 processes fit in GPU and RAM.

- **Mode A (parallel)**: 3 parallel processes give ≥1.8× the throughput → one **job** = one version × 3 seeds at once.
- **Mode B (sequential)**: otherwise, each seed runs separately and the jobs split into seeds. Follow the priority list below.

Estimate: dev = 241 turns per seed. Use the measured seconds per turn to check the schedule before starting.

---

## Phase 2: runs

### Jobs (each job = one version × seeds 13, 42 and 2026)

| Job | Version | Split | Group | Extra | Runner |
|---|---|---|---|---|---|
| D1 | M0+A0 baseline | dev | G20 | – | **Ahmed** (reassigned: mekkial's Colab GPU quota was used up by training) |
| D2 | M3+A0 | dev | G20 | – | **Ahmed** |
| D3 | M0+A1 | dev | G20 | adapter | **Ahmed** |
| D4 | M3+A1 | dev | G20 | adapter | **Zarpash** |
| DEMO | M3 memory demo for `MEMORY.md` (3 short conversations, ~15 min) | – | – | `JOB="DEMO"` | **Zarpash**, first (send `G20_shared/m3_demo_output.txt` to mekkial) |
| X1 | M3+A1, memory budget 256 (Step 5 experiment) | dev | G20EXP | `QA_M3_BUDGET=256` | **Zarpash** |
| T1 | M0+A0 | test | G20 | secret file | **Zarpash** |
| T2 | M3+A0 | test | G20 | secret file | **Ahmed** |
| T3 | M0+A1 | test | G20 | secret file, adapter | **Zarpash** |
| T4 | M3+A1 | test | G20 | secret file, adapter | **Ahmed** |
| O1 | Open version, check | dev, seed 13 only | G20OPEN | `QA_OPEN=1`, M3+A1 | **Zarpash** (or whoever has GPU left) |
| O2 | Open version, competition | test | G20OPEN | `QA_OPEN=1`, M3+A1 | same as O1; **only if O1 beats D4 on dev** |

- Dev jobs (D1–D4) start on **29 Nov** as soon as the timing test is done. **X1 starts after D4**, so the ablation has its reference.
- Test jobs start as soon as the secret file is out. **Ahmed** downloads it from Classroom and puts it in `G20_shared/secret/secret_test_questions.jsonl`. Nobody reads it for tuning, and it is never committed.
- The notebook command for each job is fixed, for example:
  `python -m harness.evaluate --group G20 --memory M3 --adapter A1 --adapter-path adapters/a1 --split test --questions secret_test_questions.jsonl --seed 42 --quiet`

### Priority if GPU time runs short (Mode B, or quotas used up)
1. Seed 13 of D1–D4 and T1–T4: all four versions exist on both sets.
2. X1 seed 13: the experiment (6 marks).
3. Seeds 42 and 2026 of T1–T4: the competition entry is complete.
4. Seeds 42 and 2026 of D1–D4: the Step 5 error bars.
5. X1 seeds 42 and 2026.
6. O1 → O2 (bonus).

If someone hits their quota, they post it in the chat at once; Ahmed reassigns the job to whoever has GPU left. Anything still missing at 30 Nov, 6 PM is written honestly in DEVIATIONS.md and the paper.

### While a job runs
- Keep the tab open, the laptop plugged in and awake. Click in the notebook every 30–40 min.
- Don't interrupt or re-run a running cell. If the runtime disconnects, re-run the job; finished seeds are already in Drive and are skipped.
- After each job, check `G20_shared/runs/<JOB>/` has a `.csv` (dev only), `.pred.jsonl`, `.json`, the trace `.jsonl` and `commit.txt` for every seed.

---

## Phase 3: integration (Ahmed; dev by 30 Nov noon, test by 6 PM)

1. Download `G20_shared/runs/` and copy every `results/*` file into the repo's `results/` and every `traces/*` file into `traces/`. Copy only; never open and change them.
2. Check: every `commit.txt` shows the `runs-v1` commit. Each version has seeds 13, 42 and 2026 for dev and test, and every `.json` has `"backend": "hf"`.
3. `python -m harness.summarize --group G20 --split dev` → table plus memory, training and interaction effects. Save the output to `report/summary_dev.txt`, and the `--latex` version to `report/table_2x2.tex`.
4. `python -m harness.trace_export --group G20` and `--group G20 --split test`; also `--group G20EXP` and `--group G20OPEN`. Each must print **"OK: traces are complete."**
5. `python -m agent.monitor.dashboard --group G20 --split dev`. Open `report/dashboard_G20_dev.html` in a browser and save a screenshot as `report/dashboard.png`. Test runs have no answers to score locally, so the dashboard uses dev.
6. Add the M0+A0 and M0+A1 practice-set rows to `MODEL_CARD.md` from the summary.
7. Commit `results/` and `report/` (traces stay out of git; they go in through the export) and push. Check the GitHub check passes.

---

## Phase 4: ERRORS.csv, 60 labelled mistakes (Step 4; Zarpash 30 + Ahmed 30; 29–30 Nov as dev results arrive)

1. `python -m agent.monitor.error_candidates --group G20 --split dev` → `ERRORS_candidates.csv`, which lists failed turns with **suggested** codes.
2. Split: **Zarpash** labels M0+A0 and M3+A0 (15 each); **Ahmed** labels M0+A1 and M3+A1 (15 each). Mix the families T1–T5 and the seeds.
3. For each row, open it with `show_turn` and decide **one** code yourself:
   E1 right document not found · E2 wrong amendment or outdated version · E3 forgot an earlier fact · E4 used a wrong fact from memory · E5 cited something that doesn't support the answer or doesn't exist · E6 answered when it should abstain · E7 abstained when it could answer · E8 wrong format.
   The suggestion is only a starting point. Change it whenever the trace says otherwise, and write a short note giving the evidence (for example, "PPC-379 not in retrieve doc_ids").
4. Copy the 60 checked rows into **`ERRORS.csv`** at the repo root, with the template's columns `config,seed,session_id,turn,code,secondary_code,note`. Delete the template's example row.
5. For the paper, pick **one success** (for example, a T4 turn where M3 gets the amendment year and M0 doesn't) and **one failure** from these traces.

---

## Phase 5: paper (Step 6; Zarpash lead, Ahmed tables; draft by 30 Nov 4 PM, final PDF by 9 PM)

File `report/section.tex` (pre-filled by P7). 3 pages plus an appendix. Compile with `pdflatex` or Overleaf, upload `report/` only, and never share the corpus.
1. **Method** (5 marks): check the drafted Memory, Training and Citation-monitor text against the code. Add the adapter link, its hash (from `train_info.json` / run manifest), the training data count (1,851), the leakage-check line, and training time and GPU from `train_info.json`.
2. **Results** (4 marks; numbers must match the results files): main table from `report/table_2x2.tex`; effects line from `summary_dev.txt`; ablation and cost tables from `agent.monitor.paper_tables`. Training GPU-hours include the failed and disconnected attempts; mekkial gives the times.
3. **Analysis** (4 marks): errors-per-version table from ERRORS.csv (all four versions); what the counts and the interaction show; the two annotated traces, turn by turn, quoting memory read/write and citations.
4. **Limitations and ethics** (2 marks): not legal advice. Rule-based extraction misses relative dates ("yesterday") and sections described only in words. Training data uses the M0 prompt format, not M3's. 215 training examples were truncated. The everyday-word table was written by us and its 8→21 result is likely optimistic. Blocking ungrounded answers can hide a right answer. Dev "correct" uses keywords, while the test uses an LLM judge. Deviations: "None" for fixed controls, plus what DEVIATIONS.md lists.
5. **Contributions**: one true line per member. mekkial: Step 1 questions and review, M3 memory, training, the Step 4 tools. Ahmed: runs …, integration, ERRORS half, tables, submission. Zarpash: runs …, ERRORS half, paper. Use the full names Zarpash collects.
6. Before the final PDF, Ahmed re-runs `harness.summarize` and checks every number in the paper against it.

---

## Phase 6: submission (Ahmed, 30 Nov 9:00–10:00 PM)

- [ ] `pytest agent/tests -q` passes; GitHub check green on the last commit; `git diff runs-v1 -- agent/` is empty, or holds only non-run files.
- [ ] `results/` contains, unchanged: G20 four versions × 3 seeds on dev and test, plus G20EXP, plus G20OPEN if run.
- [ ] `submission/G20_traces.jsonl.gz` and `submission/G20_traces_test.jsonl.gz` (plus the EXP and OPEN exports), each passing the export check.
- [ ] Repo root: `MEMORY.md`, `MODEL_CARD.md` (adapter link), `ERRORS.csv` (60 rows), `DEVIATIONS.md`; `contrib/G20.jsonl`; `review/G20_review.csv`.
- [ ] `report/`: `section.tex`, PDF, `dashboard.png`, `table_2x2.tex`.
- [ ] **mekkial (agreed):** add the instructor's GitHub account under repo Settings → Collaborators. Ahmed gets the username from Classroom or email by 30 Nov evening.
- [ ] Google Classroom (Ahmed): repo link, `results/` (zipped), the trace export file(s), the report PDF. Submit the open-leaderboard version only as the separately labelled extra version.
- [ ] Each member fills in the consent form on Classroom (optional; it doesn't affect marks).

---

## Phase 7: viva preparation (each member; after submission)

Marks are multiplied by the viva score, and each member is questioned separately. Everyone reads `docs/VIVA_NOTES.md` and can explain:
- **The graph** (`agent/graph.py`): memory_read → retrieve → generate → cite_check → memory_write.
- **M3** (`agent/memory/m3_temporal.py`, `m3_extract.py`, `m3_law.py`, `m3_synonyms.py`): what is written, how corrections retire edges, how the budget is filled, what the retrieval hint holds.
- **The citation checker policy** (drop / block / flag) and why.
- **Training**: QLoRA, the settings and why the LoRA weights are float32, the leakage check, and the limitation that training data uses the M0 format.
- **Our results**: memory, training and interaction effects; the ablation; the error counts.
- **Their own part**: the commands they ran and the files they wrote.

---

## Timeline at a glance

| When | mekkial | Ahmed | Zarpash |
|---|---|---|---|
| 28 Nov eve | Finish training; Phase 0 Drive sharing | Phase 0 setup | Phase 0 setup |
| 29 Nov AM | (GPU quota used up) | Timing test, then D1, then D2 | DEMO, then D4 |
| 29 Nov PM | Fill MEMORY.md from DEMO output | D3; download secret file when out; labelling | X1; labelling; paper Method |
| 30 Nov AM | – | T2, then T4; integrate dev by noon | T1, then T3; paper Results draft |
| 30 Nov PM | Add instructor to repo | Integrate test by 6 PM; tables; checklist | O1/O2 if GPU left; paper final by 9 PM |
| 30 Nov 10 PM | – | **Submit** | – |

## Verification (how we know each part is done)
- Prep: `pytest agent/tests -q` passes; mock smoke gate passes; the eval notebook's timing cell runs on a T4; tag `runs-v1` exists.
- Runs: every expected `results/G20_*_{dev,test}_s{13,42,2026}.json` exists with `"backend": "hf"` and the same commit.
- Step 4: trace export prints "OK: traces are complete." for every group; `ERRORS.csv` has 60 rows with one code each; `report/dashboard.png` exists.
- Step 5: `harness.summarize` prints all four versions with 3 seeds and the three effects; the G20EXP ablation row exists.
- Step 6: every number in `section.tex` matches `summary_dev.txt` or `paper_tables`; the PDF is at most 3 pages plus the appendix.
