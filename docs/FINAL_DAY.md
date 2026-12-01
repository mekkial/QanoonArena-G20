# G20 final day: 2 Dec 2026 (submission 11:59 PM, our target 9 PM)

Everything required is done (4 versions × 3 seeds on practice and test, memory experiment, 60 mistakes,
Phoenix traces, MODEL_CARD, MEMORY.md, paper draft). Today adds marks where they still move:
**viva** (multiplies everything), **paper back to 3 pages**, a **second memory experiment**, a
**reproducibility check**, and the **bonus** if time allows.

Rules still in force: never edit results or traces by hand; never tune anything on the secret test; every
new run uses tag `runs-v1`; the secret file is never committed or shared.

## Ahmed: office 3090, morning (~2 h GPU, in this order)

In the runner's clone (Python 3.11, transformers 4.57.6, adapter in `adapters/a1`, hash `ade2f70fdb9f`):
```bash
git fetch --tags && git checkout runs-v1
```

**G1 Reproducibility (~10 min).** Re-run 10 practice conversations and compare with the official 3090 runs:
```bash
python -m harness.evaluate --group G20REPRO --memory M0 --adapter A0 --split dev --seed 13 --limit 10 --backend hf
python -m harness.evaluate --group G20REPRO --memory M3 --adapter A0 --split dev --seed 13 --limit 10 --backend hf
git checkout main && git pull       # compare_runs is newer than runs-v1 (analysis only)
python -m agent.monitor.compare_runs --rerun G20REPRO --config M0+A0 --seed 13
python -m agent.monitor.compare_runs --rerun G20REPRO --config M3+A0 --seed 13
git checkout runs-v1                # back to the frozen code for the next runs
```
Post the two printed lines in the group chat.

**G2 Second memory experiment (~20 min):** M3+A1 with the everyday-word table switched off.
```bash
QA_M3_SYNONYMS=0 python -m harness.evaluate --group G20EXP2 --memory M3 --adapter A1 \
    --adapter-path adapters/a1 --split dev --all-seeds --backend hf
```

**G3 Bonus check (~15 min):** the open-leaderboard version on the practice set, seed 13.
```bash
QA_OPEN=1 python -m harness.evaluate --group G20OPEN --memory M3 --adapter A1 \
    --adapter-path adapters/a1 --split dev --seed 13 --backend hf
```
Compare its score with M3+A1 seed 13 (`python -m agent.monitor.dashboard` or the `.csv` via summarize).
**Only if G3 scores higher**, run G4.

**G4 Bonus test (~75 min):**
```bash
QA_OPEN=1 python -m harness.evaluate --group G20OPEN --memory M3 --adapter A1 --adapter-path adapters/a1 \
    --split test --questions secret_test_questions.jsonl --all-seeds --backend hf
```

While the GPU runs: check Zarpash's 45 ERRORS.csv labels with `python -m agent.monitor.show_turn`.

**After the runs:** copy the new `results/G20REPRO_*`, `G20EXP2_*`, `G20OPEN_*` and their `traces/` into the
repo; push the results only (traces stay out of git).

## Who does what

| Time | mekkial | Ahmed | Zarpash |
|---|---|---|---|
| 09:00–11:30 | Send Zarpash the screenshots (`report/phoenix_screenshots/`, `report/dashboard.png`) and the facts below; viva prep | G1–G4 on the 3090; ERRORS check | **Owns the paper:** cut to 3 pages, names, contributions, GPU-hours, Phoenix sentence + screenshot, appendix |
| ~12:00 | Update tables and DEVIATIONS with the new results (with Claude) | Push new results | – |
| 13:00–16:00 | Add the instructor as a GitHub collaborator; consent form | Trace exports (below); dashboard if needed | New numbers into the paper; mekkial checks the page count locally |
| 16:00–18:00 | **Mock viva** (30 min, all three) | Final checklist (`docs/TEAM_PLAN.md`, Phase 6) | Final PDF into `report/` |
| 18:00–21:00 | Viva prep | **Submit on Classroom** | Viva prep |

**Facts for the paper:**
- Training GPU-hours: **3.4** (one completed 201.7-min run on a Colab T4; one other attempt crashed at step 0).
- Phoenix: "Traces were recorded for every turn in the shared QanoonArena format during the runs and
  afterwards loaded into Arize Phoenix with `agent/monitor/phoenix_import.py`, keeping the original
  timestamps and span structure." Screenshot: `report/phoenix_screenshots/1_projects_four_versions.png`.
- New ablation row: `python -m agent.monitor.paper_tables --group G20 --gpu-hours 3.4` (rows for budget 256,
  word table off and the default).
- Reproducibility: one sentence with the two G1 numbers, whatever they are.
- Bonus (if run): it is a separate open-leaderboard entry; its rules were written and checked on practice
  and training data only, and not changed after the secret test was released.

**Trace exports (Ahmed, after all runs):**
```bash
python -m harness.trace_export --group G20
python -m harness.trace_export --group G20 --split test
python -m harness.trace_export --group G20EXP
python -m harness.trace_export --group G20EXP2
python -m harness.trace_export --group G20OPEN      # only if run
```
Each must print "OK: traces are complete."

## Viva (everyone; it multiplies the whole mark)
Read `docs/VIVA_NOTES.md` and run `python -m agent.m3_demo`. Be able to explain: the 5-node graph; what M3
writes and never writes, and how corrections work; the citation policy; QLoRA settings and why the LoRA
weights are float32; the results (memory +36.7, training −3.4 with a CI crossing zero, interaction +5.1)
and why the adapter alone does not help (it was trained on M0-format prompts, not M3 memory lines; 215
examples were truncated); both memory experiments; and your own commits and files.
