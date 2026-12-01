# DEVIATIONS.md — Group G20

**Fixed controls in `harness/config.yaml` and the harness code: none changed.** Model, documents,
retrieval, prompt limits, decoding, training limits and the seeds 13, 42 and 2026 are as given.

Notes, so every result can be traced (none of these changes a fixed control):

| Date | What | Why | Which results it affects |
| --- | --- | --- | --- |
| 28 Nov 2026 | During SFT, the trainable LoRA weights are cast to float32 after the trainer is built (`notebooks/g20_step3_colab.ipynb`). Epochs, LoRA r/alpha/dropout, learning rate and max length are unchanged. | On a T4, fp16 training failed with "`_amp_foreach_non_finite_check_and_unscale_cuda` not implemented for 'BFloat16'". float32 adapter weights are standard QLoRA practice. | The A1 adapter (M0+A1, M3+A1) |
| 28 Nov 2026 | 215 of the 1,851 SFT examples are longer than `max_seq_len` = 2048 tokens and are cut by the trainer. | We kept the fixed limit instead of raising it. | The A1 adapter |
| 28 Nov 2026 | The SFT notebook saves a checkpoint to Drive every 50 steps and resumes from it after a Colab disconnect. | Free Colab sessions disconnect. Resuming continues the same run; no setting changes. | The A1 adapter (`train_info.json` records whether it resumed) |
| 28 Nov 2026 | Extra result groups: `G20EXP` = M3+A1 with `QA_M3_BUDGET=256` (the Step 5 memory experiment); `G20OPEN` = the open-leaderboard version (`QA_OPEN=1`, see `agent/open_tricks.py`). | Their result files must not overwrite the main G20 results, which are produced with neither switch. | Only the G20EXP and G20OPEN files; the main G20 results are unaffected |
| 28 Nov 2026 | The citation checker (`agent/cite_check.py`) drops ungrounded citations and blocks answers whose citations were all unseen. | Step 4 asks each group to choose a policy; this is ours, and it applies to all four versions alike. | All four versions |
| 28 Nov 2026 | `requirements.txt` pins `transformers>=4.51,<5` (the starter allowed any version from 4.51). All evaluation runs use transformers 4.57.x. | With transformers 5 (Colab's default), `apply_chat_template(..., return_tensors="pt")` returns a dictionary, and the fixed `harness/backends.py` crashes on the first answer (`AttributeError` at `inputs_tensor.shape`). 4.57.6 returns a tensor, as the harness expects. The harness is unchanged. | Environment of all hf runs; no effect on prompts, model or decoding settings |
| 1 Dec 2026 | Evaluation runs used two machines: training and the official D4 (M3+A1, dev) ran on a free Colab T4; D1, D2, D3, X1 and all four test-split runs (T1–T4) ran on an office RTX 3090 (Python 3.11, torch 2.15+cu132, transformers 4.57.6). Both machines use the same frozen `runs-v1` code and the same adapter (hash `ade2f70fdb9f`); no setting differs between them. | GPU availability on free Colab ran out before all jobs finished; the office machine covered the rest to meet the deadline. | D4's own latency is not comparable to the other configs' (see `report/section.tex` Table: Cost) — a same-hardware rerun of D4 on the 3090 (`extras/D4_3090` in the team handoff) is used for the cost table only; D4's accuracy numbers are from the original Colab run |
