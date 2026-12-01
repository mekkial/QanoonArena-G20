# MODEL_CARD.md — Group G20, training type A1

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | https://drive.google.com/drive/folders/1xGeqXlJqr2jzTKQgTjF3yNvZVwPFpLVv?usp=sharing |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (4-bit NF4 base, LoRA on q/k/v/o and gate/up/down projections; loss on the answer only) |
| Adapter hash (`harness.common.file_hash`, the run manifest's `adapter_hash`) | `ade2f70fdb9f` |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data` on the train split |
| Number of SFT examples | 1,851 (T1 800, T2 358, T4 307, T3 199, T5 187; 187 targets are "I am not sure" abstentions) |
| Examples longer than max_seq_len (truncated) | 215 |
| Leakage check passed (paste the output line) | `OK: no overlap with evaluation questions.` |
| A2 only: number of preference pairs | – (A1) |
| A2 only: how the rejected answers were made | – (A1) |

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | 2 (464 optimizer steps) |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Learning rate (SFT) | 2e-4, cosine schedule |
| Batch | 1 per device × 8 gradient-accumulation steps (effective 8) |
| DPO beta and learning rate (A2) | – (A1) |
| Max sequence length | 2048 |
| Seed | 13 |
| Precision | fp16 on T4; trainable LoRA weights kept in float32 (see DEVIATIONS.md) |

## Cost
| Item | Value |
| --- | --- |
| GPU | Google Colab Tesla T4 (16 GB), free tier |
| Training time (wall clock) | 201.7 min for the completed run (plus a few minutes for a first attempt that crashed at step 0) |
| GPU-hours | ≈ 3.4 |

## Training curves
![SFT training loss](report/sft_loss.png)

Loss per 10 steps fell from 0.684 (step 10) to about 0.15–0.20 by the end of epoch 1 and 0.08–0.16 in
epoch 2 (last logged: 0.145). The lower values in epoch 2 are expected, since the same examples are seen
again; the practice-set results below show how well this generalises.

## Results on the practice set (mean of 3 seeds)
From `python -m harness.summarize --group G20 --split dev` (bootstrap CIs in `report/section.tex`).

| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | 55.84 | 0.58 | 0.49 |
| M0+A1 | 49.73 | 0.51 | 0.47 |

The adapter alone (A1) does not improve on the base model (A0) without memory — in fact it is
slightly worse on every column here. See `report/section.tex` §Results: the training effect's 95%
CI crosses zero, and A1's gain only shows up in interaction with M3 memory (M3+A1 vs M3+A0).

## Known failure cases
From `ERRORS.csv` (`python -m agent.monitor.show_turn` for full traces):
1. **M0+A1, seed 13, `DEV-T4-0061`, turn 4 (E7/E5).** Memory had just stated "the exact citation
   ... is PPC-17" one turn earlier; the model hallucinated an unrelated citation (`CPC-139`)
   instead, got blocked by `cite_check`, and abstained despite having the right answer one turn
   back in its own context. Two more near-identical cases: `DEV-T4-0062` and `DEV-T4-0064`
   (same session family, same ignored-memory pattern, different hallucinated ids `TPA-13`/`TPA-13`).
2. **M0+A1, seed 13, `DEV-T3-0041`, turn 5 (E1).** `PPC-86` was never retrieved for this
   memory-dependent question; the model answered an unrelated section (`PPC-361`, kidnapping) that
   it also hallucinated as a citation rather than retrieving.
3. **M3+A1, seed 13, `DEV-T4-0071`, turn 5 (E2).** Memory correctly held PPC-230's most recent
   amendment year (1981) in a `LAW VERSION` line, but the model's answer quoted an earlier part of
   the (30-word-truncated) amendment note and dropped the clause containing "1981" — a
   memory-presentation limit, not a retrieval or training failure.

## Limitations
- The training prompts use the M0 window memory format fixed by `harness.build_sft_data`, so the model
  never saw M3's memory lines during training.
- 215 long examples were cut at 2,048 tokens, so part of their prompt context was lost.
