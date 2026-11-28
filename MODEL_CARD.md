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
_Filled in from `python -m harness.summarize --group G20 --split dev` after the runs (Ahmed)._

| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | | | |
| M0+A1 | | | |

## Known failure cases
_At least 3 examples where the trained model is wrong, with the error code (E1 to E8), taken from the
M0+A1 / M3+A1 traces (`python -m agent.monitor.show_turn ...`) once the runs exist._

## Limitations
- The training prompts use the M0 window memory format fixed by `harness.build_sft_data`, so the model
  never saw M3's memory lines during training.
- 215 long examples were cut at 2,048 tokens, so part of their prompt context was lost.
