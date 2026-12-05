# Training status (Ryan)

Last updated: 2026-12-04, 21:35. All training is finished.

## What Jacky needs to do now

Use the extended checkpoints for all final evaluations in the paper:

1. `git pull`, then `git lfs pull`.
2. Evaluate these three (same commands as before, new files):
   - `sh src/eval_all.sh b2 checkpoints/baseline2_clean_plus250.pth`
   - `sh src/eval_all.sh aug checkpoints/aug_corrupt_plus250.pth`
   - `sh src/eval_all.sh ours checkpoints/ours_consistency_plus250.pth`
3. Update the report: results table and figure, training length, per-run validation WER.

Direct links if LFS gives trouble: `https://github.com/sriyaneti/cnn_lip_reader/raw/main/checkpoints/<file>.pth`.

## Extended checkpoints (+250 steps)

Each model was continued from its saved best checkpoint with a fresh AdamW optimizer: peak lr 2e-5, 50 warmup steps, cosine decay to 1%, same data flags as its original run. The continuation ran 500 steps with validation at +250 and +500; the saved file is the better of the two, which was +250 for all three.

| Model | File | Total steps | Original val WER | +250 | +500 |
|---|---|---|---|---|---|
| Clean FT | `baseline2_clean_plus250.pth` | 2,500 + 250 = 2,750 | 4.44% | 4.67% | 5.00% |
| Aug FT | `aug_corrupt_plus250.pth` | 2,000 + 250 = 2,250 | 4.72% | 4.67% | 4.67% |
| Ours | `ours_consistency_plus250.pth` | 2,500 + 250 = 2,750 | 4.67% | 4.61% | 4.83% |

Things to know before using them:

- **Aug FT is 2,250 steps, not 2,750.** Its saved original checkpoint was from step 2000 (step 2500 tied but did not beat it), and the step-2500 weights were not kept.
- **Clean FT is worse on validation after the extension** (4.67% against 4.44%). The differences for the other two are one word out of 1,800.
- Validation WER is on 300 clean clips from s3/s4, beam 5, as before.
- Logs: `runs/<name>_plus500/` (`hparams.json`, `curve.csv`, `best.json`).
- The original 2,500-step checkpoints are still in `checkpoints/` under their old names.

## Training-set WER (original checkpoints)

300 clean training clips (speakers s10–s12), `src/evaluate.py`, beam 5: Clean FT 0.00%, Aug FT 0.17%, Ours 0.33%. Summaries in `results/trainwer_*_summary.csv`.

## Results so far (300 clean val clips from s3/s4, beam 5)

| Step | Run 1 Clean FT | Run 2 Aug FT |
|---|---|---|
| 500 | 5.83% | 5.89% |
| 1000 | 5.17% | 5.44% |
| 1500 | 4.78% | 4.89% |
| 2000 | 4.83% | **4.72%** |
| 2500 | **4.44%** | 4.72% |

- Run 1 (#5): `checkpoints/baseline2_clean.pth`, best 4.44% at step 2500, 52.9 min, 0.76 s/step, 4.04 GiB. Logs in `runs/baseline2_clean/`.
- Run 2 (#6): `checkpoints/aug_corrupt.pth`, best 4.72% at step 2000, 52.7 min, 0.76 s/step, 4.04 GiB. Flags `--corrupt-p 0.5 --corrupt-rng`. Logs in `runs/aug_corrupt/`.
- In both models about three quarters of the validation errors are on the letter (word 4), most of the rest on the preposition (word 3).

## Run 3 — Ours, consistency (#14): training since about 19:17

- Flags: `--corrupt-p 0.5 --corrupt-rng --consistency-weight 0.15 --max-steps 2500 --val-every 500`.
- 1.03 s/step (+36% over runs 1 and 2), 4.05 GiB. Step-100 check: 33% WER on 50 clips (runs 1 and 2: 31% and 34%).
- Weight choice: in the 20-step timing run with weight 1.0, cons was about 65 and the CTC/CE loss about 42, so 0.15 makes the term about 19% of the total at the start.
- Later in training the share grows: at step 240 cons is about 24 and the CTC/CE loss about 3.6, so the weighted term (3.6) is about half of the total.
- With corruption off, cons is still about 22 at the start. The likely source is dropout in the student pass (the target pass has dropout off).

## Fixes to the consistency code (commit 1872cdb)

1. The first GPU test crashed with "variable needed for gradient computation has been modified by an inplace operation". On CUDA, BatchNorm keeps its running statistics for the backward pass, so the clean-view pass cannot run between the forward and backward passes. The target is now computed before the supervised forward pass. This does not show up on CPU.
2. The clean-view pass updated BatchNorm running statistics a second time per batch on all-clean data. The buffers are now restored after the target pass, so Ours and Aug FT get the same statistics updates.
3. Dropout was on in the clean-view pass. It is now off, so the target is not a noisy sample.
4. `curve.csv` has a `loss_cons` column (unweighted) when the weight is on.

## Decisions to confirm

- Runs 2 and 3 use `--corrupt-rng`: without it `random_corrupt` uses a fixed seed, so every clip gets the same occlusion box and the same dropped frames.
- Consistency weight 0.15, chosen by the 10–30% rule on the first steps. Because the supervised loss falls quickly, the term is about half of the loss within a few hundred steps.

## Settings shared by all three runs

AdamW, lr 1e-4, weight decay 0.03, betas (0.9, 0.98), gradient clip 10, 200 warmup steps then cosine decay to 1e-6, bf16.
Batch 8 × 4 accumulation = 32 clips per step, 2,500 steps.
Trainable: front-end, 512→768 projection, top 3 Conformer blocks, final encoder LayerNorm (54.2M of 250.4M parameters). Decoder and CTC head frozen.
Augmentation: random 88×88 crop, horizontal flip p=0.5, time masking.
Validation: 300 clips (150 each from s3 and s4) every 500 steps; best checkpoint kept.
Training data: 2,997 GRID clips (111 per training speaker), cropped with `src/preprocess.py`.

## Environments on Ryan's machine

- Training and evaluation: `.venv`, Python 3.13.5, torch 2.11.0+cu128 (RTX 5060 Laptop GPU, 8 GB).
- Cropping: `.venv-prep`, Python 3.10.21 with the pinned packages from `requirements.txt` (mediapipe 0.10.21, numpy 1.26.4, opencv-python 4.11). mediapipe 0.10.21 has no Python 3.13 build, so `src/preprocess.py` cannot run in `.venv`.
- Crop commands: `python src/preprocess.py --split train --n 111 --workers 12` (2,997 clips) and `--split val --n 150 --workers 12` (300 clips).

## Notes

- The laptop GPU sometimes drops to about half speed for a few minutes, so runs 1 and 2 took about 53 minutes each.
