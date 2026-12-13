# Looped NSA DiT

A ~6M-parameter Looped Flow-Matching Diffusion Transformer with 2D
DeepSeek-style Native Sparse Attention (NSA), trained from scratch on
anime faces at 64x64.

![Samples from the trained model](samples_grid.png)

## Model

- Rectified flow matching, Euler sampling
- 2 unique transformer blocks looped 4 times (8 effective layers)
- Dim 384, 6 heads, patch size 2 (32x32 = 1024 tokens)
- NSA attention: compressed + selected + sliding-window branches
  (block size 4, top-k 8)
- AdaLN-Zero conditioning, QK-Norm, EMA weights (decay 0.995)
- Mixed precision, gradient checkpointing

## Training

- Dataset: `ABHUY/anime-faces` — 21,551 faces, 64x64
- 5,000 steps, batch 32 (~7.4 epochs), LR 3e-4
- Final loss ~0.18
- Checkpoints and sample grids every 500 steps, resumable

## Generate samples

Download `looped_nsa_dit_latest.pt` from the
[releases](https://github.com/phon-t/looped-nsa-dit/releases), then:

```bash
pip install torch pillow
python generate_samples.py --checkpoint looped_nsa_dit_latest.pt --n 16 --seed 42
```

Each sample is saved as a native 64x64 PNG, a 4x nearest-neighbour
preview, and a tiled `grid.png`. More Euler steps (`--steps 80`)
usually gives cleaner faces at the cost of slower sampling.

## Train it yourself

Open in Colab (set Runtime to T4 GPU, then Run all):
https://colab.research.google.com/github/phon-t/looped-nsa-dit/blob/main/train_looped_nsa_dit_colab.ipynb

- `train_looped_nsa_dit_colab.ipynb` — the training notebook
  (5,000 steps, batch 32).
- `looped_nsa_dit.py` — the model and training code.
- `generate_samples.py` — sample generation from a checkpoint.

The dataset lives in Google Drive permanently (`looped-nsa-dit/data/`,
one zip), so a restart never re-downloads it — the training cell
reuses the Drive copy, else extracts the Drive zip to local disk
(~1–2 min), else downloads Hugging Face's single `data.zip` once and
saves it in Drive for all future runs.

Resilience: the model is checkpointed to Drive every 500 steps
(`looped_nsa_dit_latest.pt`) and a restart resumes from the latest
checkpoint, so a dropped runtime loses at most 500 steps.

## Limitations

64x64 output is soft and painterly; eyes and mouths are sometimes
mismatched or smeared. This is a small research model, not a
production image generator.
