# Looped NSA DiT — Colab training

Looped Flow-Matching DiT (~6M params) with 2D DeepSeek-style Native Sparse Attention,
trained on anime faces at 64x64.

Open in Colab (set Runtime to T4 GPU, then Run all):
https://colab.research.google.com/github/phon-t/looped-nsa-dit/blob/main/train_looped_nsa_dit_colab.ipynb

- `train_looped_nsa_dit_colab.ipynb` — the training notebook (5,000 steps, batch 32).
- `looped_nsa_dit.py` — the model (also written out by the notebook itself).

Dataset: `ABHUY/anime-faces` (21,551 faces, 64x64). The original `huggan/anime_faces`
was removed from Hugging Face, so the notebook was switched to this near-identical
replacement on 2026-12-10. Everything else (model, steps, batch, LR) is unchanged.

Resilience (added 2026-12-10 after a Colab runtime died mid-run): the model is
checkpointed to Drive every 500 steps (`looped_nsa_dit_latest.pt`) and a restart
resumes from the latest checkpoint, so a dropped runtime loses at most 500 steps.
A 30-minute monitor watches the run and restarts it automatically (max twice)
if the runtime dies again.
