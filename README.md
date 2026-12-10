# Looped NSA DiT — Colab training

Looped Flow-Matching DiT (~6M params) with 2D DeepSeek-style Native Sparse Attention,
trained on `huggan/anime_faces` at 64x64.

Open in Colab (set Runtime to T4 GPU, then Run all):
https://colab.research.google.com/github/phon-t/looped-nsa-dit/blob/main/train_looped_nsa_dit_colab.ipynb

- `train_looped_nsa_dit_colab.ipynb` — the training notebook (5,000 steps, batch 32).
- `looped_nsa_dit.py` — the model (also written out by the notebook itself).
