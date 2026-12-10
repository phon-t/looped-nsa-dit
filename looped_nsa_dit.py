"""Looped Flow-Matching Diffusion Transformer (DiT) with 2D DeepSeek-style Native Sparse Attention (NSA).

Features:
  - Rectified Flow / Flow Matching training (x_t = (1 - t) * x_0 + t * eps, predict v = eps - x_0)
  - Weight-tied Looped DiT blocks with AdaLN-Zero conditioned on BOTH timestep t and loop index l
  - QK-Norm (RMSNorm on Q and K) to prevent attention logit explosion across recurrence loops
  - 3-branch 2D Native Sparse Attention (NSA):
      1. Compressed global block attention
      2. Importance-routed top-k fine block attention
      3. Local 3x3 block window attention
      Merged via learned per-head sigmoid gates (toggleable with --attn dense for baselines)
  - EMA weights, mixed precision (bf16/fp16), gradient checkpointing, sample grid export,
    and compact fp16/int8 checkpoint export.

Quick start (Colab / Kaggle / Local GPU):
  pip install torch torchvision datasets pillow
  python looped_nsa_dit.py --dataset huggan/anime_faces --img-size 64 --patch-size 2 --steps 5000

Instant CPU/GPU smoke test (no downloads):
  python looped_nsa_dit.py --dataset synthetic --steps 10 --batch-size 4 --sample-every 10
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# 1. Normalization, Embeddings & AdaLN-Zero
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t in [0, 1], shape (B,)
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (t.float() * 1000.0)[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def build_2d_sincos_pos_embed(grid_h: int, grid_w: int, dim: int) -> torch.Tensor:
    assert dim % 4 == 0, "Model dim must be divisible by 4 for 2D sin-cos pos embedding."
    quarter = dim // 4
    omega = 1.0 / (10000.0 ** (torch.arange(quarter, dtype=torch.float32) / quarter))
    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    out_y = gy.reshape(-1, 1) * omega[None, :]
    out_x = gx.reshape(-1, 1) * omega[None, :]
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return pos.unsqueeze(0)  # (1, Gh*Gw, dim)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


# =============================================================================
# 2. Attention Modules: Dense Baseline & 2D DeepSeek-style Native Sparse Attention
# =============================================================================

class DenseAttention(nn.Module):
    """Standard multi-head self-attention with QK-Norm (for baseline comparison)."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class NativeSparseAttention2D(nn.Module):
    """Pure-PyTorch 2D adaptation of DeepSeek Native Sparse Attention (NSA).

    Combines three parallel attention branches over a 2D patch grid partitioned into
    (block_size x block_size) spatial blocks:
      1. Compressed branch: attends to 1 learned summary token per spatial block.
      2. Selected branch: routes each query block to its top-k highest-scoring fine blocks
         using importance scores derived from the compressed attention weights.
      3. Local branch: attends to the 3x3 neighboring spatial blocks around each query block.
    All three branches are fused with learned per-head sigmoid gates.
    """

    def __init__(self, dim: int, num_heads: int, block_size: int = 4, top_k_blocks: int = 8):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.block_size = block_size
        self.top_k_blocks = top_k_blocks
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        # Learned block compressor (pools M tokens per block into 1 summary token)
        m_tokens = block_size * block_size
        self.cmp_k_weight = nn.Parameter(torch.full((num_heads, m_tokens), 1.0 / m_tokens))
        self.cmp_v_weight = nn.Parameter(torch.full((num_heads, m_tokens), 1.0 / m_tokens))

        # Per-head 3-way branch gates (compressed, selected, local)
        self.gate_proj = nn.Linear(dim, num_heads * 3)
        nn.init.zeros_(self.gate_proj.bias)

        self.proj = nn.Linear(dim, dim, bias=False)

    def _to_blocks(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        # x: (B, H, Gh*Gw, Dh) -> (B, H, Bh*Bw, bs*bs, Dh)
        B, H, _, Dh = x.shape
        bs = self.block_size
        Bh, Bw = grid_h // bs, grid_w // bs
        x = x.reshape(B, H, Bh, bs, Bw, bs, Dh)
        x = x.permute(0, 1, 2, 4, 3, 5, 6).contiguous()
        return x.reshape(B, H, Bh * Bw, bs * bs, Dh)

    def _from_blocks(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        # x: (B, H, Bh*Bw, bs*bs, Dh) -> (B, Gh*Gw, D)
        B, H, _, _, Dh = x.shape
        bs = self.block_size
        Bh, Bw = grid_h // bs, grid_w // bs
        x = x.reshape(B, H, Bh, Bw, bs, bs, Dh)
        x = x.permute(0, 2, 4, 3, 5, 1, 6).contiguous()
        return x.reshape(B, grid_h * grid_w, H * Dh)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        bs = self.block_size
        assert grid_h % bs == 0 and grid_w % bs == 0, (
            f"Patch grid ({grid_h}x{grid_w}) must be divisible by block_size={bs}."
        )
        Bh, Bw = grid_h // bs, grid_w // bs
        NB = Bh * Bw
        M = bs * bs
        k_sel = min(self.top_k_blocks, NB)

        qkv = self.qkv(x).reshape(B, N, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]

        # Partition into spatial blocks: (B, H, NB, M, Dh)
        q_blk = self._to_blocks(q, grid_h, grid_w)
        k_blk = self._to_blocks(k, grid_h, grid_w)
        v_blk = self._to_blocks(v, grid_h, grid_w)

        # --- Branch 1: Compressed Global Attention ---
        wk = F.softmax(self.cmp_k_weight, dim=-1).view(1, H, 1, M, 1)
        wv = F.softmax(self.cmp_v_weight, dim=-1).view(1, H, 1, M, 1)
        k_cmp = (k_blk * wk).sum(dim=3)  # (B, H, NB, Dh)
        v_cmp = (v_blk * wv).sum(dim=3)  # (B, H, NB, Dh)

        # (B, H, NB, M, Dh) x (B, H, NB, Dh)^T -> (B, H, NB, M, NB)
        logits_cmp = torch.einsum("bhqmd,bhkd->bhqmk", q_blk, k_cmp) * self.scale
        attn_cmp = F.softmax(logits_cmp, dim=-1)
        o_cmp = torch.einsum("bhqmk,bhkd->bhqmd", attn_cmp, v_cmp)

        # --- Branch 2: Importance-Routed Top-k Fine Block Attention ---
        # Block importance = mean compressed attention probability across queries in each block
        block_scores = attn_cmp.mean(dim=3)  # (B, H, NB, NB)
        top_idx = block_scores.topk(k=k_sel, dim=-1).indices  # (B, H, NB, k_sel)

        # Gather selected fine key/value blocks: (B, H, NB, k_sel*M, Dh)
        flat_idx = top_idx.reshape(B, H, NB * k_sel, 1, 1).expand(-1, -1, -1, M, Dh)
        k_sel_blk = torch.gather(k_blk, dim=2, index=flat_idx).reshape(B, H, NB, k_sel * M, Dh)
        v_sel_blk = torch.gather(v_blk, dim=2, index=flat_idx).reshape(B, H, NB, k_sel * M, Dh)

        logits_slc = torch.matmul(q_blk, k_sel_blk.transpose(-2, -1)) * self.scale
        attn_slc = F.softmax(logits_slc, dim=-1)
        o_slc = torch.matmul(attn_slc, v_sel_blk)

        # --- Branch 3: Local 3x3 Block Window Attention ---
        # Unfold (Bh, Bw) block grid with 3x3 kernel to get local neighboring fine tokens
        k_map = k_blk.reshape(B * H, NB, M * Dh).transpose(1, 2).reshape(B * H, M * Dh, Bh, Bw)
        v_map = v_blk.reshape(B * H, NB, M * Dh).transpose(1, 2).reshape(B * H, M * Dh, Bh, Bw)
        k_loc = F.unfold(k_map, kernel_size=3, padding=1)  # (B*H, M*Dh*9, NB)
        v_loc = F.unfold(v_map, kernel_size=3, padding=1)

        k_loc = k_loc.transpose(1, 2).reshape(B, H, NB, M, Dh, 9).permute(0, 1, 2, 5, 3, 4).reshape(B, H, NB, 9 * M, Dh)
        v_loc = v_loc.transpose(1, 2).reshape(B, H, NB, M, Dh, 9).permute(0, 1, 2, 5, 3, 4).reshape(B, H, NB, 9 * M, Dh)

        # Mask out zero-padded out-of-bounds border blocks
        ones = torch.ones((1, 1, Bh, Bw), device=x.device, dtype=x.dtype)
        valid_nbr = F.unfold(ones, kernel_size=3, padding=1).transpose(1, 2)  # (1, NB, 9)
        valid_tok = valid_nbr.unsqueeze(-1).expand(-1, -1, -1, M).reshape(1, 1, NB, 1, 9 * M)

        logits_loc = torch.matmul(q_blk, k_loc.transpose(-2, -1)) * self.scale
        logits_loc = logits_loc.masked_fill(valid_tok == 0, -1e4)
        attn_loc = F.softmax(logits_loc, dim=-1)
        o_loc = torch.matmul(attn_loc, v_loc)

        # --- Learned Per-Head Gate Fusion ---
        gates = torch.sigmoid(self.gate_proj(x))  # (B, N, H*3)
        gates = gates.reshape(B, N, H, 3).permute(0, 2, 1, 3)  # (B, H, N, 3)
        gates_blk = self._to_blocks(gates, grid_h, grid_w)  # (B, H, NB, M, 3)

        out_blk = (
            gates_blk[..., 0:1] * o_cmp
            + gates_blk[..., 1:2] * o_slc
            + gates_blk[..., 2:3] * o_loc
        )
        out = self._from_blocks(out_blk, grid_h, grid_w)
        return self.proj(out)


# =============================================================================
# 3. Looped DiT Block & Full Flow-Matching Model
# =============================================================================

class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        attn_type: str = "nsa",
        block_size: int = 4,
        top_k_blocks: int = 8,
        mlp_ratio: float = 2.67,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        if attn_type == "nsa":
            self.attn = NativeSparseAttention2D(dim, num_heads, block_size=block_size, top_k_blocks=top_k_blocks)
        elif attn_type == "dense":
            self.attn = DenseAttention(dim, num_heads)
        else:
            raise ValueError(f"Unknown attn_type: {attn_type}")

        self.norm2 = RMSNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        hidden_dim = ((hidden_dim + 63) // 64) * 64
        self.mlp = SwiGLU(dim, hidden_dim)

        # AdaLN-Zero: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(cond).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), grid_h, grid_w)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class LoopedNSADiT(nn.Module):
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 2,
        in_channels: int = 3,
        dim: int = 384,
        num_heads: int = 6,
        unique_blocks: int = 2,
        num_loops: int = 4,
        attn_type: str = "nsa",
        block_size: int = 4,
        top_k_blocks: int = 8,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.grid_size = img_size // patch_size
        self.num_loops = num_loops
        self.grad_checkpoint = grad_checkpoint

        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.register_buffer("pos_embed", build_2d_sincos_pos_embed(self.grid_size, self.grid_size, dim), persistent=False)

        self.t_embedder = TimestepEmbedder(dim)
        self.loop_embedder = nn.Embedding(num_loops, dim)

        self.blocks = nn.ModuleList([
            DiTBlock(
                dim=dim,
                num_heads=num_heads,
                attn_type=attn_type,
                block_size=block_size,
                top_k_blocks=top_k_blocks,
            )
            for _ in range(unique_blocks)
        ])

        self.final_norm = RMSNorm(dim)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)

        self.head = nn.Linear(dim, patch_size * patch_size * in_channels)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _run_loop(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, cond, self.grid_size, self.grid_size)
        return x

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) in [-1, 1], t: (B,) in [0, 1]
        B = x.shape[0]
        h = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N, D)
        h = h + self.pos_embed.to(h.dtype)

        t_emb = self.t_embedder(t)  # (B, D)
        for loop_idx in range(self.num_loops):
            l_emb = self.loop_embedder.weight[loop_idx].unsqueeze(0).expand(B, -1)
            cond = t_emb + l_emb
            if self.grad_checkpoint and self.training:
                h = checkpoint(self._run_loop, h, cond, use_reentrant=False)
            else:
                h = self._run_loop(h, cond)

        shift, scale = self.final_adaLN(t_emb).chunk(2, dim=-1)
        h = modulate(self.final_norm(h), shift, scale)
        patches = self.head(h)  # (B, Gh*Gw, p*p*C)

        p = self.patch_size
        g = self.grid_size
        patches = patches.reshape(B, g, g, p, p, self.in_channels)
        out = patches.permute(0, 5, 1, 3, 2, 4).contiguous().reshape(B, self.in_channels, g * p, g * p)
        return out


# =============================================================================
# 4. Rectified Flow (Flow Matching) Loss & Euler Sampler
# =============================================================================

def flow_matching_loss(model: nn.Module, x0: torch.Tensor) -> torch.Tensor:
    # Logit-normal timestep sampling (SD3/Flux trick: focuses compute on mid-noise steps)
    u = torch.randn(x0.shape[0], device=x0.device)
    t = torch.sigmoid(u)
    eps = torch.randn_like(x0)
    t_view = t.view(-1, 1, 1, 1)
    x_t = (1.0 - t_view) * x0 + t_view * eps
    target_v = eps - x0
    pred_v = model(x_t, t)
    return F.mse_loss(pred_v, target_v)


@torch.no_grad()
def sample_euler(model: nn.Module, n: int, img_size: int, device: torch.device, steps: int = 24, seed: int = 0) -> torch.Tensor:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n, 3, img_size, img_size), device=device, generator=gen)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
    for i in range(steps):
        t_cur = torch.full((n,), ts[i].item(), device=device)
        dt = ts[i + 1] - ts[i]  # negative
        v = model(x, t_cur)
        x = x + dt * v
    return x.clamp(-1.0, 1.0)


def save_image_grid(tensors: torch.Tensor, path: str) -> None:
    from PIL import Image
    import numpy as np

    imgs = ((tensors.detach().cpu().float().clamp(-1, 1) + 1.0) * 127.5).round().byte()
    imgs = imgs.permute(0, 2, 3, 1).numpy()  # (N, H, W, 3)
    n, h, w, _ = imgs.shape
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for idx in range(n):
        r, c = divmod(idx, cols)
        grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = imgs[idx]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray(grid).save(path)


# =============================================================================
# 5. Datasets (Synthetic Smoke Test, Local Image Folder, or Hugging Face Hub)
# =============================================================================

class SyntheticShapesDataset(Dataset):
    """Zero-download procedural colored shapes dataset for instant pipeline verification."""

    def __init__(self, length: int = 256, img_size: int = 64):
        self.length = length
        self.img_size = img_size
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, img_size), torch.linspace(-1, 1, img_size), indexing="ij"
        )
        self.yy = yy
        self.xx = xx

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(idx + 12345)
        bg = torch.rand(3, 1, 1, generator=g) * 0.4 - 0.8
        fg = torch.rand(3, 1, 1, generator=g) * 0.8 + 0.1
        cx = (torch.rand(1, generator=g).item() - 0.5) * 0.8
        cy = (torch.rand(1, generator=g).item() - 0.5) * 0.8
        rad = 0.25 + torch.rand(1, generator=g).item() * 0.3
        mask = (((self.xx - cx) ** 2 + (self.yy - cy) ** 2) < rad ** 2).float().unsqueeze(0)
        return bg * (1.0 - mask) + fg * mask


class FolderImageDataset(Dataset):
    def __init__(self, folder: str, img_size: int):
        from PIL import Image
        self.Image = Image
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        self.paths = [p for p in Path(folder).rglob("*") if p.suffix.lower() in exts]
        assert len(self.paths) > 0, f"No images found in {folder}"
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        import numpy as np
        img = self.Image.open(self.paths[idx]).convert("RGB").resize((self.img_size, self.img_size))
        arr = torch.from_numpy(np.array(img, dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1.0
        return arr


class HFImageDataset(Dataset):
    def __init__(self, repo_id: str, img_size: int, split: str = "train", max_samples: int = 0):
        from datasets import load_dataset
        ds = load_dataset(repo_id, split=split)
        if max_samples > 0:
            ds = ds.select(range(min(max_samples, len(ds))))
        self.ds = ds
        self.img_size = img_size
        self.img_col = "image" if "image" in ds.column_names else ds.column_names[0]

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> torch.Tensor:
        import numpy as np
        img = self.ds[idx][self.img_col].convert("RGB").resize((self.img_size, self.img_size))
        arr = torch.from_numpy(np.array(img, dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1.0
        return arr


def build_dataset(name: str, img_size: int, max_samples: int) -> Dataset:
    if name == "synthetic":
        return SyntheticShapesDataset(length=max(64, max_samples or 256), img_size=img_size)
    if os.path.isdir(name):
        return FolderImageDataset(name, img_size)
    return HFImageDataset(name, img_size, max_samples=max_samples)


# =============================================================================
# 6. Training Loop & Compact Export
# =============================================================================

@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p, 1.0 - decay)


def save_compact_checkpoint(model: nn.Module, args: argparse.Namespace, out_path: str, step: int = 0) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fp16_state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
    # Write to a temp file then rename, so a runtime dying mid-write never
    # leaves a half-written checkpoint behind.
    tmp_path = out_path + ".tmp"
    torch.save({"config": vars(args), "step": step, "state_dict_fp16": fp16_state}, tmp_path)
    os.replace(tmp_path, out_path)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Saved compact FP16 checkpoint to {out_path} ({mb:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a Looped Flow-Matching DiT with 2D DeepSeek-style NSA")
    ap.add_argument("--dataset", type=str, default="synthetic", help="'synthetic', local folder, or HF repo (e.g. huggan/anime_faces)")
    ap.add_argument("--max-samples", type=int, default=0, help="Limit dataset size (0 = all)")
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--patch-size", type=int, default=2)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--unique-blocks", type=int, default=2)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--attn", type=str, choices=["nsa", "dense"], default="nsa")
    ap.add_argument("--nsa-block", type=int, default=4, help="Spatial block size for 2D NSA")
    ap.add_argument("--nsa-topk", type=int, default=8, help="Top-k selected fine blocks per query block")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing across loops")
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500, help="Save a resume checkpoint every N steps (0 = only at the end)")
    ap.add_argument("--resume", type=str, default="", help="Path to a looped_*_dit_latest.pt checkpoint to resume training from")
    ap.add_argument("--out-dir", type=str, default="runs/looped_nsa_dit")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model = LoopedNSADiT(
        img_size=args.img_size,
        patch_size=args.patch_size,
        dim=args.dim,
        num_heads=args.heads,
        unique_blocks=args.unique_blocks,
        num_loops=args.loops,
        attn_type=args.attn,
        block_size=args.nsa_block,
        top_k_blocks=args.nsa_topk,
        grad_checkpoint=args.grad_ckpt,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        fp16_state = ckpt["state_dict_fp16"]
        # Params are fp32; load_state_dict casts the fp16 weights up.
        model.load_state_dict({k: v.float() for k, v in fp16_state.items()})
        ema_model = copy.deepcopy(model).eval()
        start_step = int(ckpt.get("step", 0))
        # Optimizer restarts fresh on resume (weights + step are restored;
        # optimizer state is not saved).
        print(f"Resumed from {args.resume} at step {start_step}")

    n_params = sum(p.numel() for p in model.parameters())
    grid = args.img_size // args.patch_size
    print(
        f"Model: LoopedNSADiT ({args.attn.upper()}) | {n_params / 1e6:.2f}M params "
        f"({args.unique_blocks} blocks x {args.loops} loops = {args.unique_blocks * args.loops} eff. layers) | "
        f"tokens={grid}x{grid}={grid * grid} | device={device}"
    )

    ds = build_dataset(args.dataset, args.img_size, args.max_samples)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    step = start_step
    t0 = time.time()
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    loss = flow_matching_loss(model, batch)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss = flow_matching_loss(model, batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            update_ema(ema_model, model, decay=args.ema_decay)
            step += 1

            if step == 1 or step % max(1, min(50, args.steps // 5)) == 0 or step == args.steps:
                elapsed = time.time() - t0
                print(f"step {step:5d}/{args.steps} | loss={loss.item():.4f} | {elapsed:.1f}s")

            if args.sample_every > 0 and (step % args.sample_every == 0 or step == args.steps):
                samples = sample_euler(ema_model, n=min(16, max(4, args.batch_size)), img_size=args.img_size, device=device)
                save_image_grid(samples, os.path.join(args.out_dir, f"samples_step_{step:05d}.png"))

            if args.save_every > 0 and step % args.save_every == 0:
                save_compact_checkpoint(ema_model, args, os.path.join(args.out_dir, f"looped_{args.attn}_dit_latest.pt"), step=step)

    save_compact_checkpoint(ema_model, args, os.path.join(args.out_dir, f"looped_{args.attn}_dit_fp16.pt"), step=args.steps)


if __name__ == "__main__":
    main()
