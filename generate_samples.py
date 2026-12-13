"""Generate individual images (plus a grid) from a Looped NSA DiT checkpoint.

Usage:
    python generate_samples.py --checkpoint path/to/looped_nsa_dit_latest.pt \
        --n 16 --seed 0 --out-dir output/final_samples

The model always generates individual 64x64 images; the grid is only a
tiled overview. Each sample is saved three ways:
  - sample_XX.png        native 64x64
  - sample_XX_4x.png     256x256 nearest-neighbour upscale (phone viewing,
                         no smoothing invented)
  - grid.png             all samples tiled, as during training
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from looped_nsa_dit import LoopedNSADiT, sample_euler, save_image_grid


def load_model(ckpt_path: Path, device: torch.device) -> tuple[LoopedNSADiT, dict]:
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = LoopedNSADiT(
        img_size=cfg["img_size"],
        patch_size=cfg["patch_size"],
        dim=cfg["dim"],
        num_heads=cfg["heads"],
        unique_blocks=cfg["unique_blocks"],
        num_loops=cfg["loops"],
        attn_type=cfg["attn"],
        block_size=cfg["nsa_block"],
        top_k_blocks=cfg["nsa_topk"],
    )
    sd = {k: v.float() for k, v in ckpt["state_dict_fp16"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    model.to(device).eval()
    return model, ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="looped_*_dit_latest.pt / _fp16.pt")
    ap.add_argument("--n", type=int, default=16, help="number of individual images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=24, help="Euler sampling steps")
    ap.add_argument("--out-dir", default="output/final_samples")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(Path(args.checkpoint), device)
    cfg = ckpt["config"]
    print(f"checkpoint step: {ckpt.get('step', 'unknown')} | device: {device}")

    samples = sample_euler(
        model, n=args.n, img_size=cfg["img_size"], device=device,
        steps=args.steps, seed=args.seed,
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    imgs = ((samples.detach().cpu().float().clamp(-1, 1) + 1.0) * 127.5).round().byte()
    imgs = imgs.permute(0, 2, 3, 1).numpy()
    for i, arr in enumerate(imgs):
        img = Image.fromarray(arr)
        img.save(out / f"sample_{i:02d}.png")
        img.resize((img.width * 4, img.height * 4), Image.NEAREST).save(
            out / f"sample_{i:02d}_4x.png"
        )
    save_image_grid(samples, str(out / "grid.png"))
    print(f"saved {args.n} individual images (+4x previews) and grid.png to {out}")


if __name__ == "__main__":
    main()
