#!/usr/bin/env python3
"""Generate synthetic handwritten date images using DiffusionPen (teacher).

Run on Colab T4:
    python3 distill_dates_diffusionpen.py \\
        --n 10000 \\
        --output /content/drive/MyDrive/handwriting_distillation/dates_dataset

The script:
  1. Clones DiffusionPen if missing
  2. Downloads weights from HuggingFace if missing
  3. Loads UNetModel + CANINE + VAE
  4. Generates N date images (6 formats, 339 IAM writer styles)
  5. Saves PNG + labels.csv; supports resume

Output layout:
    <output>/
        images/
            img_00001.png
            ...
        labels.csv   (filename, text, format, day, month, year, writer_id)
"""
import argparse
import csv
import os
import random
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

# ── Date generation ───────────────────────────────────────────────────────────

FORMATS = [
    ('DD/MM/YYYY', lambda d: f'{d.day:02d}/{d.month:02d}/{d.year:04d}'),
    ('DD-MM-YYYY', lambda d: f'{d.day:02d}-{d.month:02d}-{d.year:04d}'),
    ('DD MM YYYY', lambda d: f'{d.day:02d} {d.month:02d} {d.year:04d}'),
    ('DD/MM/YY',   lambda d: f'{d.day:02d}/{d.month:02d}/{d.year % 100:02d}'),
    ('DD-MM-YY',   lambda d: f'{d.day:02d}-{d.month:02d}-{d.year % 100:02d}'),
    ('DD MM YY',   lambda d: f'{d.day:02d} {d.month:02d} {d.year % 100:02d}'),
]


def random_date(y0: int, y1: int, rng: random.Random) -> date:
    start = date(y0, 1, 1)
    delta = (date(y1, 12, 31) - start).days
    return start + timedelta(days=rng.randint(0, delta))


def build_items(n, year_start, year_end, rng):
    items = []
    for _ in range(n):
        d = random_date(year_start, year_end, rng)
        fmt_name, fmt_fn = rng.choice(FORMATS)
        wid = rng.randint(0, 338)   # 339 IAM writers, 0-based
        items.append((d, fmt_name, fmt_fn(d), wid))
    return items


# ── DiffusionPen setup ────────────────────────────────────────────────────────

DIFFUSIONPEN_DIR = Path('/content/DiffusionPen')
HF_REPO          = 'konnik/DiffusionPen'


def ensure_diffusionpen():
    if not DIFFUSIONPEN_DIR.exists():
        print('Cloning DiffusionPen...')
        subprocess.run(
            ['git', 'clone', 'https://github.com/koninik/DiffusionPen',
             str(DIFFUSIONPEN_DIR)],
            check=True,
        )
    if str(DIFFUSIONPEN_DIR) not in sys.path:
        sys.path.insert(0, str(DIFFUSIONPEN_DIR))
    os.chdir(DIFFUSIONPEN_DIR)


def ensure_weights(model_dir: Path):
    ema = model_dir / 'diffusionpen_iam_model_path' / 'models' / 'ema_ckpt.pt'
    if ema.exists():
        print(f'Weights already at {model_dir}')
        return
    print(f'Downloading DiffusionPen weights from HF ({HF_REPO})...')
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=HF_REPO,
        local_dir=str(model_dir),
        ignore_patterns=['*.md', 'saved_iam_data/*'],
    )
    print('Download complete.')


# ── Model loading ─────────────────────────────────────────────────────────────

def load_models(model_dir: Path, device: str):
    from types import SimpleNamespace
    import torch
    from unet import UNetModel
    from transformers import CanineTokenizer, CanineModel
    from diffusers import AutoencoderKL, DDIMScheduler

    args = SimpleNamespace(
        img_size=(64, 256), channels=4, emb_dim=320, num_heads=4,
        num_res_blocks=1, latent=True, unet='unet_latent', img_feat=True,
        interpolation=False, mix_rate=None, color=True, dataset='iam',
        level='word', sampling_mode='single_sampling',
        device=device, save_path=str(model_dir),
    )

    print('Loading CANINE text encoder...')
    tokenizer    = CanineTokenizer.from_pretrained('google/canine-c')
    text_encoder = CanineModel.from_pretrained('google/canine-c').to(device)
    text_encoder.eval()

    print('Loading VAE...')
    vae = AutoencoderKL.from_pretrained(
        'runwayml/stable-diffusion-v1-5', subfolder='vae'
    ).to(device)
    vae.eval()

    print('Building UNetModel...')
    # text_encoder passed here so UNet calls it internally in forward():
    #   context = self.text_encoder(**context).last_hidden_state
    # Therefore context must be the tokenizer output dict, NOT pre-computed embeddings.
    unet = UNetModel(
        image_size=args.img_size,
        in_channels=args.channels,
        model_channels=args.emb_dim,
        out_channels=args.channels,
        num_res_blocks=args.num_res_blocks,
        attention_resolutions=(1, 1),
        channel_mult=(1, 1),
        num_heads=args.num_heads,
        num_classes=339,
        context_dim=768,        # CANINE output dim — NOT emb_dim
        text_encoder=text_encoder,
        args=args,
    ).to(device)

    ema_path = model_dir / 'diffusionpen_iam_model_path' / 'models' / 'ema_ckpt.pt'
    ckpt  = torch.load(str(ema_path), map_location=device)
    state = ckpt.get('model', ckpt)
    missing, unexpected = unet.load_state_dict(state, strict=False)
    unet.eval()
    params = sum(p.numel() for p in unet.parameters()) / 1e6
    print(f'UNetModel loaded ({params:.0f}M params)'
          + (f' — {len(missing)} missing keys' if missing else ''))

    ddim = DDIMScheduler.from_pretrained(
        'runwayml/stable-diffusion-v1-5', subfolder='scheduler'
    )
    return tokenizer, text_encoder, vae, unet, ddim, args


# ── Generation ────────────────────────────────────────────────────────────────

def generate_batch(texts, writer_ids, tokenizer, text_encoder, vae, unet, ddim,
                   args, device, n_steps=50):
    import torch
    import numpy as np
    from PIL import Image

    ddim.set_timesteps(n_steps)
    B = len(texts)

    # Pass tokenizer output dict as context — UNet encodes it internally via CANINE
    tok = tokenizer(
        texts, padding='max_length', max_length=32,
        truncation=True, return_tensors='pt',
    ).to(device)

    y       = writer_ids.to(device)
    H_lat   = args.img_size[0] // 8
    W_lat   = args.img_size[1] // 8
    latents = torch.randn(B, args.channels, H_lat, W_lat, device=device)
    latents = latents * ddim.init_noise_sigma

    with torch.no_grad():
        for t in ddim.timesteps:
            t_batch    = t.expand(B).to(device)
            noise_pred = unet(latents, t_batch, context=tok, y=y)
            latents    = ddim.step(noise_pred, t, latents).prev_sample

        pixel = vae.decode(latents / 0.18215).sample   # [B, 3, 64, 256]
        pixel = (pixel.clamp(-1, 1) + 1) / 2

    imgs = []
    for img_t in pixel:
        arr = (img_t.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
        imgs.append(__import__('PIL').Image.fromarray(arr).convert('L'))
    return imgs


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic date images with DiffusionPen.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--n',           type=int, required=True,
                        help='Number of images to generate')
    parser.add_argument('--output',      type=str,
                        default='/content/drive/MyDrive/handwriting_distillation/dates_dataset',
                        help='Output directory (created if missing)')
    parser.add_argument('--model_dir',   type=str,
                        default='/content/drive/MyDrive/handwriting_distillation/diffusionpen_weights',
                        help='Where to store / find DiffusionPen weights')
    parser.add_argument('--batch_size',  type=int, default=8,
                        help='Images per GPU batch (T4: 8 ~ 10 GB VRAM)')
    parser.add_argument('--n_steps',     type=int, default=50,
                        help='DDIM denoising steps (fewer = faster, lower quality)')
    parser.add_argument('--year_start',  type=int, default=1990)
    parser.add_argument('--year_end',    type=int, default=2025)
    parser.add_argument('--seed',        type=int, default=42)
    args = parser.parse_args()

    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    if device == 'cpu':
        print('WARNING: no GPU found — generation will be very slow.')

    # Dirs
    out_dir   = Path(args.output)
    img_dir   = out_dir / 'images'
    csv_path  = out_dir / 'labels.csv'
    model_dir = Path(args.model_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Setup DiffusionPen
    ensure_diffusionpen()
    ensure_weights(model_dir)

    # Load models
    tokenizer, text_encoder, vae, unet, ddim, dp_args = load_models(model_dir, device)

    # Build date list
    rng   = random.Random(args.seed)
    items = build_items(args.n, args.year_start, args.year_end, rng)

    # Resume support
    done = set()
    if csv_path.exists():
        with open(csv_path, newline='', encoding='utf-8') as f:
            done = {row['filename'] for row in csv.DictReader(f)}
        print(f'Resuming: {len(done)} images already done')

    pad  = len(str(args.n))
    mode = 'a' if done else 'w'

    with open(csv_path, mode, newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not done:
            writer.writerow(['filename', 'text', 'format', 'day', 'month', 'year', 'writer_id'])

        batch = []
        for i, (d, fmt_name, date_str, wid) in enumerate(items, 1):
            fname = f'images/img_{i:0{pad}d}.png'
            if fname in done:
                continue
            batch.append((i, d, fmt_name, date_str, wid, fname))

            if len(batch) == args.batch_size or i == args.n:
                texts_b = [x[3] for x in batch]
                wids_b  = torch.tensor([x[4] for x in batch])
                imgs    = generate_batch(
                    texts_b, wids_b,
                    tokenizer, text_encoder, vae, unet, ddim, dp_args,
                    device, n_steps=args.n_steps,
                )
                for (idx, d_, fmt_, ds, wid_, fn), img in zip(batch, imgs):
                    img.save(str(out_dir / fn))
                    writer.writerow([fn, ds, fmt_, d_.day, d_.month, d_.year, wid_])
                f.flush()

                if i % 200 == 0 or i == args.n:
                    print(f'  {i:>{pad}}/{args.n}  last: "{date_str}" [{fmt_name}]')
                batch = []

    print(f'\nDone. {args.n} images → {out_dir}')
    print(f'Labels: {csv_path}')


if __name__ == '__main__':
    main()
