#!/usr/bin/env python3
"""Generate synthetic handwritten date images using VATr.

Usage examples:
    python generate_dates.py --n 1000
    python generate_dates.py --n 500 --output outputs/my_dates --seed 42
    python generate_dates.py --n 2000 --year_start 1990 --year_end 2024

Output layout:
    <output>/
        images/
            img_00001.png
            img_00002.png
            ...
        labels.csv   (columns: filename, text, format, day, month, year)

Requires:
    pip install -r requirements.txt
    # + VATr checkpoint in modern/third_party/VATr/files/vatr.pth
    # + resnet_18_pretrained.pth in the same folder
    # (see README.md for download instructions)
"""
import argparse
import csv
import random
import sys
from datetime import date, timedelta
from pathlib import Path

from PIL import Image

# ── Date generation ───────────────────────────────────────────────────────────

FORMATS = [
    ('DD/MM/YYYY', lambda d: f'{d.day:02d}/{d.month:02d}/{d.year:04d}'),
    ('DD-MM-YYYY', lambda d: f'{d.day:02d}-{d.month:02d}-{d.year:04d}'),
    ('DD MM YYYY', lambda d: f'{d.day:02d} {d.month:02d} {d.year:04d}'),
    ('DD/MM/YY',   lambda d: f'{d.day:02d}/{d.month:02d}/{d.year % 100:02d}'),
    ('DD-MM-YY',   lambda d: f'{d.day:02d}-{d.month:02d}-{d.year % 100:02d}'),
    ('DD MM YY',   lambda d: f'{d.day:02d} {d.month:02d} {d.year % 100:02d}'),
]


def random_date(year_start: int, year_end: int, rng: random.Random) -> date:
    start = date(year_start, 1, 1)
    end = date(year_end, 12, 31)
    delta = (end - start).days
    return start + timedelta(days=rng.randint(0, delta))


def build_date_list(n: int, year_start: int, year_end: int, rng: random.Random):
    """Return list of (date_obj, format_name, date_string)."""
    items = []
    for _ in range(n):
        d = random_date(year_start, year_end, rng)
        fmt_name, fmt_fn = rng.choice(FORMATS)
        items.append((d, fmt_name, fmt_fn(d)))
    return items


# ── Style rotation ────────────────────────────────────────────────────────────

def find_style_dirs(user_style_dir: str | None) -> list[Path]:
    """Return a list of style folders to cycle through."""
    if user_style_dir:
        p = Path(user_style_dir)
        if not p.is_dir():
            sys.exit(f'Error: --style_dir "{p}" is not a directory.')
        # If it contains subfolders, use each subfolder as a separate style
        subdirs = [x for x in p.iterdir() if x.is_dir()]
        return subdirs if subdirs else [p]

    # Fall back to VATr built-in IAM style samples
    builtin = Path('modern/third_party/VATr/files/style_samples')
    if builtin.exists():
        subdirs = sorted(x for x in builtin.iterdir() if x.is_dir())
        if subdirs:
            return subdirs
        return [builtin]

    sys.exit(
        'No style samples found. Either:\n'
        '  • Place writer images in modern/style_samples/\n'
        '  • Pass --style_dir /path/to/your/images\n'
        '  • Make sure the VATr submodule is initialised (git submodule update --init)'
    )


# ── Image rendering ───────────────────────────────────────────────────────────

def render_single(pil_img: Image.Image, scale: float = 6.0, binarize: bool = False) -> Image.Image:
    """Post-process a raw 32-px-tall VATr image."""
    from PIL import ImageFilter, ImageOps
    img = pil_img.convert('L')
    # Fix low contrast: VATr strokes are faint, stretch to full range
    img = ImageOps.autocontrast(img, cutoff=1)
    img = img.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3))
    if binarize:
        import numpy as np
        arr = np.array(img)
        # Otsu threshold
        threshold = int(arr.mean())
        img = img.point(lambda p: 0 if p < threshold else 255, '1').convert('L')
    # Two-step upscale: NEAREST first (crisp), then LANCZOS (smooth)
    w = max(1, int(img.width * scale))
    h = max(1, int(img.height * scale))
    img = img.resize((img.width * 2, img.height * 2), Image.NEAREST)
    img = img.resize((w, h), Image.LANCZOS)
    return img.convert('RGB')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic handwritten date images.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--n',           type=int,   required=True,
                        help='Number of date images to generate')
    parser.add_argument('--output',      type=str,   default='outputs/dates',
                        help='Output directory (created if missing)')
    parser.add_argument('--checkpoint',  type=str,   default=None,
                        help='Path to vatr.pth  (default: modern/third_party/VATr/files/vatr.pth)')
    parser.add_argument('--style_dir',   type=str,   default=None,
                        help='Folder of writer reference images (default: VATr built-in IAM styles)')
    parser.add_argument('--year_start',  type=int,   default=2000,
                        help='Earliest year for generated dates')
    parser.add_argument('--year_end',    type=int,   default=2025,
                        help='Latest year for generated dates')
    parser.add_argument('--scale',       type=float, default=6.0,
                        help='Upscale factor applied to raw 32-px VATr output (default 6 → 192px tall)')
    parser.add_argument('--binarize',    action='store_true',
                        help='Apply Otsu binarization for crisp black/white strokes')
    parser.add_argument('--seed',        type=int,   default=None,
                        help='Random seed for reproducibility')
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # ── Setup output dirs ─────────────────────────────────────────────────────
    out_dir   = Path(args.output)
    img_dir   = out_dir / 'images'
    csv_path  = out_dir / 'labels.csv'
    img_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────────────
    print('Loading VATr model…')
    sys.path.insert(0, str(Path(__file__).parent))
    from modern.vatr_wrapper import VATrModel
    model = VATrModel(checkpoint_path=args.checkpoint)

    # ── Style dirs ────────────────────────────────────────────────────────────
    style_dirs = find_style_dirs(args.style_dir)
    print(f'Using {len(style_dirs)} writer style(s): {[str(s) for s in style_dirs]}')

    # ── Generate date list ────────────────────────────────────────────────────
    items = build_date_list(args.n, args.year_start, args.year_end, rng)
    pad   = len(str(args.n))

    # ── Write CSV + images ────────────────────────────────────────────────────
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'text', 'format', 'day', 'month', 'year'])

        current_style = None
        for i, (d, fmt_name, date_str) in enumerate(items, 1):
            # Rotate writer style on every image for maximum diversity
            style_dir = style_dirs[i % len(style_dirs)]
            if style_dir != current_style:
                model.set_style(style_dir)
                current_style = style_dir

            pil_images = model.generate([date_str])
            img = render_single(pil_images[0], scale=args.scale, binarize=args.binarize)

            filename = f'img_{i:0{pad}d}.png'
            img.save(str(img_dir / filename))

            writer.writerow([
                f'images/{filename}',
                date_str,
                fmt_name,
                d.day,
                d.month,
                d.year,
            ])

            if i % 50 == 0 or i == args.n:
                print(f'  {i:>{pad}}/{args.n}  last: "{date_str}" [{fmt_name}]')

    print(f'\nDone. {args.n} images saved to {out_dir}/')
    print(f'Labels: {csv_path}')


if __name__ == '__main__':
    main()
