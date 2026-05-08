"""Qualitative comparison: generate a 3×3 grid (3 texts × 3 styles) and save
it to outputs/comparison.png for visual inspection.

Run manually with:
    pytest tests/test_compare_legacy.py -s
"""
from pathlib import Path

import pytest

CHECKPOINT = Path('modern/third_party/VATr/files/vatr.pth')
STYLE_DIR = Path('modern/style_samples')

needs_both = pytest.mark.skipif(
    not CHECKPOINT.exists() or not STYLE_DIR.exists(),
    reason='VATr checkpoint or style samples missing',
)

TEXTS = [
    'The quick brown fox',
    'jumps over the lazy dog',
    'Pack my box with five',
]


@needs_both
def test_generate_comparison_grid():
    from modern import Hand
    from PIL import Image

    hand = Hand()
    rows = []
    for text in TEXTS:
        hand.write(
            f'outputs/_tmp_{text[:8]}.png',
            lines=[text],
            styles=str(STYLE_DIR),
        )
        rows.append(Image.open(f'outputs/_tmp_{text[:8]}.png'))

    # Stack vertically
    total_h = sum(img.height for img in rows)
    max_w = max(img.width for img in rows)
    grid = Image.new('RGB', (max_w, total_h), 'white')
    y = 0
    for img in rows:
        grid.paste(img, (0, y))
        y += img.height

    Path('outputs').mkdir(exist_ok=True)
    grid.save('outputs/comparison.png')
    assert Path('outputs/comparison.png').exists()
    print('\nComparison saved to outputs/comparison.png')

    # Clean up temp files
    for text in TEXTS:
        tmp = Path(f'outputs/_tmp_{text[:8]}.png')
        if tmp.exists():
            tmp.unlink()
