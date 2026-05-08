"""Assemble per-line VATr images into a final multi-line PNG."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageFilter, ImageOps


def enhance(img: Image.Image) -> Image.Image:
    """Fix the low-contrast VATr output.

    VATr generates strokes with values in roughly [29, 128] on a white [255]
    background.  autocontrast stretches the range to [0, 255] and a mild
    unsharp-mask sharpens the stroke edges.
    """
    img_l = img.convert('L')
    img_l = ImageOps.autocontrast(img_l, cutoff=1)   # stretch histogram, ignore top/bottom 1%
    img_l = img_l.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3))
    return img_l


def colorize(img: Image.Image, ink_color: str, bg_color: str) -> Image.Image:
    """Convert a grayscale stroke image to colored ink on colored background."""
    ink = ImageColor.getrgb(ink_color)
    bg  = ImageColor.getrgb(bg_color)

    img_l = enhance(img)
    arr = np.array(img_l, dtype='float32') / 255.0

    result = np.zeros((*arr.shape, 3), dtype='uint8')
    for c in range(3):
        result[:, :, c] = (arr * bg[c] + (1 - arr) * ink[c]).astype('uint8')
    return Image.fromarray(result, 'RGB')


def stack_lines(
    line_images: list[Image.Image],
    line_padding: int = 8,
    page_padding: int = 24,
    bg_color: str = 'white',
    ink_color: str = 'black',
    scale: float = 6.0,
) -> Image.Image:
    """Stack line images vertically, upscale, and return a composite PIL image."""
    if not line_images:
        raise ValueError("No line images to stack.")

    colored = [colorize(img, ink_color, bg_color) for img in line_images]

    # Upscale: first nearest-neighbor (preserves crisp edges), then mild Lanczos smooth
    scaled = []
    for img in colored:
        new_w = max(1, int(img.width * scale))
        new_h = max(1, int(img.height * scale))
        # Two-step: NEAREST keeps strokes crisp at integer multiples, LANCZOS smooths
        img = img.resize((img.width * 2, img.height * 2), Image.NEAREST)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        scaled.append(img)

    max_w   = max(img.width for img in scaled)
    total_h = (
        2 * page_padding
        + sum(img.height for img in scaled)
        + line_padding * (len(scaled) - 1)
    )
    canvas_w = max_w + 2 * page_padding

    bg_rgb = ImageColor.getrgb(bg_color)
    canvas = Image.new('RGB', (canvas_w, total_h), bg_rgb)

    y = page_padding
    for img in scaled:
        canvas.paste(img, (page_padding, y))
        y += img.height + line_padding

    return canvas


def render(
    line_images: list[Image.Image],
    filename: str | Path,
    bg_color: str = 'white',
    ink_color: str = 'black',
    dpi: int = 150,
    scale: float = 6.0,
):
    """Render line images to a file.  Supports .png and .jpg."""
    filename = Path(filename)
    if filename.suffix.lower() == '.svg':
        import warnings
        warnings.warn(
            "SVG output is not supported by the modern Hand — use legacy.demo for SVG. "
            "Saving as PNG instead.",
            RuntimeWarning,
            stacklevel=3,
        )
        filename = filename.with_suffix('.png')

    composite = stack_lines(line_images, bg_color=bg_color, ink_color=ink_color, scale=scale)
    filename.parent.mkdir(parents=True, exist_ok=True)
    composite.save(str(filename), dpi=(dpi, dpi))
    return filename
