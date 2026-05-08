"""Dataset for fine-tuning VATr on a user's own handwriting.

Expected directory layout::

    style_dir/
        hello.png          # filename = text label
        world.png
        ...

Alternatively, provide a labels.csv in the folder::

    filename,text
    img_001.png,hello
    img_002.png,world

All images are expected to be word-level crops of handwritten text,
any resolution (they will be resized to 32 px height).
"""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


_SUPPORTED_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}


def _load_labels(folder: Path) -> list[tuple[Path, str]]:
    csv_path = folder / 'labels.csv'
    if csv_path.exists():
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            return [(folder / row['filename'], row['text']) for row in reader]
    # Fallback: derive label from filename stem
    pairs = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in _SUPPORTED_EXTS:
            pairs.append((p, p.stem))
    return pairs


def _img_to_tensor(path: Path, max_width: int = 192) -> torch.Tensor:
    img = Image.open(path).convert('L')
    h, w = 32, max(1, int(img.width * 32 / img.height))
    img = img.resize((w, 32), Image.BILINEAR)
    arr = np.array(img, dtype='float32')
    out = np.ones((32, max_width), dtype='float32') * 255
    out[:, : min(w, max_width)] = arr[:, : max_width]
    out = (255 - out) / 255.0
    return torch.tensor(out).unsqueeze(0)  # [1, 32, max_width]


class WriterDataset(Dataset):
    """Word-image dataset for lightweight VATr fine-tuning.

    Args:
        style_dir:   Folder with word images (see module docstring).
        num_examples: Number of style reference images per sample (≤ dataset size).
        max_width:   Pad/clip width for style images.
    """

    def __init__(self, style_dir: str | Path, num_examples: int = 15, max_width: int = 192):
        self.folder = Path(style_dir)
        self.pairs = _load_labels(self.folder)
        if not self.pairs:
            raise ValueError(f"No images found in {self.folder}")
        self.num_examples = min(num_examples, len(self.pairs))
        self.max_width = max_width

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        path, label = self.pairs[idx]
        img = _img_to_tensor(path, self.max_width)  # [1, 32, W]

        # Sample style references (excluding current item to avoid trivial copying)
        other_idxs = [i for i in range(len(self.pairs)) if i != idx]
        chosen = np.random.choice(other_idxs, self.num_examples, replace=len(other_idxs) < self.num_examples)
        style_imgs = torch.cat([_img_to_tensor(self.pairs[i][0], self.max_width) for i in chosen], dim=0)

        return {
            'img': img,            # [1, 32, W]  target image
            'label': label,
            'simg': style_imgs,    # [num_examples, 32, W]  style reference
        }
