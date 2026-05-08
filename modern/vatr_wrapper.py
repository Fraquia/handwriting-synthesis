import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

VATR_DIR = Path(__file__).parent / 'third_party' / 'VATr'
DEFAULT_CHECKPOINT = VATR_DIR / 'files' / 'vatr.pth'


@contextmanager
def _vatr_cwd():
    """VATr uses bare relative paths like 'files/unifont.pickle'.
    Temporarily change CWD and sys.path so all its imports resolve correctly."""
    prev_cwd = os.getcwd()
    prev_path = sys.path.copy()
    try:
        os.chdir(VATR_DIR)
        if str(VATR_DIR) not in sys.path:
            sys.path.insert(0, str(VATR_DIR))
        yield
    finally:
        os.chdir(prev_cwd)
        sys.path[:] = prev_path


def _load_vatr_writer(checkpoint_path: Path, device: str):
    with _vatr_cwd():
        from generator import VATr_writer, FakeArgs  # noqa: local import
        args = FakeArgs()
        args.device = device
        writer = VATr_writer(str(checkpoint_path), args)
    return writer


class VATrModel:
    """Thin wrapper around VATr_writer that handles CWD, PIL I/O, and CPU fallback."""

    def __init__(self, checkpoint_path=None, device=None):
        import torch
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if checkpoint_path is None:
            checkpoint_path = DEFAULT_CHECKPOINT
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"VATr checkpoint not found: {checkpoint_path}\n"
                "Download it from the Google Drive folder listed in "
                "modern/third_party/VATr/README.md and place it at that path."
            )
        self.device = device
        with _vatr_cwd():
            from generator import VATr_writer, FakeArgs
            args = FakeArgs()
            args.device = device
            self._writer = VATr_writer(str(checkpoint_path), args)

    def set_style(self, style_dir: str | Path):
        """Point the model at a folder of ≥15 reference writer images (PNG/JPG, any size)."""
        style_dir = Path(style_dir).resolve()  # absolute — survives _vatr_cwd() chdir
        if not style_dir.is_dir():
            raise ValueError(f"style_dir must be a directory: {style_dir}")
        imgs = list(style_dir.iterdir())
        if len(imgs) < 1:
            raise ValueError(f"style_dir is empty: {style_dir}")
        with _vatr_cwd():
            from data.dataset import FolderDataset
            self._writer.style_dataset = FolderDataset(
                str(style_dir),
                num_examples=min(15, len(imgs)),
            )

    def generate(self, texts: list[str]) -> list[Image.Image]:
        """Generate one grayscale PIL image per text string.

        Each image is 32 px tall; width scales with text length.
        """
        if self._writer.style_dataset is None:
            raise RuntimeError("Call set_style(style_dir) before generate().")
        with _vatr_cwd():
            arrays = self._writer.generate(texts)
        return [Image.fromarray(arr).convert('L') for arr in arrays]
