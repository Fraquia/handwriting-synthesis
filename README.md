# Handwriting Synthesis

Offline handwriting generation using [VATr](https://github.com/aimagelab/VATr)
(Vision Archetype Transformer — TPAMI 2024). Generates PNG images of handwritten text
conditioned on a writer's style, runnable on CPU or Colab free (T4).

## Quickstart

```bash
pip install -r requirements.txt
git submodule update --init --recursive
```

Download pretrained checkpoints (see [Setup](#setup)), then:

```python
from modern import Hand

hand = Hand()
hand.write(
    filename='outputs/hello.png',
    lines=['Hello, world!', 'This is synthetic handwriting.'],
    styles=['modern/style_samples/writer_01.png', 'modern/style_samples/writer_01.png'],
)
```

## Setup

1. **Clone with submodules**
   ```bash
   git clone --recurse-submodules <repo-url>
   ```

2. **Install deps**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download pretrained VATr checkpoints**
   ```bash
   # IAM-32 encoder/decoder
   gdown <IAM-32.pickle-gdrive-id> -O modern/third_party/VATr/files/IAM-32.pickle
   # ResNet-18 style encoder
   gdown <resnet18-gdrive-id> -O modern/third_party/VATr/files/resnet_18_pretrained.pth
   ```
   Checkpoint IDs are listed in `modern/third_party/VATr/README.md`.

## Fine-tuning on your own style

See `notebooks/colab_finetune.ipynb` for a Colab T4 workflow (~2–3 h) that fine-tunes
the decoder on 200–500 samples of your own handwriting.

```bash
python modern/finetune.py \
    --style_dir modern/style_samples/ \
    --epochs 50 \
    --batch_size 8 \
    --output modern/checkpoints/my_style.pt
```

## API

```python
Hand(checkpoint=None)
```

- `checkpoint`: path to a fine-tuned `.pt` file (optional; uses pretrained VATr by default)

```python
Hand.write(filename, lines, styles=None, bg_color='white', ink_color='black', dpi=150)
```

- `filename`: output path (`.png` or `.jpg`)
- `lines`: list of strings to render
- `styles`: list of reference image paths (one per line) or a single path for all lines
- `bg_color`, `ink_color`: background and ink colors (CSS name or hex)
- `dpi`: output resolution

## Legacy model (TF 1.6 / SVG)

The original Alex Graves RNN implementation is preserved in `legacy/`.
It generates SVG stroke-based output and requires Python 3.6 + TensorFlow 1.6.
See [`legacy/README_LEGACY.md`](legacy/README_LEGACY.md).

## References

- Bhunia et al., [Handwriting Transformers](https://arxiv.org/abs/2104.03964) (ICCV 2021)
- Nikolaidou et al., [VATr: Vecchia Archetype Transformer for Handwritten Text Recognition](https://arxiv.org/abs/2303.02995) (CVPR 2023)
- Graves, [Generating Sequences with Recurrent Neural Networks](https://arxiv.org/abs/1308.0850) (2013)
