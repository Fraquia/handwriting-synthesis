![](img/banner.svg)
# Handwriting Synthesis (Legacy — TF 1.6)

> **Note:** This is the original TensorFlow 1.6 code, preserved for reference.
> The active project now lives in `../modern/` and generates raster images (PNG) via VATr.
> See `../README.md` for the modern quickstart.

Implementation of the handwriting synthesis experiments in the paper
[Generating Sequences with Recurrent Neural Networks](https://arxiv.org/abs/1308.0850) by Alex Graves.

Web demo: <https://seanvasquez.com/handwriting-generation/>

## Requirements

Requires **Python 3.6** and TensorFlow 1.6 (not compatible with TF 2.x or Python 3.7+).

```bash
python3.6 -m venv venv-legacy
source venv-legacy/bin/activate
pip install -r ../requirements-legacy.txt
```

## Usage

Run all commands from inside the `legacy/` directory so flat imports resolve correctly.

```python
# cd legacy/  first!
from demo import Hand

hand = Hand()
hand.write(
    filename='img/usage_demo.svg',
    lines=[
        "Now this is a story all about how",
        "My life got flipped turned upside down",
    ],
    biases=[.75, .75],
    styles=[9, 9],
    stroke_colors=['red', 'blue'],
    stroke_widths=[1, 2]
)
```

![](img/usage_demo.svg)

Parameters:

- **biases**: legibility (0.0 = chaotic, 1.0+ = neat)
- **styles**: writer style index 0–30 (from IAM dataset)

## Training from scratch

Download the [IAM On-Line Handwriting Database](http://www.fki.inf.unibe.ch/databases/iam-on-line-handwriting-database) (free registration), follow `data/raw/readme.md`, then:

```bash
cd legacy/
python prepare_data.py   # XML → NumPy arrays (~2 min)
python rnn.py            # ~2 days on Tesla K80
```

## Demonstrations

### Demo #1 — fixed style, fixed bias
**Smash Mouth – All Star**
![](img/all_star.svg)

### Demo #2 — varying style, fixed bias
**Vanessa Carlton – A Thousand Miles**
![](img/downtown.svg)

### Demo #3 — fixed style, varying bias
**Leonard Cohen – Hallelujah**
![](img/give_up.svg)
