"""CPU inference smoke tests.

These tests require the VATr checkpoint and ≥1 style sample to be present.
They are skipped automatically if the checkpoint is missing, so CI without
the large model files still passes.
"""
import os
import time
from pathlib import Path

import pytest

CHECKPOINT = Path('modern/third_party/VATr/files/vatr.pth')
STYLE_DIR = Path('modern/style_samples')

needs_checkpoint = pytest.mark.skipif(
    not CHECKPOINT.exists(), reason='VATr checkpoint not downloaded'
)
needs_style = pytest.mark.skipif(
    not STYLE_DIR.exists() or not any(STYLE_DIR.iterdir()),
    reason='No style samples in modern/style_samples/'
)


@needs_checkpoint
@needs_style
def test_hand_write_produces_png(tmp_path):
    from modern import Hand
    out = tmp_path / 'out.png'
    hand = Hand()
    hand.write(str(out), lines=['Hello'], styles=str(STYLE_DIR))
    assert out.exists(), 'Output PNG was not created'
    assert out.stat().st_size > 5_000, 'Output PNG is suspiciously small (<5 KB)'


@needs_checkpoint
@needs_style
def test_hand_write_latency_cpu(tmp_path):
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')  # force CPU
    from modern import Hand
    out = tmp_path / 'latency.png'
    hand = Hand()
    start = time.time()
    hand.write(str(out), lines=['Hello world'], styles=str(STYLE_DIR))
    elapsed = time.time() - start
    assert elapsed < 60, f'CPU inference took {elapsed:.1f}s — exceeds 60s limit'


@needs_checkpoint
@needs_style
def test_legacy_kwargs_accepted_without_crash(tmp_path):
    """biases / stroke_colors / stroke_widths must not raise, only warn."""
    import warnings
    from modern import Hand
    out = tmp_path / 'legacy.png'
    hand = Hand()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        hand.write(
            str(out),
            lines=['Test'],
            styles=str(STYLE_DIR),
            biases=[0.75],
            stroke_colors=['black'],
            stroke_widths=[1.5],
        )
    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert len(dep_warnings) >= 3, 'Expected DeprecationWarning for each legacy kwarg'


@needs_checkpoint
@needs_style
def test_svg_extension_triggers_warning_and_saves_png(tmp_path):
    import warnings
    from modern import Hand
    out = tmp_path / 'output.svg'
    hand = Hand()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        saved = hand.write(str(out), lines=['Hi'], styles=str(STYLE_DIR))
    runtime_warnings = [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert runtime_warnings, 'Expected RuntimeWarning for .svg extension'
    assert saved.suffix == '.png'
    assert saved.exists()
