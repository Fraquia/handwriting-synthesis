import warnings
from pathlib import Path

from .vatr_wrapper import VATrModel
from .inference import render

_DEFAULT_STYLE_DIR = Path(__file__).parent / 'style_samples'


class Hand:
    """High-level API for generating raster handwriting images.

    Usage::

        hand = Hand()
        hand.write('out.png', ['Hello world'], styles='path/to/writer/images/')

    Compatible with the legacy ``demo.Hand`` signature where possible.
    Legacy kwargs (biases, stroke_colors, stroke_widths) are accepted but ignored.
    """

    def __init__(self, checkpoint: str | Path | None = None):
        self._model = VATrModel(checkpoint_path=checkpoint)
        self._current_style_dir: Path | None = None

    def _ensure_style(self, style_dir: str | Path | None):
        style_dir = Path(style_dir) if style_dir else _DEFAULT_STYLE_DIR
        if style_dir != self._current_style_dir:
            self._model.set_style(style_dir)
            self._current_style_dir = style_dir

    def write(
        self,
        filename: str | Path,
        lines: list[str],
        styles: str | Path | list[str | Path] | None = None,
        bg_color: str = 'white',
        ink_color: str = 'black',
        dpi: int = 150,
        # legacy kwargs — accepted but ignored
        biases=None,
        stroke_colors=None,
        stroke_widths=None,
        **kwargs,
    ) -> Path:
        """Generate handwriting and save to *filename* (PNG or JPG).

        Args:
            filename:     Output path. Extension ``.svg`` triggers a warning and
                          is changed to ``.png`` automatically.
            lines:        List of strings to render (one image per line).
            styles:       Path to a folder of ≥1 writer reference images, or a
                          list of per-line folder paths.  Defaults to
                          ``modern/style_samples/``.
            bg_color:     Background colour (CSS name or hex).
            ink_color:    Ink colour (CSS name or hex).
            dpi:          Output resolution.
            biases:       Ignored (legacy SVG parameter).
            stroke_colors:Ignored (legacy SVG parameter).
            stroke_widths:Ignored (legacy SVG parameter).
        """
        for legacy_name, legacy_val in [
            ('biases', biases),
            ('stroke_colors', stroke_colors),
            ('stroke_widths', stroke_widths),
        ]:
            if legacy_val is not None:
                warnings.warn(
                    f"'{legacy_name}' is a legacy SVG parameter and is ignored by the "
                    "modern Hand.  Use legacy.demo for SVG output.",
                    DeprecationWarning,
                    stacklevel=2,
                )

        # Resolve style directory: use first entry if a list is provided
        if isinstance(styles, list):
            style_dir = styles[0]
        else:
            style_dir = styles

        self._ensure_style(style_dir)

        line_images = self._model.generate(lines)
        return render(
            line_images,
            filename=filename,
            bg_color=bg_color,
            ink_color=ink_color,
            dpi=dpi,
        )
