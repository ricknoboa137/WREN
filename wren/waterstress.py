"""Label a (predicted) NDMI moisture image into water-stress classes.

This is the final product of the forecasting pipeline: given a predicted future
NDMI image (same spatial shape as the field, null outside), classify every
in-field pixel as drought / water-stress / healthy so the stressed sections of
the field can be marked.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from . import config as C


def classify(ndmi: np.ndarray, valid_mask: Optional[np.ndarray] = None,
             thresholds: Sequence[float] = C.WATER_STRESS_THRESHOLDS,
             null_label: int = C.WATER_STRESS_NULL) -> np.ndarray:
    """Map a 2-D NDMI image to integer water-stress classes.

    With the default two thresholds the classes are ``0`` (drought / severe),
    ``1`` (water stress), ``2`` (no stress / healthy). Pixels outside the field
    (``valid_mask == False``, or ``NaN`` in ``ndmi``) get ``null_label``.
    """
    classes = np.digitize(np.nan_to_num(ndmi, nan=-np.inf), bins=list(thresholds)).astype(int)
    null = ~np.isfinite(ndmi)
    if valid_mask is not None:
        null |= ~valid_mask
    classes[null] = null_label
    return classes


def class_fractions(classes: np.ndarray,
                    labels: Sequence[str] = C.WATER_STRESS_LABELS,
                    null_label: int = C.WATER_STRESS_NULL) -> Dict[str, float]:
    """Fraction of in-field pixels in each class (ignores null pixels)."""
    valid = classes != null_label
    total = int(valid.sum())
    if total == 0:
        return {lbl: 0.0 for lbl in labels}
    return {lbl: float((classes == k).sum()) / total for k, lbl in enumerate(labels)}


def plot_stress_map(classes: np.ndarray, ax=None,
                    labels: Sequence[str] = C.WATER_STRESS_LABELS,
                    colors: Sequence[str] = C.WATER_STRESS_COLORS,
                    null_label: int = C.WATER_STRESS_NULL, title: Optional[str] = None):
    """Render a water-stress class map with a discrete legend (null = transparent)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    cmap = ListedColormap(list(colors))
    norm = BoundaryNorm(np.arange(-0.5, len(labels) + 0.5, 1), cmap.N)
    masked = np.ma.masked_where(classes == null_label, classes)
    ax.imshow(masked, cmap=cmap, norm=norm, interpolation="nearest")
    ax.axis("off")
    if title:
        ax.set_title(title)
    ax.legend(handles=[Patch(facecolor=colors[k], label=lbl) for k, lbl in enumerate(labels)],
              loc="upper right", fontsize=8, framealpha=0.9)
    return ax
