"""Training-history plotting helpers."""
from __future__ import annotations

from typing import Iterable, Optional

import matplotlib.pyplot as plt


def plot_history(history, metrics: Optional[Iterable[str]] = None,
                 title: Optional[str] = None):
    """Plot loss and every available metric from a Keras ``History``.

    One subplot per metric, with the train curve and (if present) the matching
    ``val_`` curve overlaid. Pass ``metrics`` to restrict which keys are shown.

    Returns the matplotlib ``Figure``.
    """
    h = history.history if hasattr(history, "history") else dict(history)

    keys = [k for k in h if not k.startswith("val_")]
    if metrics is not None:
        wanted = list(metrics)
        keys = [k for k in keys if k in wanted]
    # Keep loss first for a consistent layout.
    keys = sorted(keys, key=lambda k: (k != "loss", k))
    if not keys:
        raise ValueError("No metrics found in history to plot.")

    n = len(keys)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, k in zip(axes, keys):
        ax.plot(h[k], marker="o", ms=3, label=f"train {k}")
        vk = "val_" + k
        if vk in h:
            ax.plot(h[vk], marker="o", ms=3, label=f"val {k}")
        ax.set_title(k.replace("_", " "))
        ax.set_xlabel("epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

    if title:
        fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig
