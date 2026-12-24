"""Matplotlib plotting helpers matching LUMEN's Phase 4 visual styling."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def configure_matplotlib() -> None:
    """Apply LUMEN's clean matplotlib styling defaults."""
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.size": 10,
            "axes.titlecolor": "#17334b",
        }
    )


def show(show_plot: bool = True, **images: np.ndarray) -> plt.Figure:
    """Display one or more BGR or grayscale images on a fixed 0–255 scale."""
    cols = min(3, len(images)) if len(images) != 4 else 2
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3.8 * cols, 3.25 * rows),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, (label, img) in zip(axes.flat, images.items()):
        pixels = img if img.ndim == 2 else cv.cvtColor(img, cv.COLOR_BGR2RGB)
        ax.imshow(pixels, cmap="gray", vmin=0, vmax=255)
        ax.set_title(label.replace("_", " "), loc="left")
    if show_plot:
        plt.show()
    return fig


def plot_histogram(
    series: Sequence[Tuple[str, np.ndarray, str]],
    cutoff: float | None = None,
    show_plot: bool = True,
) -> plt.Figure:
    """Plot pixel intensity histograms with an optional vertical threshold marker."""
    fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
    for label, arr, color in series:
        ax.hist(
            arr.ravel(),
            bins=256,
            range=(0, 256),
            color=color,
            alpha=0.76,
            label=label,
            histtype="stepfilled",
        )
    if cutoff is not None:
        ax.axvline(cutoff, color="#b03751", ls="--", lw=2, label=f"Cutoff {cutoff}")
    ax.set(xlim=(0, 255), xlabel="Intensity  /  black to white", ylabel="Pixel count")
    ax.set_title("Brightness distribution", loc="left")
    ax.legend(frameon=False)
    if show_plot:
        plt.show()
    return fig


def plot_contrast_curve(
    contrast_df: pd.DataFrame,
    fixed_threshold: int = 128,
    show_plot: bool = True,
) -> plt.Figure:
    """Plot fixed vs. Otsu IoU across contrast multipliers."""
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    for col, label, color, style in [
        ("Fixed IoU", f"Fixed at {fixed_threshold}", "#be5034", "o-"),
        ("Otsu IoU", "Otsu", "#087875", "s--"),
    ]:
        ax.plot(contrast_df["Contrast"], contrast_df[col], style, color=color, label=label, lw=2)
    ax.set(
        xlabel="Contrast multiplier",
        ylabel="Mask IoU",
        ylim=(-0.04, 1.06),
        xticks=list(contrast_df["Contrast"]),
    )
    ax.set_title("Segmentation performance vs. contrast", loc="left")
    ax.grid(alpha=0.18)
    ax.legend()
    if show_plot:
        plt.show()
    return fig


def plot_margin_curves(
    summary: pd.DataFrame,
    best_margin: int | None = None,
    max_spill: float = 0.1,
    min_coverage: float = 97.0,
    show_plot: bool = True,
) -> plt.Figure:
    """Plot spill and surface coverage curves across erosion margins."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    for ax, metric, worst, limit in zip(
        axes, ["Spill", "Coverage"], ["Max", "Min"], [max_spill, min_coverage]
    ):
        for tag, style, color in [("Mean", "o-", "#137c82"), (worst, "x--", "#743c98")]:
            ax.plot(summary["Margin (px)"], summary[f"{tag}_{metric}"], style, color=color, label=tag)
        ax.axhline(limit, ls=":", color="#bd4e2a", label="Target")
        if best_margin is not None:
            ax.axvspan(best_margin - 0.18, best_margin + 0.18, alpha=0.12, color="green")
        ax.set(xlabel="Margin (px)", ylabel=f"{metric} (%)", xticks=list(summary["Margin (px)"]))
        ax.set_title(f"{metric} vs. margin", loc="left")
        ax.legend(fontsize=8)
    if show_plot:
        plt.show()
    return fig
