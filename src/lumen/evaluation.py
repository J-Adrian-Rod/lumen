"""Projection spill/coverage metrics, margin optimization, and full benchmark runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Tuple

import cv2 as cv
import numpy as np
import pandas as pd

from .geometry import evaluate_alignment
from .rendering import night_sky, project
from .segmentation import evaluate_contrast_sweep, evaluate_views_thresholding, read
from .templates import generate_synthetic_dataset


def measure_projection(
    view: str,
    margin: int,
    art: np.ndarray,
    samples_dir: Path | str = "samples",
    reference_dir: Path | str = "reference",
) -> list[str | int | float]:
    """Measure projection spill (%) and wall coverage (%) against a ground-truth mask."""
    photo = read(Path(samples_dir) / f"{view}.jpg")
    ref_img = cv.imread(str(Path(reference_dir) / f"{view}.png"), cv.IMREAD_GRAYSCALE)
    if ref_img is None:
        raise FileNotFoundError(f"Missing reference mask for {view}")
    ref = ref_img > 0
    _, _, output = project(photo, art, margin)
    lit = output.any(axis=2)
    assert lit.any() and ref.any()
    spill = float((lit & ~ref).sum() / lit.sum())
    coverage = float((lit & ref).sum() / ref.sum())
    return [view, margin, 100.0 * spill, 100.0 * coverage]


def evaluate_margins(
    views: Iterable[str],
    art: np.ndarray,
    margins: Iterable[int] = range(11),
    samples_dir: Path | str = "samples",
    reference_dir: Path | str = "reference",
) -> pd.DataFrame:
    """Sweep safety margins across views and return per-observation spill and coverage."""
    rows = [
        measure_projection(v, m, art=art, samples_dir=samples_dir, reference_dir=reference_dir)
        for v in views
        for m in margins
    ]
    return pd.DataFrame(rows, columns=["View", "Margin (px)", "Spill (%)", "Coverage (%)"])


def select_optimal_margin(
    metrics: pd.DataFrame,
    max_spill: float = 0.1,
    min_coverage: float = 97.0,
) -> Tuple[pd.DataFrame, int | None]:
    """Aggregate margin metrics and select the margin maximizing mean coverage under constraints.

    Constraints: ``Max_Spill <= max_spill`` (percentage points) and
    ``Min_Coverage >= min_coverage`` (percentage points).
    """
    summary = metrics.groupby("Margin (px)", as_index=False).agg(
        Mean_Spill=("Spill (%)", "mean"),
        Mean_Coverage=("Coverage (%)", "mean"),
        Max_Spill=("Spill (%)", "max"),
        Min_Coverage=("Coverage (%)", "min"),
    )
    summary["Pass"] = (summary["Max_Spill"] <= max_spill) & (summary["Min_Coverage"] >= min_coverage)
    feasible = summary[summary["Pass"]].sort_values(
        ["Mean_Coverage", "Margin (px)"], ascending=[False, True]
    )
    best = None if feasible.empty else int(feasible.iloc[0]["Margin (px)"])
    return summary, best


def run_synthetic_benchmarks(
    work_dir: Path | str,
    save_results_dir: Path | str | None = None,
    max_spill: float = 0.1,
    min_coverage: float = 97.0,
) -> dict[str, Any]:
    """Run the full Phase 1–4 synthetic benchmark suite and optionally export CSVs."""
    root = Path(work_dir)
    generate_synthetic_dataset(root)

    samples_dir = root / "samples"
    reference_dir = root / "reference"
    views = sorted(p.stem for p in samples_dir.glob("*.jpg"))
    art = night_sky()

    comparison = evaluate_views_thresholding(samples_dir, reference_dir)

    front_gray = cv.cvtColor(read(samples_dir / "A_front.jpg"), cv.COLOR_BGR2GRAY)
    front_truth = cv.imread(str(reference_dir / "A_front.png"), cv.IMREAD_GRAYSCALE)
    contrast_df, _ = evaluate_contrast_sweep(front_gray, front_truth)

    projection_metrics = evaluate_margins(
        views, art=art, margins=range(11), samples_dir=samples_dir, reference_dir=reference_dir
    )
    margin_summary, best_margin = select_optimal_margin(
        projection_metrics, max_spill=max_spill, min_coverage=min_coverage
    )
    trial_margin = best_margin if best_margin is not None else 0

    alignment = evaluate_alignment(
        views, samples_dir=samples_dir, reference_dir=reference_dir, art=art, margin=trial_margin
    )

    if save_results_dir is not None:
        out = Path(save_results_dir)
        out.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(out / "comparison.csv", index=False)
        contrast_df.to_csv(out / "contrast.csv", index=False)
        projection_metrics.to_csv(out / "projection_metrics.csv", index=False)
        margin_summary.to_csv(out / "margin_summary.csv", index=False)
        alignment.to_csv(out / "alignment.csv", index=False)

    return {
        "views": views,
        "comparison": comparison,
        "contrast": contrast_df,
        "projection_metrics": projection_metrics,
        "margin_summary": margin_summary,
        "best_margin": best_margin,
        "alignment": alignment,
    }
