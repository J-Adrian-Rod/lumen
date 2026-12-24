"""Phase 3 tests: procedural night sky, projection masking, and margin optimization."""

from __future__ import annotations

import pytest

from lumen.evaluation import evaluate_margins, select_optimal_margin
from lumen.rendering import erode_mask, night_sky, project
from lumen.segmentation import read
from lumen.templates import generate_synthetic_dataset


def test_night_sky_reproducible_and_nonzero():
    art1 = night_sky(seed=7)
    art2 = night_sky(seed=7)
    assert art1.shape == (600, 800, 3)
    assert art1.dtype == "uint8"
    assert (art1 == art2).all()
    assert art1.min() >= 1


def test_project_respects_mask_and_erosion(tmp_path):
    generate_synthetic_dataset(tmp_path)
    photo = read(tmp_path / "samples" / "A_front.jpg")
    art = night_sky()

    _, mask0, out0 = project(photo, art, margin=0)
    _, mask1, out1 = project(photo, art, margin=1)

    assert not out0[mask0 == 0].any()
    assert not out1[mask1 == 0].any()
    assert (mask1 > 0).sum() < (mask0 > 0).sum()

    with pytest.raises(ValueError):
        erode_mask(mask0, margin=-1)


def test_margin_optimization_66_observations_selects_1px(tmp_path):
    generate_synthetic_dataset(tmp_path)
    views = sorted(p.stem for p in (tmp_path / "samples").glob("*.jpg"))
    art = night_sky()

    metrics = evaluate_margins(
        views,
        art=art,
        margins=range(11),
        samples_dir=tmp_path / "samples",
        reference_dir=tmp_path / "reference",
    )
    assert len(metrics) == 66

    summary, best = select_optimal_margin(metrics, max_spill=0.1, min_coverage=97.0)
    assert best == 1
    row1 = summary.loc[summary["Margin (px)"] == 1].iloc[0]
    assert row1["Mean_Spill"] == pytest.approx(0.0, abs=1e-6)
    assert row1["Mean_Coverage"] == pytest.approx(98.16, abs=0.05)
    assert row1["Min_Coverage"] == pytest.approx(97.94, abs=0.05)
    assert bool(row1["Pass"]) is True
    assert summary["Pass"].sum() == 1
