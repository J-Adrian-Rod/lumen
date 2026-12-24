"""Phase 1–2 tests: template geometry, synthetic dataset, segmentation, and opening detection."""

from __future__ import annotations

import cv2 as cv
import numpy as np
import pytest

from lumen.detection import batch, count_features, detect
from lumen.segmentation import (
    evaluate_contrast_sweep,
    evaluate_views_thresholding,
    fixed_mask,
    iou,
    otsu,
    read,
)
from lumen.templates import EXPECTED_OPENINGS, design, generate_synthetic_dataset, render_cutout_svg


def test_design_geometries_and_svgs():
    pts_a, boxes_a = design("A")
    pts_b, boxes_b = design("B")
    assert pts_a.shape == (5, 2)
    assert len(boxes_a) == 3  # 2 windows + 1 door
    assert pts_b.shape == (4, 2)
    assert len(boxes_b) == 5  # 4 windows + 1 door

    svg_a = render_cutout_svg("A")
    svg_b = render_cutout_svg("B")
    assert 'width="155.0mm"' in svg_a and 'height="122.5mm"' in svg_a
    assert 'width="117.5mm"' in svg_b and 'height="150.0mm"' in svg_b

    with pytest.raises(ValueError):
        design("C")


def test_synthetic_dataset_and_otsu_vs_fixed(tmp_path):
    generate_synthetic_dataset(tmp_path)
    samples = sorted((tmp_path / "samples").glob("*.jpg"))
    assert len(samples) == 6
    assert (tmp_path / "capture.csv").exists()

    report = evaluate_views_thresholding(tmp_path / "samples", tmp_path / "reference")
    assert len(report) == 6
    # Otsu should achieve >99.8% IoU on all six views including dim views
    assert (report["Otsu IoU"] > 0.998).all()
    # Fixed cutoff 128 collapses on dim views
    dim_rows = report[report["View"].str.endswith("_dim")]
    assert (dim_rows["Fixed IoU"] < 0.01).all()


def test_contrast_sweep_matches_phase4_findings(tmp_path):
    generate_synthetic_dataset(tmp_path)
    front_gray = cv.cvtColor(read(tmp_path / "samples" / "A_front.jpg"), cv.COLOR_BGR2GRAY)
    truth = cv.imread(str(tmp_path / "reference" / "A_front.png"), cv.IMREAD_GRAYSCALE)

    df, masks = evaluate_contrast_sweep(front_gray, truth)
    assert len(df) == 5
    assert len(masks) == 5
    # At 0.4 and 0.2 contrast, fixed cutoff 128 yields 0.0 IoU while Otsu exceeds 0.9999
    low_contrast = df[df["Contrast"] <= 0.4]
    assert (low_contrast["Fixed IoU"] == 0.0).all()
    assert (df["Otsu IoU"] > 0.9999).all()


def test_detect_all_six_synthetic_opening_counts(tmp_path):
    generate_synthetic_dataset(tmp_path)
    for path in sorted((tmp_path / "samples").glob("*.jpg")):
        result = detect(read(path), method="otsu")
        counts = count_features(result)
        expected = EXPECTED_OPENINGS[path.name[0]]
        assert counts == expected, f"Mismatch on {path.name}: {counts} vs {expected}"


def test_detect_rejects_blank_or_border_touching_images():
    blank = np.zeros((300, 400, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="No bright region"):
        detect(blank)

    full_white = np.full((300, 400, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="dark margins"):
        detect(full_white)


def test_batch_exports_artifacts_and_counts(tmp_path):
    generate_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "batch_out"
    rows = batch(tmp_path / "samples", method="otsu", output_dir=out_dir, verbose=False)
    assert len(rows) == 6
    assert (out_dir / "counts.csv").exists()
    assert (out_dir / "A_front.jpg_overlay.png").exists()
    assert (out_dir / "A_front.jpg_surface.png").exists()
    assert (out_dir / "A_front.jpg.json").exists()


def test_iou_edge_cases():
    empty = np.zeros((10, 10), dtype=np.uint8)
    assert iou(empty, empty) == 1.0
    a = np.zeros((10, 10), dtype=np.uint8)
    a[:5, :5] = 255
    assert iou(a, a) == 1.0
    assert iou(a, empty) == 0.0
    assert fixed_mask(a, 128).max() == 255
    _, otsu_mask = otsu(a)
    assert iou(otsu_mask, a) == 1.0
