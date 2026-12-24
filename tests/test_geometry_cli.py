"""Phase 4 tests: homography alignment, opening-center RMSE, and CLI execution."""

from __future__ import annotations

import pytest

from lumen.cli import main as cli_main
from lumen.evaluation import run_synthetic_benchmarks
from lumen.geometry import align, evaluate_alignment
from lumen.rendering import night_sky
from lumen.segmentation import read
from lumen.templates import generate_synthetic_dataset


def test_homography_alignment_reduces_angled_rmse_below_1px(tmp_path):
    generate_synthetic_dataset(tmp_path)
    views = sorted(p.stem for p in (tmp_path / "samples").glob("*.jpg"))
    art = night_sky()

    df = evaluate_alignment(
        views,
        samples_dir=tmp_path / "samples",
        reference_dir=tmp_path / "reference",
        art=art,
        margin=1,
    )
    by_view = df.set_index("View")

    # Matches Phase 4 benchmark: A_angle 71.71 -> 0.93 px, B_angle 49.65 -> 0.88 px
    assert by_view.loc["A_angle", "Rectangle RMSE (px)"] > 70.0
    assert by_view.loc["A_angle", "Perspective RMSE (px)"] < 1.0
    assert by_view.loc["B_angle", "Rectangle RMSE (px)"] > 48.0
    assert by_view.loc["B_angle", "Perspective RMSE (px)"] < 1.0


def test_align_rejects_mismatched_template(tmp_path):
    generate_synthetic_dataset(tmp_path)
    pic_a = read(tmp_path / "samples" / "A_angle.jpg")
    art = night_sky()
    # Building A has 5 corners; asking for template B (4 corners) should raise ValueError
    with pytest.raises(ValueError, match="Unexpected corner count"):
        align(pic_a, "B", art=art, margin=1)


def test_run_synthetic_benchmarks_and_cli(tmp_path):
    bench_dir = tmp_path / "bench"
    rc = cli_main(["benchmark", "--output-dir", str(bench_dir), "--export-kit"])
    assert rc == 0
    assert (bench_dir / "LUMEN_Test_Kit.zip").exists()
    for csv_name in (
        "comparison.csv",
        "contrast.csv",
        "projection_metrics.csv",
        "margin_summary.csv",
        "alignment.csv",
    ):
        assert (bench_dir / "results" / csv_name).exists()
    assert (bench_dir / "results" / "A_angle_aligned.png").exists()
    assert (bench_dir / "results" / "B_angle_aligned.png").exists()

    batch_out = tmp_path / "batch_out"
    rc_batch = cli_main(
        ["batch", str(bench_dir / "samples"), "--output-dir", str(batch_out), "--align"]
    )
    assert rc_batch == 0
    assert (batch_out / "counts.csv").exists()
    assert (batch_out / "A_angle.jpg_aligned.png").exists()

    kit_dir = tmp_path / "kit"
    rc_kit = cli_main(["export-kit", "--output-dir", str(kit_dir)])
    assert rc_kit == 0
    assert (kit_dir / "templates" / "cutout_A.svg").exists()
    assert (kit_dir / "templates" / "cutout_B.svg").exists()
    assert (kit_dir / "capture_checklist.csv").exists()


def test_run_synthetic_benchmarks_api(tmp_path):
    res = run_synthetic_benchmarks(tmp_path)
    assert res["best_margin"] == 1
    assert len(res["projection_metrics"]) == 66
    assert len(res["alignment"]) == 6
