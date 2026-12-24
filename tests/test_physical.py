"""Phase 5 tests: real-world chromatic + GrabCut exterior/interior wooden model pipeline."""

from __future__ import annotations

import cv2 as cv
import numpy as np
import pytest

from lumen.cli import main as cli_main
from lumen.detection import detect
from lumen.physical import detect_physical, project_physical
from lumen.rendering import night_sky


def _make_wooden_scene(interior: bool = False) -> np.ndarray:
    """Create a synthetic warm-wood structure against a bright cool-gray wall and black desk."""
    h, w = 480, 640
    # Cool light-gray wall background (high L*, neutral a*/b*)
    img = np.full((h, w, 3), (192, 196, 190), dtype=np.uint8)
    # Dark tabletop at the bottom
    img[int(0.84 * h) :, :] = (16, 18, 20)

    # Warm light wood color (BGR: lower B, warm G/R -> high CIELAB b* and +a*)
    wood = (162, 196, 222)
    pts = np.array(
        [[110, 145], [320, 65], [530, 145], [530, 415], [110, 415]], dtype=np.int32
    )
    cv.fillPoly(img, [pts], wood)

    if not interior:
        # Cut-through windows and doorway showing cool gray wall behind
        cv.rectangle(img, (165, 190), (235, 275), (175, 179, 173), -1)
        cv.rectangle(img, (405, 190), (475, 275), (175, 179, 173), -1)
        cv.rectangle(img, (280, 255), (360, 400), (170, 174, 168), -1)
    else:
        # Interior shelf + vertical divider extending to wall edges (creates 3 distinct rooms)
        cv.rectangle(img, (110, 260), (530, 274), (110, 140, 165), -1)
        cv.rectangle(img, (314, 274), (326, 415), (110, 140, 165), -1)
        # Subtle wood-edge outlines for Canny room boundaries
        cv.line(img, (110, 260), (530, 260), (65, 85, 105), 3)
        cv.line(img, (110, 274), (530, 274), (65, 85, 105), 3)
        cv.line(img, (314, 274), (314, 415), (65, 85, 105), 3)
        cv.line(img, (326, 274), (326, 415), (65, 85, 105), 3)
        # Two recessed dark window panes on oblique side strips (~18 px wide)
        cv.rectangle(img, (122, 180), (140, 232), (82, 106, 128), -1)
        cv.rectangle(img, (500, 180), (518, 232), (82, 106, 128), -1)

    return img


def test_baseline_fails_on_bright_wall_while_physical_succeeds():
    img = _make_wooden_scene(interior=False)

    # Grayscale Otsu merges warm wood with bright gray wall -> fails border check
    with pytest.raises(ValueError, match="dark margins"):
        detect(img)

    # Phase 5 chromatic + GrabCut cleanly isolates the wooden facade and openings
    det = detect_physical(img, mode="exterior")
    assert 20.0 < det["wall_coverage_pct"] < 65.0
    kinds = [f["kind"] for f in det["features"]]
    assert kinds.count("window") == 2
    assert kinds.count("door") == 1

    rendered = project_physical(img, art=night_sky(), detection=det, margin=2)
    assert rendered["projector_frame"].shape == img.shape
    assert rendered["composite"].shape == img.shape
    assert not rendered["projector_frame"][rendered["mask"] == 0].any()


def test_interior_mode_extracts_rooms_and_excludes_recessed_windows():
    img = _make_wooden_scene(interior=True)
    det = detect_physical(img, mode="interior")

    assert len(det["rooms"]) >= 2
    assert (det["rooms_mask"] > 0).any()
    kinds = [f["kind"] for f in det["features"]]
    assert kinds.count("recessed_window") >= 2

    rendered = project_physical(img, art=night_sky(), detection=det, mode="interior", target="rooms")
    assert not rendered["projector_frame"][rendered["mask"] == 0].any()
    # Recessed window panes must remain unlit in projector output
    assert not rendered["projector_frame"][det["recessed_mask"] > 0].any()


def test_physical_mode_validation_and_cli(tmp_path):
    img = _make_wooden_scene(interior=False)
    with pytest.raises(ValueError, match="exterior"):
        detect_physical(img, mode="invalid")  # type: ignore[arg-type]

    img_path = tmp_path / "wood_castle.jpg"
    cv.imwrite(str(img_path), img)
    out_dir = tmp_path / "phys_out"

    rc = cli_main(
        ["physical", str(img_path), "--mode", "exterior", "--margin", "2", "--output-dir", str(out_dir)]
    )
    assert rc == 0
    assert (out_dir / "wood_castle_overlay.png").exists()
    assert (out_dir / "wood_castle_mask.png").exists()
    assert (out_dir / "wood_castle_projector.png").exists()
    assert (out_dir / "wood_castle_composite.png").exists()
    assert (out_dir / "wood_castle.json").exists()
