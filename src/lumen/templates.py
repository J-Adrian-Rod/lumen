"""Template geometries, SVG cutout generation, and synthetic dataset synthesis.

Defines the canonical flat-facade specifications for Building A (pitched roof,
2 windows, 1 door) and Building B (flat roof, 4 windows, 1 door), generates
reproducible synthetic views with ground-truth wall masks and homographies, and
writes the printable SVG templates and physical capture checklist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2 as cv
import numpy as np

CAPTURE_CHECKLIST_CSV = (
    "filename,folder,view,light,framing,expected_windows,expected_doors,notes\n"
    "A_01.jpg,photos,front,even,center,2,1,\n"
    "A_02.jpg,photos,left 15 degrees,even,center,2,1,\n"
    "A_03.jpg,photos,right 15 degrees,even,center,2,1,\n"
    "A_04.jpg,photos,front,dim,center,2,1,\n"
    "A_05.jpg,photos,left 15 degrees,dim,center,2,1,\n"
    "A_06.jpg,photos,right 15 degrees,dim,center,2,1,\n"
    "A_07.jpg,photos,front,even,farther,2,1,\n"
    "A_08.jpg,photos,left 15 degrees,even,farther,2,1,\n"
    "A_09.jpg,photos,right 15 degrees,even,farther,2,1,\n"
    "A_10.jpg,holdout,front,even,off center,2,1,\n"
    "A_11.jpg,holdout,left 15 degrees,even,off center,2,1,\n"
    "A_12.jpg,holdout,right 15 degrees,even,off center,2,1,\n"
    "B_01.jpg,photos,front,even,center,4,1,\n"
    "B_02.jpg,photos,left 15 degrees,even,center,4,1,\n"
    "B_03.jpg,photos,right 15 degrees,even,center,4,1,\n"
    "B_04.jpg,photos,front,dim,center,4,1,\n"
    "B_05.jpg,photos,left 15 degrees,dim,center,4,1,\n"
    "B_06.jpg,photos,right 15 degrees,dim,center,4,1,\n"
    "B_07.jpg,photos,front,even,farther,4,1,\n"
    "B_08.jpg,photos,left 15 degrees,even,farther,4,1,\n"
    "B_09.jpg,photos,right 15 degrees,even,farther,4,1,\n"
    "B_10.jpg,holdout,front,even,off center,4,1,\n"
    "B_11.jpg,holdout,left 15 degrees,even,off center,4,1,\n"
    "B_12.jpg,holdout,right 15 degrees,even,off center,4,1,\n"
)

EXPECTED_OPENINGS = {
    "A": {"window": 2, "door": 1},
    "B": {"window": 4, "door": 1},
}

SYNTHETIC_VIEWS = ("front", "angle", "dim")


def design(name: str) -> Tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Return exterior polygon vertices and opening rectangles for template A or B.

    Parameters
    ----------
    name:
        Template identifier (``'A'`` for pitched roof, ``'B'`` for flat roof).

    Returns
    -------
    points:
        ``(N, 2)`` int32 array of exterior facade corners in template coordinates.
    boxes:
        List of ``(x1, y1, x2, y2)`` bounding boxes for windows and doors.
    """
    model = name.upper()
    if model == "A":
        points = [(0, 150), (300, 0), (600, 150), (600, 470), (0, 470)]
        boxes = [(75, 210, 175, 320), (425, 210, 525, 320), (245, 275, 355, 470)]
    elif model == "B":
        points = [(0, 0), (450, 0), (450, 580), (0, 580)]
        boxes = [(x, y, x + 88, y + 90) for y in (55, 216) for x in (65, 290)]
        boxes.append((65, 370, 175, 580))
    else:
        raise ValueError(f"Unknown template '{name}'. Expected 'A' or 'B'.")
    return np.int32(points), boxes


def render_cutout_svg(name: str) -> str:
    """Build a printable full-size SVG template (4 px = 1 mm) for model A or B."""
    points, boxes = design(name)
    w, h = points.max(axis=0)
    path = " ".join(f"{x},{y}" for x, y in points)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{(w + 20) / 4}mm" height="{(h + 20) / 4}mm" '
        f'viewBox="-10 -10 {w + 20} {h + 20}">'
        f'<polygon points="{path}" fill="white" stroke="black" stroke-width="2"/>'
    )
    svg += "".join(
        f'<rect x="{a}" y="{b}" width="{c - a}" height="{d - b}"/>'
        for a, b, c, d in boxes
    )
    return svg + "</svg>"


def generate_synthetic_dataset(
    output_dir: Path | str = ".",
    seed: int = 42,
    write_checklist: bool = True,
) -> Path:
    """Create reproducible test inputs, ground-truth references, and SVG cutouts.

    Generates six synthetic views (``A_front``, ``A_angle``, ``A_dim``,
    ``B_front``, ``B_angle``, ``B_dim``) under ``<output_dir>/samples/``,
    reference wall masks and ground-truth homographies under
    ``<output_dir>/reference/``, printable ``cutout_A.svg`` / ``cutout_B.svg``,
    and optionally ``capture.csv``.
    """
    root = Path(output_dir)
    samples_dir = root / "samples"
    reference_dir = root / "reference"
    samples_dir.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    for name in ("A", "B"):
        points, boxes = design(name)
        w, h = points.max(axis=0)
        mask = np.zeros((h + 1, w + 1), np.uint8)
        cv.fillPoly(mask, [points], 255)
        for a, b, c, d in boxes:
            cv.rectangle(mask, (a, b), (c, d), 0, -1)

        (root / f"cutout_{name}.svg").write_text(render_cutout_svg(name), encoding="utf-8")

        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        for view, delta in (("front", 0), ("angle", 55), ("dim", -34)):
            dst = (
                src
                + [(900 - w) / 2, (700 - h) / 2]
                + np.array([[0, delta], [0, -delta], [0, delta], [0, -delta]])
            )
            H = cv.getPerspectiveTransform(src, dst.astype("float32"))
            np.save(reference_dir / f"{name}_{view}.npy", H)  # scoring only

            wall = cv.warpPerspective(mask, H, (900, 700))
            # Keep the known wall geometry before noise for later scoring.
            cv.imwrite(
                str(reference_dir / f"{name}_{view}.png"),
                (wall >= 128).astype("uint8") * 255,
            )

            img = 20 + wall.astype(float) * (0.34 if view == "dim" else 0.8)
            img = (
                cv.GaussianBlur(img, (5, 5), 1)
                + rng.normal(0, 4, img.shape)
                + np.linspace(-12, 12, 900)
            )
            cv.imwrite(
                str(samples_dir / f"{name}_{view}.jpg"),
                np.clip(img, 0, 255).astype("uint8"),
            )

    if write_checklist:
        (root / "capture.csv").write_text(CAPTURE_CHECKLIST_CSV, encoding="utf-8")

    return root
