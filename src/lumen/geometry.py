"""Planar homography estimation, perspective-corrected rendering, and RMSE scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import cv2 as cv
import numpy as np
import pandas as pd

from .detection import detect
from .rendering import erode_mask, night_sky
from .segmentation import read
from .templates import design


def transform_points(H: np.ndarray, pts: Iterable[Iterable[float]]) -> np.ndarray:
    """Apply a 3x3 projective homography ``H`` to a sequence of 2D points."""
    arr = np.float32(list(pts)).reshape(-1, 1, 2)
    return cv.perspectiveTransform(arr, H).reshape(-1, 2)


def align(
    pic: np.ndarray,
    model: str,
    art: np.ndarray | None = None,
    margin: int = 1,
    method: str = "otsu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate template-to-camera homography and warp artwork onto the facade.

    On Building A (5 exterior corners), the roof peak is omitted and the 4 eaves
    and base corners define the homography. On Building B (4 exterior corners),
    all 4 corners are used.

    Returns ``(H, aligned_camera_view, front_rectified_view)``.
    """
    if art is None:
        art = night_sky()
    model_id = model.upper()

    result = detect(pic, method=method)
    corners = np.float32(result["outline"])
    p, _ = design(model_id)
    if len(corners) != len(p):
        raise ValueError("Unexpected corner count. Check the silhouette and template name.")

    if model_id == "A":
        corners = np.delete(corners, int(corners[:, 1].argmin()), axis=0)

    sides = corners[np.argsort(corners[:, 0])]
    left, right = [a[np.argsort(a[:, 1])] for a in (sides[:2], sides[2:])]
    destination = np.float32([left[0], right[0], right[1], left[1]])
    if not cv.isContourConvex(destination.astype("int32")):
        raise ValueError("Check model rotation and corners.")

    source = np.float32(p[[0, 2, 3, 4]] if model_id == "A" else p)
    H = cv.getPerspectiveTransform(source, destination)

    w, h = map(int, p.max(axis=0))
    scale = max((w + 1) / art.shape[1], (h + 1) / art.shape[0])
    enlarged = cv.resize(art, None, fx=scale, fy=scale)
    x0 = (enlarged.shape[1] - w - 1) // 2
    y0 = (enlarged.shape[0] - h - 1) // 2
    texture = enlarged[y0 : y0 + h + 1, x0 : x0 + w + 1]

    size = (pic.shape[1], pic.shape[0])
    warped = cv.warpPerspective(texture, H, size, borderMode=cv.BORDER_REPLICATE)
    mask = erode_mask(result["surface"], margin)
    aligned = cv.bitwise_and(warped, warped, mask=mask)
    front = cv.warpPerspective(aligned, np.linalg.inv(H), (w + 1, h + 1))
    return H, aligned, front


def score_view_alignment(
    view: str,
    samples_dir: Path | str = "samples",
    reference_dir: Path | str = "reference",
    art: np.ndarray | None = None,
    margin: int = 1,
) -> list[str | float]:
    """Compare rectangular vs. homography alignment RMSE at unseen opening centers."""
    pic = read(Path(samples_dir) / f"{view}.jpg")
    p, boxes = design(view[0])
    w, h = p.max(axis=0)
    centers = [[(x + a) / 2, (y + b) / 2] for x, y, a, b in boxes]

    x, y, r, s = cv.boundingRect(detect(pic)["surface"])
    rectangle = np.array([[(r - 1) / w, 0.0, x], [0.0, (s - 1) / h, y], [0.0, 0.0, 1.0]], dtype=float)
    H, _, _ = align(pic, view[0], art=art, margin=margin)

    H_ref = np.load(Path(reference_dir) / f"{view}.npy")
    target = transform_points(H_ref, centers)

    def rmse(matrix: np.ndarray) -> float:
        delta = transform_points(matrix, centers) - target
        return float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))

    return [view, rmse(rectangle), rmse(H)]


def evaluate_alignment(
    views: Iterable[str],
    samples_dir: Path | str = "samples",
    reference_dir: Path | str = "reference",
    art: np.ndarray | None = None,
    margin: int = 1,
) -> pd.DataFrame:
    """Evaluate rectangle vs. homography alignment RMSE across multiple views."""
    rows = [
        score_view_alignment(v, samples_dir=samples_dir, reference_dir=reference_dir, art=art, margin=margin)
        for v in views
    ]
    return pd.DataFrame(rows, columns=["View", "Rectangle RMSE (px)", "Perspective RMSE (px)"])
