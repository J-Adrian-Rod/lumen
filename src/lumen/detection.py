"""Architectural facade isolation and window/door feature extraction.

Assumes a single bright, upright, convex facade against a dark background.
Uses connected components to isolate the wall, a convex hull to bridge the
doorway notch at the facade base, and geometric rules (area, fill ratio,
base gap, and aspect ratio) to distinguish doors from windows.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from .segmentation import preprocess, read

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def detect(image: np.ndarray, method: str = "otsu") -> dict[str, Any]:
    """Detect the facade silhouette, wall mask, and window/door openings.

    Parameters
    ----------
    image:
        Input BGR image.
    method:
        Thresholding method: ``'otsu'`` (default) or ``'fixed'``.

    Returns
    -------
    dict
        Contains ``gray``, ``blur``, ``threshold``, ``bright``, ``surface``,
        ``outline`` (list of ``[x, y]`` corner vertices), ``gaps``,
        ``overlay`` (annotated BGR image), and ``features`` (list of detected
        window/door metadata dictionaries).
    """
    gray, blur, bright, level = preprocess(image, method)
    n, labels, stats, _ = cv.connectedComponentsWithStats(bright)
    if n < 2:
        raise ValueError("No bright region")

    largest = 1 + int(stats[1:, cv.CC_STAT_AREA].argmax())
    x, y, w, h, area = map(int, stats[largest])
    if area < gray.size * 0.04 or min(x, y, gray.shape[1] - x - w, gray.shape[0] - y - h) < 1:
        raise ValueError("Center one bright facade with dark margins on every side")

    surface = (labels == largest).astype("uint8") * 255
    contours, _ = cv.findContours(surface, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    hull = cv.convexHull(max(contours, key=cv.contourArea))
    outline = cv.approxPolyDP(hull, 0.008 * cv.arcLength(hull, True), True)
    envelope = cv.fillConvexPoly(np.zeros_like(gray), hull, 255)

    # Closing the notch at the base makes the door a measurable dark region.
    gaps = cv.subtract(envelope, surface)
    regions, _ = cv.findContours(gaps, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    overlay = image.copy()
    cv.polylines(overlay, [outline], True, (60, 210, 65), 3)
    features: list[dict[str, Any]] = []
    for region in regions:
        a, b, r, s = cv.boundingRect(region)
        size = cv.contourArea(region)
        fill = size / (r * s)
        if size < 0.005 * w * h or fill < 0.55:
            continue
        # Local base height accounts for a sloping bottom edge.
        base = int(np.flatnonzero(envelope[:, a + r // 2])[-1])
        gap = float(base - (b + s - 1)) / h
        kind = "door" if gap < 0.06 and s / r > 1.15 else "window"
        features.append(
            dict(
                kind=kind,
                x=a,
                y=b,
                width=r,
                height=s,
                area_px=float(size),
                aspect=round(s / r, 3),
                fill=round(fill, 3),
                base_gap=round(gap, 3),
            )
        )
        color = (0, 155, 255) if kind == "door" else (255, 210, 35)
        cv.drawContours(overlay, [region], -1, color, 3)
        cv.putText(
            overlay,
            kind,
            (a + 3, b + s // 2),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv.LINE_AA,
        )

    return dict(
        gray=gray,
        blur=blur,
        threshold=level,
        bright=bright,
        surface=surface,
        outline=outline.reshape(-1, 2).tolist(),
        gaps=gaps,
        overlay=overlay,
        features=features,
    )


def count_features(result: dict[str, Any]) -> dict[str, int]:
    """Count detected windows and doors in a ``detect()`` output dictionary."""
    kinds = [f["kind"] for f in result["features"]]
    return {"window": kinds.count("window"), "door": kinds.count("door")}


def batch(
    folder: Path | str,
    method: str = "otsu",
    output_dir: Path | str | None = None,
    verbose: bool = True,
) -> list[list[Any]]:
    """Run facade detection across a folder of JPEG/PNG images and save outputs."""
    folder_path = Path(folder)
    paths = sorted(p for p in folder_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"Add JPEG or PNG files to {folder_path}")

    out = (
        Path(output_dir)
        if output_dir is not None
        else Path("results") / folder_path.resolve().name / method
    )
    out.mkdir(parents=True, exist_ok=True)

    rows: list[list[Any]] = []
    for path in paths:
        try:
            result = detect(read(path), method)
        except ValueError as exc:
            if verbose:
                print(path.name, exc)
            rows.append([path.name, "", "", str(exc)])
            continue

        for key in ("overlay", "surface"):
            if not cv.imwrite(str(out / f"{path.name}_{key}.png"), result[key]):
                raise OSError(f"Could not write image {key} for {path.name}")

        data = {k: result[k] for k in ("outline", "features", "threshold")}
        data["height_width"] = list(result["surface"].shape)
        (out / f"{path.name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

        counts = count_features(result)
        row = [path.name, counts["window"], counts["door"], "processed"]
        if verbose:
            print(*row)
        rows.append(row)

    with (out / "counts.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["file", "windows", "doors", "status"], *rows])

    return rows
