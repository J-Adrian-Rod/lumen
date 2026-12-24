"""Image loading, preprocessing, thresholding, and segmentation metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import cv2 as cv
import numpy as np
import pandas as pd


def read(path: Path | str, max_dim: int = 1200) -> np.ndarray:
    """Read an image from disk (JPEG, PNG, or HEIC/HEIF) and scale to ``max_dim``.

    Automatically handles iPhone ``.HEIC``/``.HEIF`` images and EXIF orientation
    metadata when ``pillow`` and ``pillow-heif`` are installed.
    """
    file_path = Path(path)
    image = None
    if file_path.suffix.lower() not in {".heic", ".heif"}:
        image = cv.imread(str(file_path))

    if image is None:
        try:
            from PIL import Image, ImageOps

            if file_path.suffix.lower() in {".heic", ".heif"}:
                import pillow_heif

                pillow_heif.register_heif_opener()

            with Image.open(file_path) as pil_img:
                rgb = np.asarray(ImageOps.exif_transpose(pil_img).convert("RGB"))
            image = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        except Exception as exc:  # pragma: no cover - error path validated below
            raise ValueError(
                f"Cannot read {file_path}. Export as JPEG/PNG or install pillow-heif for HEIC."
            ) from exc

    scale = min(1.0, max_dim / max(image.shape[:2]))
    return cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)


def fixed_mask(gray: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Apply a fixed binary brightness threshold to a grayscale image."""
    return cv.threshold(gray, threshold, 255, cv.THRESH_BINARY)[1]


def otsu(gray: np.ndarray) -> Tuple[float, np.ndarray]:
    """Select an automatic brightness cutoff with Otsu's method."""
    return cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)


def preprocess(
    image: np.ndarray,
    method: str = "otsu",
    fixed_threshold: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Convert BGR image to grayscale, blur, threshold, and morphologically open.

    Returns ``(gray, blur, cleaned_mask, threshold_level)``.
    """
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    if method not in ("otsu", "fixed"):
        raise ValueError("Choose 'otsu' or 'fixed'")
    flag = cv.THRESH_BINARY | (cv.THRESH_OTSU if method == "otsu" else 0)
    level, bright = cv.threshold(blur, fixed_threshold, 255, flag)
    cleaned = cv.morphologyEx(bright, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return gray, blur, cleaned, float(level)


def iou(pred: np.ndarray, ref: np.ndarray) -> float:
    """Compute Intersection over Union (IoU) between two binary masks."""
    p = pred > 0
    r = ref > 0
    union = np.logical_or(p, r).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(p, r).sum() / union)


def scale_contrast(gray: np.ndarray, multiplier: float, floor: float = 20.0) -> np.ndarray:
    """Simulate reduced lighting contrast while preserving geometry."""
    adjusted = floor + multiplier * (gray.astype(float) - floor)
    return np.clip(adjusted, 0, 255).astype("uint8")


def evaluate_views_thresholding(
    samples_dir: Path | str,
    reference_dir: Path | str,
    fixed_threshold: int = 128,
) -> pd.DataFrame:
    """Compare fixed thresholding against Otsu across all synthetic sample views."""
    samples_path = Path(samples_dir)
    ref_path = Path(reference_dir)
    rows = []
    for path in sorted(samples_path.glob("*.jpg")):
        pixels = cv.cvtColor(read(path), cv.COLOR_BGR2GRAY)
        reference = cv.imread(str(ref_path / f"{path.stem}.png"), cv.IMREAD_GRAYSCALE)
        if reference is None:
            raise FileNotFoundError(f"Missing reference mask for {path.stem}")
        cutoff, auto = otsu(pixels)
        rows.append(
            [
                path.stem,
                int(cutoff),
                iou(fixed_mask(pixels, fixed_threshold), reference),
                iou(auto, reference),
            ]
        )
    return pd.DataFrame(rows, columns=["View", "Otsu cutoff", "Fixed IoU", "Otsu IoU"])


def evaluate_contrast_sweep(
    gray: np.ndarray,
    truth: np.ndarray,
    contrast_levels: Iterable[float] = (1.0, 0.8, 0.6, 0.4, 0.2),
    fixed_threshold: int = 128,
) -> Tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compare fixed vs. Otsu segmentation across simulated contrast levels."""
    rows = []
    fixed_masks: dict[str, np.ndarray] = {}
    for c in contrast_levels:
        adjusted = scale_contrast(gray, c)
        fixed = fixed_mask(adjusted, fixed_threshold)
        cutoff, automatic = otsu(adjusted)
        fixed_masks[f"Contrast {c:.1f}"] = fixed
        rows.append([c, int(cutoff), iou(fixed, truth), iou(automatic, truth)])
    df = pd.DataFrame(rows, columns=["Contrast", "Otsu cutoff", "Fixed IoU", "Otsu IoU"])
    return df, fixed_masks
