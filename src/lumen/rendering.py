"""Procedural artwork generation and projection masking."""

from __future__ import annotations

from typing import Tuple

import cv2 as cv
import numpy as np

from .detection import detect


def night_sky(seed: int = 7, height: int = 600, width: int = 800) -> np.ndarray:
    """Generate a reusable procedural night-sky landscape in BGR format."""
    rng = np.random.default_rng(seed)
    h, w = height, width
    y, x = np.mgrid[:h, :w]
    t = y[..., None] / h
    sky = (1 - t) * np.array([65, 18, 10]) + t * np.array([166, 72, 167])
    for offset, shade in [(0, [75, 100, 0]), (68, [44, 38, 4])]:
        wave = 238 + offset + 49 * np.sin(x / 128) + 32 * np.sin(x / 70)
        sky += np.exp(-((y - wave) / 41) ** 2)[..., None] * shade
    sky += np.exp(-((x - 400) ** 2 + (y - 132) ** 2) / 7400)[..., None] * [34, 75, 80]
    canvas = np.clip(sky, 1, 255).astype("uint8")
    for _ in range(310):
        a, b = int(rng.integers(w)), int(rng.integers(400))
        cv.circle(canvas, (a, b), int(rng.choice([1, 1, 1, 2])), (241, 245, 255), -1, cv.LINE_AA)
    cv.circle(canvas, (400, 132), 46, (173, 232, 255), -1, cv.LINE_AA)
    for i, color in enumerate([(141, 72, 99), (99, 43, 53), (68, 29, 20)]):
        ridge = 396 + 62 * i + 36 * np.sin(x / 77 + i * 2) + 15 * np.sin(x / 33 + i)
        canvas[y > ridge] = color
    return canvas


def erode_mask(wall_mask: np.ndarray, margin: int = 0) -> np.ndarray:
    """Shrink a binary wall mask inward by ``margin`` morphological iterations."""
    if margin < 0:
        raise ValueError("margin must be non-negative")
    if margin == 0:
        return wall_mask
    return cv.erode(wall_mask, np.ones((3, 3), np.uint8), iterations=margin)


def project(
    photo: np.ndarray,
    art: np.ndarray,
    margin: int = 0,
    method: str = "otsu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit artwork to the facade bounding box and mask it to the detected wall.

    Returns ``(fitted_unmasked, eroded_mask, masked_projection)``.
    """
    wall = detect(photo, method=method)["surface"]
    x, y, w, h = cv.boundingRect(wall)
    fitted = np.zeros_like(photo)
    fitted[y : y + h, x : x + w] = cv.resize(art, (w, h), interpolation=cv.INTER_AREA)
    # Shrinking the white region leaves a dark safety margin at every edge.
    mask = erode_mask(wall, margin)
    output = cv.bitwise_and(fitted, fitted, mask=mask)
    assert not output[mask == 0].any()
    return fitted, mask, output
