"""Phase 5 real-world physical model detector for exterior and interior wooden facades.

Unlike synthetic black-backdrop test images, physical 3D wooden miniatures
photographed in front of a light wall share nearly identical grayscale luminance
with their backdrop—causing grayscale Otsu thresholding to merge the model with
the wall. This module resolves that failure mode using:

1. Ambient background chromaticity estimation in CIELAB (a*, b*) space.
2. Directional warmth separation + luminance gating (handling both cool gray
   walls and dark tabletops while retaining warm interior wood shadows).
3. GrabCut boundary refinement seeded by high-confidence foreground/background
   regions, followed by full-resolution crisp opening enforcement.
4. Cut-through opening extraction (windows, doors, arches) via RETR_CCOMP, plus
   optional morphological black-hat detection for recessed oblique window panes
   and structural edge-bounded interior room wall segmentation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import cv2 as cv
import numpy as np

from .rendering import erode_mask, night_sky

PhysicalMode = Literal["exterior", "interior"]
ProjectionTarget = Literal["surface", "rooms"]


def compute_warmth_map(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Compute CIELAB luminance and directional warmth relative to the top backdrop.

    Returns ``(L, warmth, a_bg, b_bg, bg_p99)``.
    """
    blur = cv.GaussianBlur(image, (5, 5), 0)
    lab = cv.cvtColor(blur, cv.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    h = L.shape[0]

    top_h = max(12, int(0.035 * h))
    top_strip = lab[:top_h, :, :]
    bright_top = top_strip[top_strip[:, :, 0] > 90]
    if len(bright_top) < 50:
        bright_top = top_strip.reshape(-1, 3)

    a_bg = float(np.median(bright_top[:, 1]))
    b_bg = float(np.median(bright_top[:, 2]))

    da = np.maximum(0.0, a - a_bg)
    db = np.maximum(0.0, b - b_bg)
    warmth = np.hypot(1.6 * da, db)

    top_da = np.maximum(0.0, bright_top[:, 1] - a_bg)
    top_db = np.maximum(0.0, bright_top[:, 2] - b_bg)
    bg_p99 = float(np.percentile(np.hypot(1.6 * top_da, top_db), 99))
    return L, warmth, a_bg, b_bg, bg_p99


def detect_recessed_window_panes(
    image: np.ndarray,
    surface_mask: np.ndarray,
    blackhat_threshold: int = 42,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Detect recessed oblique window panes inside an interior wood mask via black-hat."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (25, 25))
    bh = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)

    k3 = np.ones((3, 3), np.uint8)
    inner_wood = cv.erode(surface_mask, k3, iterations=3)
    recessed = ((bh > blackhat_threshold) & (inner_wood > 0)).astype(np.uint8) * 255
    recessed = cv.morphologyEx(recessed, cv.MORPH_OPEN, k3)

    h, w = gray.shape
    min_area = max(100, int(0.00011 * h * w))
    max_area = int(0.03 * h * w)
    cnts, _ = cv.findContours(recessed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    pane_mask = np.zeros_like(surface_mask)
    panes: list[dict[str, Any]] = []
    for cnt in cnts:
        area = float(cv.contourArea(cnt))
        if not (min_area <= area <= max_area):
            continue
        x, y, bw, bh_box = cv.boundingRect(cnt)
        aspect = bh_box / max(bw, 1)
        fill = area / max(bw * bh_box, 1)
        # Exclude elongated or L-shaped shelf/divider shadows; keep solid window panes
        if not (0.4 <= aspect <= 4.5) or fill < 0.45:
            continue
        cv.drawContours(pane_mask, [cnt], -1, 255, -1)
        panes.append(
            dict(
                kind="recessed_window",
                x=int(x),
                y=int(y),
                width=int(bw),
                height=int(bh_box),
                area_px=area,
                aspect=round(aspect, 3),
                fill=round(fill, 3),
                contour=cnt,
            )
        )
    return pane_mask, panes


def segment_interior_rooms(
    image: np.ndarray,
    surface_mask: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Extract individual planar interior room walls bounded by structural edges."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    k3 = np.ones((3, 3), np.uint8)
    inner_wood = cv.erode(surface_mask, k3, iterations=3)

    edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 0), 35, 100)
    barriers = cv.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    candidates = cv.bitwise_and(inner_wood, cv.bitwise_not(barriers))

    n, labels, stats, _ = cv.connectedComponentsWithStats(candidates)
    rooms_mask = np.zeros_like(surface_mask)
    rooms: list[np.ndarray] = []
    for i in range(1, n):
        area = stats[i, cv.CC_STAT_AREA]
        bw = stats[i, cv.CC_STAT_WIDTH]
        bh_box = stats[i, cv.CC_STAT_HEIGHT]
        if area >= 0.015 * h * w and bw >= 0.12 * w and bh_box >= 0.08 * h:
            rm = (labels == i).astype(np.uint8) * 255
            rm = cv.dilate(rm, k3, iterations=3)
            rm = cv.bitwise_and(rm, inner_wood)
            rooms_mask = cv.bitwise_or(rooms_mask, rm)
            rooms.append(rm)

    return rooms_mask, rooms


def detect_physical(
    image: np.ndarray,
    mode: PhysicalMode = "exterior",
    exclude_recessed_windows: bool | None = None,
    use_grabcut: bool = True,
    grabcut_iters: int = 3,
    min_component_ratio: float = 0.015,
) -> dict[str, Any]:
    """Segment a physical 3D wooden facade or interior and locate excluded openings.

    Parameters
    ----------
    image:
        Input BGR image (supports both exterior facades and open interiors).
    mode:
        ``'exterior'`` for front/back facades or ``'interior'`` for cutaway
        interiors (enables interior room wall extraction and automatic recessed
        window-pane detection when no cut-through windows are present).
    exclude_recessed_windows:
        Override whether morphological black-hat recessed window detection is
        applied. When ``None`` (default), automatically enabled in ``'interior'``
        mode when no cut-through openings were detected.
    use_grabcut:
        If ``True`` (default), refines initial chromatic warmth seeds with
        half-resolution GrabCut for crisp wood boundaries.
    """
    if mode not in ("exterior", "interior"):
        raise ValueError("mode must be 'exterior' or 'interior'")

    h, w = image.shape[:2]
    L, warmth, a_bg, b_bg, bg_p99 = compute_warmth_map(image)

    # Reject black desk / cool shadows while preserving warm interior shadows
    dark_bg = (L < 48.0) & (warmth < max(bg_p99 + 5.0, 9.0))
    non_dark = ~dark_bg
    if not np.any(non_dark):
        raise ValueError("No illuminated foreground surface detected.")

    warmth_u8 = np.clip(warmth * 10.0, 0, 255).astype(np.uint8)
    t_otsu_u8, _ = cv.threshold(warmth_u8[non_dark], 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    t_otsu = t_otsu_u8 / 10.0

    t_low = max(bg_p99 + 1.4, 2.8)
    t_mid = min(t_otsu, max(t_low + 1.2, 0.62 * t_otsu))
    t_high = max(t_otsu * 1.05, t_low + 2.5)

    if use_grabcut:
        gc_mask = np.full((h, w), cv.GC_PR_BGD, dtype=np.uint8)
        gc_mask[dark_bg] = cv.GC_BGD
        gc_mask[(warmth < bg_p99 + 0.6) & non_dark] = cv.GC_BGD
        gc_mask[(warmth >= t_low) & non_dark] = cv.GC_PR_FGD
        gc_mask[(warmth >= t_high) & (L > 75)] = cv.GC_FGD

        gc_mask[: max(6, int(0.02 * h)), :] = cv.GC_BGD
        bot_h = max(6, int(0.03 * h))
        gc_mask[h - bot_h :, :][L[h - bot_h :, :] < 80] = cv.GC_BGD

        if np.any((gc_mask == cv.GC_FGD) | (gc_mask == cv.GC_PR_FGD)) and np.any(
            (gc_mask == cv.GC_BGD) | (gc_mask == cv.GC_PR_BGD)
        ):
            small_w, small_h = max(1, w // 2), max(1, h // 2)
            small = cv.resize(image, (small_w, small_h), interpolation=cv.INTER_AREA)
            gc_small = cv.resize(gc_mask, (small_w, small_h), interpolation=cv.INTER_NEAREST)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv.grabCut(small, gc_small, None, bgd_model, fgd_model, grabcut_iters, cv.GC_INIT_WITH_MASK)
            fg_small = np.where((gc_small == cv.GC_FGD) | (gc_small == cv.GC_PR_FGD), 255, 0).astype(
                np.uint8
            )
            raw_mask = cv.resize(fg_small, (w, h), interpolation=cv.INTER_NEAREST)
        else:
            raw_mask = ((warmth >= t_mid) & non_dark).astype(np.uint8) * 255

        raw_mask[dark_bg] = 0
        raw_mask[warmth < bg_p99 + 0.4] = 0
    else:
        raw_mask = ((warmth >= t_mid) & non_dark).astype(np.uint8) * 255

    k3 = np.ones((3, 3), np.uint8)
    cleaned = cv.morphologyEx(raw_mask, cv.MORPH_OPEN, k3)
    cleaned = cv.morphologyEx(cleaned, cv.MORPH_CLOSE, k3)

    n, labels, stats, _ = cv.connectedComponentsWithStats(cleaned)
    surface = np.zeros_like(cleaned)
    for i in range(1, n):
        if stats[i, cv.CC_STAT_AREA] >= min_component_ratio * h * w:
            surface[labels == i] = 255

    if not np.any(surface):
        raise ValueError("No physical wooden facade met the minimum area threshold.")

    # Extract cut-through openings (windows, doors, arches) via RETR_CCOMP
    contours, hierarchy = cv.findContours(surface, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    min_hole_area = 0.0003 * h * w
    features: list[dict[str, Any]] = []
    ext_contours: list[np.ndarray] = []
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            parent = hierarchy[0][idx][3]
            if parent == -1:
                ext_contours.append(cnt)
            else:
                area = float(cv.contourArea(cnt))
                if area < min_hole_area:
                    cv.drawContours(surface, [cnt], -1, 255, -1)
                    continue
                x, y, bw, bh_box = cv.boundingRect(cnt)
                aspect = bh_box / max(bw, 1)
                fill = area / max(bw * bh_box, 1)
                if area > 0.012 * h * w and aspect > 1.25:
                    kind = "door"
                elif (bw / max(bh_box, 1)) > 1.5 and y < h * 0.45:
                    kind = "arch"
                else:
                    kind = "window"
                features.append(
                    dict(
                        kind=kind,
                        x=int(x),
                        y=int(y),
                        width=int(bw),
                        height=int(bh_box),
                        area_px=area,
                        aspect=round(aspect, 3),
                        fill=round(fill, 3),
                        contour=cnt,
                    )
                )

    # Optional recessed paned window exclusion & room extraction for interiors
    recessed_mask = np.zeros_like(surface)
    rooms_mask = np.zeros_like(surface)
    rooms: list[np.ndarray] = []
    run_recessed = (
        exclude_recessed_windows
        if exclude_recessed_windows is not None
        else (mode == "interior" and len(features) == 0)
    )
    if run_recessed:
        recessed_mask, recessed_panes = detect_recessed_window_panes(image, surface)
        features.extend(recessed_panes)
        surface = cv.bitwise_and(surface, cv.bitwise_not(cv.dilate(recessed_mask, k3, iterations=1)))

    if mode == "interior":
        rooms_mask, rooms = segment_interior_rooms(image, surface)
        if np.any(recessed_mask):
            rooms_mask = cv.bitwise_and(
                rooms_mask, cv.bitwise_not(cv.dilate(recessed_mask, k3, iterations=2))
            )

    # Render annotated overlay
    overlay = image.copy()
    cv.drawContours(overlay, ext_contours, -1, (60, 220, 65), 3)
    color_map = {
        "door": (0, 155, 255),
        "arch": (220, 130, 255),
        "window": (255, 210, 35),
        "recessed_window": (0, 100, 255),
    }
    for feat in features:
        cv.drawContours(overlay, [feat["contour"]], -1, color_map.get(feat["kind"], (255, 210, 35)), 3)

    # Strip numpy contours from serializable metadata view while keeping them available
    serializable_features = [{k: v for k, v in f.items() if k != "contour"} for f in features]

    return dict(
        mode=mode,
        surface=surface,
        rooms_mask=rooms_mask,
        rooms=rooms,
        recessed_mask=recessed_mask,
        overlay=overlay,
        features=serializable_features,
        warmth=warmth_u8,
        bg_ab=(round(a_bg, 2), round(b_bg, 2)),
        warmth_otsu=round(t_otsu, 2),
        wall_coverage_pct=round(100.0 * float((surface > 0).mean()), 2),
    )


def project_physical(
    image: np.ndarray,
    art: np.ndarray | None = None,
    detection: dict[str, Any] | None = None,
    mode: PhysicalMode = "exterior",
    margin: int = 3,
    target: ProjectionTarget = "surface",
) -> dict[str, Any]:
    """Project procedural artwork onto a physical model wall or interior rooms.

    Returns a dictionary with ``mask``, ``projector_frame`` (exact masked HDMI
    output with zero spill outside ``mask``), ``composite`` (realistic
    darkened-room lit-wood simulation), and ``detection``.
    """
    if art is None:
        art = night_sky(seed=7)
    if detection is None:
        detection = detect_physical(image, mode=mode)

    if target == "rooms" and np.any(detection["rooms_mask"]):
        base_mask = detection["rooms_mask"]
    else:
        base_mask = detection["surface"]

    ys, xs = np.nonzero(base_mask)
    if len(xs) == 0:
        raise ValueError("Target projection mask is empty.")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    fitted = np.zeros_like(image)
    fitted[y0:y1, x0:x1] = cv.resize(art, (x1 - x0, y1 - y0), interpolation=cv.INTER_AREA)

    mask = erode_mask(base_mask, margin) if margin > 0 else base_mask
    projector_frame = cv.bitwise_and(fitted, fitted, mask=mask)
    assert not projector_frame[mask == 0].any()

    # Realistic dark-room simulation: ambient room dim + projected light * wood albedo
    albedo = np.clip(image.astype(np.float32) / 225.0, 0.2, 1.15)
    dark_room = image.astype(np.float32) * 0.20
    lit_wood = projector_frame.astype(np.float32) * albedo * 1.15
    alpha = (cv.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0)[..., None]
    composite = np.clip(dark_room * (1.0 - 0.55 * alpha) + lit_wood * alpha, 0, 255).astype(np.uint8)

    return dict(
        mask=mask,
        projector_frame=projector_frame,
        composite=composite,
        detection=detection,
    )
