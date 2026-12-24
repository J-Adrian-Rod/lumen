"""Phase 6 procedural animation engine and MP4/GIF projection reel renderer.

Generates seamlessly looping procedural scenes (aurora night sky with twinkling
and shooting stars, warm hearth interior, enchanted firefly forest) and adapts
them to single facades, multi-opening cutaway interiors, or individual interior
rooms while maintaining strict zero-spill masking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2 as cv
import numpy as np
from PIL import Image

from .physical import PhysicalMode, ProjectionTarget, detect_physical
from .rendering import erode_mask
from .segmentation import read

SceneTheme = Literal["aurora", "hearth", "forest"]
OutputMode = Literal["composite", "projector", "side_by_side"]


@dataclass
class _SceneCache:
    """Precomputed coordinate grids and deterministic particle tables for fast rendering."""

    height: int
    width: int
    x: np.ndarray
    y: np.ndarray
    t_norm: np.ndarray
    stars_xy: np.ndarray
    stars_r: np.ndarray
    stars_phase: np.ndarray
    fireflies: np.ndarray
    embers: np.ndarray


def _build_cache(height: int, width: int, seed: int = 7) -> _SceneCache:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width].astype(np.float32)
    t_norm = (y / max(height, 1))[..., None]

    n_stars = 220
    stars_xy = np.column_stack(
        [
            rng.uniform(0, width, size=n_stars),
            rng.uniform(0, height * 0.68, size=n_stars),
        ]
    )
    stars_r = rng.choice([1, 1, 1, 2], size=n_stars)
    stars_phase = rng.uniform(0, 2 * np.pi, size=n_stars)

    n_fireflies = 28
    fireflies = np.column_stack(
        [
            rng.uniform(0.08, 0.92, size=n_fireflies),  # cx
            rng.uniform(0.18, 0.85, size=n_fireflies),  # cy
            rng.uniform(0.04, 0.12, size=n_fireflies),  # ax
            rng.uniform(0.03, 0.10, size=n_fireflies),  # ay
            rng.uniform(0, 2 * np.pi, size=n_fireflies),  # phase
            rng.choice([1, 2], size=n_fireflies),  # freq
        ]
    )

    n_embers = 34
    embers = np.column_stack(
        [
            rng.uniform(0.15, 0.85, size=n_embers),  # base x
            rng.uniform(0.0, 1.0, size=n_embers),  # offset
            rng.uniform(0.02, 0.06, size=n_embers),  # sway amp
            rng.uniform(0, 2 * np.pi, size=n_embers),  # sway phase
        ]
    )
    return _SceneCache(
        height=height,
        width=width,
        x=x,
        y=y,
        t_norm=t_norm,
        stars_xy=stars_xy,
        stars_r=stars_r,
        stars_phase=stars_phase,
        fireflies=fireflies,
        embers=embers,
    )


def night_sky_frame(
    phase: float,
    height: int = 600,
    width: int = 800,
    seed: int = 7,
    cache: _SceneCache | None = None,
) -> np.ndarray:
    """Render one seamlessly looping BGR frame of LUMEN's animated aurora night sky.

    ``phase`` ranges over ``[0, 2*pi)`` for one complete seamless cycle.
    """
    c = cache if (cache is not None and cache.height == height and cache.width == width) else _build_cache(height, width, seed)
    x, y, t = c.x, c.y, c.t_norm

    # Twilight-to-violet gradient matching Phase 3 night_sky palette (BGR)
    sky = (1.0 - t) * np.array([65.0, 18.0, 10.0], dtype=np.float32) + t * np.array(
        [166.0, 72.0, 167.0], dtype=np.float32
    )

    # Flowing aurora ribbons (periodic in phase for seamless looping)
    sx = x * (800.0 / max(width, 1))
    sy = y * (600.0 / max(height, 1))
    for k, (offset, shade, dir_sign) in enumerate(
        [(0.0, np.array([82.0, 118.0, 8.0], dtype=np.float32), 1.0),
         (68.0, np.array([56.0, 48.0, 14.0], dtype=np.float32), -1.0)]
    ):
        wave = (
            236.0
            + offset
            + 48.0 * np.sin(sx / 128.0 + dir_sign * phase)
            + 30.0 * np.sin(sx / 70.0 - 2.0 * dir_sign * phase)
        )
        shimmer = 0.85 + 0.15 * np.sin(phase + k * 1.8 + sx / 190.0)
        band = np.exp(-((sy - wave) / 42.0) ** 2) * shimmer
        sky += band[..., None] * shade

    # Gently breathing moon halo
    mx, my = width * 0.50, height * 0.22
    halo_r = (min(width, height) * 0.145) ** 2
    pulse = 0.92 + 0.12 * np.sin(phase)
    halo = np.exp(-((x - mx) ** 2 + (y - my) ** 2) / max(halo_r, 1.0)) * pulse
    sky += halo[..., None] * np.array([38.0, 82.0, 88.0], dtype=np.float32)

    canvas = np.clip(sky, 1, 255).astype(np.uint8)

    # Twinkling stars
    twinkles = 0.45 + 0.55 * np.sin(2.0 * phase + c.stars_phase)
    for (px, py), r, tw in zip(c.stars_xy, c.stars_r, twinkles):
        b_val = int(np.clip(200 + 55 * tw, 120, 255))
        g_val = int(np.clip(210 + 45 * tw, 130, 255))
        r_val = int(np.clip(225 + 30 * tw, 140, 255))
        cv.circle(canvas, (int(px), int(py)), int(r), (b_val, g_val, r_val), -1, cv.LINE_AA)

    # Periodic shooting star streaking cleanly during phase in [0.15, 0.55] of cycle
    u = (phase % (2.0 * np.pi)) / (2.0 * np.pi)
    if 0.15 <= u <= 0.50:
        prog = (u - 0.15) / 0.35
        x_head = int(width * (0.14 + 0.62 * prog))
        y_head = int(height * (0.10 + 0.24 * prog))
        x_tail = int(x_head - width * 0.11)
        y_tail = int(y_head - height * 0.045)
        fade = float(np.sin(np.pi * prog))
        color = (int(210 * fade + 45), int(235 * fade + 20), int(255 * fade))
        cv.line(canvas, (x_tail, y_tail), (x_head, y_head), color, 2, cv.LINE_AA)
        cv.circle(canvas, (x_head, y_head), 3, (230, 248, 255), -1, cv.LINE_AA)

    # Crisp moon disc
    moon_r = max(8, int(min(width, height) * 0.075))
    cv.circle(canvas, (int(mx), int(my)), moon_r, (173, 232, 255), -1, cv.LINE_AA)

    # Layered mountain ridges along the lower silhouette
    for i, color in enumerate([(141, 72, 99), (99, 43, 53), (68, 29, 20)]):
        ridge = 396.0 + 62.0 * i + 36.0 * np.sin(sx / 77.0 + i * 2.0) + 15.0 * np.sin(sx / 33.0 + i)
        canvas[sy > ridge] = color

    return canvas


def cozy_hearth_frame(
    phase: float,
    height: int = 400,
    width: int = 400,
    seed: int = 11,
    cache: _SceneCache | None = None,
) -> np.ndarray:
    """Render a warm storybook hearth / candlelight interior room scene (BGR)."""
    c = cache if (cache is not None and cache.height == height and cache.width == width) else _build_cache(height, width, seed)
    x, y, t = c.x, c.y, c.t_norm

    # Deep plum-mahogany ceiling down to warm golden hearth base (BGR)
    wall = (1.0 - t) * np.array([58.0, 26.0, 42.0], dtype=np.float32) + t * np.array(
        [48.0, 108.0, 198.0], dtype=np.float32
    )

    # Flickering hearth firelight radiating from bottom-center
    fx, fy = width * 0.50, height * 0.90
    flicker = 0.88 + 0.12 * np.sin(3.0 * phase) + 0.06 * np.cos(5.0 * phase)
    r2 = (min(width, height) * 0.42) ** 2
    glow = np.exp(-((x - fx) ** 2 + (y - fy) ** 2) / max(r2, 1.0)) * flicker
    wall += glow[..., None] * np.array([32.0, 115.0, 165.0], dtype=np.float32)

    # Soft ceiling lantern bloom
    lx, ly = width * 0.50, height * 0.18
    lr2 = (min(width, height) * 0.22) ** 2
    lantern = np.exp(-((x - lx) ** 2 + (y - ly) ** 2) / max(lr2, 1.0)) * (0.9 + 0.1 * np.cos(2.0 * phase))
    wall += lantern[..., None] * np.array([45.0, 120.0, 155.0], dtype=np.float32)

    canvas = np.clip(wall, 1, 255).astype(np.uint8)

    # Subtle wainscotting / bookshelf lines for interior architectural depth
    for frac in (0.38, 0.62, 0.82):
        yy = int(height * frac)
        cv.line(canvas, (0, yy), (width, yy), (34, 48, 86), max(1, height // 140))

    # Gently rising glowing embers
    u = (phase % (2.0 * np.pi)) / (2.0 * np.pi)
    for bx, off, amp, sp in c.embers:
        prog = (u + off) % 1.0
        ex = int(width * (bx + amp * np.sin(2.0 * np.pi * prog + sp)))
        ey = int(height * (0.94 - 0.78 * prog))
        alpha = float(np.sin(np.pi * prog))
        rad = 2 if alpha > 0.6 else 1
        col = (int(60 + 90 * alpha), int(165 + 75 * alpha), int(225 + 30 * alpha))
        cv.circle(canvas, (ex, ey), rad, col, -1, cv.LINE_AA)

    return canvas


def enchanted_forest_frame(
    phase: float,
    height: int = 400,
    width: int = 400,
    seed: int = 19,
    cache: _SceneCache | None = None,
) -> np.ndarray:
    """Render an enchanted emerald-twilight interior scene with drifting fireflies (BGR)."""
    c = cache if (cache is not None and cache.height == height and cache.width == width) else _build_cache(height, width, seed)
    x, y, t = c.x, c.y, c.t_norm

    # Deep midnight-blue to emerald-teal interior wash (BGR)
    bg = (1.0 - t) * np.array([72.0, 42.0, 14.0], dtype=np.float32) + t * np.array(
        [88.0, 118.0, 32.0], dtype=np.float32
    )

    # Diagonal moonbeam shafts softly shimmering across the room
    beam_coord = (x / max(width, 1)) * 1.4 - (y / max(height, 1)) * 0.6
    shaft = (
        np.exp(-((beam_coord - 0.35) / 0.16) ** 2)
        + 0.7 * np.exp(-((beam_coord - 0.75) / 0.14) ** 2)
    ) * (0.75 + 0.25 * np.sin(phase))
    bg += shaft[..., None] * np.array([62.0, 88.0, 42.0], dtype=np.float32)

    canvas = np.clip(bg, 1, 255).astype(np.uint8)

    # Soft rolling enchanted hills / botanical silhouettes at bottom
    sx = x * (400.0 / max(width, 1))
    sy = y * (400.0 / max(height, 1))
    for i, col in enumerate([(56, 78, 22), (38, 54, 16)]):
        ridge = 295.0 + 42.0 * i + 24.0 * np.sin(sx / 48.0 + i * 2.1 + 0.3 * np.sin(phase))
        canvas[sy > ridge] = col

    # Drifting golden fireflies
    for cx, cy, ax, ay, ph, freq in c.fireflies:
        fx = int(width * (cx + ax * np.sin(freq * phase + ph)))
        fy = int(height * (cy + ay * np.cos(phase + ph)))
        glow_str = 0.55 + 0.45 * np.sin(2.0 * phase + ph)
        cv.circle(canvas, (fx, fy), 5, (45, int(130 * glow_str), int(115 * glow_str)), -1, cv.LINE_AA)
        cv.circle(canvas, (fx, fy), 2, (125, int(245 * glow_str), int(255 * glow_str)), -1, cv.LINE_AA)

    return canvas


def render_scene_frame(
    theme: SceneTheme,
    phase: float,
    height: int,
    width: int,
    seed: int = 7,
    cache: _SceneCache | None = None,
) -> np.ndarray:
    """Dispatch procedural frame generation by theme name."""
    if theme == "aurora":
        return night_sky_frame(phase, height=height, width=width, seed=seed, cache=cache)
    if theme == "hearth":
        return cozy_hearth_frame(phase, height=height, width=width, seed=seed, cache=cache)
    if theme == "forest":
        return enchanted_forest_frame(phase, height=height, width=width, seed=seed, cache=cache)
    raise ValueError(f"Unknown theme '{theme}'. Choose 'aurora', 'hearth', or 'forest'.")


def sort_rooms_reading_order(rooms: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Order detected room masks top-to-bottom (by floor band), then left-to-right."""
    if not rooms:
        return []
    keyed = []
    for rm in rooms:
        ys, xs = np.nonzero(rm)
        if len(xs) == 0:
            continue
        cy = float(ys.mean())
        cx = float(xs.mean())
        # Quantize y into floor bands (~20% of image height) so same-floor rooms sort left-to-right
        band = int(cy // max(1.0, rm.shape[0] * 0.22))
        keyed.append((band, cx, rm))
    keyed.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in keyed]


def _composite_dark_room(
    image_f: np.ndarray,
    albedo: np.ndarray,
    projector_frame: np.ndarray,
    alpha_3c: np.ndarray,
    ambient: float = 0.20,
) -> np.ndarray:
    dark_room = image_f * ambient
    lit_wood = projector_frame.astype(np.float32) * albedo * 1.15
    comp = dark_room * (1.0 - 0.55 * alpha_3c) + lit_wood * alpha_3c
    return np.clip(comp, 0, 255).astype(np.uint8)


def _save_gif(frames_bgr: Sequence[np.ndarray], path: Path, fps: int) -> None:
    pil_frames = [
        Image.fromarray(cv.cvtColor(f, cv.COLOR_BGR2RGB)).quantize(colors=192, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    duration_ms = max(20, int(round(1000.0 / max(fps, 1))))
    pil_frames[0].save(
        path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def _save_mp4(frames_bgr: Sequence[np.ndarray], path: Path, fps: int) -> None:
    if not frames_bgr:
        raise ValueError("Cannot write an empty video.")
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    writer = cv.VideoWriter(str(path), fourcc, float(fps), (w, h))
    if not writer.isOpened():
        raise OSError(f"Failed to open VideoWriter for {path}")
    try:
        for frame in frames_bgr:
            writer.write(frame)
    finally:
        writer.release()


def render_animation(
    image: np.ndarray,
    mode: PhysicalMode = "exterior",
    target: ProjectionTarget = "surface",
    theme: SceneTheme = "aurora",
    per_room: bool = False,
    room_themes: Sequence[SceneTheme] = ("aurora", "hearth", "forest"),
    output_mode: OutputMode = "composite",
    n_frames: int = 48,
    fps: int = 16,
    margin: int = 3,
    ambient: float = 0.20,
    output_mp4: Path | str | None = None,
    output_gif: Path | str | None = None,
    detection: dict[str, Any] | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    """Render a seamlessly looping procedural projection animation onto a physical photo.

    When ``per_room=True`` and ``mode='interior'`` detects multiple rooms (e.g.,
    an open-front dollhouse), each room receives its own distinct procedural
    theme from ``room_themes`` with strict zero-spill masking.
    """
    det = detection if detection is not None else detect_physical(image, mode=mode)
    h, w = image.shape[:2]

    use_rooms = per_room and mode == "interior" and len(det["rooms"]) >= 2
    sorted_rooms = sort_rooms_reading_order(det["rooms"]) if use_rooms else []

    if use_rooms:
        eroded_rooms = [erode_mask(rm, margin) if margin > 0 else rm for rm in sorted_rooms]
        # Exclude any recessed window masks cleanly
        if np.any(det["recessed_mask"]):
            rec_dil = cv.dilate(det["recessed_mask"], np.ones((3, 3), np.uint8), iterations=2)
            eroded_rooms = [cv.bitwise_and(rm, cv.bitwise_not(rec_dil)) for rm in eroded_rooms]
        eroded_rooms = [rm for rm in eroded_rooms if np.any(rm)]
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        for rm in eroded_rooms:
            combined_mask = cv.bitwise_or(combined_mask, rm)
        room_specs = []
        for idx, rm in enumerate(eroded_rooms):
            ys, xs = np.nonzero(rm)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            r_theme = room_themes[idx % len(room_themes)]
            room_specs.append((rm, x0, y0, x1 - x0, y1 - y0, r_theme, _build_cache(y1 - y0, x1 - x0, seed + idx * 7)))
    else:
        base_mask = det["rooms_mask"] if (target == "rooms" and np.any(det["rooms_mask"])) else det["surface"]
        combined_mask = erode_mask(base_mask, margin) if margin > 0 else base_mask
        ys, xs = np.nonzero(combined_mask)
        if len(xs) == 0:
            raise ValueError("Projection mask is empty after erosion.")
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        main_cache = _build_cache(bh, bw, seed)

    image_f = image.astype(np.float32)
    albedo = np.clip(image_f / 225.0, 0.2, 1.15)
    alpha_3c = (cv.GaussianBlur(combined_mask, (5, 5), 0).astype(np.float32) / 255.0)[..., None]

    frames: list[np.ndarray] = []
    for f_idx in range(n_frames):
        phase = 2.0 * np.pi * (f_idx / max(n_frames, 1))
        projector_frame = np.zeros_like(image)

        if use_rooms:
            for rm, rx0, ry0, rbw, rbh, r_theme, r_cache in room_specs:
                art = render_scene_frame(r_theme, phase, height=rbh, width=rbw, seed=seed, cache=r_cache)
                sub_mask = rm[ry0 : ry0 + rbh, rx0 : rx0 + rbw]
                roi = projector_frame[ry0 : ry0 + rbh, rx0 : rx0 + rbw]
                roi[sub_mask > 0] = art[sub_mask > 0]
        else:
            art = render_scene_frame(theme, phase, height=bh, width=bw, seed=seed, cache=main_cache)
            fitted = np.zeros_like(image)
            fitted[y0 : y0 + bh, x0 : x0 + bw] = art
            projector_frame = cv.bitwise_and(fitted, fitted, mask=combined_mask)

        assert not projector_frame[combined_mask == 0].any()

        if output_mode == "projector":
            frame_out = projector_frame
        elif output_mode == "composite":
            frame_out = _composite_dark_room(image_f, albedo, projector_frame, alpha_3c, ambient=ambient)
        elif output_mode == "side_by_side":
            comp = _composite_dark_room(image_f, albedo, projector_frame, alpha_3c, ambient=ambient)
            frame_out = np.hstack([projector_frame, comp])
        else:
            raise ValueError(f"Unknown output_mode '{output_mode}'.")

        frames.append(frame_out)

    if output_mp4 is not None:
        mp4_path = Path(output_mp4)
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        _save_mp4(frames, mp4_path, fps=fps)

    if output_gif is not None:
        gif_path = Path(output_gif)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        _save_gif(frames, gif_path, fps=fps)

    return {
        "frames": frames,
        "mask": combined_mask,
        "detection": det,
        "used_per_room": use_rooms,
        "n_frames": len(frames),
        "fps": fps,
    }


def _fit_letterbox(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize and center a frame on a deep charcoal theater canvas without distortion."""
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv.resize(frame, (nw, nh), interpolation=cv.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), (14, 14, 18), dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _draw_caption_bar(frame: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    """Stamp a crisp portfolio lower-third title bar onto a reel frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    bar_h = 46
    overlay = out.copy()
    cv.rectangle(overlay, (0, h - bar_h), (w, h), (12, 16, 26), -1)
    cv.addWeighted(overlay, 0.78, out, 0.22, 0.0, out)
    cv.putText(out, title, (16, h - 24), cv.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 255), 1, cv.LINE_AA)
    cv.putText(out, subtitle, (16, h - 7), cv.FONT_HERSHEY_SIMPLEX, 0.43, (165, 210, 235), 1, cv.LINE_AA)
    return out


def render_portfolio_reel(
    specs: Sequence[dict[str, Any]],
    output_mp4: Path | str | None = None,
    output_gif: Path | str | None = None,
    canvas_size: tuple[int, int] = (720, 480),
    frames_per_clip: int = 36,
    crossfade_frames: int = 6,
    fps: int = 15,
    margin: int = 3,
    max_dim: int = 720,
) -> list[np.ndarray]:
    """Render a multi-structure showcase reel switching cleanly across physical models.

    Each entry in ``specs`` is a dict with keys:
    ``path`` (Path/str), ``title`` (str), ``mode`` ('exterior'|'interior'),
    optional ``target`` ('surface'|'rooms'), ``theme`` ('aurora'|'hearth'|'forest'),
    and ``per_room`` (bool).
    """
    target_w, target_h = canvas_size
    clips: list[list[np.ndarray]] = []

    for spec in specs:
        img = read(spec["path"], max_dim=max_dim)
        mode: PhysicalMode = spec.get("mode", "exterior")
        target: ProjectionTarget = spec.get("target", "surface")
        theme: SceneTheme = spec.get("theme", "aurora")
        per_room: bool = bool(spec.get("per_room", False))

        res = render_animation(
            img,
            mode=mode,
            target=target,
            theme=theme,
            per_room=per_room,
            output_mode=spec.get("output_mode", "composite"),
            n_frames=frames_per_clip,
            fps=fps,
            margin=margin,
        )
        det = res["detection"]
        kinds = [f["kind"] for f in det["features"]]
        n_win = kinds.count("window") + kinds.count("recessed_window")
        n_door = kinds.count("door")
        if res["used_per_room"]:
            sub = f"Mode: interior (per-room) | {len(det['rooms'])} rooms | {n_win} side windows avoided"
        else:
            sub = f"Mode: {mode} | wall: {det['wall_coverage_pct']:.1f}% | {n_win} windows, {n_door} doors excluded"

        clip_frames = [
            _draw_caption_bar(_fit_letterbox(fr, target_w, target_h), spec["title"], sub)
            for fr in res["frames"]
        ]
        clips.append(clip_frames)

    if not clips:
        raise ValueError("specs must contain at least one clip specification.")

    reel: list[np.ndarray] = list(clips[0])
    for nxt in clips[1:]:
        xf = min(crossfade_frames, len(reel), len(nxt))
        if xf > 0:
            tail = reel[-xf:]
            reel = reel[:-xf]
            for i in range(xf):
                alpha = (i + 1) / (xf + 1)
                blended = cv.addWeighted(tail[i], 1.0 - alpha, nxt[i], alpha, 0.0)
                reel.append(blended)
            reel.extend(nxt[xf:])
        else:
            reel.extend(nxt)

    if output_mp4 is not None:
        mp4_path = Path(output_mp4)
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        _save_mp4(reel, mp4_path, fps=fps)

    if output_gif is not None:
        gif_path = Path(output_gif)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        _save_gif(reel, gif_path, fps=fps)

    return reel
