"""Phase 6 tests: procedural animation loops, per-room themes, MP4/GIF export, and portfolio reel."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from PIL import Image
import pytest

from lumen.animation import (
    cozy_hearth_frame,
    enchanted_forest_frame,
    night_sky_frame,
    render_animation,
    render_portfolio_reel,
    render_scene_frame,
)
from lumen.cli import main as cli_main
from test_physical import _make_wooden_scene


def test_procedural_scenes_loop_seamlessly_and_vary_over_time():
    for theme in ("aurora", "hearth", "forest"):
        f0 = render_scene_frame(theme, 0.0, height=160, width=200)
        f_mid = render_scene_frame(theme, np.pi, height=160, width=200)
        f_end = render_scene_frame(theme, 2.0 * np.pi, height=160, width=200)

        assert f0.shape == (160, 200, 3)
        assert f0.dtype == np.uint8
        # Seamless loop: phase=0 and phase=2*pi match closely (allowing float rounding)
        assert float(np.max(np.abs(f0.astype(int) - f_end.astype(int)))) <= 2.0
        # Animation genuinely changes mid-cycle
        assert float(np.mean(np.abs(f0.astype(float) - f_mid.astype(float)))) > 0.5

    with pytest.raises(ValueError, match="Unknown theme"):
        render_scene_frame("invalid", 0.0, height=100, width=100)  # type: ignore[arg-type]


def test_render_animation_zero_spill_and_exports_mp4_gif(tmp_path):
    img = _make_wooden_scene(interior=False)
    mp4_path = tmp_path / "castle_proj.mp4"
    gif_path = tmp_path / "castle_proj.gif"

    res = render_animation(
        img,
        mode="exterior",
        theme="aurora",
        output_mode="projector",
        n_frames=8,
        fps=10,
        margin=2,
        output_mp4=mp4_path,
        output_gif=gif_path,
    )
    assert res["n_frames"] == 8
    assert res["used_per_room"] is False
    mask = res["mask"]
    for fr in res["frames"]:
        assert not fr[mask == 0].any()

    # Verify readable MP4 and animated GIF
    assert mp4_path.exists() and mp4_path.stat().st_size > 1000
    cap = cv.VideoCapture(str(mp4_path))
    assert cap.isOpened()
    ok, first = cap.read()
    cap.release()
    assert ok and first.shape == img.shape

    assert gif_path.exists() and gif_path.stat().st_size > 1000
    with Image.open(gif_path) as im:
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 0) == 8


def test_per_room_interior_animation_and_side_by_side():
    img = _make_wooden_scene(interior=True)
    res = render_animation(
        img,
        mode="interior",
        per_room=True,
        output_mode="side_by_side",
        n_frames=4,
        fps=8,
        margin=2,
    )
    assert res["used_per_room"] is True
    assert len(res["frames"]) == 4
    # Side-by-side doubles width
    assert res["frames"][0].shape == (img.shape[0], img.shape[1] * 2, 3)


def test_portfolio_reel_and_animate_cli(tmp_path):
    ext_path = tmp_path / "ext.jpg"
    int_path = tmp_path / "int.jpg"
    cv.imwrite(str(ext_path), _make_wooden_scene(interior=False))
    cv.imwrite(str(int_path), _make_wooden_scene(interior=True))

    reel_mp4 = tmp_path / "reel.mp4"
    reel_gif = tmp_path / "reel.gif"
    reel = render_portfolio_reel(
        [
            {"path": ext_path, "title": "Model Exterior", "mode": "exterior", "theme": "aurora"},
            {"path": int_path, "title": "Model Interior", "mode": "interior", "per_room": True},
        ],
        output_mp4=reel_mp4,
        output_gif=reel_gif,
        canvas_size=(400, 300),
        frames_per_clip=6,
        crossfade_frames=2,
        fps=10,
        max_dim=400,
    )
    # 6 + 6 - 2 crossfade = 10 frames
    assert len(reel) == 10
    assert reel[0].shape == (300, 400, 3)
    assert reel_mp4.exists() and reel_gif.exists()

    # Verify CLI animate command
    cli_mp4 = tmp_path / "cli_anim.mp4"
    rc = cli_main(
        [
            "animate",
            str(int_path),
            "--mode",
            "interior",
            "--per-room",
            "--frames",
            "4",
            "--fps",
            "8",
            "--max-dim",
            "400",
            "--mp4",
            str(cli_mp4),
        ]
    )
    assert rc == 0
    assert cli_mp4.exists()
