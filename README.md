# LUMEN — Intelligent Projection Mapping Using Computer Vision

An end-to-end computer vision, segmentation, geometric optimization, homography, and procedural animation prototype that automatically adapts reusable visual storytelling to physical architectural facades and cutaway interiors—identifying projectable walls, excluding windows and doors, minimizing edge spill, and rendering seamlessly looping zero-spill projector videos.

> **Portfolio context:** Designed by Adrian Rodriguez to connect classical computer vision, perceptual color-space segmentation (CIELAB + GrabCut), linear algebra (planar homography), mathematical optimization, and procedural graphics to theme-park / Imagineering-inspired spatial storytelling.

![LUMEN Phase 6 Animated Multi-Structure Reel](docs/lumen_phase6_reel.gif)

---

## Launch Directly in Google Colab

| Notebook | Purpose | Launch |
|---|---|---|
| **Phase 6 — Procedural Animation & Per-Room Reel** | Generate seamlessly looping `.mp4` / `.gif` projections (aurora night sky, flickering hearth, enchanted firefly forest) with per-room interior storytelling and zero-spill HDMI video export | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/lumen/blob/main/notebooks/LUMEN_Phase_6_Procedural_Animation.ipynb) |
| **Phase 5 — Physical 3D Models (Exterior & Interior)** | Upload iPhone `.HEIC`/`.JPG`/`.PNG` photos of wooden facades or cutaway interiors; runs CIELAB + GrabCut wall/opening detection, interior room wall isolation, HDMI mask export, and dark-room projection simulation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/lumen/blob/main/notebooks/LUMEN_Phase_5_Physical_Validation.ipynb) |
| **Phase 4 — Modular Synthetic Pipeline** | Synced Colab + local notebook backed by `src/lumen/` — contrast sweeps, 66-observation margin optimization, and homography RMSE validation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/lumen/blob/main/notebooks/LUMEN_Phase_4_Modular.ipynb) |
| **Phase 4 — Original Baseline** | Preserved standalone Phase 1–4 educational notebook with inline implementations and saved synthetic outputs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/lumen/blob/main/notebooks/LUMEN_Phase_4_Baseline.ipynb) |

---

## Pipeline & Roadmap

```text
Camera / iPhone (.HEIC/.JPG) -> CIELAB Ambient Backdrop Model & Directional Warmth
  -> GrabCut Boundary Refinement -> Cut-Through Opening Extraction (Windows / Doors / Arches)
  -> Interior Mode: Recessed Window Black-Hat Exclusion & Structural Room Wall Segmentation
  -> Safety Margin Erosion (Spill Optimization) -> Planar Homography / Adaptive Rendering
  -> Procedural Animation Engine (Aurora · Hearth · Firefly Forest) -> Zero-Spill HDMI MP4 / GIF
```

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | Environment setup & reproducible synthetic dataset (Buildings A & B across front, angled, and dim views) | Completed |
| **Phase 2** | Automatic Otsu segmentation, exterior boundary detection, and window/door feature classification | Completed |
| **Phase 3** | Procedural night-sky artwork, wall-only projection masking, and 66-observation margin optimization | Completed |
| **Phase 4** | 4-corner planar homography perspective correction & held-out opening-center RMSE validation | Completed (synthetic) |
| **Phase 5** | Real-world 3D wooden exterior & interior validation (`.HEIC` support, CIELAB + GrabCut, recessed window avoidance, interior room wall segmentation) | Completed (4 wooden models validated) |
| **Phase 6** | Seamless procedural animation (aurora + shooting stars, flickering hearth, enchanted firefly forest), per-room interior themes, and MP4/GIF reel export | Completed |
| **Phase 7** | Integrated live demonstration & hardware projector alignment (camera-to-projector calibration) | Next |

---

## Validated Results

### Phase 6 — Per-Room Interior Storytelling & Multi-Structure Animation

![LUMEN Phase 6 Storyboard](docs/lumen_phase6_storyboard.png)

- **Seamless periodic loops:** Every procedural scene (`aurora`, `hearth`, `forest`) is parameterized over phase $\theta \in [0, 2\pi)$ for jump-free continuous playback on physical structures.
- **Per-room interior mapping (`per_room=True`):** Automatically assigns distinct animated themes to each detected room inside cutaway models while keeping shelves, vertical dividers, and recessed side-wall windows unlit.
- **Dual export modes:** Outputs either **zero-spill HDMI projector videos** (`--output-mode projector`, guaranteed `0,0,0` black outside walls and inside openings) or **dark-room lit-wood simulations** (`--output-mode composite`).

### Phase 5 — Real-World 3D Wooden Models (`results/physical_validation.csv`)

![LUMEN Phase 5 Physical 3D Showcase](docs/lumen_phase5_physical_showcase.png)

Testing the Phase 4 grayscale baseline directly on iPhone `.HEIC` photographs revealed an immediate real-world failure mode: because the light gray wall behind the wooden structures has nearly identical luminance (`L* ≈ 170–197`) to the wood (`L* ≈ 142–220`), grayscale Otsu merges the background wall with the structure on all 4 photos. Modeling background chromaticity in **CIELAB (`a*`, `b*`)** + **GrabCut** resolves this across both exterior facades and cutaway interiors:

| Photo | Model & View | Target | Phase 4 Grayscale Otsu | Phase 5 Wall (%) | Windows Excluded | Doors / Arches | Interior Rooms |
|---|---|---|---|---:|---:|---:|---:|
| `IMG_5578.HEIC` | Wooden Castle — Exterior | `surface` | Failed (wall/backdrop merge) | 48.12% | 13 | 1 door, 1 arch | — |
| `IMG_5580.HEIC` | Wooden Castle — Interior | `surface` | Failed (wall/backdrop merge) | 48.84% | 18 | 1 door | 2 |
| `IMG_5581.HEIC` | Wooden House — Interior | `rooms` | Failed (wall/backdrop merge) | 30.24% | 4 (recessed panes) | 0 | 3 |
| `IMG_5582.HEIC` | Wooden House — Exterior | `surface` | Failed (wall/backdrop merge) | 38.14% | 0 | 0 | — |

### Phases 1–4 — Synthetic Camera-View Benchmarks (`results/`)

![LUMEN Phase 4 Synthetic Showcase](docs/lumen_phase4_showcase.png)

- **Contrast robustness (`results/contrast.csv`):** Fixed threshold (128) dropped to `0.00%` IoU at 40% and 20% contrast; Otsu maintained `100.00%` (`> 0.9999`) IoU across all 5 contrast levels.
- **Margin optimization (`results/margin_summary.csv`):** Across 66 observations (6 views × 11 margins), **1 px** was the sole feasible margin under `Max Spill <= 0.1%` and `Min Coverage >= 97%` (**0.00%** mean spill, **98.16%** mean coverage, **97.94%** min coverage).
- **Perspective correction (`results/alignment.csv`):** 4-corner planar homography reduced unseen opening-center RMSE from **71.71 → 0.93 px** (-98.7%) on `A_angle` and **49.65 → 0.88 px** (-98.2%) on `B_angle`.

> **Scope & Limitations:** Physical dark-room renders simulate camera-view projection. Full physical projector deployment still requires camera-to-projector structured-light calibration and live optical spill verification (Phase 7).

---

## Repository Structure

```text
lumen/
├── assets/
│   ├── templates/
│   │   ├── cutout_A.svg                        # Printable Building A template (pitched roof, 15 cm wide)
│   │   └── cutout_B.svg                        # Printable Building B template (flat roof, 11.25 cm wide)
│   └── capture_checklist.csv                   # 24-shot physical data collection protocol
├── docs/
│   ├── LUMEN_Project_Overview.md               # Methodology, findings, and roadmap
│   ├── lumen_phase4_showcase.png               # Phase 4 synthetic detection & homography showcase
│   ├── lumen_phase5_physical_showcase.png      # Phase 5 real wooden exterior & interior showcase
│   ├── lumen_phase6_storyboard.png             # Phase 6 per-room storytelling & reel keyframes
│   └── lumen_phase6_reel.gif                   # Phase 6 animated multi-structure projection reel
├── notebooks/
│   ├── LUMEN_Phase_4_Baseline.ipynb            # Preserved standalone Phase 4 Colab notebook
│   ├── LUMEN_Phase_4_Modular.ipynb             # Synced Phase 1–4 modular Colab + local notebook
│   ├── LUMEN_Phase_5_Physical_Validation.ipynb # Phase 5 exterior & interior physical photo notebook
│   └── LUMEN_Phase_6_Procedural_Animation.ipynb # Phase 6 animated MP4/GIF & per-room notebook
├── results/
│   ├── comparison.csv                          # Per-view fixed vs. Otsu IoU
│   ├── contrast.csv                            # 5-level contrast sweep IoU
│   ├── projection_metrics.csv                  # 66 margin sweep observations
│   ├── margin_summary.csv                      # Aggregated margin feasibility table
│   ├── alignment.csv                           # Rectangle vs. homography RMSE per view
│   └── physical_validation.csv                 # Phase 4 vs. Phase 5 real-photo validation summary
├── src/lumen/
│   ├── templates.py                            # Building A/B geometry, SVG generator, synthetic dataset
│   ├── segmentation.py                         # Image I/O (JPEG/PNG/HEIC), preprocessing, fixed/Otsu, IoU
│   ├── detection.py                            # Synthetic facade isolation, opening classification, batch runner
│   ├── physical.py                             # Phase 5 CIELAB+GrabCut exterior/interior detector & room renderer
│   ├── rendering.py                            # Procedural night sky, mask erosion, rectangular projection
│   ├── animation.py                            # Phase 6 seamless procedural scenes, per-room & MP4/GIF reel engine
│   ├── geometry.py                             # Corner ordering, planar homography warp, RMSE scoring
│   ├── evaluation.py                           # Spill/coverage metrics, margin selection, benchmark runner
│   ├── visualization.py                        # Image grids, histograms, contrast & margin charts
│   └── cli.py                                  # CLI entry point (benchmark, batch, physical, animate, export-kit)
├── tests/
│   ├── test_segmentation_detection.py
│   ├── test_projection_margin.py
│   ├── test_geometry_cli.py
│   ├── test_physical.py
│   └── test_animation.py
└── pyproject.toml
```

---

## Local Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run full test suite (Phases 1–6)
pytest -v

# Render a zero-spill HDMI projector MP4 loop for a wooden castle exterior
python -m lumen.cli animate path/to/castle.HEIC --mode exterior --theme aurora --output-mode projector --mp4 outputs/castle_hdmi.mp4

# Render a per-room animated interior loop (aurora + hearth + firefly forest) for a wooden dollhouse
python -m lumen.cli animate path/to/house_interior.HEIC --mode interior --per-room --output-mode composite --mp4 outputs/house_rooms.mp4 --gif outputs/house_rooms.gif

# Run Phase 5 static detection & dark-room preview on any .HEIC/.JPG/.PNG photo
python -m lumen.cli physical path/to/castle_interior.HEIC --mode interior --target surface --margin 3 --output-dir outputs/castle_int

# Reproduce all Phase 1–4 synthetic benchmarks, previews, and LUMEN_Test_Kit.zip
python -m lumen.cli benchmark --output-dir outputs/synthetic_benchmark --export-kit
```
