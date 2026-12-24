# LUMEN — Intelligent Projection Mapping Using Computer Vision

An end-to-end computer vision, segmentation, geometric optimization, and homography prototype that automatically adapts reusable visual artwork to physical architectural facades—identifying exterior walls, excluding windows and doors, minimizing edge spill, and correcting perspective distortion.

> **Portfolio context:** Designed by Adrian Rodriguez to connect classical computer vision, statistical thresholding, linear algebra (planar homography), and mathematical optimization to theme-park / Imagineering-inspired spatial storytelling. Current benchmarks are validated on synthetic camera-view simulations; physical model validation and camera-projector calibration are the active next phases.

![LUMEN Phase 4 Showcase](docs/lumen_phase4_showcase.png)

---

## Launch Directly in Google Colab

| Notebook | Purpose | Launch |
|---|---|---|
| **Phase 4 — Modular Pipeline (Recommended)** | Synced Colab + local notebook backed by `src/lumen/` — synthetic benchmarks, contrast & margin curves, homography RMSE, and Phase 5 physical photo upload | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/lumen/blob/main/notebooks/LUMEN_Phase_4_Modular.ipynb) |
| **Phase 4 — Original Baseline** | Preserved standalone Phase 1–4 educational notebook with inline implementations and saved synthetic outputs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/lumen/blob/main/notebooks/LUMEN_Phase_4_Baseline.ipynb) |

---

## Pipeline & Roadmap

```text
Camera / Photo -> Preprocessing & Otsu Segmentation -> Largest-Component Facade Isolation
  -> Convex-Hull Opening Extraction (Windows vs. Doors) -> Safety Margin Erosion (Spill Optimization)
  -> 4-Corner Planar Homography (Template -> Camera) -> Masked Adaptive Rendering -> RMSE / IoU Evaluation
```

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | Environment setup & reproducible synthetic dataset (Buildings A & B across front, angled, and dim views) | Completed |
| **Phase 2** | Automatic Otsu segmentation, exterior boundary detection, and window/door feature classification | Completed |
| **Phase 3** | Procedural night-sky artwork, wall-only projection masking, and 66-observation margin optimization | Completed |
| **Phase 4** | 4-corner planar homography perspective correction & held-out opening-center RMSE validation | Completed (synthetic) |
| **Phase 5** | Physical cardboard model construction (`A_01`/`A_02`/`B_01`/`B_02` -> 24-shot dataset) & real-photo validation | Next |
| **Phase 6** | Procedural nighttime animation (animated aurora, twinkling stars, shooting stars) reused across layouts | Planned |
| **Phase 7** | Integrated side-by-side demonstration switching between Building A and Building B | Planned |
| **Phase 8** | Portfolio release & camera-to-projector physical calibration extension | Planned |

---

## Validated Synthetic Results (Phases 1–4)

All tables below are reproducible from `src/lumen/` and committed under [`results/`](results/).

### 1. Segmentation Under Varying Contrast (`results/contrast.csv`)

| Contrast | Otsu Cutoff | Fixed (128) IoU | Otsu IoU |
|---:|---:|---:|---:|
| 100% (`1.0`) | 121 | 99.99% | 100.00% |
| 80% (`0.8`) | 100 | 99.58% | 100.00% |
| 60% (`0.6`) | 80 | 98.22% | 100.00% |
| 40% (`0.4`) | 60 | 0.00% | 100.00% |
| 20% (`0.2`) | 39 | 0.00% | 100.00% |

### 2. Margin Optimization Across 66 Observations (`results/margin_summary.csv`)

Evaluated across 6 synthetic views × 11 erosion margins (`0–10 px`) with constraints `Max Spill <= 0.1%` and `Min Coverage >= 97.0%`:

| Metric | Value |
|---|---|
| Optimal margin | **1 px** (sole feasible setting) |
| Mean projection spill | **0.00%** |
| Mean surface coverage | **98.16%** |
| Minimum surface coverage | **97.94%** |

### 3. Perspective Correction Error at Unseen Opening Centers (`results/alignment.csv`)

| View | Rectangle Fit RMSE (px) | Homography RMSE (px) | Error Reduction |
|---|---:|---:|---:|
| `A_angle` | 71.71 | **0.93** | -98.7% |
| `B_angle` | 49.65 | **0.88** | -98.2% |
| `A_dim` | 42.52 | **0.48** | -98.9% |
| `B_dim` | 26.77 | **0.81** | -97.0% |
| `A_front` | 0.38 | 0.86 | — |
| `B_front` | 0.00 | 0.50 | — |

> **Scope & Limitations:** All metrics above come from synthetic images of two flat, upright, convex facades with high wall-to-opening contrast. Physical camera noise, shadows, lens distortion, optical projector spill, and camera-to-projector calibration remain to be measured in Phase 5+.

---

## Repository Structure

```text
lumen/
├── assets/
│   ├── templates/
│   │   ├── cutout_A.svg                 # Printable Building A template (pitched roof, 15 cm wide)
│   │   └── cutout_B.svg                 # Printable Building B template (flat roof, 11.25 cm wide)
│   └── capture_checklist.csv            # 24-shot physical data collection protocol
├── docs/
│   ├── LUMEN_Project_Overview.md        # Methodology, findings, and year-end roadmap
│   └── lumen_phase4_showcase.png        # Phase 4 detection & perspective correction summary
├── notebooks/
│   ├── LUMEN_Phase_4_Baseline.ipynb     # Preserved standalone Phase 4 Colab notebook
│   └── LUMEN_Phase_4_Modular.ipynb      # Synced Colab + local notebook powered by src/lumen/
├── results/
│   ├── comparison.csv                   # Per-view fixed vs. Otsu IoU
│   ├── contrast.csv                     # 5-level contrast sweep IoU
│   ├── projection_metrics.csv           # 66 margin sweep observations
│   ├── margin_summary.csv               # Aggregated margin feasibility table
│   └── alignment.csv                    # Rectangle vs. homography RMSE per view
├── src/lumen/
│   ├── templates.py                     # Building A/B geometry, SVG generator, synthetic dataset
│   ├── segmentation.py                  # Image I/O, preprocessing, fixed/Otsu, IoU, contrast sweeps
│   ├── detection.py                     # Facade isolation, opening classification, batch runner
│   ├── rendering.py                     # Procedural night sky, mask erosion, rectangular projection
│   ├── geometry.py                      # Corner ordering, planar homography warp, RMSE scoring
│   ├── evaluation.py                    # Spill/coverage metrics, margin selection, benchmark runner
│   ├── visualization.py                 # Image grids, histograms, contrast & margin charts
│   └── cli.py                           # CLI entry point (benchmark, batch, export-kit)
├── tests/
│   ├── test_segmentation_detection.py
│   ├── test_projection_margin.py
│   └── test_geometry_cli.py
└── pyproject.toml
```

---

## Local Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run unit tests (Phases 1–4)
pytest -v

# Reproduce all synthetic benchmarks, previews, and LUMEN_Test_Kit.zip
python -m lumen.cli benchmark --output-dir outputs/synthetic_benchmark --export-kit

# Run detection + perspective-corrected alignment on your physical model photos
python -m lumen.cli batch path/to/photos --method otsu --align --margin 1 --output-dir outputs/physical_check
```

---

## Next Step: Phase 5 Physical Validation

1. Print [`assets/templates/cutout_A.svg`](assets/templates/cutout_A.svg) and [`assets/templates/cutout_B.svg`](assets/templates/cutout_B.svg) at 100% scale, trim the exterior outline (keeping the black windows and doors intact), and mount flat on cardboard.
2. Photograph `A_01.jpg` (straight-on), `A_02.jpg` (15° left), `B_01.jpg` (straight-on), and `B_02.jpg` (15° left) against an evenly lit matte black backdrop following [`assets/capture_checklist.csv`](assets/capture_checklist.csv).
3. Test locally with `python -m lumen.cli batch photos/ --align` or open **Phase 4 — Modular Pipeline** in Colab and set `UPLOAD_PHOTOS = True` in Section 6.
