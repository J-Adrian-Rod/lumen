"""Command-line interface for Project LUMEN benchmarks and physical photo evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

import cv2 as cv

from .detection import IMAGE_EXTENSIONS, batch
from .evaluation import run_synthetic_benchmarks
from .geometry import align
from .physical import detect_physical, project_physical
from .rendering import night_sky, project
from .segmentation import read
from .templates import CAPTURE_CHECKLIST_CSV, render_cutout_svg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lumen",
        description="LUMEN — Intelligent Projection Mapping Using Computer Vision",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    bench = subparsers.add_parser(
        "benchmark",
        help="Run the full Phase 1–4 synthetic benchmark suite and export CSVs/previews",
    )
    bench.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/synthetic_benchmark"),
        help="Directory to write synthetic samples, benchmark CSVs, and preview PNGs",
    )
    bench.add_argument(
        "--export-kit",
        action="store_true",
        help="Also bundle SVG templates, checklist, and CSVs into LUMEN_Test_Kit.zip",
    )

    run_batch = subparsers.add_parser(
        "batch",
        help="Run baseline facade detection and optional homography alignment on a folder of photos",
    )
    run_batch.add_argument("folder", type=Path, help="Folder containing JPEG, PNG, or HEIC photos")
    run_batch.add_argument(
        "--method",
        choices=("otsu", "fixed"),
        default="otsu",
        help="Thresholding method (default: otsu)",
    )
    run_batch.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for overlays, masks, JSON metadata, and counts.csv",
    )
    run_batch.add_argument(
        "--align",
        action="store_true",
        help="Also generate perspective-corrected projections for files starting with A or B",
    )
    run_batch.add_argument(
        "--margin",
        type=int,
        default=1,
        help="Safety margin in pixels for perspective-corrected projection (default: 1)",
    )

    phys = subparsers.add_parser(
        "physical",
        help="Run Phase 5 chromatic + GrabCut detector and projection renderer on physical model photos",
    )
    phys.add_argument("input", type=Path, help="Single image file or folder of JPEG/PNG/HEIC photos")
    phys.add_argument(
        "--mode",
        choices=("exterior", "interior"),
        default="exterior",
        help="Structure view mode: exterior facade or cutaway interior (default: exterior)",
    )
    phys.add_argument(
        "--target",
        choices=("surface", "rooms"),
        default="surface",
        help="Project onto full wall surface or detected interior room back-walls (default: surface)",
    )
    phys.add_argument(
        "--margin",
        type=int,
        default=3,
        help="Inward erosion safety margin in pixels (default: 3)",
    )
    phys.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/physical"),
        help="Output directory for overlays, projector masks, composites, and metadata JSON",
    )

    kit = subparsers.add_parser(
        "export-kit",
        help="Write printable cutout_A.svg, cutout_B.svg, and capture_checklist.csv",
    )
    kit.add_argument(
        "--output-dir",
        type=Path,
        default=Path("assets"),
        help="Destination directory for templates and checklist",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        out = args.output_dir
        out.mkdir(parents=True, exist_ok=True)
        results_dir = out / "results"
        res = run_synthetic_benchmarks(work_dir=out, save_results_dir=results_dir)
        art = night_sky()
        best = res["best_margin"] if res["best_margin"] is not None else 1

        for name in ("A_front", "B_front"):
            photo = read(out / "samples" / f"{name}.jpg")
            _, _, output = project(photo, art, margin=best)
            cv.imwrite(str(results_dir / f"{name}_projection.png"), output)

        for name in ("A_angle", "B_angle"):
            photo = read(out / "samples" / f"{name}.jpg")
            _, aligned, front = align(photo, name[0], art=art, margin=best)
            cv.imwrite(str(results_dir / f"{name}_aligned.png"), aligned)
            cv.imwrite(str(results_dir / f"{name}_front_rectified.png"), front)

        if args.export_kit:
            kit_path = out / "LUMEN_Test_Kit.zip"
            with zipfile.ZipFile(kit_path, "w") as zf:
                for fname in ("cutout_A.svg", "cutout_B.svg", "capture.csv"):
                    zf.write(out / fname, arcname=fname)
                for fname in (
                    "comparison.csv",
                    "projection_metrics.csv",
                    "contrast.csv",
                    "margin_summary.csv",
                    "alignment.csv",
                ):
                    zf.write(results_dir / fname, arcname=fname)
            print(f"Exported test kit to {kit_path}")

        print(f"Selected optimal margin: {res['best_margin']} px")
        print("\nAlignment RMSE (px):")
        print(res["alignment"].round(2).to_string(index=False))
        return 0

    if args.command == "batch":
        out = (
            args.output_dir
            if args.output_dir is not None
            else Path("outputs") / args.folder.resolve().name / args.method
        )
        batch(args.folder, method=args.method, output_dir=out, verbose=True)
        if args.align:
            art = night_sky()
            for path in sorted(args.folder.iterdir()):
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                model = path.name[0].upper()
                if model not in ("A", "B"):
                    continue
                try:
                    _, aligned, front = align(read(path), model, art=art, margin=args.margin)
                    cv.imwrite(str(out / f"{path.name}_aligned.png"), aligned)
                    cv.imwrite(str(out / f"{path.name}_front_rectified.png"), front)
                except (ValueError, cv.error) as exc:
                    print(f"{path.name} alignment skipped: {exc}")
        return 0

    if args.command == "physical":
        out = args.output_dir
        out.mkdir(parents=True, exist_ok=True)
        if args.input.is_dir():
            paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        else:
            paths = [args.input]
        if not paths:
            raise FileNotFoundError(f"No JPEG/PNG/HEIC images found at {args.input}")

        art = night_sky(seed=7)
        for path in paths:
            img = read(path)
            det = detect_physical(img, mode=args.mode)
            rendered = project_physical(
                img, art=art, detection=det, mode=args.mode, margin=args.margin, target=args.target
            )
            stem = path.stem
            cv.imwrite(str(out / f"{stem}_overlay.png"), det["overlay"])
            cv.imwrite(str(out / f"{stem}_mask.png"), rendered["mask"])
            cv.imwrite(str(out / f"{stem}_projector.png"), rendered["projector_frame"])
            cv.imwrite(str(out / f"{stem}_composite.png"), rendered["composite"])
            meta = {
                "file": path.name,
                "mode": args.mode,
                "target": args.target,
                "bg_ab": det["bg_ab"],
                "warmth_otsu": det["warmth_otsu"],
                "wall_coverage_pct": det["wall_coverage_pct"],
                "room_count": len(det["rooms"]),
                "features": det["features"],
            }
            (out / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"{path.name}: mode={args.mode} wall={det['wall_coverage_pct']:.1f}% "
                f"openings={len(det['features'])} rooms={len(det['rooms'])}"
            )
        return 0

    if args.command == "export-kit":
        templates_dir = args.output_dir / "templates"
        templates_dir.mkdir(parents=True, exist_ok=True)
        for model in ("A", "B"):
            (templates_dir / f"cutout_{model}.svg").write_text(
                render_cutout_svg(model), encoding="utf-8"
            )
        (args.output_dir / "capture_checklist.csv").write_text(
            CAPTURE_CHECKLIST_CSV, encoding="utf-8"
        )
        print(f"Exported templates and checklist to {args.output_dir}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
