"""LUMEN — Intelligent Projection Mapping Using Computer Vision."""

from .animation import (
    cozy_hearth_frame,
    enchanted_forest_frame,
    night_sky_frame,
    render_animation,
    render_portfolio_reel,
    render_scene_frame,
    sort_rooms_reading_order,
)
from .detection import batch, count_features, detect
from .evaluation import (
    evaluate_margins,
    measure_projection,
    run_synthetic_benchmarks,
    select_optimal_margin,
)
from .geometry import align, evaluate_alignment, score_view_alignment, transform_points
from .physical import (
    compute_warmth_map,
    detect_physical,
    detect_recessed_window_panes,
    project_physical,
    segment_interior_rooms,
)
from .rendering import erode_mask, night_sky, project
from .segmentation import (
    evaluate_contrast_sweep,
    evaluate_views_thresholding,
    fixed_mask,
    iou,
    otsu,
    preprocess,
    read,
    scale_contrast,
)
from .templates import (
    CAPTURE_CHECKLIST_CSV,
    EXPECTED_OPENINGS,
    SYNTHETIC_VIEWS,
    design,
    generate_synthetic_dataset,
    render_cutout_svg,
)
from .visualization import (
    configure_matplotlib,
    plot_contrast_curve,
    plot_histogram,
    plot_margin_curves,
    show,
)

__version__ = "0.6.0"

__all__ = [
    "CAPTURE_CHECKLIST_CSV",
    "EXPECTED_OPENINGS",
    "SYNTHETIC_VIEWS",
    "__version__",
    "align",
    "batch",
    "compute_warmth_map",
    "configure_matplotlib",
    "count_features",
    "cozy_hearth_frame",
    "design",
    "detect",
    "detect_physical",
    "detect_recessed_window_panes",
    "enchanted_forest_frame",
    "erode_mask",
    "evaluate_alignment",
    "evaluate_contrast_sweep",
    "evaluate_margins",
    "evaluate_views_thresholding",
    "fixed_mask",
    "generate_synthetic_dataset",
    "iou",
    "measure_projection",
    "night_sky",
    "night_sky_frame",
    "otsu",
    "plot_contrast_curve",
    "plot_histogram",
    "plot_margin_curves",
    "preprocess",
    "project",
    "project_physical",
    "read",
    "render_animation",
    "render_cutout_svg",
    "render_portfolio_reel",
    "render_scene_frame",
    "run_synthetic_benchmarks",
    "scale_contrast",
    "score_view_alignment",
    "segment_interior_rooms",
    "select_optimal_margin",
    "show",
    "sort_rooms_reading_order",
    "transform_points",
]
