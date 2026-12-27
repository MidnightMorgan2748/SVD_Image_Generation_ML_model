"""SVD-Powered Reality Engine package."""

from .svd_engine import (
    SVDCache,
    compute_metrics,
    compute_svd_cache,
    gavish_donoho_threshold,
    reconstruct_rank_k,
    reconstruct_eigen_layer,
    run_matrix_completion,
    build_comparison_curve,
    image_to_base64_png,
    matrix_to_error_heatmap_base64,
    mask_to_base64_png,
)

__all__ = [
    "SVDCache",
    "compute_metrics",
    "compute_svd_cache",
    "gavish_donoho_threshold",
    "reconstruct_rank_k",
    "reconstruct_eigen_layer",
    "run_matrix_completion",
    "build_comparison_curve",
    "image_to_base64_png",
    "matrix_to_error_heatmap_base64",
    "mask_to_base64_png",
]
