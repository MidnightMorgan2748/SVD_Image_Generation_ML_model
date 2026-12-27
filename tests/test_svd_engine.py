"""Mathematical verification tests for the SVD Reality Engine."""

import numpy as np

from engine.samples import apply_damage, generate_sample
from engine.svd_engine import (
    compute_metrics,
    compute_svd_cache,
    gavish_donoho_threshold,
    reconstruct_eigen_layer,
    reconstruct_rank_k,
    run_matrix_completion,
    storage_stats,
)


def test_full_rank_exact_reconstruction():
    arr, _ = generate_sample("architecture")
    cache = compute_svd_cache(arr)
    rec = reconstruct_rank_k(cache, cache.max_rank)
    max_err = float(np.max(np.abs(arr - rec)))
    assert max_err < 1e-6, f"Full-rank reconstruction error too high: {max_err}"
    metrics = compute_metrics(arr, rec)
    assert metrics["psnr"] > 90.0
    assert metrics["ssim"] > 0.9999


def test_eckart_young_monotonic_energy_and_error():
    arr, _ = generate_sample("satellite")
    cache = compute_svd_cache(arr)
    energies = []
    errors = []
    for k in [1, 4, 12, 32, 64]:
        rec = reconstruct_rank_k(cache, k)
        metrics = compute_metrics(arr, rec)
        energies.append(float(cache.cumulative_energy[k - 1]))
        errors.append(metrics["relative_error"])
    assert energies == sorted(energies), "Cumulative energy must be monotonically non-decreasing"
    assert errors == sorted(errors, reverse=True), "Relative error must decrease with rank"


def test_gavish_donoho_recovers_true_low_rank_under_noise():
    rng = np.random.default_rng(123)
    m, n, true_rank = 100, 120, 4
    u = rng.standard_normal((m, true_rank))
    v = rng.standard_normal((true_rank, n))
    clean = u @ v
    noisy = clean + rng.normal(0.0, 0.35, size=(m, n))
    s = np.linalg.svd(noisy, compute_uv=False)
    gd = gavish_donoho_threshold(s, m, n)
    assert gd["optimal_rank"] == true_rank, f"Expected rank {true_rank}, got {gd['optimal_rank']}"


def test_soft_impute_recovers_climate_matrix_from_10_pct():
    arr, _ = generate_sample("climate")
    damaged, mask = apply_damage(arr, keep_pct=10.0, seed=7)
    assert 0.08 < float(np.mean(mask)) < 0.13

    frames = list(
        run_matrix_completion(
            damaged,
            mask,
            arr,
            algorithm="soft_impute",
            rank=10,
            iterations=35,
        )
    )
    assert len(frames) >= 2
    first_psnr = frames[0]["metrics"]["psnr"]
    final_psnr = frames[-1]["metrics"]["psnr"]
    assert final_psnr > first_psnr, "Soft-Impute should improve PSNR over iterations"
    assert final_psnr > 18.0, f"Expected strong climate recovery from 10% pixels, got {final_psnr} dB"


def test_soft_impute_architecture_5pct_challenge():
    arr, _ = generate_sample("architecture")
    damaged, mask = apply_damage(arr, keep_pct=5.0, seed=42)
    frames = list(
        run_matrix_completion(
            damaged,
            mask,
            arr,
            algorithm="soft_impute",
            rank=18,
            iterations=40,
        )
    )
    baseline = compute_metrics(arr, damaged, mask)["psnr"]
    final_psnr = frames[-1]["metrics"]["psnr"]
    assert final_psnr > baseline + 8.0, f"Expected dramatic improvement over baseline ({baseline} -> {final_psnr} dB)"


def test_hard_impute_and_auto_denoise():
    arr, _ = generate_sample("deepfield")
    damaged, mask = apply_damage(arr, gaussian_noise=0.22, seed=9)
    raw_psnr = compute_metrics(arr, damaged)["psnr"]

    denoise_frames = list(
        run_matrix_completion(damaged, mask, arr, algorithm="auto_denoise", rank=16, iterations=10)
    )
    assert denoise_frames[-1]["done"] is True
    assert denoise_frames[-1]["metrics"]["psnr"] > raw_psnr + 6.0

    # Missing stripe recovery with hard_impute
    d2, m2 = apply_damage(arr, scanlines=8, seed=9)
    hi_frames = list(
        run_matrix_completion(d2, m2, arr, algorithm="hard_impute", rank=18, iterations=25)
    )
    assert hi_frames[-1]["metrics"]["psnr"] > compute_metrics(arr, d2, m2)["psnr"] + 5.0


def test_eigen_layer_and_storage_stats():
    arr, _ = generate_sample("synthwave")
    cache = compute_svd_cache(arr)
    vis, cum, sigma = reconstruct_eigen_layer(cache, 1)
    assert vis.shape == arr.shape
    assert cum.shape == arr.shape
    assert sigma > 0
    stats = storage_stats(arr.shape[0], arr.shape[1], arr.shape[2], 12)
    assert stats["compression_ratio"] > 5.0
    assert stats["stored_params"] < stats["original_params"]


def test_all_samples_generate_valid_rgb_arrays():
    for sid in ["architecture", "satellite", "document", "climate", "synthwave", "deepfield"]:
        arr, meta = generate_sample(sid)
        assert arr.ndim == 3 and arr.shape[2] == 3
        assert np.all(np.isfinite(arr))
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
        assert meta["id"] == sid
