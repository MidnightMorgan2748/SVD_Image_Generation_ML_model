"""Core linear algebra & SVD reconstruction engine.

Implements exact Singular Value Decomposition (SVD), Eckart-Young-Mirsky
low-rank approximation, Gavish-Donoho optimal hard thresholding for
denoising, Soft-Impute (Iterative Singular Value Thresholding) and
Iterative Rank-k Hard-Impute for matrix completion/inpainting, plus
pure-NumPy image fidelity metrics (MSE, RMSE, PSNR, SSIM, Frobenius error).
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Generator

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Pure-NumPy Image & Matrix Utilities
# ---------------------------------------------------------------------------

def _gaussian_kernel_1d(size: int = 7, sigma: float = 1.5) -> np.ndarray:
    radius = size // 2
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def _convolve2d_separable(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    pad = len(kernel) // 2
    padded_x = np.pad(arr, ((0, 0), (pad, pad)), mode="reflect")
    # Vectorized 1D horizontal convolution via shifted views
    tmp = np.zeros_like(arr, dtype=np.float64)
    w = arr.shape[1]
    for i, coeff in enumerate(kernel):
        tmp += coeff * padded_x[:, i : i + w]
    padded_y = np.pad(tmp, ((pad, pad), (0, 0)), mode="reflect")
    out = np.zeros_like(arr, dtype=np.float64)
    h = arr.shape[0]
    for i, coeff in enumerate(kernel):
        out += coeff * padded_y[i : i + h, :]
    return out


_SSIM_KERNEL = _gaussian_kernel_1d(7, 1.5)


def compute_ssim(ref: np.ndarray, est: np.ndarray) -> float:
    """Compute mean SSIM over grayscale or RGB arrays normalized in [0, 1]."""
    ref = np.asarray(ref, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    if ref.ndim == 3:
        # Luminance-weighted perceptual SSIM
        ref_l = 0.299 * ref[..., 0] + 0.587 * ref[..., 1] + 0.114 * ref[..., 2]
        est_l = 0.299 * est[..., 0] + 0.587 * est[..., 1] + 0.114 * est[..., 2]
        return compute_ssim(ref_l, est_l)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu1 = _convolve2d_separable(ref, _SSIM_KERNEL)
    mu2 = _convolve2d_separable(est, _SSIM_KERNEL)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(0.0, _convolve2d_separable(ref * ref, _SSIM_KERNEL) - mu1_sq)
    sigma2_sq = np.maximum(0.0, _convolve2d_separable(est * est, _SSIM_KERNEL) - mu2_sq)
    sigma12 = _convolve2d_separable(ref * est, _SSIM_KERNEL) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.clip(np.mean(num / den), -1.0, 1.0))


def compute_metrics(
    ref: np.ndarray,
    est: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute reconstruction quality metrics between ref and est in [0, 1]."""
    ref_f = np.asarray(ref, dtype=np.float64)
    est_f = np.clip(np.asarray(est, dtype=np.float64), 0.0, 1.0)
    diff = ref_f - est_f

    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    if mse <= 1e-12:
        psnr = 99.9
    else:
        psnr = float(10.0 * math.log10(1.0 / mse))

    ref_norm = float(np.linalg.norm(ref_f.ravel()))
    rel_fro = float(np.linalg.norm(diff.ravel()) / max(ref_norm, 1e-12))
    ssim = compute_ssim(ref_f, est_f)

    result: dict[str, float] = {
        "mse": round(mse, 6),
        "rmse": round(rmse, 5),
        "psnr": round(min(psnr, 99.9), 2),
        "ssim": round(ssim, 4),
        "relative_error": round(rel_fro, 5),
        "accuracy_pct": round(max(0.0, (1.0 - rel_fro) * 100.0), 2),
    }

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.ndim == 2 and ref_f.ndim == 3:
            m_full = m[..., None]
            m_full = np.broadcast_to(m_full, ref_f.shape)
        else:
            m_full = m
        missing = ~m_full
        if np.any(missing):
            miss_mse = float(np.mean(diff[missing] ** 2))
            result["missing_rmse"] = round(math.sqrt(miss_mse), 5)
            result["missing_psnr"] = round(
                99.9 if miss_mse <= 1e-12 else min(99.9, 10.0 * math.log10(1.0 / miss_mse)),
                2,
            )
        if np.any(m_full):
            obs_mse = float(np.mean(diff[m_full] ** 2))
            result["observed_rmse"] = round(math.sqrt(obs_mse), 5)
        result["observed_pct"] = round(float(np.mean(m) * 100.0), 2)

    return result


# ---------------------------------------------------------------------------
# Encoding Helpers (PNG base64 for ultra-fast browser rendering)
# ---------------------------------------------------------------------------

def array_to_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(arr, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)


def image_to_base64_png(arr: np.ndarray, mask: np.ndarray | None = None, tint_missing: bool = False) -> str:
    """Encode a [0, 1] grayscale or RGB array as a data-URL PNG string."""
    u8 = array_to_uint8(arr)
    if u8.ndim == 2:
        if tint_missing and mask is not None:
            rgb = np.stack([u8, u8, u8], axis=-1)
            miss = ~np.asarray(mask, dtype=bool)
            rgb[miss] = np.array([251, 113, 133], dtype=np.uint8)  # subtle coral
            img = Image.fromarray(rgb, mode="RGB")
        else:
            img = Image.fromarray(u8, mode="L")
    else:
        if tint_missing and mask is not None:
            rgb = u8.copy()
            miss = ~np.asarray(mask, dtype=bool)
            # Blend missing pixels with obsidian-rose tint for clarity
            rgb[miss] = np.array([38, 16, 28], dtype=np.uint8)
            img = Image.fromarray(rgb, mode="RGB")
        else:
            img = Image.fromarray(u8, mode="RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def matrix_to_error_heatmap_base64(ref: np.ndarray, est: np.ndarray, amplify: float = 3.5) -> str:
    """Render |ref - est| as a perceptually distinct Obsidian -> Cyan -> Amber -> Coral heatmap."""
    diff = np.abs(np.asarray(ref, dtype=np.float64) - np.clip(np.asarray(est, dtype=np.float64), 0.0, 1.0))
    if diff.ndim == 3:
        err = np.mean(diff, axis=-1)
    else:
        err = diff
    t = np.clip(err * amplify, 0.0, 1.0)

    # Smooth 4-stop scientific ramp
    stops_t = np.array([0.0, 0.30, 0.65, 1.0])
    stops_r = np.array([9, 14, 245, 251])
    stops_g = np.array([12, 165, 158, 113])
    stops_b = np.array([20, 233, 11, 133])

    r = np.interp(t, stops_t, stops_r).astype(np.uint8)
    g = np.interp(t, stops_t, stops_g).astype(np.uint8)
    b = np.interp(t, stops_t, stops_b).astype(np.uint8)
    img = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def mask_to_base64_png(mask: np.ndarray) -> str:
    """Return RGBA PNG where missing pixels are translucent coral and observed are transparent."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    miss = ~m
    rgba[miss, 0] = 251
    rgba[miss, 1] = 88
    rgba[miss, 2] = 122
    rgba[miss, 3] = 148
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Gavish-Donoho Optimal Hard Thresholding (2014)
# ---------------------------------------------------------------------------

def gavish_donoho_threshold(singular_values: np.ndarray, m: int, n: int) -> dict[str, float | int]:
    """Compute Gavish-Donoho optimal hard threshold for unknown noise level.

    Paper: Gavish & Donoho (2014), 'The Optimal Hard Threshold for Singular
    Values is 4/sqrt(3)'.
    """
    s = np.asarray(singular_values, dtype=np.float64)
    if s.size == 0:
        return {"threshold": 0.0, "optimal_rank": 1, "beta": 1.0, "omega": 2.858}

    beta = min(m, n) / max(m, n)
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    median_s = float(np.median(s))
    tau = float(omega * median_s)
    k_opt = int(np.sum(s > tau))
    k_opt = max(1, min(k_opt, len(s)))
    return {
        "threshold": round(tau, 5),
        "optimal_rank": k_opt,
        "beta": round(beta, 4),
        "omega": round(omega, 4),
        "median_sigma": round(median_s, 5),
    }


# ---------------------------------------------------------------------------
# Exact SVD Cache for Instant Real-Time Rank-k & Eigen-Layer Scrubbing
# ---------------------------------------------------------------------------

@dataclass
class SVDCache:
    height: int
    width: int
    channels: int
    max_rank: int
    u_list: list[np.ndarray]
    s_list: list[np.ndarray]
    vt_list: list[np.ndarray]
    avg_spectrum: np.ndarray
    cumulative_energy: np.ndarray
    total_energy: float
    gd_info: dict[str, float | int]
    is_grayscale: bool


def compute_svd_cache(arr: np.ndarray) -> SVDCache:
    """Compute full thin SVD for each channel of a [0, 1] image or data matrix."""
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 2:
        h, w = x.shape
        channels = 1
        slices = [x]
        is_gray = True
    else:
        h, w, channels = x.shape
        slices = [x[..., c] for c in range(channels)]
        is_gray = False

    u_list: list[np.ndarray] = []
    s_list: list[np.ndarray] = []
    vt_list: list[np.ndarray] = []
    for sl in slices:
        u, s, vt = np.linalg.svd(sl, full_matrices=False)
        u_list.append(u)
        s_list.append(s)
        vt_list.append(vt)

    max_rank = len(s_list[0])
    # Average spectrum across channels (using RMS for energy fidelity)
    s_sq_sum = np.zeros(max_rank, dtype=np.float64)
    s_mean = np.zeros(max_rank, dtype=np.float64)
    for s in s_list:
        s_sq_sum += s * s
        s_mean += s / len(s_list)

    total_energy = float(np.sum(s_sq_sum))
    if total_energy <= 1e-12:
        cum_energy = np.ones(max_rank, dtype=np.float64)
    else:
        cum_energy = np.cumsum(s_sq_sum) / total_energy

    gd_info = gavish_donoho_threshold(s_mean, h, w)

    return SVDCache(
        height=h,
        width=w,
        channels=channels,
        max_rank=max_rank,
        u_list=u_list,
        s_list=s_list,
        vt_list=vt_list,
        avg_spectrum=s_mean,
        cumulative_energy=cum_energy,
        total_energy=total_energy,
        gd_info=gd_info,
        is_grayscale=is_gray,
    )


def storage_stats(h: int, w: int, channels: int, k: int) -> dict[str, float | int]:
    """Calculate exact SVD rank-k parameter storage vs raw matrix."""
    k = max(1, min(k, min(h, w)))
    original_vals = h * w * channels
    stored_vals = k * (h + w + 1) * channels
    ratio = original_vals / max(stored_vals, 1)
    kept_pct = (stored_vals / max(original_vals, 1)) * 100.0
    return {
        "rank": k,
        "original_params": int(original_vals),
        "stored_params": int(stored_vals),
        "compression_ratio": round(ratio, 2),
        "data_kept_pct": round(kept_pct, 2),
        "data_discarded_pct": round(100.0 - kept_pct, 2),
    }


def reconstruct_rank_k(cache: SVDCache, k: int) -> np.ndarray:
    """Reconstruct rank-k approximation A_k = U_k Sigma_k V_k^T."""
    k = max(1, min(int(k), cache.max_rank))
    if cache.is_grayscale:
        u = cache.u_list[0][:, :k]
        s = cache.s_list[0][:k]
        vt = cache.vt_list[0][:k, :]
        return np.clip((u * s) @ vt, 0.0, 1.0)

    out = np.empty((cache.height, cache.width, cache.channels), dtype=np.float64)
    for c in range(cache.channels):
        u = cache.u_list[c][:, :k]
        s = cache.s_list[c][:k]
        vt = cache.vt_list[c][:k, :]
        out[..., c] = (u * s) @ vt
    return np.clip(out, 0.0, 1.0)


def reconstruct_eigen_layer(cache: SVDCache, index_1based: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (single rank-1 outer product visual, cumulative sum up to i, singular value sigma_i)."""
    idx = max(1, min(int(index_1based), cache.max_rank))
    i = idx - 1

    # Single rank-1 outer product σ_i u_i v_i^T
    if cache.is_grayscale:
        layer = cache.s_list[0][i] * np.outer(cache.u_list[0][:, i], cache.vt_list[0][i, :])
        sigma_val = float(cache.s_list[0][i])
    else:
        layer_ch = []
        for c in range(cache.channels):
            layer_ch.append(cache.s_list[c][i] * np.outer(cache.u_list[c][:, i], cache.vt_list[c][i, :]))
        layer = np.stack(layer_ch, axis=-1)
        sigma_val = float(cache.avg_spectrum[i])

    # Normalize diverging layer for dramatic obsidian-cyan-amber visualization
    abs_max = float(np.max(np.abs(layer)))
    if abs_max > 1e-12:
        norm = layer / abs_max  # [-1, 1]
    else:
        norm = np.zeros_like(layer)

    if norm.ndim == 3:
        signed_val = np.mean(norm, axis=-1)
    else:
        signed_val = norm

    # Diverging ramp: negative -> warm amber, 0 -> deep obsidian, positive -> electric cyan
    vis = np.zeros((cache.height, cache.width, 3), dtype=np.float64)
    pos = np.clip(signed_val, 0.0, 1.0)
    neg = np.clip(-signed_val, 0.0, 1.0)
    base = np.array([10.0, 14.0, 22.0]) / 255.0
    cyan = np.array([34.0, 211.0, 238.0]) / 255.0
    amber = np.array([251.0, 146.0, 60.0]) / 255.0
    vis = base[None, None, :] + pos[..., None] * (cyan - base) + neg[..., None] * (amber - base)
    vis = np.clip(vis, 0.0, 1.0)

    cumulative = reconstruct_rank_k(cache, idx)
    return vis, cumulative, sigma_val


def build_comparison_curve(cache: SVDCache, truth: np.ndarray, ranks: list[int] | None = None) -> list[dict]:
    """Compute trade-off curve data (rank, data_kept_pct, energy_pct, psnr, ssim, rel_error)."""
    if ranks is None:
        r_max = cache.max_rank
        candidates = sorted(
            {
                1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, r_max
            }
        )
        ranks = [r for r in candidates if r <= r_max]

    points = []
    for k in ranks:
        est = reconstruct_rank_k(cache, k)
        metrics = compute_metrics(truth, est)
        stats = storage_stats(cache.height, cache.width, cache.channels, k)
        energy_pct = float(cache.cumulative_energy[k - 1] * 100.0)
        points.append(
            {
                "rank": int(k),
                "data_kept_pct": stats["data_kept_pct"],
                "compression_ratio": stats["compression_ratio"],
                "energy_pct": round(energy_pct, 2),
                "info_lost_pct": round(100.0 - energy_pct, 2),
                "psnr": metrics["psnr"],
                "ssim": metrics["ssim"],
                "relative_error": metrics["relative_error"],
            }
        )
    return points


# ---------------------------------------------------------------------------
# Matrix Completion / Inpainting ("Reconstructing Reality from Broken Data")
# ---------------------------------------------------------------------------

def _smart_init_matrix(observed: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Initialize missing entries using blended observed global/row/col means.

    Significantly outperforms zero-fill when >70% of pixels are erased, while
    remaining pure linear-algebra initialization with zero fabricated texture.
    """
    m = mask.astype(np.float64)
    if np.any(mask):
        global_mean = float(np.mean(observed[mask]))
    else:
        global_mean = 0.5

    row_sums = np.sum(observed * m, axis=1, keepdims=True)
    row_cnts = np.sum(m, axis=1, keepdims=True)
    row_mean = np.where(row_cnts > 0, row_sums / np.maximum(row_cnts, 1.0), global_mean)

    col_sums = np.sum(observed * m, axis=0, keepdims=True)
    col_cnts = np.sum(m, axis=0, keepdims=True)
    col_mean = np.where(col_cnts > 0, col_sums / np.maximum(col_cnts, 1.0), global_mean)

    # Regularize sparse rows/cols back toward the global mean
    w_row = row_cnts / (row_cnts + 4.0)
    w_col = col_cnts / (col_cnts + 4.0)
    r_est = w_row * row_mean + (1.0 - w_row) * global_mean
    c_est = w_col * col_mean + (1.0 - w_col) * global_mean
    fill = 0.5 * (r_est + c_est)

    init = np.where(mask, observed, fill)

    # For completely unobserved rows or columns (e.g. dead satellite pushbroom
    # scanlines where SVD has zero direct samples), linearly interpolate the
    # initial seed across valid neighboring lines so SVT/ALS starts on-manifold.
    h, w = observed.shape
    valid_rows = np.where(row_cnts[:, 0] > 0)[0]
    if 0 < len(valid_rows) < h:
        dead_rows = np.where(row_cnts[:, 0] == 0)[0]
        for dr in dead_rows:
            pos = int(np.searchsorted(valid_rows, dr))
            if pos == 0:
                init[dr, :] = init[valid_rows[0], :]
            elif pos >= len(valid_rows):
                init[dr, :] = init[valid_rows[-1], :]
            else:
                r0, r1 = valid_rows[pos - 1], valid_rows[pos]
                alpha = (dr - r0) / max(r1 - r0, 1)
                init[dr, :] = (1.0 - alpha) * init[r0, :] + alpha * init[r1, :]

    valid_cols = np.where(col_cnts[0, :] > 0)[0]
    if 0 < len(valid_cols) < w:
        dead_cols = np.where(col_cnts[0, :] == 0)[0]
        for dc in dead_cols:
            pos = int(np.searchsorted(valid_cols, dc))
            if pos == 0:
                init[:, dc] = init[:, valid_cols[0]]
            elif pos >= len(valid_cols):
                init[:, dc] = init[:, valid_cols[-1]]
            else:
                c0, c1 = valid_cols[pos - 1], valid_cols[pos]
                alpha = (dc - c0) / max(c1 - c0, 1)
                init[:, dc] = (1.0 - alpha) * init[:, c0] + alpha * init[:, c1]

    return init, global_mean


def _stack_channels(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Stack (H, W, 3) -> (H, 3*W) so cross-channel structure shares singular vectors."""
    if arr.ndim == 2:
        return arr.copy(), True
    h, w, c = arr.shape
    return arr.transpose(0, 2, 1).reshape(h, w * c).copy(), False


def _unstack_channels(mat: np.ndarray, is_gray: bool, channels: int = 3) -> np.ndarray:
    if is_gray:
        return mat
    h, wc = mat.shape
    w = wc // channels
    return mat.reshape(h, channels, w).transpose(0, 2, 1)


def _expand_mask(mask: np.ndarray, is_gray: bool, channels: int = 3) -> np.ndarray:
    if is_gray:
        return mask.astype(bool)
    m3 = np.repeat(mask[..., None].astype(bool), channels, axis=2)
    stacked, _ = _stack_channels(m3.astype(np.float64))
    return stacked > 0.5


def run_matrix_completion(
    damaged: np.ndarray,
    mask: np.ndarray,
    truth: np.ndarray,
    algorithm: str = "soft_impute",
    rank: int = 24,
    iterations: int = 35,
    noise_aware: bool = False,
    shrinkage_scale: float = 1.0,
) -> Generator[dict, None, None]:
    """Stream iteration-by-iteration matrix completion frames.

    Algorithms:
      - 'soft_impute': Mazumder-Hastie-Tibshirani SVT with warm-started lambda decay.
      - 'hard_impute': Iterative truncated rank-k SVD with rank continuation ramp.
      - 'auto_denoise': Single-pass Gavish-Donoho optimal hard thresholding (plus
                        gentle missing-entry completion if mask has holes).
    """
    dam = np.asarray(damaged, dtype=np.float64)
    tru = np.asarray(truth, dtype=np.float64)
    msk = np.asarray(mask, dtype=bool)
    h, w = msk.shape
    channels = 1 if dam.ndim == 2 else dam.shape[2]

    y_mat, is_gray = _stack_channels(dam)
    m_mat = _expand_mask(msk, is_gray, channels)
    obs_fraction = float(np.mean(msk))
    has_missing = obs_fraction < 0.9999

    # Track completely dead rows/cols (nullspace of P_Omega) so SVT doesn't shrink them to flat grey
    dead_rows = np.where(~np.any(m_mat, axis=1))[0]
    dead_cols = np.where(~np.any(m_mat, axis=0))[0]
    live_rows = np.where(np.any(m_mat, axis=1))[0]
    live_cols = np.where(np.any(m_mat, axis=0))[0]

    def _heal_dead_lines(mat: np.ndarray) -> np.ndarray:
        if len(dead_rows) == 0 and len(dead_cols) == 0:
            return mat
        out = mat.copy()
        if len(live_rows) > 0 and len(dead_rows) > 0:
            for dr in dead_rows:
                pos = int(np.searchsorted(live_rows, dr))
                if pos == 0:
                    out[dr, :] = out[live_rows[0], :]
                elif pos >= len(live_rows):
                    out[dr, :] = out[live_rows[-1], :]
                else:
                    r0, r1 = live_rows[pos - 1], live_rows[pos]
                    a = (dr - r0) / max(r1 - r0, 1)
                    out[dr, :] = (1.0 - a) * out[r0, :] + a * out[r1, :]
        if len(live_cols) > 0 and len(dead_cols) > 0:
            for dc in dead_cols:
                pos = int(np.searchsorted(live_cols, dc))
                if pos == 0:
                    out[:, dc] = out[:, live_cols[0]]
                elif pos >= len(live_cols):
                    out[:, dc] = out[:, live_cols[-1]]
                else:
                    c0, c1 = live_cols[pos - 1], live_cols[pos]
                    a = (dc - c0) / max(c1 - c0, 1)
                    out[:, dc] = (1.0 - a) * out[:, c0] + a * out[:, c1]
        return out

    # Initialize missing entries with row/col-aware observed mean (and center matrix)
    x_cur, global_mean = _smart_init_matrix(y_mat, m_mat)
    # Initial centering improves nuclear-norm completion drastically
    y_centered = y_mat - global_mean
    x_centered = x_cur - global_mean

    if algorithm == "auto_denoise" and not has_missing:
        # Pure Gavish-Donoho optimal SVD denoising (instant exact single-step)
        u, s, vt = np.linalg.svd(y_mat, full_matrices=False)
        gd = gavish_donoho_threshold(s, y_mat.shape[0], y_mat.shape[1])
        k_opt = int(gd["optimal_rank"])
        x_rec_mat = np.clip((u[:, :k_opt] * s[:k_opt]) @ vt[:k_opt, :], 0.0, 1.0)
        x_rec = _unstack_channels(x_rec_mat, is_gray, channels)
        metrics = compute_metrics(tru, x_rec, msk)
        yield {
            "iteration": 1,
            "total_iterations": 1,
            "algorithm": algorithm,
            "effective_rank": k_opt,
            "threshold": gd["threshold"],
            "observed_fraction": round(obs_fraction * 100.0, 2),
            "metrics": metrics,
            "image": image_to_base64_png(x_rec),
            "error_map": matrix_to_error_heatmap_base64(tru, x_rec),
            "done": True,
            "final_array": x_rec,
        }
        return

    max_r = min(x_centered.shape)
    target_rank = max(1, min(int(rank), max_r))

    if algorithm == "soft_impute" and has_missing and obs_fraction < 0.65:
        # Exact nuclear-norm regularized Alternating Least Squares (Soft-Impute-ALS,
        # Hastie, Mazumder, Lee, & Zadeh 2015). Because R, G, B share the same spatial
        # observation mask, each column Gram matrix is factored ONCE and applied to all
        # channels simultaneously (3x speedup, rock-solid recovery even at 5% pixels!).
        mh, mw = y_centered.shape
        r_als = max(2, min(target_rank, min(mh, mw) // 2))
        if obs_fraction <= 0.08:
            r_als = min(r_als, 12)
        u0, s0, vt0 = np.linalg.svd(x_centered, full_matrices=False)
        A = u0[:, :r_als] * np.sqrt(np.maximum(s0[:r_als], 1e-8))[None, :]
        B = vt0[:r_als, :].T * np.sqrt(np.maximum(s0[:r_als], 1e-8))[None, :]
        I_r = np.eye(r_als, dtype=np.float64)

        als_iters = max(8, min(int(iterations), 40))
        lam_start_als = (0.42 if not noise_aware else 0.90) * shrinkage_scale
        lam_end_als = (0.16 if not noise_aware else 0.45) * shrinkage_scale
        if obs_fraction <= 0.06:
            lam_end_als = max(lam_end_als, 0.18 * shrinkage_scale)

        frame_indices = set(np.linspace(1, als_iters, min(als_iters, 20), dtype=int).tolist())
        frame_indices.add(1)
        frame_indices.add(als_iters)

        # Precompute channel-shared column masks when RGB shares identical pixel loss
        shared_col_mask = (not is_gray) and channels == 3
        y_col_blocks = y_centered.reshape(mh, channels, w) if shared_col_mask else None

        for t in range(1, als_iters + 1):
            progress = (t - 1) / max(als_iters - 1, 1)
            lam_reg = lam_start_als * ((lam_end_als / lam_start_als) ** progress)
            reg_mat = lam_reg * I_r

            # Update row factors A[i] from observed columns
            for i in range(mh):
                obs = m_mat[i]
                if not np.any(obs):
                    continue
                Bo = B[obs]
                A[i] = np.linalg.solve(Bo.T @ Bo + reg_mat, Bo.T @ y_centered[i, obs])

            # Update column factors B[j] from observed rows (shared Gram across RGB!)
            if shared_col_mask and y_col_blocks is not None:
                for j in range(w):
                    obs = msk[:, j]
                    if not np.any(obs):
                        continue
                    Ao = A[obs]
                    gram = Ao.T @ Ao + reg_mat
                    # Solve all 3 channels simultaneously as a single RHS matrix (r_als x 3)
                    rhs = Ao.T @ y_col_blocks[obs, :, j]
                    sol = np.linalg.solve(gram, rhs).T  # (3, r_als)
                    for c_idx in range(channels):
                        B[c_idx * w + j] = sol[c_idx]
            else:
                for j in range(mw):
                    obs = m_mat[:, j]
                    if not np.any(obs):
                        continue
                    Ao = A[obs]
                    B[j] = np.linalg.solve(Ao.T @ Ao + reg_mat, Ao.T @ y_centered[obs, j])

            x_centered = np.clip(A @ B.T, -global_mean, 1.0 - global_mean)
            x_full_mat = x_centered + global_mean
            if not noise_aware and t == als_iters:
                x_display_mat = np.where(m_mat, y_mat, x_full_mat)
            else:
                x_display_mat = x_full_mat
            final_rec = np.clip(_unstack_channels(x_display_mat, is_gray, channels), 0.0, 1.0)

            if t in frame_indices:
                metrics = compute_metrics(tru, final_rec, msk)
                payload = {
                    "iteration": t,
                    "total_iterations": als_iters,
                    "algorithm": algorithm,
                    "effective_rank": int(r_als),
                    "threshold": round(lam_reg, 4),
                    "observed_fraction": round(obs_fraction * 100.0, 2),
                    "metrics": metrics,
                    "image": image_to_base64_png(final_rec),
                    "done": t == als_iters,
                }
                if t == als_iters:
                    payload["error_map"] = matrix_to_error_heatmap_base64(tru, final_rec)
                    payload["final_array"] = final_rec
                yield payload
        return

    # Compute initial singular value scale for adaptive SVT lambda schedule
    try:
        s0 = np.linalg.svd(x_centered, compute_uv=False)
        sigma_max = float(s0[0]) if len(s0) > 0 else 1.0
        gd0 = gavish_donoho_threshold(s0, x_centered.shape[0], x_centered.shape[1])
    except np.linalg.LinAlgError:
        sigma_max = 1.0
        gd0 = {"threshold": 0.05, "optimal_rank": min(rank, min(h, w))}

    total_iters = max(5, min(int(iterations), 80))
    max_r = min(x_centered.shape)
    target_rank = max(1, min(int(rank), max_r))

    # For dense holes / moderate sparsity, FISTA-accelerated Soft-Impute converges
    # dramatically faster than unaccelerated SVT.
    sparsity_boost = 1.0 + max(0.0, (0.55 - obs_fraction) * 1.1)
    lam_start = max(1e-4, 0.16 * sigma_max * sparsity_boost * shrinkage_scale)
    if noise_aware or algorithm == "auto_denoise":
        lam_end = max(1e-4, float(gd0["threshold"]) * 0.42 * shrinkage_scale)
    else:
        s_ref = float(s0[min(target_rank, len(s0) - 1)]) if len(s0) > target_rank else 0.015 * sigma_max
        lam_end = max(1e-4, min(lam_start * 0.5, max(0.012 * sigma_max, s_ref * 0.30)) * shrinkage_scale)

    # Relaxed observation fidelity factor if noisy
    relax = 0.72 if noise_aware else 1.0

    # Stream intermediate frames smoothly (cap emitted snapshots to ~24 for crisp 30fps playback)
    frame_indices = set(np.linspace(1, total_iters, min(total_iters, 24), dtype=int).tolist())
    frame_indices.add(1)
    frame_indices.add(total_iters)

    eff_rank = target_rank
    cur_threshold = 0.0
    final_rec = dam.copy()
    x_prev = x_centered.copy()

    for t in range(1, total_iters + 1):
        progress = (t - 1) / max(total_iters - 1, 1)

        if has_missing:
            # Gentle FISTA/Nesterov extrapolation accelerates convergence on big holes
            mom = 0.58 * ((t - 2) / (t + 1)) if (algorithm == "soft_impute" and t > 2 and not noise_aware) else 0.0
            x_ext = x_centered + mom * (x_centered - x_prev)
            if relax < 1.0:
                z = x_ext.copy()
                z[m_mat] = (1.0 - relax) * x_ext[m_mat] + relax * y_centered[m_mat]
            else:
                z = np.where(m_mat, y_centered, x_ext)
        else:
            z = y_centered

        u, s, vt = np.linalg.svd(z, full_matrices=False)

        if algorithm == "hard_impute":
            # Smooth rank continuation locks in global geometry before fine detail
            ramp = min(1.0, progress / 0.45)
            k_start = max(1, min(3, target_rank))
            k_t = int(round(k_start + (target_rank - k_start) * ramp))
            k_t = max(1, min(k_t, len(s)))
            s_shrunk = s[:k_t]
            x_next = (u[:, :k_t] * s_shrunk) @ vt[:k_t, :]
            eff_rank = k_t
            cur_threshold = float(s[k_t - 1]) if k_t > 0 else 0.0
        elif algorithm == "auto_denoise":
            gd_t = gavish_donoho_threshold(s, z.shape[0], z.shape[1])
            tau = float(gd_t["threshold"])
            # Blend soft thresholding early -> exact hard threshold at end
            if t < total_iters:
                tau_t = tau * (1.15 - 0.15 * progress)
                s_thresh = np.maximum(s - tau_t * 0.65, 0.0)
                active = int(np.sum(s_thresh > 1e-8))
                active = max(1, active)
                x_next = (u[:, :active] * s_thresh[:active]) @ vt[:active, :]
                eff_rank = active
                cur_threshold = tau_t
            else:
                k_opt = int(gd_t["optimal_rank"])
                x_next = (u[:, :k_opt] * s[:k_opt]) @ vt[:k_opt, :]
                eff_rank = k_opt
                cur_threshold = tau
        else:
            # Soft-Impute (SVT) with exponential continuation decay
            lam_t = lam_start * ((lam_end / lam_start) ** progress)
            s_thresh = np.maximum(s - lam_t, 0.0)
            active = int(np.sum(s_thresh > 1e-8))
            if active == 0:
                active = 1
                s_thresh[0] = s[0] * 0.5
            x_next = (u[:, :active] * s_thresh[:active]) @ vt[:active, :]
            eff_rank = active
            cur_threshold = float(lam_t)

        # Keep values bounded inside feasible image range [-global_mean, 1-global_mean]
        x_prev = x_centered
        x_centered = np.clip(x_next, -global_mean, 1.0 - global_mean)
        if has_missing and (len(dead_rows) > 0 or len(dead_cols) > 0):
            x_centered = _heal_dead_lines(x_centered)

        # Final clean output preserves exact observed pixels when noiseless
        x_full_mat = x_centered + global_mean
        if has_missing and not noise_aware and t == total_iters:
            x_display_mat = np.where(m_mat, y_mat, x_full_mat)
        else:
            x_display_mat = x_full_mat

        final_rec = np.clip(_unstack_channels(x_display_mat, is_gray, channels), 0.0, 1.0)

        if t in frame_indices:
            metrics = compute_metrics(tru, final_rec, msk)
            payload = {
                "iteration": t,
                "total_iterations": total_iters,
                "algorithm": algorithm,
                "effective_rank": int(eff_rank),
                "threshold": round(cur_threshold, 5),
                "observed_fraction": round(obs_fraction * 100.0, 2),
                "metrics": metrics,
                "image": image_to_base64_png(final_rec),
                "done": t == total_iters,
            }
            if t == total_iters:
                payload["error_map"] = matrix_to_error_heatmap_base64(tru, final_rec)
                payload["final_array"] = final_rec
            yield payload
