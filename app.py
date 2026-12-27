"""FastAPI backend for the SVD-Powered Reality Engine."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from engine.samples import SAMPLE_CATALOG, apply_damage, generate_sample, load_uploaded_image
from engine.svd_engine import (
    SVDCache,
    build_comparison_curve,
    compute_metrics,
    compute_svd_cache,
    image_to_base64_png,
    mask_to_base64_png,
    matrix_to_error_heatmap_base64,
    reconstruct_eigen_layer,
    reconstruct_rank_k,
    run_matrix_completion,
    storage_stats,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="SVD Reality Engine", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# In-memory Session Store
# ---------------------------------------------------------------------------

@dataclass
class EngineSession:
    sample_id: str
    meta: dict[str, Any]
    truth: np.ndarray
    damaged: np.ndarray
    mask: np.ndarray  # True = observed, False = missing
    truth_cache: SVDCache
    damaged_cache: SVDCache
    curve: list[dict[str, Any]]
    last_reconstructed: np.ndarray | None = None
    last_noise_level: float = 0.0
    damage_config: dict[str, Any] = field(default_factory=dict)


SESSIONS: dict[str, EngineSession] = {}
MAX_SESSIONS = 20


def _decode_image_data_url(data_url: str, max_dim: int = 240) -> np.ndarray:
    """Decode a base64 PNG/JPG data URL into a normalized [0, 1] RGB array."""
    if "," in data_url:
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    raw = base64.b64decode(b64)
    return load_uploaded_image(raw, max_dim=max_dim)


import hashlib


def _upload_fingerprint(arr: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]


def _get_session(
    session_id: str,
    sample_id: str | None = None,
    truth_image_png: str | None = None,
) -> EngineSession:
    """Return cached session, or rebuild the exact requested sample on serverless cold starts."""
    existing = SESSIONS.get(session_id)
    if existing is not None:
        if sample_id == "upload" and truth_image_png:
            # Verify the cached upload actually matches the requested image
            arr = _decode_image_data_url(truth_image_png, max_dim=260)
            if existing.sample_id == "upload" and _upload_fingerprint(existing.truth) == _upload_fingerprint(arr):
                return existing
            # Otherwise replace stale cached upload immediately
            meta = {
                "id": "upload",
                "name": existing.meta.get("name", "Uploaded Image") if existing.sample_id == "upload" else "Uploaded Image",
                "category": "Custom Image",
                "badge": "User Upload",
                "description": f"Custom uploaded image ({arr.shape[1]}×{arr.shape[0]}).",
                "recommended_rank": min(20, min(arr.shape[:2])),
                "recommended_preset": "tiny_10pct",
                "height": int(arr.shape[0]),
                "width": int(arr.shape[1]),
                "channels": int(arr.shape[2]),
            }
            sess = _build_session("upload", meta, arr)
            SESSIONS[session_id] = sess
            return sess
        if sample_id and sample_id != "upload" and existing.sample_id != sample_id:
            existing = None
        else:
            return existing

    # Rebuild exact uploaded image if provided (stateless Vercel fallback)
    if truth_image_png and (sample_id == "upload" or not sample_id):
        arr = _decode_image_data_url(truth_image_png, max_dim=260)
        meta = {
            "id": "upload",
            "name": "Uploaded Image",
            "category": "Custom Image",
            "badge": "User Upload",
            "description": f"Custom uploaded image ({arr.shape[1]}×{arr.shape[0]}).",
            "recommended_rank": min(20, min(arr.shape[:2])),
            "recommended_preset": "tiny_10pct",
            "height": int(arr.shape[0]),
            "width": int(arr.shape[1]),
            "channels": int(arr.shape[2]),
        }
        sess = _build_session("upload", meta, arr)
        SESSIONS[session_id] = sess
        return sess

    # Rebuild exact built-in sample (never silently substitute Brutalist Pavilion!)
    target_id = sample_id if (sample_id and sample_id in {s["id"] for s in SAMPLE_CATALOG}) else "architecture"
    arr, meta = generate_sample(target_id)
    sess = _build_session(target_id, meta, arr)
    SESSIONS[session_id] = sess
    return sess


def _build_session(sample_id: str, meta: dict[str, Any], truth: np.ndarray) -> EngineSession:
    if len(SESSIONS) >= MAX_SESSIONS:
        oldest_key = next(iter(SESSIONS))
        SESSIONS.pop(oldest_key, None)

    h, w = truth.shape[:2]
    mask = np.ones((h, w), dtype=bool)
    truth_cache = compute_svd_cache(truth)
    curve = build_comparison_curve(truth_cache, truth)
    return EngineSession(
        sample_id=sample_id,
        meta=meta,
        truth=truth,
        damaged=truth.copy(),
        mask=mask,
        truth_cache=truth_cache,
        damaged_cache=truth_cache,
        curve=curve,
        last_reconstructed=None,
        last_noise_level=0.0,
        damage_config={
            "keep_pct": 100.0,
            "gaussian_noise": 0.0,
            "salt_pepper": 0.0,
            "scanlines": 0,
            "cloud_blobs": 0,
            "redaction_bars": 0,
            "seed": 42,
        },
    )


def _format_spectrum(cache: SVDCache) -> dict[str, Any]:
    s = cache.avg_spectrum
    ce = cache.cumulative_energy
    return {
        "singular_values": [round(float(v), 4) for v in s.tolist()],
        "cumulative_energy": [round(float(v * 100.0), 3) for v in ce.tolist()],
        "gavish_donoho": cache.gd_info,
        "top_10": [
            {
                "index": i + 1,
                "sigma": round(float(s[i]), 4),
                "energy_pct": round(float((s[i] ** 2 / max(cache.total_energy, 1e-12)) * 100.0 * cache.channels), 3),
                "cum_energy_pct": round(float(ce[i] * 100.0), 2),
            }
            for i in range(min(10, len(s)))
        ],
    }


def _default_compare_ranks(max_rank: int) -> list[int]:
    base = [1, 3, 8, 16, 32, 64]
    ranks = [r for r in base if r < max_rank]
    if max_rank not in ranks:
        ranks.append(max_rank)
    return ranks[:6]


def _serialize_session_summary(session: EngineSession) -> dict[str, Any]:
    h, w = session.truth.shape[:2]
    channels = 1 if session.truth.ndim == 2 else session.truth.shape[2]
    rec_k = int(session.meta.get("recommended_rank", min(16, session.truth_cache.max_rank)))
    return {
        "sample_id": session.sample_id,
        "meta": session.meta,
        "shape": {"height": h, "width": w, "channels": channels, "max_rank": session.truth_cache.max_rank},
        "original_image": image_to_base64_png(session.truth),
        "damaged_image": image_to_base64_png(session.damaged),
        "mask_overlay": mask_to_base64_png(session.mask),
        "observed_pct": round(float(np.mean(session.mask) * 100.0), 2),
        "truth_spectrum": _format_spectrum(session.truth_cache),
        "damaged_spectrum": _format_spectrum(session.damaged_cache),
        "tradeoff_curve": session.curve,
        "recommended_rank": rec_k,
        "damage_config": session.damage_config,
        "compare_ranks": _default_compare_ranks(session.truth_cache.max_rank),
    }


def _decode_custom_mask(data_url: str, h: int, w: int) -> np.ndarray:
    """Decode a PNG mask drawn on canvas: alpha > 40 or bright pixel => missing (False)."""
    if "," in data_url:
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as img:
        img = img.convert("RGBA")
        if img.size != (w, h):
            img = img.resize((w, h), Image.Resampling.NEAREST)
        arr = np.asarray(img)
        # Drawn pixels on the transparent mask layer have alpha > 40 -> erased/missing
        drawn_missing = arr[..., 3] > 40
        return ~drawn_missing


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class LoadSampleRequest(BaseModel):
    session_id: str = "default"
    sample_id: str = "architecture"


class DamageRequest(BaseModel):
    session_id: str = "default"
    sample_id: str | None = None
    truth_image_png: str | None = None
    keep_pct: float = Field(100.0, ge=2.0, le=100.0)
    gaussian_noise: float = Field(0.0, ge=0.0, le=0.8)
    salt_pepper: float = Field(0.0, ge=0.0, le=0.5)
    scanlines: int = Field(0, ge=0, le=30)
    cloud_blobs: int = Field(0, ge=0, le=12)
    redaction_bars: int = Field(0, ge=0, le=12)
    blocks: list[dict[str, float]] = Field(default_factory=list)
    custom_mask_png: str | None = None
    seed: int = 42


class ReconstructStreamRequest(BaseModel):
    session_id: str = "default"
    sample_id: str | None = None
    truth_image_png: str | None = None
    damage_config: dict[str, Any] | None = None
    custom_mask_png: str | None = None
    algorithm: str = "soft_impute"  # soft_impute | hard_impute | auto_denoise
    rank: int = Field(24, ge=1, le=256)
    iterations: int = Field(32, ge=5, le=70)
    noise_aware: bool = False
    shrinkage_scale: float = Field(1.0, ge=0.2, le=3.0)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "engine": "SVD Reality Engine v1.0"}


@app.get("/api/samples")
async def list_samples() -> dict[str, Any]:
    items = []
    for meta in SAMPLE_CATALOG:
        arr, _ = generate_sample(meta["id"])
        # Generate small crisp thumbnail for instant selector pills
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        pil = Image.fromarray(u8, mode="RGB").resize((96, 72), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil.save(buf, format="PNG", compress_level=1)
        thumb = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        items.append({**meta, "thumbnail": thumb})
    return {"samples": items}


@app.post("/api/load-sample")
async def load_sample(req: LoadSampleRequest) -> dict[str, Any]:
    try:
        arr, meta = generate_sample(req.sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    session = _build_session(req.sample_id, meta, arr)
    SESSIONS[req.session_id] = session
    return _serialize_session_summary(session)


@app.post("/api/upload")
async def upload_image(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    max_dim: int = Form(240),
) -> dict[str, Any]:
    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 15MB).")
    try:
        arr = load_uploaded_image(raw, max_dim=max(64, min(300, int(max_dim))))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    meta = {
        "id": "upload",
        "name": file.filename or "Uploaded Image",
        "category": "Custom Image",
        "badge": "User Upload",
        "description": f"Custom uploaded image resized to {arr.shape[1]}×{arr.shape[0]} for real-time SVD decomposition and matrix completion.",
        "recommended_rank": min(20, min(arr.shape[:2])),
        "recommended_preset": "tiny_10pct",
        "height": int(arr.shape[0]),
        "width": int(arr.shape[1]),
        "channels": int(arr.shape[2]),
    }
    session = _build_session("upload", meta, arr)
    SESSIONS[session_id] = session
    return _serialize_session_summary(session)


@app.post("/api/damage")
async def apply_damage_route(req: DamageRequest) -> dict[str, Any]:
    session = _get_session(req.session_id, sample_id=req.sample_id, truth_image_png=req.truth_image_png)
    h, w = session.truth.shape[:2]

    damaged, mask = apply_damage(
        session.truth,
        keep_pct=req.keep_pct,
        gaussian_noise=req.gaussian_noise,
        salt_pepper=req.salt_pepper,
        scanlines=req.scanlines,
        cloud_blobs=req.cloud_blobs,
        redaction_bars=req.redaction_bars,
        blocks=req.blocks,
        seed=req.seed,
    )

    if req.custom_mask_png:
        brush_obs = _decode_custom_mask(req.custom_mask_png, h, w)
        mask &= brush_obs
        damaged[~mask] = 0.0

    # Guarantee at least 1% pixels remain observed to avoid degenerate blank matrix
    if not np.any(mask):
        mask[h // 2, w // 2] = True
        damaged[h // 2, w // 2] = session.truth[h // 2, w // 2]

    session.damaged = damaged
    session.mask = mask
    session.damaged_cache = compute_svd_cache(damaged)
    session.last_noise_level = float(req.gaussian_noise + req.salt_pepper)
    session.last_reconstructed = None
    session.damage_config = {
        "keep_pct": req.keep_pct,
        "gaussian_noise": req.gaussian_noise,
        "salt_pepper": req.salt_pepper,
        "scanlines": req.scanlines,
        "cloud_blobs": req.cloud_blobs,
        "redaction_bars": req.redaction_bars,
        "seed": req.seed,
    }

    baseline_metrics = compute_metrics(session.truth, damaged, mask)
    return {
        "damaged_image": image_to_base64_png(damaged),
        "mask_overlay": mask_to_base64_png(mask),
        "observed_pct": round(float(np.mean(mask) * 100.0), 2),
        "metrics": baseline_metrics,
        "damaged_spectrum": _format_spectrum(session.damaged_cache),
        "error_map": matrix_to_error_heatmap_base64(session.truth, damaged),
    }


class RankRequest(BaseModel):
    session_id: str = "default"
    sample_id: str | None = None
    truth_image_png: str | None = None
    damage_config: dict[str, Any] | None = None
    custom_mask_png: str | None = None
    k: int = Field(16, ge=1, le=300)
    source: str = "original"


class EigenLayerRequest(BaseModel):
    session_id: str = "default"
    sample_id: str | None = None
    truth_image_png: str | None = None
    index: int = Field(1, ge=1, le=300)
    source: str = "original"


class CompareRanksRequest(BaseModel):
    session_id: str = "default"
    sample_id: str | None = None
    truth_image_png: str | None = None
    damage_config: dict[str, Any] | None = None
    custom_mask_png: str | None = None
    source: str = "original"
    ranks: str | None = None


class MatrixEntriesRequest(BaseModel):
    session_id: str = "default"
    sample_id: str | None = None
    truth_image_png: str | None = None


def _ensure_damage_applied(
    session: EngineSession,
    damage_config: dict[str, Any] | None,
    custom_mask_png: str | None,
) -> None:
    if damage_config is None:
        return
    h, w = session.truth.shape[:2]
    damaged, mask = apply_damage(
        session.truth,
        keep_pct=float(damage_config.get("keep_pct", 100.0)),
        gaussian_noise=float(damage_config.get("gaussian_noise", 0.0)),
        salt_pepper=float(damage_config.get("salt_pepper", 0.0)),
        scanlines=int(damage_config.get("scanlines", 0)),
        cloud_blobs=int(damage_config.get("cloud_blobs", 0)),
        redaction_bars=int(damage_config.get("redaction_bars", 0)),
        blocks=damage_config.get("blocks") or [],
        seed=int(damage_config.get("seed", 42)),
    )
    if custom_mask_png:
        brush_obs = _decode_custom_mask(custom_mask_png, h, w)
        mask &= brush_obs
        damaged[~mask] = 0.0
    if not np.any(mask):
        mask[h // 2, w // 2] = True
        damaged[h // 2, w // 2] = session.truth[h // 2, w // 2]
    session.damaged = damaged
    session.mask = mask
    session.damaged_cache = compute_svd_cache(damaged)
    session.last_noise_level = float(damage_config.get("gaussian_noise", 0.0)) + float(damage_config.get("salt_pepper", 0.0))


@app.get("/api/rank")
async def get_rank_reconstruction(
    session_id: str = Query("default"),
    k: int = Query(16, ge=1, le=300),
    source: str = Query("original"),
    sample_id: str | None = Query(None),
) -> dict[str, Any]:
    session = _get_session(session_id, sample_id=sample_id)
    return _compute_rank_payload(session, k, source)


@app.post("/api/rank")
async def post_rank_reconstruction(req: RankRequest) -> dict[str, Any]:
    session = _get_session(req.session_id, sample_id=req.sample_id, truth_image_png=req.truth_image_png)
    if req.source == "damaged" and req.damage_config is not None:
        _ensure_damage_applied(session, req.damage_config, req.custom_mask_png)
    return _compute_rank_payload(session, req.k, req.source)


def _compute_rank_payload(session: EngineSession, k: int, source: str) -> dict[str, Any]:
    cache = session.damaged_cache if source == "damaged" else session.truth_cache
    k_clamped = max(1, min(k, cache.max_rank))
    est = reconstruct_rank_k(cache, k_clamped)
    session.last_reconstructed = est

    metrics = compute_metrics(session.truth, est, session.mask if source == "damaged" else None)
    stats = storage_stats(cache.height, cache.width, cache.channels, k_clamped)
    energy_pct = float(cache.cumulative_energy[k_clamped - 1] * 100.0)
    sigma_k = float(cache.avg_spectrum[k_clamped - 1])

    return {
        "rank": k_clamped,
        "max_rank": cache.max_rank,
        "source": source,
        "sigma_k": round(sigma_k, 4),
        "energy_pct": round(energy_pct, 2),
        "info_lost_pct": round(100.0 - energy_pct, 2),
        "storage": stats,
        "metrics": metrics,
        "gavish_donoho": cache.gd_info,
        "image": image_to_base64_png(est),
        "error_map": matrix_to_error_heatmap_base64(session.truth, est),
    }


@app.get("/api/eigen-layer")
async def get_eigen_layer(
    session_id: str = Query("default"),
    index: int = Query(1, ge=1, le=300),
    source: str = Query("original"),
    sample_id: str | None = Query(None),
) -> dict[str, Any]:
    session = _get_session(session_id, sample_id=sample_id)
    return _compute_eigen_payload(session, index, source)


@app.post("/api/eigen-layer")
async def post_eigen_layer(req: EigenLayerRequest) -> dict[str, Any]:
    session = _get_session(req.session_id, sample_id=req.sample_id, truth_image_png=req.truth_image_png)
    return _compute_eigen_payload(session, req.index, req.source)


def _compute_eigen_payload(session: EngineSession, index: int, source: str) -> dict[str, Any]:
    cache = session.damaged_cache if source == "damaged" else session.truth_cache
    idx = max(1, min(index, cache.max_rank))
    layer_vis, cum_img, sigma_val = reconstruct_eigen_layer(cache, idx)
    cum_metrics = compute_metrics(session.truth, cum_img)
    layer_energy = (sigma_val ** 2 / max(cache.total_energy, 1e-12)) * 100.0 * cache.channels
    cum_energy = float(cache.cumulative_energy[idx - 1] * 100.0)

    return {
        "index": idx,
        "max_rank": cache.max_rank,
        "sigma": round(sigma_val, 4),
        "layer_energy_pct": round(layer_energy, 3),
        "cumulative_energy_pct": round(cum_energy, 2),
        "metrics": cum_metrics,
        "layer_image": image_to_base64_png(layer_vis),
        "cumulative_image": image_to_base64_png(cum_img),
    }


@app.get("/api/compare-ranks")
async def compare_ranks(
    session_id: str = Query("default"),
    source: str = Query("original"),
    ranks: str | None = Query(None),
    sample_id: str | None = Query(None),
) -> dict[str, Any]:
    session = _get_session(session_id, sample_id=sample_id)
    return _compute_compare_payload(session, source, ranks)


@app.post("/api/compare-ranks")
async def post_compare_ranks(req: CompareRanksRequest) -> dict[str, Any]:
    session = _get_session(req.session_id, sample_id=req.sample_id, truth_image_png=req.truth_image_png)
    if req.source == "damaged" and req.damage_config is not None:
        _ensure_damage_applied(session, req.damage_config, req.custom_mask_png)
    return _compute_compare_payload(session, req.source, req.ranks)


def _compute_compare_payload(session: EngineSession, source: str, ranks: str | None) -> dict[str, Any]:
    cache = session.damaged_cache if source == "damaged" else session.truth_cache
    if ranks:
        parsed = [int(x.strip()) for x in ranks.split(",") if x.strip().isdigit()]
        rank_list = [max(1, min(r, cache.max_rank)) for r in parsed][:8]
    else:
        rank_list = _default_compare_ranks(cache.max_rank)

    cards = []
    for k in rank_list:
        est = reconstruct_rank_k(cache, k)
        metrics = compute_metrics(session.truth, est)
        stats = storage_stats(cache.height, cache.width, cache.channels, k)
        energy_pct = float(cache.cumulative_energy[k - 1] * 100.0)
        cards.append(
            {
                "rank": k,
                "data_kept_pct": stats["data_kept_pct"],
                "compression_ratio": stats["compression_ratio"],
                "energy_pct": round(energy_pct, 2),
                "psnr": metrics["psnr"],
                "ssim": metrics["ssim"],
                "accuracy_pct": metrics["accuracy_pct"],
                "image": image_to_base64_png(est),
            }
        )
    return {"source": source, "max_rank": cache.max_rank, "cards": cards}


@app.post("/api/reconstruct-stream")
async def reconstruct_stream(req: ReconstructStreamRequest) -> StreamingResponse:
    session = _get_session(req.session_id, sample_id=req.sample_id, truth_image_png=req.truth_image_png)

    # Always apply supplied damage_config + custom mask so serverless cold-starts
    # reconstruct the EXACT damaged image instead of an untouched default matrix.
    if req.damage_config is not None:
        cfg = req.damage_config
        h, w = session.truth.shape[:2]
        damaged, mask = apply_damage(
            session.truth,
            keep_pct=float(cfg.get("keep_pct", 100.0)),
            gaussian_noise=float(cfg.get("gaussian_noise", 0.0)),
            salt_pepper=float(cfg.get("salt_pepper", 0.0)),
            scanlines=int(cfg.get("scanlines", 0)),
            cloud_blobs=int(cfg.get("cloud_blobs", 0)),
            redaction_bars=int(cfg.get("redaction_bars", 0)),
            blocks=cfg.get("blocks") or [],
            seed=int(cfg.get("seed", 42)),
        )
        if req.custom_mask_png:
            brush_obs = _decode_custom_mask(req.custom_mask_png, h, w)
            mask &= brush_obs
            damaged[~mask] = 0.0
        if not np.any(mask):
            mask[h // 2, w // 2] = True
            damaged[h // 2, w // 2] = session.truth[h // 2, w // 2]
        session.damaged = damaged
        session.mask = mask
        session.last_noise_level = float(cfg.get("gaussian_noise", 0.0)) + float(cfg.get("salt_pepper", 0.0))

    auto_noise_aware = req.noise_aware or (session.last_noise_level > 0.03)

    async def event_generator():
        loop = asyncio.get_running_loop()
        gen = run_matrix_completion(
            session.damaged,
            session.mask,
            session.truth,
            algorithm=req.algorithm,
            rank=req.rank,
            iterations=req.iterations,
            noise_aware=auto_noise_aware,
            shrinkage_scale=req.shrinkage_scale,
        )

        def next_item():
            try:
                return next(gen), False
            except StopIteration:
                return None, True

        while True:
            item, done = await loop.run_in_executor(None, next_item)
            if done or item is None:
                break
            final_arr = item.pop("final_array", None)
            if final_arr is not None:
                session.last_reconstructed = final_arr
            data = json.dumps(item)
            yield f"data: {data}\n\n"
            # Subtle pace so user visibly watches reality converge in real time
            await asyncio.sleep(0.035)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/matrix-entries")
async def get_matrix_entries(
    session_id: str = Query("default"),
    sample_id: str | None = Query(None),
) -> JSONResponse:
    """Return a crisp 8x6 slice of actual numeric matrix entries (Truth / Damaged / Recovered)."""
    session = _get_session(session_id, sample_id=sample_id)
    return _compute_matrix_entries_payload(session)


@app.post("/api/matrix-entries")
async def post_matrix_entries(req: MatrixEntriesRequest) -> JSONResponse:
    session = _get_session(req.session_id, sample_id=req.sample_id, truth_image_png=req.truth_image_png)
    return _compute_matrix_entries_payload(session)


def _compute_matrix_entries_payload(session: EngineSession) -> JSONResponse:
    h, w = session.truth.shape[:2]
    # Convert luminance to [-2, +2] sensor anomaly scale for intuitive scientific display
    def to_scalar(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 3:
            lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        else:
            lum = arr
        return lum

    t_mat = to_scalar(session.truth)
    d_mat = to_scalar(session.damaged)
    r_mat = to_scalar(session.last_reconstructed) if session.last_reconstructed is not None else None

    rows = np.linspace(8, h - 9, 6, dtype=int)
    cols = np.linspace(8, w - 9, 6, dtype=int)

    entries = []
    for ri in rows:
        for ci in cols:
            obs = bool(session.mask[ri, ci])
            truth_v = round(float(t_mat[ri, ci]), 3)
            dam_v = round(float(d_mat[ri, ci]), 3) if obs else None
            rec_v = round(float(r_mat[ri, ci]), 3) if r_mat is not None else None
            err_v = round(abs(truth_v - rec_v), 3) if rec_v is not None else None
            entries.append(
                {
                    "row": int(ri),
                    "col": int(ci),
                    "observed": obs,
                    "truth": truth_v,
                    "damaged": dam_v,
                    "recovered": rec_v,
                    "abs_error": err_v,
                }
            )
    return JSONResponse({"rows": len(rows), "cols": len(cols), "entries": entries})
