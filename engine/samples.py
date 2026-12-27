"""Procedural high-contrast sample scenes & scientific datasets for SVD experiments.

Every dataset is synthesized offline via NumPy & Pillow so the app loads
instantly with zero external network dependencies and showcases diverse
singular value decay profiles (ultra-low-rank geometry, periodic climate
tensors, crisp documents, natural satellite topography, and RGB scenes).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SAMPLE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "architecture",
        "name": "Brutalist Pavilion",
        "category": "Low-Rank Geometry",
        "badge": "5% Challenge Star",
        "description": "Geometric colonnade, window grid, sky gradient & mirror basin. Naturally low-rank — recovers remarkably well from just 5% of original pixels.",
        "recommended_rank": 12,
        "recommended_preset": "tiny_5pct",
    },
    {
        "id": "satellite",
        "name": "Orbital Terrain",
        "category": "Satellite Imagery",
        "badge": "Cloud & Scanline",
        "description": "Synthetic satellite coastline with ridge topography, ocean bathymetry, river delta and crater ring. Ideal for cloud-cover & dead-sensor reconstruction.",
        "recommended_rank": 22,
        "recommended_preset": "satellite_loss",
    },
    {
        "id": "document",
        "name": "Archival Report",
        "category": "Document Recovery",
        "badge": "Erased Text",
        "description": "High-contrast technical briefing sheet with masthead, dense columns, structured grid & mathematical diagram for redaction and denoising experiments.",
        "recommended_rank": 26,
        "recommended_preset": "redacted_doc",
    },
    {
        "id": "climate",
        "name": "Climate Anomaly Matrix",
        "category": "Incomplete Dataset",
        "badge": "Exact Rank-6 Physics",
        "description": "Spatiotemporal ocean-temperature matrix built from 6 coupled seasonal & wave modes. Inspect actual missing sensor values vs SVD-recovered numbers.",
        "recommended_rank": 6,
        "recommended_preset": "sensor_drop",
    },
    {
        "id": "synthwave",
        "name": "Harmonic Horizon",
        "category": "RGB Color Channels",
        "badge": "Per-Channel SVD",
        "description": "Retro-futuristic solar horizon with layered glow bands, twin peaks & perspective grid. Reveals how R, G, and B channels compress differently.",
        "recommended_rank": 16,
        "recommended_preset": "tiny_10pct",
    },
    {
        "id": "deepfield",
        "name": "Wave Interference",
        "category": "Signal & Denoising",
        "badge": "Gavish-Donoho",
        "description": "Concentric standing-wave interference field and harmonic filaments. Built to showcase automatic Gavish-Donoho optimal rank denoising under heavy noise.",
        "recommended_rank": 14,
        "recommended_preset": "heavy_noise",
    },
]


def _get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _make_architecture(h: int = 192, w: int = 256) -> np.ndarray:
    """Low-rank architectural colonnade reflected across water."""
    y = np.linspace(0.0, 1.0, h)[:, None]
    x = np.linspace(0.0, 1.0, w)[None, :]

    # Smooth dusk sky gradient (rank 1-2!)
    r = np.clip(0.08 + 0.72 * (y ** 1.45), 0, 1)
    g = np.clip(0.14 + 0.44 * (y ** 1.15), 0, 1)
    b = np.clip(0.28 + 0.34 * (1.0 - np.abs(y - 0.55) * 1.6), 0, 1)
    img = np.stack([np.broadcast_to(r, (h, w)), np.broadcast_to(g, (h, w)), np.broadcast_to(b, (h, w))], axis=-1).copy()

    # Crisp glowing sun band behind pavilion (low-rank circle approximated cleanly)
    dist = np.sqrt(((x - 0.74) * (w / h)) ** 2 + (y - 0.25) ** 2)
    sun = np.exp(-(dist ** 2) / 0.011)
    img[..., 0] = np.clip(img[..., 0] + 0.92 * sun, 0, 1)
    img[..., 1] = np.clip(img[..., 1] + 0.68 * sun, 0, 1)
    img[..., 2] = np.clip(img[..., 2] + 0.26 * sun, 0, 1)

    horizon = int(h * 0.66)

    # Sky cloud strata (horizontal low-rank ribbons)
    for cy, amp, width_y, shift in [(0.16, 0.14, 0.025, 0.0), (0.31, 0.10, 0.02, 1.2)]:
        band = np.exp(-((y - cy) / width_y) ** 2) * (0.55 + 0.45 * np.cos(2 * np.pi * x * 1.5 + shift))
        img += band[..., None] * np.array([amp * 1.1, amp * 0.85, amp * 0.7])

    # Main brutalist upper slab
    y0, y1 = int(h * 0.22), int(h * 0.31)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    img[y0:y1, x0:x1] = np.array([0.84, 0.86, 0.90])
    img[y0 + int(h * 0.06):y1, x0:x1] = np.array([0.16, 0.20, 0.27])

    # Secondary roof overhang
    img[int(h * 0.18):y0, int(w * 0.22):int(w * 0.78)] = np.array([0.92, 0.93, 0.95])
    # Accent terracotta architectural frieze
    img[int(h * 0.21):int(h * 0.225), int(w * 0.22):int(w * 0.78)] = np.array([0.95, 0.46, 0.22])

    # Colonnade facade & dark recessed interior
    img[y1:horizon, x0:x1] = np.array([0.09, 0.12, 0.18])
    # Lit warm interior window grid (classic orthogonal low-rank structure!)
    num_cols = 8
    col_w = (x1 - x0) // num_cols
    for c in range(num_cols):
        px = x0 + c * col_w
        # Concrete pillar
        img[y1:horizon, px:px + max(5, col_w // 4)] = np.array([0.80, 0.82, 0.87])
        img[y1:horizon, px + max(5, col_w // 4):px + max(8, col_w // 3)] = np.array([0.45, 0.50, 0.58])
        # Warm glowing panes between pillars
        wx0 = px + max(10, int(col_w * 0.38))
        wx1 = px + col_w - 3
        if wx1 > wx0:
            for row_i, (ry0, ry1, glow) in enumerate([
                (0.35, 0.46, 0.95 if (c % 2 == 0) else 0.48),
                (0.49, 0.60, 0.85 if ((c + 1) % 3 != 0) else 0.32),
            ]):
                img[int(h * ry0):int(h * ry1), wx0:wx1] = np.array([
                    0.96 * glow,
                    0.72 * glow if glow > 0.6 else 0.58 * glow,
                    0.34 * glow if glow > 0.6 else 0.75 * glow,
                ])

    # Plinth base
    img[horizon - 8:horizon, x0 - 12:x1 + 12] = np.array([0.74, 0.77, 0.83])
    img[horizon - 3:horizon, x0 - 12:x1 + 12] = np.array([0.10, 0.78, 0.88])  # subtle cyan strip

    # Water mirror reflection below horizon
    refl_h = h - horizon
    src = img[horizon - refl_h:horizon, :][::-1].copy()
    ripple = 0.08 * np.sin(2.0 * np.pi * np.linspace(0, 18, refl_h))[:, None, None]
    water_tint = np.array([0.48, 0.62, 0.78])[None, None, :]
    img[horizon:, :] = np.clip(src * water_tint + 0.05 + ripple, 0.0, 1.0)

    return np.clip(img, 0.0, 1.0)


def _fbm_lowrank(h: int, w: int, seed: int = 42) -> np.ndarray:
    """Fast smooth terrain heightfield via summed oriented cosine harmonics."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    field = np.zeros((h, w), dtype=np.float64)
    for freq, amp in [(1.2, 0.45), (2.4, 0.25), (4.8, 0.14), (9.5, 0.08), (18.0, 0.04)]:
        for _ in range(3):
            theta = rng.uniform(0, np.pi)
            phase = rng.uniform(0, 2 * np.pi)
            kx = freq * math.cos(theta)
            ky = freq * math.sin(theta)
            field += amp * 0.4 * np.cos(2 * np.pi * (kx * x + ky * y) + phase)
    field = (field - field.min()) / max(field.max() - field.min(), 1e-8)
    return field


def _make_satellite(h: int = 192, w: int = 256) -> np.ndarray:
    """Synthetic orbital satellite coastline & ridge terrain."""
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    elev = _fbm_lowrank(h, w, seed=17)
    # Tilt landmass diagonally from NW coast to SE sea
    elev = np.clip(elev * 0.82 + (0.62 - 0.55 * x - 0.28 * y) + 0.18, 0.0, 1.0)

    # Carve a dramatic river canyon + crater ring
    river_center = 0.48 + 0.12 * np.sin(2 * np.pi * y * 1.4) - 0.18 * (y - 0.5)
    river = np.exp(-((x - river_center) / 0.022) ** 2) * (elev > 0.36)
    elev = np.clip(elev - 0.28 * river, 0.0, 1.0)

    crater_r = np.sqrt(((x - 0.30) * (w / h)) ** 2 + (y - 0.34) ** 2)
    crater_rim = 0.14 * np.exp(-((crater_r - 0.11) / 0.022) ** 2)
    crater_bowl = -0.10 * np.exp(-(crater_r / 0.09) ** 2)
    elev = np.clip(elev + crater_rim + crater_bowl, 0.0, 1.0)

    # Terrain shading (directional sunlight from NW)
    gy, gx = np.gradient(elev)
    shade = np.clip(0.85 - 12.0 * gx - 10.0 * gy, 0.48, 1.25)

    # Hypsometric satellite color palette
    img = np.zeros((h, w, 3), dtype=np.float64)
    # Deep ocean -> turquoise shelf -> sandy coast -> forest -> alpine -> snow peak
    stops = np.array([0.0, 0.30, 0.42, 0.46, 0.62, 0.78, 0.90, 1.0])
    cr = np.array([0.04, 0.06, 0.14, 0.76, 0.18, 0.42, 0.64, 0.94])
    cg = np.array([0.10, 0.24, 0.48, 0.70, 0.42, 0.46, 0.62, 0.95])
    cb = np.array([0.24, 0.46, 0.62, 0.50, 0.22, 0.32, 0.58, 0.97])

    img[..., 0] = np.interp(elev, stops, cr)
    img[..., 1] = np.interp(elev, stops, cg)
    img[..., 2] = np.interp(elev, stops, cb)

    # Apply shading mainly over land
    land_mask = np.clip((elev - 0.42) / 0.05, 0.0, 1.0)[..., None]
    img = img * (1.0 - 0.55 * land_mask + 0.55 * land_mask * shade[..., None])

    # Crisp subtle telemetry lat/lon grid lines
    for gx_pos in range(32, w, 64):
        img[:, gx_pos:gx_pos + 1] = img[:, gx_pos:gx_pos + 1] * 0.85 + np.array([0.05, 0.12, 0.16])
    for gy_pos in range(32, h, 64):
        img[gy_pos:gy_pos + 1, :] = img[gy_pos:gy_pos + 1, :] * 0.85 + np.array([0.05, 0.12, 0.16])

    return np.clip(img, 0.0, 1.0)


def _make_document(h: int = 192, w: int = 256) -> np.ndarray:
    """Crisp high-contrast archival document page with text, grid & formula."""
    img = Image.new("RGB", (w, h), color=(244, 241, 234))
    draw = ImageDraw.Draw(img)

    f_title = _get_font(16, bold=True)
    f_sub = _get_font(9, bold=True)
    f_body = _get_font(8, bold=False)
    f_big = _get_font(12, bold=True)

    # Outer border & header bar
    draw.rectangle([8, 8, w - 9, h - 9], outline=(42, 48, 58), width=2)
    draw.rectangle([8, 8, w - 9, 34], fill=(20, 28, 42))
    draw.text((16, 12), "SVD REALITY LAB", fill=(34, 211, 238), font=f_title)
    draw.text((w - 78, 16), "DOC #042", fill=(245, 158, 11), font=f_sub)

    # Sub-heading line
    draw.text((16, 42), "PROJECT: LOW-RANK SIGNAL RECOVERY", fill=(22, 28, 38), font=f_sub)
    draw.line([(16, 55), (w - 16, 55)], fill=(140, 148, 162), width=1)

    # Left column dense text blocks
    lines = [
        "1. DECOMPOSITION MODEL",
        "   A = U * Sigma * V^T",
        "   Rank-k keeps dominant",
        "   eigen-modes & discards",
        "   isotropic noise tail.",
        "",
        "2. MATRIX COMPLETION",
        "   Given sparse mask O,",
        "   Soft-Impute minimizes",
        "   nuclear norm ||X||_*",
        "   subject to P_O(X)=Y.",
    ]
    yy = 62
    for line in lines:
        col = (180, 72, 28) if line.startswith(("1.", "2.")) else (34, 40, 52)
        draw.text((16, yy), line, fill=col, font=f_body)
        yy += 10

    # Right column structured data table
    tx, ty = 148, 63
    draw.rectangle([tx, ty, w - 16, ty + 68], outline=(30, 38, 52), width=1)
    draw.rectangle([tx, ty, w - 16, ty + 14], fill=(30, 42, 60))
    draw.text((tx + 5, ty + 3), "RANK   PSNR   ERR%", fill=(230, 240, 250), font=f_body)
    rows = [
        "  4    21.8   14.2",
        "  8    26.4    8.6",
        " 16    31.9    4.1",
        " 32    38.7    1.7",
        " 64    46.2    0.6",
    ]
    ry = ty + 17
    for idx, rtext in enumerate(rows):
        if idx % 2 == 1:
            draw.rectangle([tx + 1, ry - 1, w - 17, ry + 9], fill=(228, 232, 238))
        draw.text((tx + 5, ry), rtext, fill=(24, 30, 40), font=f_body)
        ry += 10

    # Bottom stamp & equation banner
    draw.rectangle([148, 139, w - 16, 168], outline=(200, 62, 68), width=2)
    draw.text((157, 146), "VERIFIED", fill=(200, 62, 68), font=f_big)
    draw.text((16, 171), "ECKART-YOUNG OPTIMAL APPROXIMATION", fill=(72, 82, 98), font=f_body)

    arr = np.asarray(img, dtype=np.float64) / 255.0
    return arr


def _make_climate(h: int = 128, w: int = 192) -> np.ndarray:
    """True rank-6 spatiotemporal climate / ocean temperature anomaly matrix."""
    lat = np.linspace(-1.0, 1.0, h)[:, None]
    lon = np.linspace(0.0, 1.0, w)[None, :]

    # 6 exact physical separable modes u_i(lat) * v_i(lon)
    u1 = np.cos(0.48 * np.pi * lat)
    v1 = np.ones_like(lon)
    u2 = np.sin(np.pi * lat)
    v2 = np.sin(2.0 * np.pi * lon)
    u3 = np.exp(-((lat - 0.05) / 0.28) ** 2)
    v3 = np.cos(2.0 * np.pi * (lon * 2.0 - 0.15))
    u4 = np.cos(2.0 * np.pi * lat)
    v4 = np.sin(2.0 * np.pi * (lon * 3.0 + 0.2))
    u5 = np.exp(-((lat + 0.45) / 0.25) ** 2) - np.exp(-((lat - 0.45) / 0.25) ** 2)
    v5 = np.cos(2.0 * np.pi * (lon * 4.0))
    u6 = np.sin(3.0 * np.pi * lat)
    v6 = np.sin(2.0 * np.pi * (lon * 5.0 - 0.3))

    scalar_field = (
        1.25 * (u1 @ v1)
        + 0.65 * (u2 @ v2)
        + 0.52 * (u3 @ v3)
        + 0.28 * (u4 @ v4)
        + 0.22 * (u5 @ v5)
        + 0.15 * (u6 @ v6)
    )
    t = (scalar_field - scalar_field.min()) / max(scalar_field.max() - scalar_field.min(), 1e-8)

    # Rich scientific diverging colormap (Deep Navy -> Cyan -> Ivory -> Amber -> Crimson)
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    cr = np.array([0.05, 0.08, 0.88, 0.96, 0.86])
    cg = np.array([0.12, 0.64, 0.92, 0.62, 0.14])
    cb = np.array([0.36, 0.78, 0.90, 0.14, 0.22])
    rgb = np.stack([np.interp(t, stops, cr), np.interp(t, stops, cg), np.interp(t, stops, cb)], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def _make_synthwave(h: int = 192, w: int = 256) -> np.ndarray:
    """Dramatic retro-futuristic horizon highlighting RGB channel decomposition."""
    y = np.linspace(0.0, 1.0, h)[:, None]
    x = np.linspace(0.0, 1.0, w)[None, :]
    horizon = 0.58

    # Twilight gradient sky
    sky_t = np.clip(y / horizon, 0.0, 1.0)
    r = np.interp(sky_t, [0.0, 0.55, 1.0], [0.04, 0.34, 0.96])
    g = np.interp(sky_t, [0.0, 0.55, 1.0], [0.03, 0.08, 0.28])
    b = np.interp(sky_t, [0.0, 0.55, 1.0], [0.16, 0.38, 0.42])
    img = np.stack([np.broadcast_to(r, (h, w)), np.broadcast_to(g, (h, w)), np.broadcast_to(b, (h, w))], axis=-1).copy()

    # Large striped glowing sun
    sr = np.sqrt(((x - 0.5) * (w / h)) ** 2 + (y - 0.40) ** 2)
    sun_mask = (sr < 0.22) & (y < horizon)
    # Iconic horizontal scanline slices inside lower half of sun
    stripe_wave = np.sin(2.0 * np.pi * (y - 0.34) * 38.0)
    slice_cut = (y > 0.38) & (stripe_wave > (0.65 - (y - 0.38) * 3.8))
    sun_active = sun_mask & (~slice_cut)
    sun_t = np.broadcast_to(np.clip((y - 0.18) / 0.40, 0.0, 1.0), (h, w))
    img[sun_active, 0] = 1.0
    img[sun_active, 1] = np.interp(sun_t[sun_active], [0.0, 1.0], [0.92, 0.26])
    img[sun_active, 2] = np.interp(sun_t[sun_active], [0.0, 1.0], [0.32, 0.58])

    # Soft halo glow around sun
    halo = np.exp(-((sr / 0.36) ** 2)) * (y < horizon)
    img[..., 0] = np.clip(img[..., 0] + 0.35 * halo, 0, 1)
    img[..., 1] = np.clip(img[..., 1] + 0.10 * halo, 0, 1)
    img[..., 2] = np.clip(img[..., 2] + 0.24 * halo, 0, 1)

    # Twin symmetric mountain ridges
    ridge = (
        horizon
        - 0.14 * np.exp(-((x - 0.18) / 0.13) ** 2)
        - 0.10 * np.exp(-((x - 0.34) / 0.09) ** 2)
        - 0.16 * np.exp(-((x - 0.82) / 0.14) ** 2)
        - 0.08 * np.exp(-((x - 0.66) / 0.08) ** 2)
    )
    mtn = (y >= ridge) & (y < horizon)
    img[mtn] = np.array([0.07, 0.05, 0.14])
    ridge_edge = np.abs(y - ridge) < 0.008
    img[ridge_edge] = np.array([0.20, 0.90, 0.98])

    # Perspective neon grid floor
    floor = np.broadcast_to(y >= horizon, (h, w))
    fy = np.broadcast_to(np.clip((y - horizon) / (1.0 - horizon), 1e-3, 1.0), (h, w))
    img[floor, 0] = 0.04 + 0.08 * (1.0 - fy[floor])
    img[floor, 1] = 0.03 + 0.04 * (1.0 - fy[floor])
    img[floor, 2] = 0.12 + 0.18 * (1.0 - fy[floor])

    # Horizontal perspective lines
    z_inv = 1.0 / (fy + 0.08)
    h_grid = np.abs(np.sin(np.pi * z_inv * 1.15)) < 0.09
    # Vertical converging lines
    persp_x = (x - 0.5) / (fy + 0.09)
    v_grid = np.abs(np.sin(np.pi * persp_x * 1.8)) < 0.07
    grid = floor & (h_grid | v_grid)
    img[grid] = np.array([0.14, 0.86, 0.98])

    # Horizon glow line
    hline = (np.abs(y - horizon) < 0.007)[:, 0]
    img[hline, :] = np.array([1.0, 0.42, 0.78])

    return np.clip(img, 0.0, 1.0)


def _make_deepfield(h: int = 192, w: int = 256) -> np.ndarray:
    """Harmonic wave-interference nebula designed for dramatic Gavish-Donoho denoising."""
    y = np.linspace(-1.0, 1.0, h)[:, None]
    x = np.linspace(-w / h, w / h, w)[None, :]

    r1 = np.sqrt((x + 0.36) ** 2 + (y + 0.10) ** 2)
    r2 = np.sqrt((x - 0.38) ** 2 + (y - 0.14) ** 2)
    r0 = np.sqrt(x ** 2 + y ** 2)

    wave = (
        np.cos(14.0 * r1) * np.exp(-1.15 * r1)
        + np.cos(14.0 * r2) * np.exp(-1.15 * r2)
        + 0.48 * np.cos(9.0 * x) * np.cos(6.0 * y) * np.exp(-0.9 * r0 * r0)
    )
    t = np.clip((wave + 1.1) / 2.2, 0.0, 1.0)

    # Luminous deep-space palette: obsidian -> indigo -> electric cyan -> warm gold
    stops = np.array([0.0, 0.32, 0.58, 0.82, 1.0])
    cr = np.array([0.03, 0.10, 0.08, 0.88, 0.99])
    cg = np.array([0.04, 0.16, 0.72, 0.62, 0.92])
    cb = np.array([0.09, 0.44, 0.86, 0.24, 0.76])
    img = np.stack([np.interp(t, stops, cr), np.interp(t, stops, cg), np.interp(t, stops, cb)], axis=-1)

    return np.clip(img, 0.0, 1.0)


def generate_sample(sample_id: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Return (float64 RGB array in [0, 1], metadata dict) for a sample id."""
    builders = {
        "architecture": _make_architecture,
        "satellite": _make_satellite,
        "document": _make_document,
        "climate": _make_climate,
        "synthwave": _make_synthwave,
        "deepfield": _make_deepfield,
    }
    if sample_id not in builders:
        raise KeyError(f"Unknown sample id: {sample_id}")
    arr = builders[sample_id]()
    meta = next(item for item in SAMPLE_CATALOG if item["id"] == sample_id)
    return arr, {**meta, "height": int(arr.shape[0]), "width": int(arr.shape[1]), "channels": int(arr.shape[2])}


def load_uploaded_image(raw_bytes: bytes, max_dim: int = 240) -> np.ndarray:
    """Decode uploaded image bytes cleanly and resize preserving aspect ratio."""
    import io

    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        pil_img = pil_img.convert("RGB")
        w, h = pil_img.size
        scale = min(1.0, float(max_dim) / max(w, h))
        new_w = max(32, int(round(w * scale)))
        new_h = max(32, int(round(h * scale)))
        # Keep dimensions even for clean math display
        new_w = new_w - (new_w % 2)
        new_h = new_h - (new_h % 2)
        if (new_w, new_h) != (w, h):
            pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return np.asarray(pil_img, dtype=np.float64) / 255.0


def apply_damage(
    truth: np.ndarray,
    *,
    keep_pct: float = 100.0,
    gaussian_noise: float = 0.0,
    salt_pepper: float = 0.0,
    scanlines: int = 0,
    cloud_blobs: int = 0,
    redaction_bars: int = 0,
    blocks: list[dict[str, float]] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply reproducible synthetic damage & missingness mask to truth array.

    Returns (damaged_array, observed_mask_bool_2d).
    """
    h, w = truth.shape[:2]
    rng = np.random.default_rng(seed)
    mask = np.ones((h, w), dtype=bool)

    # Random pixel sampling (keep_pct down to 2%!)
    if keep_pct < 99.99:
        prob = max(0.02, min(1.0, keep_pct / 100.0))
        mask &= rng.random((h, w)) < prob

    # Dead sensor horizontal/vertical scanlines
    if scanlines > 0:
        for i in range(scanlines):
            if i % 3 == 0:
                col = int(rng.integers(2, max(3, w - 4)))
                thickness = int(rng.integers(2, 6))
                mask[:, col:min(w, col + thickness)] = False
            else:
                row = int(rng.integers(2, max(3, h - 4)))
                thickness = int(rng.integers(2, 5))
                mask[row:min(h, row + thickness), :] = False

    # Organic satellite cloud / occlusion blobs
    if cloud_blobs > 0:
        yy, xx = np.ogrid[:h, :w]
        for _ in range(cloud_blobs):
            cx = rng.uniform(0.15 * w, 0.85 * w)
            cy = rng.uniform(0.15 * h, 0.85 * h)
            rx = rng.uniform(0.07 * w, 0.17 * w)
            ry = rng.uniform(0.07 * h, 0.17 * h)
            mask &= (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) > 1.0

    # Document censor / redaction bars
    if redaction_bars > 0:
        for i in range(redaction_bars):
            by = int(rng.uniform(0.14 * h, 0.84 * h))
            bh = int(rng.integers(max(4, int(0.03 * h)), max(6, int(0.08 * h))))
            bx0 = int(rng.uniform(0.05 * w, 0.32 * w))
            bx1 = int(rng.uniform(0.55 * w, 0.94 * w))
            mask[by:min(h, by + bh), bx0:bx1] = False

    # User-drawn rectangular cutouts (normalized coordinates 0..1)
    if blocks:
        for blk in blocks:
            x0 = max(0, min(w, int(round(blk["x"] * w))))
            y0 = max(0, min(h, int(round(blk["y"] * h))))
            x1 = max(0, min(w, int(round((blk["x"] + blk["w"]) * w))))
            y1 = max(0, min(h, int(round((blk["y"] + blk["h"]) * h))))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = False

    damaged = truth.copy()

    # Add Gaussian noise on observed pixels
    if gaussian_noise > 1e-4:
        damaged = np.clip(damaged + rng.normal(0.0, gaussian_noise, size=damaged.shape), 0.0, 1.0)

    # Salt & pepper impulse noise
    if salt_pepper > 1e-4:
        sp = rng.random((h, w))
        salt = sp < (salt_pepper * 0.5)
        pepper = (sp >= (salt_pepper * 0.5)) & (sp < salt_pepper)
        damaged[salt] = 1.0
        damaged[pepper] = 0.0

    # Erase missing pixels (0 in damaged array; UI renders mask overlay clearly)
    if damaged.ndim == 3:
        damaged[~mask] = 0.0
    else:
        damaged[~mask] = 0.0

    return damaged, mask
