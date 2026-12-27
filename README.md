# Reconstructing the World from Broken Data — An SVD-Powered Reality Engine

An interactive, mathematically rigorous linear algebra studio that uses **Singular Value Decomposition (SVD)**, **Gavish–Donoho Optimal Hard Thresholding**, and **Soft-Impute Matrix Completion (Iterative Singular Value Thresholding)** to recover missing, corrupted, noisy, and ultra-sparse visual & scientific data in real time.

## Quick Start

```bash
pip install -r requirements.txt
python run.py
```

Then open **http://127.0.0.1:8000** in your browser.

> Zero external CDN assets or API keys required — everything runs locally and offline using FastAPI, NumPy, and Pillow.

---

## Core Capabilities

1. **Matrix Completion / Inpainting (`Complete` Mode)**
   - Paint directly onto any image with the **Eraser Brush** or drag **Box Cutouts** to destroy arbitrary regions.
   - Drop random pixels down to **2% / 5% / 10%** kept (`5% Reality` one-click challenge!), inject **Gaussian & Salt-and-Pepper noise**, or add **dead satellite scanlines**, **cloud occlusion blobs**, and **document redaction bars**.
   - Stream live iteration-by-iteration reconstruction over Server-Sent Events (SSE) using:
     - **Soft-Impute (SVT)** — Mazumder, Hastie, & Tibshirani (2010) nuclear-norm minimization with warm-started $\lambda_t$ continuation and cross-channel RGB matrix coupling.
     - **Iterative Rank-$k$ SVD (Hard-Impute)** — alternating low-rank projection with smooth rank ramp.
     - **Gavish–Donoho Auto-Denoise** — automatic optimal singular-value threshold $\tau = \omega(\beta) \cdot \mathrm{median}(\sigma)$ requiring zero manual noise estimates.
2. **Real-Time Rank-$k$ Compression & Denoising (`Compress` Mode)**
   - Scrub $k$ from `1` to full rank and watch exact PSNR, SSIM, compression ratio, data stored %, and energy captured update instantaneously from cached $U, \Sigma, V^T$ factors.
   - Compare 6 ranks side-by-side (`Compare` tab) and click any card to jump directly to it.
3. **Rank-1 Eigen-Layer Explorer (`Layers` Mode)**
   - Inspect individual rank-1 outer products $\sigma_i u_i v_i^T$ (cyan = positive energy, amber = negative energy).
   - Hit **Play Sum** (or **Rank-1 Build**) to watch an entire scene emerge one singular component at a time.
4. **Built-In Procedural Worlds & Custom Uploads**
   - *Brutalist Pavilion* (low-rank geometry — star of the **5% Reality** challenge)
   - *Orbital Terrain* (satellite coastline, ridges, clouds & dead scanlines)
   - *Archival Report* (text, tabular grid & redaction bars)
   - *Climate Anomaly Matrix* (true rank-6 physical dataset — inspect recovered numeric `NaN` entries!)
   - *Harmonic Horizon* (RGB channel decomposition)
   - *Wave Interference* (Gavish–Donoho automatic denoising)
   - Drag/upload any PNG, JPG, or WebP photo from your computer.
5. **Interactive Telemetry & Export**
   - Split-curtain before/after slider (`Damaged ↔ Reconstructed` or `Original ↔ Reconstructed`) + absolute error heatmap.
   - Custom SVG charts: log singular value spectrum with Gavish–Donoho $\tau$, cumulative energy curve, live convergence plot (PSNR & Missing RMSE vs iteration), and compression-accuracy trade-off curve.
   - Live math inspector showing matrix dimensions, exact parameter counts, Eckart–Young–Mirsky theorem note, top 10 singular values, and sampled numeric matrix entry recovery table.
   - **Export Sheet** generates a downloadable high-resolution `Original | Damaged | SVD Reconstruction` comparison PNG.

---

## Mathematics Behind the Engine

### 1. Singular Value Decomposition & Eckart–Young–Mirsky
Any real matrix $A \in \mathbb{R}^{m \times n}$ decomposes into:
$$A = U \Sigma V^T = \sum_{i=1}^{r} \sigma_i u_i v_i^T$$
where $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$. Retaining only the top $k$ singular components gives $A_k = U_k \Sigma_k V_k^T$, which stores $k(m + n + 1)$ values instead of $mn$ and is guaranteed optimal in Frobenius and spectral norm among all rank-$k$ matrices.

### 2. Soft-Impute Matrix Completion (SVT)
Given an observed index mask $\Omega$ and damaged matrix $Y$, we solve:
$$\min_X \frac{1}{2} \|P_\Omega(Y) - P_\Omega(X)\|_F^2 + \lambda \|X\|_*$$
by iterating:
$$X^{(t+1)} = \mathcal{S}_{\lambda_t}\!\left(P_\Omega(Y) + P_{\Omega^c}(X^{(t)})\right)$$
where $\mathcal{S}_\lambda(Z) = U\,\mathrm{diag}(\max(\sigma_i - \lambda, 0))\,V^T$ soft-thresholds singular values while decaying $\lambda_t$ exponentially from coarse global structure to crisp detail.

### 3. Gavish–Donoho Optimal Hard Thresholding
For an $m \times n$ matrix ($m \le n$, aspect ratio $\beta = m/n$) corrupted by unknown isotropic noise:
$$\omega(\beta) \approx 0.56\beta^3 - 0.95\beta^2 + 1.82\beta + 1.43, \qquad \tau = \omega(\beta)\,\mathrm{median}(\sigma)$$
Keeping singular values $\sigma_i > \tau$ estimates the asymptotically optimal denoising rank $k^*$.

---

## Project Layout

```text
SVD_Math_Project/
├── app.py                  # FastAPI server + SSE reconstruction stream
├── run.py                  # One-command launcher
├── requirements.txt        # Python dependencies
├── engine/
│   ├── svd_engine.py       # SVD cache, metrics, Gavish-Donoho, Soft/Hard-Impute, eigen-layers
│   └── samples.py          # Procedural worlds & damage/mask generators
├── static/
│   ├── index.html          # Studio UI layout
│   ├── styles.css          # Obsidian Scientific Observatory theme
│   └── app.js              # Interactive canvas, split slider, SSE player, SVG charts, export
└── tests/
    └── test_svd_engine.py  # Mathematical correctness verification
```

## Running Tests

```bash
pytest -v
```
