"""
Teammate Modules Integrated from `guhua-stereo-viewer` (tpuyoung123)
====================================================================
Decoupled, stackable functional adaptations of all 4 core manual algorithms
from teammate's repository so they can be toggled on/off independently and
freely combined with our ViT/DepthPro/SAM/CLPD/DomainBridge modules:

  1. `apply_teammate_ink_prior`    — InkPrior v2 (Lum + sat_gate Sat + DoG/Sobel Tex + Three-Distances framing)
                                     + Confidence-weighted adaptive fusion
  2. `apply_teammate_void_prior`   — VoidPrior (flat blank sky / cloud mist / horizontal water mask)
                                     + void confidence suppression
  3. `segment_slic_ink_regions`    — Self-contained SLIC superpixels (uses cv2.ximgproc when present,
                                     falls back cleanly to pure vectorized NumPy/OpenCV SLIC)
                                     + Lab Region Adjacency Graph merging + small-region absorption
  4. `apply_teammate_contact_order`— Ground Contact-Point Depth Ordering (Ma et al. 2011:
                                     98th-percentile bottom contact row + bottom-band median depth)
                                     with intra-region relief preservation
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .common import guided_filter


FRAMING_GAMMA: Dict[str, float] = {
    "gaoyuan": 1.0,
    "shenyuan": 1.3,
    "pingyuan": 1.8,
}

VOID_LEVEL = 0.03
WATER_LEVEL = 0.22


def _percentile_norm(x: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    p_lo = float(np.percentile(arr, lo))
    p_hi = float(np.percentile(arr, hi))
    if p_hi - p_lo < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - p_lo) / (p_hi - p_lo), 0.0, 1.0).astype(np.float32)


def _box_filter(x: np.ndarray, r: int) -> np.ndarray:
    k = max(1, int(r) * 2 + 1)
    return cv2.boxFilter(x.astype(np.float32), -1, (k, k), normalize=True)


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Teammate InkPrior v2 (from depth_optimize.py)
# ---------------------------------------------------------------------------

def compute_ink_prior_v2(
    rgb: np.ndarray,
    r_tex: int = 16,
    framing: str = "gaoyuan",
) -> Tuple[np.ndarray, Dict]:
    """
    Teammate's InkPrior v2:
      - Luminance (0.40): near-dark / far-light ("墨分五色")
      - Saturation (0.10 * sat_gate): auto-gates off for pure ink paintings
      - Brushstroke Density (0.30): DoG + Sobel magnitude local energy
      - Vertical Framing (0.20): Three-Distances power ramp
    Returns (prior [0,1] where 1=near, metadata).
    """
    if framing not in FRAMING_GAMMA:
        framing = "gaoyuan"
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape

    lum = _percentile_norm(1.0 - gray)

    sat_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32) / 255.0
    sat = _percentile_norm(sat_raw)
    spread = float(np.percentile(sat_raw, 95) - np.percentile(sat_raw, 20))
    sat_gate = float(np.clip((spread - 0.08) / 0.15, 0.0, 1.0))

    g1 = cv2.GaussianBlur(gray, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(gray, (0, 0), 2.5)
    dog = _box_filter(np.abs(g1 - g2), r_tex)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = _box_filter(np.sqrt(gx * gx + gy * gy), r_tex)
    tex = 0.5 * _percentile_norm(dog) + 0.5 * _percentile_norm(grad)

    ramp = (np.linspace(0.0, 1.0, h, dtype=np.float32) ** FRAMING_GAMMA[framing])
    vert = np.tile(ramp[:, None], (1, w))

    w_lum, w_sat, w_tex, w_vert = 0.40, 0.10 * sat_gate, 0.30, 0.20
    total = w_lum + w_sat + w_tex + w_vert
    prior = (w_lum * lum + w_sat * sat + w_tex * tex + w_vert * vert) / total
    prior = _percentile_norm(prior, 0.5, 99.5)
    return prior, {"sat_gate": round(sat_gate, 3), "framing": framing}


def apply_teammate_ink_prior(
    depth: np.ndarray,
    rgb: np.ndarray,
    alpha: float = 0.55,
    framing: str = "gaoyuan",
    r_tex: int = 16,
    guided_r: int = 12,
    guided_eps: float = 8e-3,
    void_mask: Optional[np.ndarray] = None,
    water_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Stackable modifier: Confidence-weighted adaptive fusion with Teammate InkPrior v2.
    Where the input depth has strong local structure (`conf`), trust depth;
    where flat/weak, gracefully reinforce with InkPrior v2 and snap to ink strokes.
    """
    d_in = _percentile_norm(depth, 0.5, 99.5)
    prior, p_meta = compute_ink_prior_v2(rgb, r_tex=r_tex, framing=framing)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    gx = cv2.Sobel(d_in, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d_in, cv2.CV_32F, 0, 1, ksize=3)
    conf = _percentile_norm(_box_filter(np.sqrt(gx * gx + gy * gy), 8), 2, 98)

    if void_mask is not None or water_mask is not None:
        gate = np.zeros_like(conf)
        if void_mask is not None:
            gate = np.maximum(gate, void_mask)
        if water_mask is not None:
            gate = np.maximum(gate, water_mask)
        conf = conf * (1.0 - 0.7 * gate)

    a = float(np.clip(alpha, 0.05, 0.95))
    w_model = a + (1.0 - a) * conf
    base = w_model * d_in + (1.0 - w_model) * prior
    fused = guided_filter(gray, base, radius=guided_r, eps=guided_eps)
    out = _percentile_norm(fused, 0.5, 99.5)
    return out, {**p_meta, "alpha": a, "w_model_mean": round(float(w_model.mean()), 3)}


# ---------------------------------------------------------------------------
# 2. Teammate VoidPrior (from depth_optimize.py)
# ---------------------------------------------------------------------------

def compute_void_prior_masks(
    rgb: np.ndarray,
    r_flat: int = 24,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Teammate's VoidPrior soft masks:
      - `void`: flat bright blank silk/paper & cloud mist regions
      - `water`: flat horizontal-stroke lake/river regions
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    dog = np.abs(cv2.GaussianBlur(gray, (0, 0), 1.0) - cv2.GaussianBlur(gray, (0, 0), 2.5))
    energy = _percentile_norm(_box_filter(np.sqrt(gx * gx + gy * gy) + 2.0 * dog, r_flat), 1, 95)
    flat = 1.0 - _smoothstep(0.10, 0.40, energy)
    light = _percentile_norm(gray, 1, 99)

    gy_e = _box_filter(np.abs(gy), r_flat)
    gx_e = _box_filter(np.abs(gx), r_flat)
    orient = (gy_e - gx_e) / (gy_e + gx_e + 1e-6)
    horiz = _smoothstep(0.15, 0.55, orient)

    water = (flat * horiz * _smoothstep(0.40, 0.80, light)).astype(np.float32)
    blank = flat * _smoothstep(0.60, 0.92, light) * (1.0 - horiz)
    mist = flat * _smoothstep(0.35, 0.70, light) * (1.0 - horiz) * (1.0 - blank)
    void = np.maximum(blank, mist).astype(np.float32)
    return void, water, {
        "void_fraction": round(float((void > 0.5).mean()), 4),
        "water_fraction": round(float((water > 0.5).mean()), 4),
    }


def apply_teammate_void_prior(
    depth: np.ndarray,
    rgb: np.ndarray,
    void_strength: float = 0.75,
    r_flat: int = 24,
    clpd_water_mask: Optional[np.ndarray] = None,
    clpd_solid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Stackable modifier: Suppresses false foreground depth hallucinations in blank silk/sky/mist
    (VoidPrior). Protects CLPD water AND solid painted terrain (mountains/trees/rocks/buildings)
    so smooth mineral-pigment slopes are NEVER punched into black depth holes!
    """
    d = _percentile_norm(depth, 0.5, 99.5)
    void, water, meta = compute_void_prior_masks(rgb, r_flat=r_flat)

    # Synergy guard: if CLPD water mask is provided, don't crush water into sky void
    if clpd_water_mask is not None:
        w_prot = np.clip(clpd_water_mask.astype(np.float32), 0.0, 1.0)
        void = void * (1.0 - 0.90 * w_prot)

    # CRITICAL guard (v7): never punch depth holes inside solid CLPD mountains, rocks, trees, or buildings!
    if clpd_solid_mask is not None:
        s_prot = cv2.GaussianBlur(np.clip(clpd_solid_mask.astype(np.float32), 0.0, 1.0), (0, 0), sigmaX=3.0)
        void = void * (1.0 - 0.95 * s_prot)
        water = water * (1.0 - 0.95 * s_prot)

    # Never punch holes into the bottom 45% painted mineral slopes with low brightness
    h, w = d.shape[:2]
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    void = void * np.clip(1.25 - 0.85 * y_norm, 0.20, 1.0)

    s = float(np.clip(void_strength, 0.0, 1.0))
    d = d * (1.0 - s * void) + VOID_LEVEL * (s * void)
    w_blend = 0.35 * water
    d = d * (1.0 - w_blend) + WATER_LEVEL * w_blend

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    d = 0.7 * guided_filter(gray, d, radius=8, eps=2e-3) + 0.3 * d
    return _percentile_norm(d, 0.5, 99.5), meta


# ---------------------------------------------------------------------------
# 3. Teammate SLIC Ink Regions (self-contained fallback if cv2.ximgproc absent)
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        p = self.parent
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _fast_numpy_slic(lab: np.ndarray, region_size: int = 20, m: float = 12.0, n_iters: int = 5) -> Tuple[np.ndarray, int]:
    """
    Pure NumPy vectorized SLIC superpixels (works without opencv-contrib/scikit-image!).
    Runs in ~100ms on 512-768px paintings by only searching the 3x3 grid neighborhood of centers.
    """
    h, w, _ = lab.shape
    step = max(8, int(region_size))
    gy = max(2, h // step)
    gx = max(2, w // step)
    sy = h / float(gy)
    sx = w / float(gx)

    cy_idx = np.clip(((np.arange(gy) + 0.5) * sy).astype(np.int32), 0, h - 1)
    cx_idx = np.clip(((np.arange(gx) + 0.5) * sx).astype(np.int32), 0, w - 1)
    grid_y, grid_x = np.meshgrid(cy_idx, cx_idx, indexing="ij")

    # Initial centers: [gy, gx, 5] -> (L, a, b, y, x)
    centers = np.zeros((gy, gx, 5), dtype=np.float32)
    centers[..., :3] = lab[grid_y, grid_x]
    centers[..., 3] = grid_y.astype(np.float32)
    centers[..., 4] = grid_x.astype(np.float32)

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    cell_y = np.clip((yy / sy).astype(np.int32), 0, gy - 1)
    cell_x = np.clip((xx / sx).astype(np.int32), 0, gx - 1)

    inv_s2 = (m / float(step)) ** 2
    labels = np.zeros((h, w), dtype=np.int32)
    n_clusters = gy * gx

    for _ in range(n_iters):
        best_dist = np.full((h, w), np.inf, dtype=np.float32)
        for dy in (-1, 0, 1):
            ny = np.clip(cell_y + dy, 0, gy - 1)
            for dx in (-1, 0, 1):
                nx = np.clip(cell_x + dx, 0, gx - 1)
                c = centers[ny, nx]  # [h, w, 5]
                dc = (
                    (lab[..., 0] - c[..., 0]) ** 2
                    + (lab[..., 1] - c[..., 1]) ** 2
                    + (lab[..., 2] - c[..., 2]) ** 2
                )
                ds = (yy - c[..., 3]) ** 2 + (xx - c[..., 4]) ** 2
                dist = dc + inv_s2 * ds
                better = dist < best_dist
                best_dist = np.where(better, dist, best_dist)
                labels = np.where(better, ny * gx + nx, labels)

        # Update cluster centers via bincount
        flat_l = labels.ravel()
        cnt = np.bincount(flat_l, minlength=n_clusters).astype(np.float32)
        valid = cnt > 0
        c_flat = centers.reshape(n_clusters, 5)
        for ch in range(3):
            sums = np.bincount(flat_l, weights=lab[..., ch].ravel(), minlength=n_clusters)
            c_flat[valid, ch] = sums[valid] / cnt[valid]
        c_flat[valid, 3] = np.bincount(flat_l, weights=yy.ravel(), minlength=n_clusters)[valid] / cnt[valid]
        c_flat[valid, 4] = np.bincount(flat_l, weights=xx.ravel(), minlength=n_clusters)[valid] / cnt[valid]

    # Remap contiguous 0..n-1
    uniq, inv = np.unique(labels, return_inverse=True)
    return inv.reshape(h, w).astype(np.int32), int(len(uniq))


def _neighbor_map(labels: np.ndarray) -> Dict[int, List[int]]:
    pairs = np.concatenate(
        [
            np.stack([labels[:, :-1].ravel(), labels[:, 1:].ravel()], axis=1),
            np.stack([labels[:-1, :].ravel(), labels[1:, :].ravel()], axis=1),
        ]
    )
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if len(pairs) == 0:
        return {}
    pairs.sort(axis=1)
    uniq, counts = np.unique(pairs, axis=0, return_counts=True)
    table: Dict[int, List[Tuple[int, int]]] = {}
    for (a, b), c in zip(uniq, counts):
        table.setdefault(int(a), []).append((int(b), int(c)))
        table.setdefault(int(b), []).append((int(a), int(c)))
    return {k: [i for i, _ in sorted(v, key=lambda t: -t[1])] for k, v in table.items()}


def _absorb(labels: np.ndarray, targets: np.ndarray, neighbor: Dict[int, List[int]]) -> None:
    tset = {int(t) for t in targets}
    for rid in sorted(tset):
        cand = [c for c in neighbor.get(rid, []) if c not in tset]
        if not cand:
            cand = neighbor.get(rid, [])
        if not cand:
            continue
        labels[labels == rid] = cand[0]


def segment_slic_ink_regions(
    rgb: np.ndarray,
    max_side: int = 512,
    region_size: int = 18,
    color_thresh: float = 8.5,
    min_area: float = 0.004,
    max_layers: int = 14,
) -> np.ndarray:
    """
    Teammate's `ink_layers.py` algorithm:
    SLIC superpixels -> Region Adjacency Graph Lab color merging -> small-region absorption.
    Returns uint8 label map (1..N) matching rgb.shape[:2].
    """
    h, w = rgb.shape[:2]
    # Preserve vertical detail on ultra-wide scrolls (e.g. 4.7:1 Qianli Jiangshan):
    # cap by short-side >= 320px (max long-side 1440px) so SLIC never collapses to 109px blocky stairs!
    aspect = max(h, w) / float(max(1, min(h, w)))
    eff_max_side = int(min(1440, round(max_side * min(aspect, 2.8)))) if aspect > 1.8 else max_side
    scale = min(1.0, eff_max_side / float(max(h, w)))
    small_rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    small_bgr = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    if hasattr(cv2, "ximgproc"):
        slic = cv2.ximgproc.createSuperpixelSLIC(
            small_bgr, algorithm=cv2.ximgproc.SLIC, region_size=region_size, ruler=10.0
        )
        slic.iterate(10)
        slic.enforceLabelConnectivity(max(region_size, 8))
        sp = slic.getLabels().astype(np.int32)
        n_sp = int(slic.getNumberOfSuperpixels())
    else:
        sp, n_sp = _fast_numpy_slic(lab, region_size=region_size)

    flat = sp.ravel()
    cnt = np.bincount(flat, minlength=n_sp).astype(np.float64)
    color = np.stack(
        [np.bincount(flat, weights=lab[..., c].ravel(), minlength=n_sp) / np.maximum(cnt, 1.0) for c in range(3)],
        axis=1,
    )

    pairs = np.concatenate(
        [
            np.stack([sp[:, :-1].ravel(), sp[:, 1:].ravel()], axis=1),
            np.stack([sp[:-1, :].ravel(), sp[1:, :].ravel()], axis=1),
        ]
    )
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if len(pairs) > 0:
        pairs.sort(axis=1)
        pairs = np.unique(pairs, axis=0)

    uf = _UnionFind(n_sp)
    tiny = max(4.0, 0.002 * cnt.sum())
    for _ in range(8):
        roots = np.array([uf.find(i) for i in range(n_sp)])
        _, inv = np.unique(roots, return_inverse=True)
        w_grp = np.bincount(inv, weights=cnt)
        col_grp = np.stack([np.bincount(inv, weights=color[:, c] * cnt) for c in range(3)], axis=1)
        col_grp = col_grp / np.maximum(w_grp, 1.0)[:, None]
        merged = False
        for a, b in pairs:
            ia, ib = inv[uf.find(int(a))], inv[uf.find(int(b))]
            if ia == ib:
                continue
            dist = float(np.linalg.norm(col_grp[ia] - col_grp[ib]))
            limit = color_thresh * (1.8 if min(w_grp[ia], w_grp[ib]) < tiny else 1.0)
            if dist < limit:
                uf.union(int(a), int(b))
                merged = True
        if not merged:
            break

    roots = np.array([uf.find(i) for i in range(n_sp)])
    _, inv = np.unique(roots, return_inverse=True)
    labels = inv[sp]

    min_px = max(1, int(min_area * labels.size))
    counts_all = np.bincount(labels.ravel())
    small_ids = np.where(counts_all < min_px)[0]
    if len(small_ids) > 0:
        _absorb(labels, small_ids, _neighbor_map(labels))

    ids, counts = np.unique(labels, return_counts=True)
    if len(ids) > max_layers:
        keep = set(int(i) for i in ids[np.argsort(-counts)[:max_layers]])
        drop = np.array([int(i) for i in ids if int(i) not in keep])
        _absorb(labels, drop, _neighbor_map(labels))

    ids = np.unique(labels)
    remap = np.zeros(int(ids.max()) + 1, dtype=np.int32)
    remap[ids] = np.arange(1, len(ids) + 1)
    labels = remap[labels]
    if labels.shape != (h, w):
        labels = cv2.resize(labels.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    return labels.astype(np.uint8)


# ---------------------------------------------------------------------------
# 4. Teammate Ground Contact-Point Depth Ordering (from layer_order.py)
# ---------------------------------------------------------------------------

def _contact_stats(depth: np.ndarray, mask: np.ndarray, q: float = 0.98, band_frac: float = 0.02) -> Dict[str, float]:
    h = depth.shape[0]
    rows = np.flatnonzero(mask.any(axis=1))
    counts = mask.sum(axis=1)[rows]
    cum = np.cumsum(counts)
    con_row = int(rows[min(len(rows) - 1, int(np.searchsorted(cum, q * counts.sum())))])
    band = max(1, int(round(band_frac * h)))
    r0 = max(0, con_row - band)
    sub = depth[r0 : con_row + 1][mask[r0 : con_row + 1]]
    if sub.size == 0:
        sub = depth[con_row][mask[con_row]]
    return {
        "contact_y": con_row / float(max(h - 1, 1)),
        "contact_row": float(con_row),
        "contact_depth": float(np.median(sub)) if sub.size else 0.0,
    }


def apply_teammate_contact_order(
    depth: np.ndarray,
    rgb: np.ndarray,
    region_labels: Optional[np.ndarray] = None,
    beta: float = 0.45,
    residual_gain: float = 0.45,
    blend_strength: float = 0.65,
    max_layers: int = 14,
    min_area: float = 0.003,
    sky_lock_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Stackable modifier: Teammate's Contact-Point Depth Ordering (Ma et al. 2011).
    Uses SLIC ink regions (or external SAM/CLPD label map if supplied!), computes each
    region's 98th-percentile bottom contact row & contact depth, re-orders regions
    monotonically, preserves intra-region relief residuals, and edge-snaps with guided filter.
    """
    d_in = _percentile_norm(depth, 0.5, 99.5)
    labels = region_labels
    if labels is None or labels.shape != d_in.shape:
        labels = segment_slic_ink_regions(rgb, max_layers=max_layers)

    stats: List[Dict[str, float]] = []
    for lid in np.unique(labels):
        if int(lid) == 0:
            continue
        m = labels == lid
        area = float(m.mean())
        if area < min_area:
            continue
        s = _contact_stats(d_in, m)
        s.update(id=int(lid), area=area, old=float(d_in[m].mean()))
        stats.append(s)

    if len(stats) < 2:
        return d_in, {"regions": len(stats), "beta": beta}

    depths = np.array([s["contact_depth"] for s in stats], dtype=np.float32)
    order = sorted(range(len(stats)), key=lambda j: stats[j]["contact_depth"])
    for r, j in enumerate(order):
        stats[j]["model_level"] = 0.5 if (depths.max() - depths.min() < 0.02) else r / float(max(len(stats) - 1, 1))

    ys_c = np.array([s["contact_y"] for s in stats], dtype=np.float32)
    lo, hi = float(ys_c.min()), float(ys_c.max())
    span = hi - lo
    b = float(np.clip(beta, 0.0, 1.0))
    for s in stats:
        s["prior_level"] = ((s["contact_y"] - lo) / span) if span >= 0.05 else 0.5
        s["new_level"] = (1.0 - b) * s["model_level"] + b * s["prior_level"]

    ordered = d_in.copy()
    for s in stats:
        m = labels == s["id"]
        ordered[m] = s["new_level"] + float(residual_gain) * (d_in[m] - s["old"])

    ordered = _percentile_norm(ordered, 0.5, 99.5)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    ordered = _percentile_norm(guided_filter(gray, ordered, radius=8, eps=1.5e-3), 0.5, 99.5)

    mix = float(np.clip(blend_strength, 0.0, 1.0))
    out = _percentile_norm(mix * ordered + (1.0 - mix) * d_in, 0.5, 99.5)
    if sky_lock_mask is not None and np.any(sky_lock_mask):
        # Preserve locked sky/top-haze pixels so SLIC contact ordering never lifts sky forward!
        sl = cv2.GaussianBlur(sky_lock_mask.astype(np.float32), (0, 0), sigmaX=2.0)
        out = out * (1.0 - sl) + d_in * sl
    return out, {"regions": len(stats), "beta": b, "blend": mix}
