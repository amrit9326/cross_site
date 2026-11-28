"""The six interpretable feature families (spec Stage 5).

Each family returns a dict {feature_name: float}. Every feature is registered
in REGISTRY with its metadata contract and invariance declaration. Values that
cannot be computed are returned as np.nan (never zero-filled).

Families:
  1. geometry        page/line layout: density, occupancy, margins, spacing
  2. orientation     dominant slant, circular dispersion/entropy, anisotropy
  3. contour         curvature, direction transitions, stroke-width proxy, roughness
  4. topology        components, endpoints, junctions, holes, branch stats
  5. texture         LBP, Gabor energy, wavelet energy, fractal dimension
  6. consistency     patch dispersion + resolution/binarisation robustness proxies
"""
from __future__ import annotations

import numpy as np

from ..preprocessing.views import Views, preprocess
from ..segmentation.segment import segment_lines, extract_patches
from .registry import REGISTRY, FeatureSpec, INVARIANT, MILD, STRONG


# --------------------------------------------------------------------------- #
# registration (declare the contract once, at import)                         #
# --------------------------------------------------------------------------- #
def _reg(name, family, view="style", vmin=-np.inf, vmax=np.inf, invariance=None):
    REGISTRY.register(FeatureSpec(
        name=name, family=family, view=view, vmin=vmin, vmax=vmax,
        invariance=invariance or {"translate": INVARIANT, "scale": MILD,
                                  "rotate_small": MILD, "contrast": MILD, "compress": MILD},
    ))


# geometry
for _n in ["geo_ink_density", "geo_occupancy", "geo_margin_asym_x",
           "geo_margin_asym_y", "geo_line_count", "geo_line_spacing_mean",
           "geo_line_spacing_cv", "geo_aspect_ratio"]:
    _reg(_n, "geometry", view="geometry", vmin=0.0)
# orientation
for _n, _inv in [("ori_dominant", STRONG), ("ori_circular_dispersion", MILD),
                 ("ori_entropy", MILD), ("ori_anisotropy", MILD),
                 ("ori_local_var", MILD)]:
    _reg(_n, "orientation", view="geometry",
         invariance={"translate": INVARIANT, "scale": MILD,
                     "rotate_small": _inv, "contrast": MILD, "compress": MILD})
# contour
for _n in ["cnt_curvature_mean", "cnt_curvature_std", "cnt_dir_transitions",
           "cnt_stroke_width_mean", "cnt_stroke_width_cv", "cnt_roughness",
           "cnt_solidity"]:
    _reg(_n, "contour")
# topology
for _n in ["top_n_components", "top_comp_area_cv", "top_endpoints",
           "top_junctions", "top_holes", "top_branch_len_mean"]:
    _reg(_n, "topology", vmin=0.0)
# texture
for _n in ["tex_lbp_entropy", "tex_lbp_uniformity", "tex_gabor_energy_mean",
           "tex_gabor_energy_cv", "tex_wavelet_energy", "tex_fractal_dim",
           "tex_lacunarity"]:
    _reg(_n, "texture")
# consistency / robustness
for _n in ["con_patch_density_cv", "con_patch_ori_dispersion",
           "con_resolution_stability", "con_binarization_stability",
           "con_foreground_intensity"]:
    _reg(_n, "consistency")


NAN = float("nan")


# --------------------------------------------------------------------------- #
# family implementations                                                      #
# --------------------------------------------------------------------------- #
def family_geometry(v: Views) -> dict:
    g = v.geometry.astype(np.float32)
    mask = v.gmask
    h, w = mask.shape
    ink = float(mask.mean())
    # occupancy = bbox fill
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return {k: NAN for k in ["geo_ink_density", "geo_occupancy", "geo_margin_asym_x",
                                 "geo_margin_asym_y", "geo_line_count",
                                 "geo_line_spacing_mean", "geo_line_spacing_cv",
                                 "geo_aspect_ratio"]}
    bw = xs.max() - xs.min() + 1
    bh = ys.max() - ys.min() + 1
    occ = float(mask.sum() / (bw * bh))
    margin_x = abs(xs.min() - (w - 1 - xs.max())) / max(1, w)
    margin_y = abs(ys.min() - (h - 1 - ys.max())) / max(1, h)
    lines = segment_lines(mask)
    n_lines = len(lines)
    if n_lines >= 2:
        centers = [(a + b) / 2 for a, b in lines]
        spac = np.diff(centers)
        sp_mean = float(np.mean(spac))
        sp_cv = float(np.std(spac) / (np.mean(spac) + 1e-6))
    else:
        sp_mean, sp_cv = NAN, NAN
    return {
        "geo_ink_density": ink,
        "geo_occupancy": occ,
        "geo_margin_asym_x": float(margin_x),
        "geo_margin_asym_y": float(margin_y),
        "geo_line_count": float(n_lines),
        "geo_line_spacing_mean": sp_mean,
        "geo_line_spacing_cv": sp_cv,
        "geo_aspect_ratio": float(bw / (bh + 1e-6)),
    }


def family_orientation(v: Views) -> dict:
    import cv2
    g = v.geometry.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.arctan2(gy, gx)  # [-pi, pi]
    m = mag > (mag.mean() + 1e-6)
    if m.sum() < 20:
        return {k: NAN for k in ["ori_dominant", "ori_circular_dispersion",
                                 "ori_entropy", "ori_anisotropy", "ori_local_var"]}
    a = ang[m]
    w = mag[m]
    # orientation doubled (undirected)
    a2 = (2 * a) % (2 * np.pi)
    C = np.sum(w * np.cos(a2)) / np.sum(w)
    S = np.sum(w * np.sin(a2)) / np.sum(w)
    R = np.sqrt(C * C + S * S)                 # resultant length
    dominant = 0.5 * np.arctan2(S, C)
    dispersion = 1.0 - R                        # circular dispersion
    hist, _ = np.histogram(a2, bins=18, range=(0, 2 * np.pi), weights=w)
    p = hist / (hist.sum() + 1e-9)
    entropy = float(-(p * np.log(p + 1e-12)).sum())
    anisotropy = float(R)
    # local variability: std of orientation across row-blocks
    blocks = np.array_split(a, 8)
    local_var = float(np.mean([np.var(b) for b in blocks if len(b) > 1])) if len(a) > 8 else NAN
    return {
        "ori_dominant": float(dominant),
        "ori_circular_dispersion": float(dispersion),
        "ori_entropy": entropy,
        "ori_anisotropy": anisotropy,
        "ori_local_var": local_var,
    }


def family_contour(v: Views) -> dict:
    import cv2
    binary = (v.binary * 255).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if len(c) >= 10]
    if not contours:
        return {k: NAN for k in ["cnt_curvature_mean", "cnt_curvature_std",
                                 "cnt_dir_transitions", "cnt_stroke_width_mean",
                                 "cnt_stroke_width_cv", "cnt_roughness", "cnt_solidity"]}
    curv_all, dirs_all, rough_all, solidity_all = [], [], [], []
    for c in contours:
        pts = c[:, 0, :].astype(np.float32)
        d1 = np.gradient(pts, axis=0)
        d2 = np.gradient(d1, axis=0)
        num = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        den = (d1[:, 0] ** 2 + d1[:, 1] ** 2) ** 1.5 + 1e-6
        curv = num / den
        curv_all.append(curv)
        angles = np.arctan2(d1[:, 1], d1[:, 0])
        dirs_all.append(np.sum(np.abs(np.diff(angles)) > 0.3))
        peri = cv2.arcLength(c, True)
        area = cv2.contourArea(c)
        hull = cv2.convexHull(c)
        harea = cv2.contourArea(hull)
        if harea > 0:
            solidity_all.append(area / harea)
        if area > 0:
            rough_all.append(peri ** 2 / (4 * np.pi * area))
    curv_cat = np.concatenate(curv_all) if curv_all else np.array([NAN])
    # stroke width proxy: distance transform on ink
    dt = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    sw = dt[v.binary]
    sw = sw[sw > 0] * 2.0
    return {
        "cnt_curvature_mean": float(np.nanmean(curv_cat)),
        "cnt_curvature_std": float(np.nanstd(curv_cat)),
        "cnt_dir_transitions": float(np.mean(dirs_all)) if dirs_all else NAN,
        "cnt_stroke_width_mean": float(np.mean(sw)) if sw.size else NAN,
        "cnt_stroke_width_cv": float(np.std(sw) / (np.mean(sw) + 1e-6)) if sw.size else NAN,
        "cnt_roughness": float(np.mean(rough_all)) if rough_all else NAN,
        "cnt_solidity": float(np.mean(solidity_all)) if solidity_all else NAN,
    }


def family_topology(v: Views) -> dict:
    import cv2
    binary = v.binary.astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    n_comp = max(0, n_labels - 1)
    if n_comp == 0:
        return {k: NAN for k in ["top_n_components", "top_comp_area_cv", "top_endpoints",
                                 "top_junctions", "top_holes", "top_branch_len_mean"]}
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    area_cv = float(np.std(areas) / (np.mean(areas) + 1e-6))
    # endpoints / junctions from skeleton neighbour counts
    skel = v.skeleton.astype(np.uint8)
    k = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], np.uint8)
    neigh = cv2.filter2D(skel, -1, k)
    endpoints = int(np.sum((neigh == 11)))            # 10 (self) + 1 neighbour
    junctions = int(np.sum(neigh >= 13))              # >=3 neighbours
    # holes via Euler: holes ~ components - euler_number (approx through contours)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hierarchy is not None:
        holes = int(np.sum(hierarchy[0, :, 3] != -1))  # contours with a parent = holes
    branch_len = float(skel.sum() / max(1, junctions + endpoints))
    return {
        "top_n_components": float(n_comp),
        "top_comp_area_cv": area_cv,
        "top_endpoints": float(endpoints),
        "top_junctions": float(junctions),
        "top_holes": float(holes),
        "top_branch_len_mean": branch_len,
    }


def family_texture(v: Views) -> dict:
    import cv2
    g = v.style.astype(np.float32)
    out = {}
    # LBP
    try:
        from skimage.feature import local_binary_pattern
        lbp = local_binary_pattern(v.style, P=8, R=1, method="uniform")
        hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
        p = hist / (hist.sum() + 1e-9)
        out["tex_lbp_entropy"] = float(-(p * np.log(p + 1e-12)).sum())
        out["tex_lbp_uniformity"] = float((p ** 2).sum())
    except Exception:
        out["tex_lbp_entropy"] = NAN
        out["tex_lbp_uniformity"] = NAN
    # Gabor energy over orientations
    energies = []
    for theta in np.linspace(0, np.pi, 4, endpoint=False):
        kern = cv2.getGaborKernel((15, 15), 3.0, theta, 6.0, 0.5, 0, ktype=cv2.CV_32F)
        resp = cv2.filter2D(g, cv2.CV_32F, kern)
        energies.append(float(np.mean(resp ** 2)))
    energies = np.array(energies)
    out["tex_gabor_energy_mean"] = float(energies.mean())
    out["tex_gabor_energy_cv"] = float(energies.std() / (energies.mean() + 1e-6))
    # wavelet energy
    try:
        import pywt
        coeffs = pywt.wavedec2(g, "haar", level=2)
        detail = np.concatenate([np.ravel(d) for lvl in coeffs[1:] for d in lvl])
        out["tex_wavelet_energy"] = float(np.mean(detail ** 2))
    except Exception:
        out["tex_wavelet_energy"] = NAN
    # fractal dimension (box counting on ink) + lacunarity
    out["tex_fractal_dim"] = _fractal_dim(v.binary)
    out["tex_lacunarity"] = _lacunarity(v.binary)
    return out


def family_consistency(v: Views) -> dict:
    patches = extract_patches(v.binary)
    if len(patches) < 2:
        dens_cv = NAN
        ori_disp = NAN
    else:
        dens = np.array([p.mean() for p in patches])
        dens_cv = float(dens.std() / (dens.mean() + 1e-6))
        oris = []
        for p in patches:
            import cv2
            pf = p.astype(np.float32)
            gx = cv2.Sobel(pf, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(pf, cv2.CV_32F, 0, 1)
            oris.append(np.arctan2(gy.sum(), gx.sum()))
        oris = np.array(oris)
        ori_disp = float(1.0 - np.abs(np.mean(np.exp(1j * 2 * oris))))
    # robustness proxies: how stable density is under downscale / re-binarise
    res_stab = _resolution_stability(v)
    bin_stab = _binarization_stability(v)
    fg_intensity = float(v.geometry[v.gmask].mean()) if v.gmask.any() else NAN
    return {
        "con_patch_density_cv": dens_cv,
        "con_patch_ori_dispersion": ori_disp,
        "con_resolution_stability": res_stab,
        "con_binarization_stability": bin_stab,
        "con_foreground_intensity": fg_intensity,
    }


# ------------------------------- helpers ----------------------------------- #
def _fractal_dim(binary: np.ndarray) -> float:
    img = binary.astype(bool)
    if img.sum() == 0:
        return NAN
    sizes = 2 ** np.arange(1, 6)
    counts = []
    for s in sizes:
        h = (img.shape[0] // s) * s
        w = (img.shape[1] // s) * s
        if h == 0 or w == 0:
            continue
        sub = img[:h, :w].reshape(h // s, s, w // s, s)
        counts.append(np.sum(sub.any(axis=(1, 3))))
    if len(counts) < 2:
        return NAN
    sizes = sizes[:len(counts)]
    coeffs = np.polyfit(np.log(1.0 / sizes), np.log(counts), 1)
    return float(coeffs[0])


def _lacunarity(binary: np.ndarray, box: int = 16) -> float:
    img = binary.astype(float)
    if img.shape[0] < box or img.shape[1] < box:
        return NAN
    import cv2
    k = np.ones((box, box), np.float32)
    s = cv2.filter2D(img, -1, k)
    m = s.mean()
    var = s.var()
    if m <= 0:
        return NAN
    return float(1.0 + var / (m * m))


def _resolution_stability(v: Views) -> float:
    import cv2
    base = float(v.binary.mean())
    small = cv2.resize(v.style, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    _, b2 = cv2.threshold(255 - small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    d = float((b2 > 0).mean())
    return float(1.0 - abs(base - d) / (base + 1e-6))


def _binarization_stability(v: Views) -> float:
    import cv2
    base = float(v.binary.mean())
    _, b2 = cv2.threshold(255 - v.style, int((255 - v.style).mean()), 255, cv2.THRESH_BINARY)
    d = float((b2 > 0).mean())
    return float(1.0 - abs(base - d) / (base + 1e-6))


# --------------------------------------------------------------------------- #
# top-level extractor                                                         #
# --------------------------------------------------------------------------- #
FAMILY_FNS = {
    "geometry": family_geometry,
    "orientation": family_orientation,
    "contour": family_contour,
    "topology": family_topology,
    "texture": family_texture,
    "consistency": family_consistency,
}


def extract_all(views: Views) -> dict:
    """Run every family on a preprocessed Views object. Missing -> NaN."""
    out: dict[str, float] = {}
    if not views.valid:
        for name in REGISTRY.names():
            out[name] = NAN
        return out
    for fam, fn in FAMILY_FNS.items():
        try:
            out.update(fn(views))
        except Exception:
            for n in REGISTRY.families().get(fam, []):
                out.setdefault(n, NAN)
    # ensure every registered feature present, in registry order
    return {n: float(out.get(n, NAN)) for n in REGISTRY.names()}


def extract_from_path(image_path: str) -> dict:
    return extract_all(preprocess(image_path))
