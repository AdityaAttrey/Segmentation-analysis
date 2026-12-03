# -*- coding: utf-8 -*-
from google.colab import drive
drive.mount('/content/drive')

import os, json, glob
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.stats import ks_2samp
from skimage.segmentation import watershed
from skimage.morphology import h_maxima
from skimage.measure import label as sk_label
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['font.family'] = 'sans-serif'

# 1. Paths (matches your existing Drive layout)
W = "[put info here]/paper_results/split_work"
OUT_DIR = "[put info here]/paper_results"
cfg = json.load(open(f"{W}/cfg.json"))
P = json.load(open(f"{W}/polys.json"))
polys, HW = P["polys"], P["hw"]
test_frames = cfg["test"]

# Auto-locate raw frame PNGs for the thresholding baseline
# Replace the FRAME_DIRS / FRAME_DIR block near the top with:
FRAME_DIRS = [
    "[put info here]/cavitation_frames",
    "[put info here]cavitation_dataset/v2/images",
    "[put info here]/cavitation_dataset/images",
]

def load_gray_frame(fname):
    for d in FRAME_DIRS:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img
    print(f"Warning: could not read {fname} from any folder")
    return None

# 2. Exact watershed separation from your run_eval.py
def split_touching(mask, h=0.5):
    m = mask.astype(bool)
    if not m.any():
        return m.astype(np.uint8)
    dist = cv2.GaussianBlur(ndi.distance_transform_edt(m).astype(np.float32), (0, 0), 1.0)
    markers = sk_label(h_maxima(dist, h) & m, connectivity=2)
    n, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    has = set(np.unique(cc[markers > 0]).tolist())
    nxt = int(markers.max()) + 1
    for k in range(1, n):
        if k not in has:
            ys, xs = np.nonzero(cc == k)
            j = int(np.argmax(dist[ys, xs]))
            markers[ys[j], xs[j]] = nxt
            nxt += 1
    lab = watershed(-dist, markers, mask=m, connectivity=2)
    lab[ndi.maximum_filter(lab, size=3) > lab] = 0
    return (lab > 0).astype(np.uint8)

# 3. Noise-adaptive thresholding baseline (Sec. 2.3)
def noise_adaptive_threshold(gray):
    H, W_img = gray.shape
    valid = np.ones((H, W_img), dtype=bool)
    valid[gray.mean(axis=1) < 10, :] = False
    valid[:, gray.mean(axis=0) < 10] = False
    valid[:3, :] = valid[-3:, :] = valid[:, :3] = valid[:, -3:] = False

    small = cv2.resize(gray, (W_img // 4, H // 4), interpolation=cv2.INTER_AREA)
    bg_small = cv2.medianBlur(small, 31)
    bg = cv2.resize(bg_small, (W_img, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    sig = bg - smooth

    vals = sig[valid]
    sigma_n = 1.4826 * np.median(np.abs(vals - np.median(vals)))
    strong = (sig > 6.0 * sigma_n) & valid
    weak = (sig > 3.0 * sigma_n) & valid

    # Hysteresis: keep weak components that touch a strong seed
    n_w, lab_w = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.unique(lab_w[strong])
    keep = keep[keep > 0]
    mask = np.isin(lab_w, keep)

    # Fill holes & discard regions < 4 px
    mask = ndi.binary_fill_holes(mask).astype(np.uint8)
    n_c, lab_c, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for k in range(1, n_c):
        if stats[k, cv2.CC_STAT_AREA] >= 4:
            out[lab_c == k] = 1
    return out

def masks_for(f):
    out = []
    for seg in polys[f]:
        m = np.zeros(HW[f], np.uint8)
        for poly in seg:
            cv2.fillPoly(m, [np.round(np.array(poly).reshape(-1, 2)).astype(np.int32)], 1)
        out.append(m.view(bool))
    return out

def areas_from_binary(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return stats[1:, cv2.CC_STAT_AREA].astype(float) if n > 1 else np.array([])

def eq_diam(area):
    return 2.0 * np.sqrt(np.asarray(area, dtype=float) / np.pi)

# 4. Collect distributions & per-bubble errors on the 15 test frames
gt_areas, mod_raw_areas, mod_sep_areas, thr_sep_areas = [], [], [], []
pair_gt_a, pair_mod_a, pair_thr_a = [], [], []

for f in test_frames:
    ins = masks_for(f)
    for m in ins:
        gt_areas.append(float(m.sum()))

    # U-Net raw & separated (h=0.5)
    mm = np.load(f"{W}/pred/{f}.npy").astype(np.uint8)
    sm = split_touching(mm, h=0.5)
    mod_raw_areas.extend(areas_from_binary(mm))
    mod_sep_areas.extend(areas_from_binary(sm))
    _, lab_m, st_m, _ = cv2.connectedComponentsWithStats(sm, connectivity=8)

    # Thresholding separated (h=0.5)
   # Thresholding separated (h=0.5)
    lab_t = st_t = None
    gray = load_gray_frame(f)
    if gray is not None:
        tm = split_touching(noise_adaptive_threshold(gray), h=0.5)
        thr_sep_areas.extend(areas_from_binary(tm))
        _, lab_t, st_t, _ = cv2.connectedComponentsWithStats(tm, connectivity=8)

    # Match each hand-annotated bubble to its dominant separated predicted piece
    for m in ins:
        a_gt = float(m.sum())
        vm = lab_m[m]; vm = vm[vm > 0]
        if vm.size > 0:
            pid = int(np.bincount(vm).argmax())
            a_mod = float(st_m[pid, cv2.CC_STAT_AREA])
        else:
            a_mod = np.nan

        if lab_t is not None:
            vt = lab_t[m]; vt = vt[vt > 0]
            a_thr = float(st_t[int(np.bincount(vt).argmax()), cv2.CC_STAT_AREA]) if vt.size > 0 else np.nan
        else:
            a_thr = np.nan

        pair_gt_a.append(a_gt)
        pair_mod_a.append(a_mod)
        pair_thr_a.append(a_thr)

gt_a, mod_raw_a, mod_sep_a = np.array(gt_areas), np.array(mod_raw_areas), np.array(mod_sep_areas)
thr_sep_a = np.array(thr_sep_areas) if thr_sep_areas else None
gt_d, mod_raw_d, mod_sep_d = eq_diam(gt_a), eq_diam(mod_raw_a), eq_diam(mod_sep_a)
thr_sep_d = eq_diam(thr_sep_a) if thr_sep_a is not None else None

def summarize(name, arr_a, arr_d):
    print(f"{name:22s} | n={len(arr_a):4d} | "
          f"Area med={np.median(arr_a):6.1f} (IQR {np.percentile(arr_a,25):.1f}-{np.percentile(arr_a,75):.1f}, 95th={np.percentile(arr_a,95):.1f}) | "
          f"d_eq med={np.median(arr_d):5.2f} (IQR {np.percentile(arr_d,25):.2f}-{np.percentile(arr_d,75):.2f}, 95th={np.percentile(arr_d,95):.2f})")

print("\n=== DISTRIBUTION SUMMARY (15 TEST FRAMES) ===")
summarize("Hand-annotated (SAM)", gt_a, gt_d)
summarize("U-Net (raw mask)", mod_raw_a, mod_raw_d)
summarize("U-Net + Watershed", mod_sep_a, mod_sep_d)
if thr_sep_a is not None:
    summarize("Thresh + Watershed", thr_sep_a, thr_sep_d)
    ks_m_t = ks_2samp(mod_sep_d, thr_sep_d)
    print(f"KS test (U-Net+WS vs Thresh+WS d_eq): D = {ks_m_t.statistic:.3f}, p = {ks_m_t.pvalue:.3g}")

# Per-bubble errors on matched hand-annotated test bubbles
p_gt_a, p_mod_a, p_thr_a = np.array(pair_gt_a), np.array(pair_mod_a), np.array(pair_thr_a)
p_gt_d, p_mod_d, p_thr_d = eq_diam(p_gt_a), eq_diam(p_mod_a), eq_diam(p_thr_a)

def err_report(label, pred_a, pred_d):
    ok = ~np.isnan(pred_a)
    rel_a = (pred_a[ok] - p_gt_a[ok]) / p_gt_a[ok] * 100
    abs_d = np.abs(pred_d[ok] - p_gt_d[ok])
    rel_d = (pred_d[ok] - p_gt_d[ok]) / p_gt_d[ok] * 100
    r2_d = np.corrcoef(p_gt_d[ok], pred_d[ok])[0, 1] ** 2
    print(f"\nPer-bubble error — {label} (matched {ok.sum()}/{len(ok)}):")
    print(f"  Area:  median rel. bias = {np.median(rel_a):+.1f}%, median |rel. err| = {np.median(np.abs(rel_a)):.1f}%")
    print(f"  d_eq:  MAE = {np.mean(abs_d):.2f} px, median |err| = {np.median(abs_d):.2f} px "
          f"(median |rel. err| = {np.median(np.abs(rel_d)):.1f}%), R^2 = {r2_d:.3f}")

err_report("U-Net + Watershed (h=0.5)", p_mod_a, p_mod_d)
if thr_sep_a is not None:
    err_report("Thresholding + Watershed (h=0.5)", p_thr_a, p_thr_d)

# 5. Publication-ready SVG figure (BSD histogram + Per-bubble d_eq parity plot)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={'wspace': 0.28})

bins = np.logspace(np.log10(2.0), np.log10(max(gt_d.max(), mod_sep_d.max()) * 1.05), 26)
ax1.hist(mod_sep_d, bins=bins, density=True, alpha=0.45, color='#1B365D', edgecolor='#1B365D', lw=0.8, label='U-Net + Watershed')
if thr_sep_d is not None:
    ax1.hist(thr_sep_d, bins=bins, density=True, histtype='step', lw=2.0, color='#C84B31', label='Thresholding + Watershed')
ax1.hist(gt_d, bins=bins, density=True, histtype='step', lw=2.0, ls='--', color='#1F7A7A', label='Hand-annotated (SAM)')
ax1.set_xscale('log')
ax1.set_xlabel('Equivalent Diameter $d_{eq}$ (px, log scale)', fontsize=9.8, fontweight='bold')
ax1.set_ylabel('Probability Density', fontsize=9.8, fontweight='bold')
ax1.set_title('(a) Bubble Equivalent-Diameter Distribution', fontsize=10.5, fontweight='bold', color='#1B365D')
ax1.grid(True, linestyle='--', alpha=0.4)
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
ax1.legend(fontsize=8.2, frameon=True, facecolor='white')

ok_m = ~np.isnan(p_mod_d)
ax2.scatter(p_gt_d[ok_m], p_mod_d[ok_m], s=22, alpha=0.72, color='#1B365D', edgecolors='none', label='U-Net + Watershed')
if thr_sep_a is not None:
    ok_t = ~np.isnan(p_thr_d)
    ax2.scatter(p_gt_d[ok_t], p_thr_d[ok_t], s=18, alpha=0.45, marker='^', color='#C84B31', edgecolors='none', label='Thresholding + Watershed')
lim = max(p_gt_d.max(), np.nanmax(p_mod_d)) * 1.08
ax2.plot([0, lim], [0, lim], '--', color='#4A5568', lw=1.2, label='1:1 Reference')
ax2.set_xlim(0, lim); ax2.set_ylim(0, lim)
ax2.set_xlabel('Hand-Annotated $d_{eq}$ (px)', fontsize=9.8, fontweight='bold')
ax2.set_ylabel('Predicted $d_{eq}$ (px)', fontsize=9.8, fontweight='bold')
ax2.set_title('(b) Per-Bubble Size Agreement (Test Polygons)', fontsize=10.5, fontweight='bold', color='#1B365D')
ax2.grid(True, linestyle='--', alpha=0.4)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
ax2.legend(fontsize=8.2, frameon=True, facecolor='white', loc='upper left')

svg_path = f"{OUT_DIR}/fig_sec35_bubble_size_comparison.svg"
fig.savefig(svg_path, format='svg', bbox_inches='tight', facecolor='white')
fig.savefig(f"{OUT_DIR}/fig_sec35_bubble_size_comparison.png", format='png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print("\nSaved SVG to:", svg_path)
