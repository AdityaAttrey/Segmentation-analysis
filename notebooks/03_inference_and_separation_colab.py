# -*- coding: utf-8 -*-
"""step3_use_trained_model_colab(with_split_det).ipynb

# Step 3: Use the trained model (works any time, no retraining)

"""

from google.colab import drive
drive.mount('/content/drive')
!pip -q install segmentation-models-pytorch

import torch
print('torch', torch.__version__, '| GPU available:', torch.cuda.is_available())
# If this errors: Runtime -> Restart session, then run the cells again from the top.

import os, json, random, re, time, shutil
import numpy as np, cv2
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
from skimage.segmentation import watershed
from skimage.morphology import h_maxima
from skimage.measure import label as sk_label

def auto_label(gray, p):
    """Threshold-based bubble finder for dark bubbles on a uniform gray (background-subtracted) frame.
    The threshold is set relative to each frame's own noise level, so grainy frames are handled automatically."""
    g = gray.astype(np.float32)
    # ignore pure-black letterbox rows/columns at the image border
    valid = np.ones(g.shape, bool)
    valid[np.median(g, axis=1) < p['BORDER_LEVEL'], :] = False
    valid[:, np.median(g, axis=0) < p['BORDER_LEVEL']] = False
    valid = ndi.binary_erosion(valid, iterations=p['EDGE_MARGIN'], border_value=1)
    # slowly-varying background (so uneven lighting does not matter)
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, 31), (g.shape[1], g.shape[0]),
                    interpolation=cv2.INTER_LINEAR).astype(np.float32)
    # light denoise, then "how much darker than background is each pixel"
    sm = cv2.GaussianBlur(g, (0, 0), p['DENOISE_SIGMA'])
    sig = bg - sm
    sig[~valid] = 0
    vals = sig[valid]
    noise = max(1.4826 * float(np.median(np.abs(vals - np.median(vals)))), 1e-3)   # robust noise level of THIS frame
    m = apply_hysteresis_threshold(sig, p['K_LOW'] * noise, p['K_HIGH'] * noise)
    # drop specks smaller than MIN_AREA pixels
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= p['MIN_AREA']
    m = ndi.binary_fill_holes(keep[lab])
    return m.astype(np.uint8), noise

def stretch_rgb(gray):
    lo, hi = np.percentile(gray, 1), np.percentile(gray, 99.5)
    g = np.clip((gray.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)

def outline(rgb, mask, color, rainbow=False):
    out = rgb.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if rainbow:   # each bubble gets its own color, so touching bubbles are obviously separate
        pal = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 160, 0), (200, 0, 255), (0, 200, 200)]
        for i, cn in enumerate(cnts): cv2.drawContours(out, [cn], -1, pal[i % len(pal)], 1)
    else:
        cv2.drawContours(out, cnts, -1, color, 1)
    return out

def split_touching(mask, h=1.0):
    """Split bubbles that touch/overlap into separate bubbles (watershed on the distance-to-edge map).
    Each bubble becomes its own blob, separated from its neighbours by a thin 1-pixel gap.
    h = how pronounced a 'neck' must be before a blob is cut in two: LOWER = splits more, HIGHER = splits less."""
    m = mask.astype(bool)
    if not m.any(): return m.astype(np.uint8)
    dist = cv2.GaussianBlur(ndi.distance_transform_edt(m).astype(np.float32), (0, 0), 1.0)
    markers = sk_label(h_maxima(dist, h) & m, connectivity=2)
    # blobs that got no marker (very small ones) must keep one, or they would vanish
    n, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    has = set(np.unique(cc[markers > 0]).tolist())
    nxt = int(markers.max()) + 1
    for k in range(1, n):
        if k not in has:
            ys, xs = np.nonzero(cc == k)
            j = int(np.argmax(dist[ys, xs])); markers[ys[j], xs[j]] = nxt; nxt += 1
    lab = watershed(-dist, markers, mask=m, connectivity=2, watershed_line=True)
    return (lab > 0).astype(np.uint8)

def count_blobs(mask, min_area=1):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= min_area).sum())

def side_by_side(*panels):
    sep = np.full((panels[0].shape[0], 6, 3), 255, np.uint8)
    parts = []
    for i, p in enumerate(panels):
        if i: parts.append(sep)
        parts.append(p)
    return np.hstack(parts)

def object_scores(pr, gt, small_px=30):
    """Bubble-by-bubble scoring: did we find each true bubble, and is each predicted bubble a real one?"""
    ng, lg, sg, _ = cv2.connectedComponentsWithStats((gt > 0).astype(np.uint8), connectivity=8)
    npd, lp, sp, _ = cv2.connectedComponentsWithStats((pr > 0).astype(np.uint8), connectivity=8)
    both = (pr > 0) & (gt > 0)
    hit_g = set(np.unique(lg[both]).tolist()) - {0}
    hit_p = set(np.unique(lp[both]).tolist()) - {0}
    small = [i for i in range(1, ng) if sg[i, cv2.CC_STAT_AREA] < small_px]
    return dict(n_gt=ng - 1, n_gt_hit=len(hit_g), n_pred=npd - 1, n_pred_hit=len(hit_p),
                n_small=len(small), n_small_hit=sum(1 for i in small if i in hit_g))

import torch, pandas as pd
import segmentation_models_pytorch as smp
from IPython.display import display, Image

# ------------------------- CONFIG -------------------------
DRIVE_DIR  = '[put info here]'
V2_DIR     = f'{DRIVE_DIR}/v2'
OUT_DIR    = f'{DRIVE_DIR}/model_output_v2'
FRAMES_DIR = '[put info here'
AVI_PATH   = '[put info here'   # only used to read the total frame count
TOTAL_FRAMES = None        # or type the number of frames yourself if the video path above is wrong
ENCODER, UP = 'resnet34', 2
SMALL_PX, GAP = 30, 5
# Split touching bubbles into separate bubbles (applies to the comparison pictures and to the saved masks / bubbles.csv)
SPLIT_TOUCHING = True
SPLIT_H = 0.5      # LOWER (0.5) = cuts clumps more aggressively, HIGHER (2-3) = only cuts very clear necks
# SAME numbers as Step 1 / Step 2:
P = dict(DENOISE_SIGMA=1.0, K_LOW=3.0, K_HIGH=6.0, MIN_AREA=4, BORDER_LEVEL=10, EDGE_MARGIN=3)
# ----------------------------------------------------------

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
split = json.load(open(f'{OUT_DIR}/split.json'))
def num(n): return int(re.findall(r'\d+', n)[0])

model = smp.Unet(ENCODER, encoder_weights=None, in_channels=3, classes=1).to(dev)
model.load_state_dict(torch.load(f'{OUT_DIR}/best.pt', map_location=dev)); model.eval()

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
def to_input(img_rgb):
    h, w = img_rgb.shape[:2]
    H, W = -(-h // 32) * 32, -(-w // 32) * 32
    pad = np.zeros((H, W, 3), np.uint8); pad[:h, :w] = img_rgb      # bottom/right padding only
    x = (pad.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)

@torch.no_grad()
def predict_prob(img_rgb):
    big = cv2.resize(img_rgb, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC) if UP != 1 else img_rgb
    with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
        lo = model(to_input(big).to(dev))
    p = torch.sigmoid(lo[0, 0].float()).cpu().numpy()[:big.shape[0], :big.shape[1]]
    return cv2.resize(p, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_AREA) if UP != 1 else p

def load_v2(n):
    img = cv2.cvtColor(cv2.imread(f'{V2_DIR}/images/{n}', cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return img, (cv2.imread(f'{V2_DIR}/masks/{n}', cv2.IMREAD_GRAYSCALE) > 0)
print('model loaded; frames in split:', {k: len(v) for k, v in split.items()})

"""## Re-measure the best cut-off and the test scores (with the alignment fix)"""

val_probs = {n: predict_prob(load_v2(n)[0]) for n in split['val']}
best_t, best_v = 0.5, -1
for t in np.arange(0.1, 0.91, 0.05):
    tp = fp = fn = 0
    for n, p in val_probs.items():
        gt = load_v2(n)[1]; pr = p > t
        tp += (pr & gt).sum(); fp += (pr & ~gt).sum(); fn += (~pr & gt).sum()
    iou = tp / (tp + fp + fn + 1e-9)
    if iou > best_v: best_v, best_t = iou, float(t)
THR = round(best_t, 2)
print('Best cut-off on validation frames:', THR, '(val IoU', round(best_v, 4), ')')

tp = fp = fn = tn = 0; obj = dict(n_gt=0, n_gt_hit=0, n_pred=0, n_pred_hit=0, n_small=0, n_small_hit=0)
for n in split['test']:
    img, g = load_v2(n); pr = predict_prob(img) > THR
    tp += (pr & g).sum(); fp += (pr & ~g).sum(); fn += (~pr & g).sum(); tn += (~pr & ~g).sum()
    for k, v in object_scores(pr, g, SMALL_PX).items(): obj[k] += v
e = 1e-9
res = dict(pixel_accuracy=(tp+tn)/(tp+tn+fp+fn+e), pixel_iou=tp/(tp+fp+fn+e), pixel_precision=tp/(tp+fp+e), pixel_recall=tp/(tp+fn+e),
           bubbles_found_pct=100*obj['n_gt_hit']/max(obj['n_gt'], 1),
           predicted_bubbles_real_pct=100*obj['n_pred_hit']/max(obj['n_pred'], 1),
           small_bubbles_found_pct=100*obj['n_small_hit']/max(obj['n_small'], 1), **obj)
res = {k: round(float(v), 4) for k, v in res.items()}
json.dump({'threshold': THR, 'encoder': ENCODER, 'upscale': UP, 'alignment_fixed': True}, open(f'{OUT_DIR}/threshold.json', 'w'))
json.dump(res, open(f'{OUT_DIR}/test_metrics.json', 'w'), indent=1)
for k, v in res.items(): print(f'{k:28s} {v}')

"""## Look at frames the model has never seen: original | plain thresholding | trained model

Touching bubbles are now split into separate bubbles, and **each bubble gets its own outline color**. If a clump is still merged, lower `SPLIT_H` (try 0.5) in the config cell; if single bubbles are being cut in two, raise it (try 2).

"""

N_VIEW = 12
os.makedirs(f'{OUT_DIR}/compare', exist_ok=True)
if TOTAL_FRAMES: total = TOTAL_FRAMES
else:
    cap = cv2.VideoCapture(AVI_PATH); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
assert total > 0, 'Could not get the frame count: set TOTAL_FRAMES (or fix AVI_PATH) in the config cell.'
print('total frames:', total, flush=True)

seen_names = set(split['train'] + split['val'] + split['test'])
held_nums = np.array([num(n) for n in split['val'] + split['test']])
rng = random.Random(11); view = []; tries = 0
while len(view) < N_VIEW and tries < 5000:
    tries += 1
    i = rng.randint(1, total); f = f'frame_{i:04d}.png'
    if f in seen_names or f in view or np.abs(held_nums - i).min() <= GAP: continue
    if os.path.exists(f'{FRAMES_DIR}/{f}'): view.append(f)
view.sort(); print('picked', len(view), 'unseen frames', flush=True)

for k, f in enumerate(view):
    t0 = time.time()
    img = cv2.cvtColor(cv2.imread(f'{FRAMES_DIR}/{f}', cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thr_mask, _ = auto_label(gray, P); mod_mask = predict_prob(img) > THR
    n_before = (count_blobs(thr_mask), count_blobs(mod_mask))
    if SPLIT_TOUCHING: thr_mask, mod_mask = split_touching(thr_mask, SPLIT_H), split_touching(mod_mask, SPLIT_H)
    rgb = stretch_rgb(gray)
    side = side_by_side(rgb, outline(rgb, thr_mask, (255, 0, 0), rainbow=SPLIT_TOUCHING), outline(rgb, mod_mask, (255, 0, 0), rainbow=SPLIT_TOUCHING))
    cv2.imwrite(f'{OUT_DIR}/compare/{f}', cv2.cvtColor(side, cv2.COLOR_RGB2BGR))
    print(f'[{k+1}/{len(view)}] {f} | threshold {n_before[0]} -> {count_blobs(thr_mask)} bubbles | model {n_before[1]} -> {count_blobs(mod_mask)} bubbles (before -> after splitting) | {time.time()-t0:.1f}s', flush=True)
    display(Image(filename=f'{OUT_DIR}/compare/{f}'))

"""## Run on the video (set `RUN = True`)

Saves a mask per frame and `bubbles_<method>.csv` (one row per bubble per frame: position, area, equivalent diameter, all in pixels).
Use `START_FRAME` / `END_FRAME` to process just the part of the video you need (for example one bubble formation + collapse event) so it finishes quickly.
Progress prints every 50 frames; results are saved as it goes, so an interruption doesn't lose everything.
"""

RUN, METHOD = False, 'model'          # METHOD: 'model' or 'threshold'
START_FRAME, END_FRAME = 1, None      # None = to the end of the video
if RUN:
    end = END_FRAME or total
    out_masks = f'{OUT_DIR}/predicted_masks_{METHOD}'; os.makedirs(out_masks, exist_ok=True)
    rows = []; t_start = time.time(); done = 0
    for i in range(START_FRAME, end + 1):
        f = f'frame_{i:04d}.png'
        if not os.path.exists(f'{FRAMES_DIR}/{f}'): continue
        img = cv2.cvtColor(cv2.imread(f'{FRAMES_DIR}/{f}', cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if METHOD == 'model': m = (predict_prob(img) > THR).astype(np.uint8)
        else: m, _ = auto_label(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), P)
        if SPLIT_TOUCHING: m = split_touching(m, SPLIT_H)
        cv2.imwrite(f'{out_masks}/{f}', m)
        n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for j in range(1, n):
            a = int(st[j, cv2.CC_STAT_AREA])
            if a >= P['MIN_AREA']:
                rows.append(dict(frame=i, x_px=round(float(cen[j][0]), 1), y_px=round(float(cen[j][1]), 1),
                                 area_px=a, eq_diameter_px=round(float(2 * np.sqrt(a / np.pi)), 2)))
        done += 1
        if done % 50 == 0:
            print(f'{done} frames done | frame {i} | {(time.time()-t_start)/done:.2f} s/frame', flush=True)
            pd.DataFrame(rows).to_csv(f'{OUT_DIR}/bubbles_{METHOD}.csv', index=False)
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/bubbles_{METHOD}.csv', index=False)
    print('Done ->', out_masks, 'and', f'{OUT_DIR}/bubbles_{METHOD}.csv')
else:
    print('RUN is False: set it to True to process frames.')

import numpy as np, cv2, random
from scipy.stats import spearmanr

# ---- 1. Table 1 with 95% CI (resampling the 15 test frames) ----
rows = []
for n in split['test']:
    img, g = load_v2(n); pr = predict_prob(img) > THR
    o = object_scores(pr, g, SMALL_PX)
    o.update(tp=(pr & g).sum(), fp=(pr & ~g).sum(), fn=(~pr & g).sum()); rows.append(o)
def summ(R):
    s = {k: sum(r[k] for r in R) for k in R[0]}
    return dict(iou=s['tp']/(s['tp']+s['fp']+s['fn']), prec=s['tp']/(s['tp']+s['fp']), rec=s['tp']/(s['tp']+s['fn']),
                found=100*s['n_gt_hit']/s['n_gt'], real=100*s['n_pred_hit']/s['n_pred'], small=100*s['n_small_hit']/s['n_small'])
rng = np.random.default_rng(0)
boots = [summ([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(5000)]
for k in boots[0]:
    v = np.array([b[k] for b in boots]); print(f"{k}: {summ(rows)[k]:.4f}  95% CI [{np.percentile(v,2.5):.4f}, {np.percentile(v,97.5):.4f}]")

# ---- 2. Unseen frames: counts, h sweep, noise vs. dark area, stability ----
held = np.array([num(n) for n in split['val'] + split['test']]); seen = set(split['train'] + split['val'] + split['test'])
rng2 = random.Random(5); unseen = []
while len(unseen) < 50:
    i = rng2.randint(1, total); f = f'frame_{i:04d}.png'
    if f not in seen and f not in unseen and np.abs(held - i).min() > GAP and os.path.exists(f'{FRAMES_DIR}/{f}'): unseen.append(f)
def load_frame(f):
    img = cv2.cvtColor(cv2.imread(f'{FRAMES_DIR}/{f}'), cv2.COLOR_BGR2RGB); return img, cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
H = [0.5, 1.0, 2.0, 3.0]; cm = {h: [] for h in H}; ct = {h: [] for h in H}; raw_m, raw_t, noise, dark = [], [], [], []
for f in unseen:
    img, gray = load_frame(f); mm = (predict_prob(img) > THR).astype(np.uint8); tm, nz = auto_label(gray, P)
    raw_m.append(count_blobs(mm)); raw_t.append(count_blobs(tm)); noise.append(nz); dark.append(mm.mean())
    for h in H: cm[h].append(count_blobs(split_touching(mm, h))); ct[h].append(count_blobs(split_touching(tm, h)))
print('mean objects/frame  model raw', np.mean(raw_m), '| threshold raw', np.mean(raw_t))
for h in H: print(f'h={h}: model {np.mean(cm[h]):.1f} | threshold {np.mean(ct[h]):.1f}')
print('noise estimate vs. model dark-pixel fraction, Spearman:', spearmanr(noise, dark))

cons = [f'frame_{i:04d}.png' for i in range(1000, 1100) if os.path.exists(f'{FRAMES_DIR}/{f"frame_{i:04d}.png"}')]
cnt = {'model': [], 'thr': []}
for f in cons:
    img, gray = load_frame(f)
    cnt['model'].append(count_blobs(split_touching((predict_prob(img) > THR).astype(np.uint8), SPLIT_H)))
    cnt['thr'].append(count_blobs(split_touching(auto_label(gray, P)[0], SPLIT_H)))
for k, v in cnt.items(): v = np.array(v); print(k, 'mean', v.mean(), 'std of frame-to-frame change', np.diff(v).std())

# ---- 3. Fig. 1 frame ----
FIG_FRAME = 'frame_XXXX.png'   # <- put your frame here
img, gray = load_frame(FIG_FRAME); mm = (predict_prob(img) > THR).astype(np.uint8)
print(FIG_FRAME, 'objects before/after splitting:', count_blobs(mm), '->', count_blobs(split_touching(mm, SPLIT_H)))
