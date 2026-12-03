# -*- coding: utf-8 -*-

# Run this cell first. It only mounts Drive and installs the model library.
from google.colab import drive
drive.mount('/content/drive')
!pip -q install segmentation-models-pytorch

"""## 2. Settings and helper functions"""

# ================= CONFIG + HELPERS (nothing here touches your existing files; results go to a NEW folder) =================
import os, json, random, re, time, shutil, collections
import numpy as np, cv2, pandas as pd
from scipy import ndimage as ndi
from scipy.stats import spearmanr
from skimage.filters import apply_hysteresis_threshold
from skimage.segmentation import watershed
from skimage.morphology import h_maxima
from skimage.measure import label as sk_label

DRIVE_DIR  = '[put info here]cavitation_dataset'
V2_DIR     = '[put info here]v2'
OUT_DIR    = f'[put info here]/model_output_v2'                  # read-only: best.pt, split.json, threshold.json
FRAMES_DIR = '[put info here]cavitation_frames'
COCO_PATH  = '[put info here]/annotations_coco.json'            # <-- set this to wherever annotations_coco.json is
RESULT_DIR = '[put info here]/paper_results'                       # NEW folder for everything this notebook writes
TOTAL_FRAMES = 7000
ENCODER, UP = 'resnet34', 2
SPLIT_H, SMALL_PX, GAP = 0.5, 30, 5
P = dict(DENOISE_SIGMA=1.0, K_LOW=3.0, K_HIGH=6.0, MIN_AREA=4, BORDER_LEVEL=10, EDGE_MARGIN=3)
N_UNSEEN, N_CONSEC, STAB_START = 30, 60, 1000                # raise N_UNSEEN for tighter numbers (slower)
H_LIST = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]

os.makedirs(RESULT_DIR, exist_ok=True)
RES = {}
def save():
    json.dump(RES, open(f'{RESULT_DIR}/results.json', 'w'), indent=1, default=float)
    print('(saved to', f'{RESULT_DIR}/results.json)')

def num(n): return int(re.findall(r'\d+', n)[0])

def auto_label(gray, p):
    g = gray.astype(np.float32)
    valid = np.ones(g.shape, bool)
    valid[np.median(g, axis=1) < p['BORDER_LEVEL'], :] = False
    valid[:, np.median(g, axis=0) < p['BORDER_LEVEL']] = False
    valid = ndi.binary_erosion(valid, iterations=p['EDGE_MARGIN'], border_value=1)
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, 31), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    sm = cv2.GaussianBlur(g, (0, 0), p['DENOISE_SIGMA'])
    sig = bg - sm; sig[~valid] = 0
    vals = sig[valid]
    noise = max(1.4826 * float(np.median(np.abs(vals - np.median(vals)))), 1e-3)
    m = apply_hysteresis_threshold(sig, p['K_LOW'] * noise, p['K_HIGH'] * noise)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= p['MIN_AREA']
    return ndi.binary_fill_holes(keep[lab]).astype(np.uint8), noise

def split_touching(mask, h=1.0):
    m = mask.astype(bool)
    if not m.any(): return m.astype(np.uint8)
    dist = cv2.GaussianBlur(ndi.distance_transform_edt(m).astype(np.float32), (0, 0), 1.0)
    markers = sk_label(h_maxima(dist, h) & m, connectivity=2)
    n, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    has = set(np.unique(cc[markers > 0]).tolist()); nxt = int(markers.max()) + 1
    for k in range(1, n):
        if k not in has:
            ys, xs = np.nonzero(cc == k); j = int(np.argmax(dist[ys, xs])); markers[ys[j], xs[j]] = nxt; nxt += 1
    lab = watershed(-dist, markers, mask=m, connectivity=2)          # NB: watershed_line=True can run away on some masks
    lab[ndi.maximum_filter(lab, size=3) > lab] = 0                    # so the 1-px dividing lines are drawn here instead
    return (lab > 0).astype(np.uint8)

def count_blobs(mask, min_area=1):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= min_area).sum())

def object_scores(pr, gt, small_px=30):
    ng, lg, sg, _ = cv2.connectedComponentsWithStats((gt > 0).astype(np.uint8), connectivity=8)
    npd, lp, sp, _ = cv2.connectedComponentsWithStats((pr > 0).astype(np.uint8), connectivity=8)
    both = (pr > 0) & (gt > 0)
    hit_g = set(np.unique(lg[both]).tolist()) - {0}; hit_p = set(np.unique(lp[both]).tolist()) - {0}
    small = [i for i in range(1, ng) if sg[i, cv2.CC_STAT_AREA] < small_px]
    return dict(n_gt=ng - 1, n_gt_hit=len(hit_g), n_pred=npd - 1, n_pred_hit=len(hit_p),
                n_small=len(small), n_small_hit=sum(1 for i in small if i in hit_g))

CACHE = '/content/frames_cache'; os.makedirs(CACHE, exist_ok=True)
def load_frame(f):
    """Reads a frame from Drive once, then from fast local disk."""
    p = f'{CACHE}/{f}'
    if not os.path.exists(p): shutil.copy(f'{FRAMES_DIR}/{f}', p)
    img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    return img, cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

def load_v2(n):
    img = cv2.cvtColor(cv2.imread(f'{V2_DIR}/images/{n}'), cv2.COLOR_BGR2RGB)
    return img, cv2.imread(f'{V2_DIR}/masks/{n}', cv2.IMREAD_GRAYSCALE) > 0

split = json.load(open(f'{OUT_DIR}/split.json'))
THR = json.load(open(f'{OUT_DIR}/threshold.json'))['threshold']
SEEN = set(split['train'] + split['val'] + split['test'])
HELD = np.array([num(n) for n in split['val'] + split['test']])
print({k: len(v) for k, v in split.items()}, '| cut-off', THR)

"""## 3. Load the trained model and sanity-check it"""

# ================= LOAD THE TRAINED MODEL + SANITY CHECK =================
import torch
import segmentation_models_pytorch as smp
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', dev)
model = smp.Unet(ENCODER, encoder_weights=None, in_channels=3, classes=1).to(dev)
model.load_state_dict(torch.load(f'{OUT_DIR}/best.pt', map_location=dev)); model.eval()
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

@torch.no_grad()
def predict_prob(img_rgb):
    """Enlarge 2x, predict (padding bottom/right only), shrink back: probability map at the original frame size."""
    big = cv2.resize(img_rgb, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    H, W = big.shape[:2]; ph, pw = (-H) % 32, (-W) % 32
    if ph or pw: big = cv2.copyMakeBorder(big, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    x = torch.from_numpy(((big.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]).to(dev)
    with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')): lo = model(x)
    p = torch.sigmoid(lo[0, 0].float()).cpu().numpy()[:H, :W]
    return cv2.resize(p, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_AREA)

# Sanity check: this standalone notebook must reproduce your published test scores (IoU 0.946, found 97.75%).
tp = fp = fn = 0; found = ng = 0
for n in split['test']:
    img, g = load_v2(n); pr = predict_prob(img) > THR
    tp += (pr & g).sum(); fp += (pr & ~g).sum(); fn += (~pr & g).sum()
    o = object_scores(pr, g, SMALL_PX); found += o['n_gt_hit']; ng += o['n_gt']
iou = tp / (tp + fp + fn); print(f'test pixel IoU {iou:.4f} (expected 0.9460) | bubbles found {100*found/ng:.2f}% (expected 97.75%)')
assert abs(iou - 0.946) < 0.003, 'Does not match the earlier results: STOP and tell Claude before using any numbers below.'

"""## 4. Fig. 1 frame (objects before/after splitting)"""

# ================= FIG. 1 FRAME: objects before/after splitting, and the lower-left cluster =================
FIG_FRAME = 'frame_0488.png'
img, gray = load_frame(FIG_FRAME)
mm = (predict_prob(img) > THR).astype(np.uint8); sm = split_touching(mm, SPLIT_H)
tm, _ = auto_label(gray, P); ts = split_touching(tm, SPLIT_H)
print(f'{FIG_FRAME}: model {count_blobs(mm)} -> {count_blobs(sm)} | thresholding {count_blobs(tm)} -> {count_blobs(ts)}  (h = {SPLIT_H})')
BOX = (360, 480, 175, 245)    # x0, x1, y0, y1 around the lower-left cluster in the 1280x320 frame; adjust if needed
def comps(m, box=BOX):
    n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8); x0, x1, y0, y1 = box
    return [(int(st[j, 4]), tuple(map(int, cen[j]))) for j in range(1, n) if x0 <= cen[j][0] <= x1 and y0 <= cen[j][1] <= y1]
print('cluster region, before splitting (area px, centre):', comps(mm))
print('cluster region, after splitting :', comps(sm))
RES['fig1'] = dict(frame=FIG_FRAME, h=SPLIT_H, model_before=count_blobs(mm), model_after=count_blobs(sm),
                   thr_before=count_blobs(tm), thr_after=count_blobs(ts), cluster_before=len(comps(mm)), cluster_after=len(comps(sm)))
save()

"""## 5. Table 2: splitting accuracy against your hand-annotated polygons (val + test frames)"""

# ================= TABLE 2, crash-proof version (replaces cell 5) =================
# The scoring runs in a separate, memory-limited process: if something misbehaves, THIS notebook survives and prints why.
import subprocess, sys, resource, gc
H5 = [0.5, 1.0, 2.0, 3.0]
WORK = f'{RESULT_DIR}/split_work'; os.makedirs(f'{WORK}/pred', exist_ok=True)
FRAMES = split['val'] + split['test']

# --- 1) cheap check of the COCO file (plain Python, no image arrays) ---
C = json.load(open(COCO_PATH))
id2f = {i['id']: i['file_name'] for i in C['images']}
print('image sizes in COCO file (height, width):', dict(collections.Counter((i['height'], i['width']) for i in C['images'])))
polys, HW, bad, xs_all, ys_all = {}, {}, 0, [], []
dims = {i['id']: (i['height'], i['width']) for i in C['images']}
for a in C['annotations']:
    f = id2f[a['image_id']]
    if f not in FRAMES: continue
    polys.setdefault(f, []).append(a['segmentation']); HW[f] = dims[a['image_id']]
    for poly in a['segmentation']:
        bad += int(len(poly) % 2 == 1 or len(poly) < 6); xs_all += poly[0::2]; ys_all += poly[1::2]
print(f'val+test: {sum(len(v) for v in polys.values())} bubbles in {len(polys)} frames, most in one frame: {max(len(v) for v in polys.values())}')
print(f'polygon x range [{min(xs_all):.0f}, {max(xs_all):.0f}], y range [{min(ys_all):.0f}, {max(ys_all):.0f}], malformed polygons: {bad}')
json.dump(dict(polys=polys, hw=HW), open(f'{WORK}/polys.json', 'w')); del C, polys; gc.collect()

# --- 2) predict the 30 frames once and save the masks (small bool files) ---
for k, f in enumerate(FRAMES):
    p = f'{WORK}/pred/{f}.npy'
    if not os.path.exists(p):
        img, _ = load_v2(f); np.save(p, predict_prob(img) > THR); del img
print('predicted masks saved for', len(FRAMES), 'frames')

# --- 3) the scoring script (runs in its own process, no GPU, no model) ---
SCRIPT = r'''
import json, sys, collections, gc, faulthandler, numpy as np, cv2
faulthandler.enable()
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.morphology import h_maxima
from skimage.measure import label as sk_label
cfg = json.load(open(sys.argv[1])); W = cfg['work']; H5 = cfg['H5']
P = json.load(open(W + '/polys.json')); polys, HW = P['polys'], P['hw']

def split_touching(mask, h=1.0):
    m = mask.astype(bool)
    if not m.any(): return m.astype(np.uint8)
    dist = cv2.GaussianBlur(ndi.distance_transform_edt(m).astype(np.float32), (0, 0), 1.0)
    markers = sk_label(h_maxima(dist, h) & m, connectivity=2)
    n, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    has = set(np.unique(cc[markers > 0]).tolist()); nxt = int(markers.max()) + 1
    for k in range(1, n):
        if k not in has:
            ys, xs = np.nonzero(cc == k); j = int(np.argmax(dist[ys, xs])); markers[ys[j], xs[j]] = nxt; nxt += 1
    lab = watershed(-dist, markers, mask=m, connectivity=2)          # NB: watershed_line=True can run away on some masks
    lab[ndi.maximum_filter(lab, size=3) > lab] = 0                    # so the 1-px dividing lines are drawn here instead
    return (lab > 0).astype(np.uint8)

def count_blobs(mask):
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8); return int(n - 1)

def masks_for(f):
    out = []
    for seg in polys[f]:
        m = np.zeros(HW[f], np.uint8)
        for poly in seg: cv2.fillPoly(m, [np.round(np.array(poly).reshape(-1, 2)).astype(np.int32)], 1)
        out.append(m.view(bool))
    return out

def piece_of(ins, lab):
    v = lab[ins]; v = v[v > 0]
    return None if v.size < 0.5 * ins.sum() else int(np.bincount(v).argmax())

def eval_frame(f, R):
    print(f, 'masks', flush=True); ins = masks_for(f); mm = np.load(W + '/pred/' + f + '.npy').astype(np.uint8)
    _, lab0 = cv2.connectedComponents(mm, connectivity=8); blob = [piece_of(i, lab0) for i in ins]
    for h in H5:
        print(f, 'h =', h, flush=True)
        sm = split_touching(mm, h); _, lab1 = cv2.connectedComponents(sm, connectivity=8)
        r = R[h]; r['objs'].append(count_blobs(sm)); piece = [piece_of(i, lab1) for i in ins]
        for k, i in enumerate(ins):
            if blob[k] is None: continue
            r['n'] += 1
            ov = np.bincount(lab1[i & (lab1 > 0)], minlength=int(lab1.max()) + 1)[1:]
            r['frag'] += int((ov >= 0.2 * i.sum()).sum() >= 2)
        for a_ in range(len(piece)):
            for b_ in range(a_ + 1, len(piece)):
                if blob[a_] is not None and blob[a_] == blob[b_]:
                    r['pairs'] += 1; r['sep'] += int(piece[a_] is not None and piece[b_] is not None and piece[a_] != piece[b_])
    del ins; gc.collect()

out = {}
for name in ['val', 'test']:
    R = {h: dict(n=0, frag=0, pairs=0, sep=0, objs=[]) for h in H5}
    for f in cfg[name]: eval_frame(f, R)
    out[name] = {str(h): dict(objects_per_frame=float(np.mean(r['objs'])), n_bubbles=r['n'], n_wrongly_cut=r['frag'],
                              n_pairs=r['pairs'], n_pairs_separated=r['sep']) for h, r in R.items()}
json.dump(out, open(W + '/split_eval.json', 'w'))
print('SCRIPT FINISHED OK', flush=True)
'''
open(f'{WORK}/run_eval.py', 'w').write(SCRIPT)
json.dump(dict(work=WORK, H5=H5, val=split['val'], test=split['test']), open(f'{WORK}/cfg.json', 'w'))
if os.path.exists(f'{WORK}/split_eval.json'): os.remove(f'{WORK}/split_eval.json')

def _limit(): resource.setrlimit(resource.RLIMIT_AS, (6 * 1024**3, 6 * 1024**3))      # this process may use at most ~6 GB
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
r = subprocess.run([sys.executable, f'{WORK}/run_eval.py', f'{WORK}/cfg.json'], preexec_fn=_limit, env=env, capture_output=True, text=True, timeout=1800)
print(r.stdout[-1500:]); print(r.stderr[-3000:]); print('exit code:', r.returncode)

# --- 4) read the results ---
if r.returncode == 0 and os.path.exists(f'{WORK}/split_eval.json'):
    E = json.load(open(f'{WORK}/split_eval.json')); RES['split_eval'] = {}
    for name in ['val', 'test']:
        print(f'--- {name} ---'); RES['split_eval'][name] = {}
        for h, d in E[name].items():
            cut = 100 * d['n_wrongly_cut'] / max(d['n_bubbles'], 1); merged = 100 * (d['n_pairs'] - d['n_pairs_separated']) / max(d['n_pairs'], 1)
            print(f"h={h}: objects/frame {d['objects_per_frame']:.1f} | single bubbles wrongly cut {cut:.1f}% (of {d['n_bubbles']}) | touching pairs left merged {merged:.1f}% (of {d['n_pairs']})")
            RES['split_eval'][name][h] = dict(**d, wrongly_cut_pct=cut, left_merged_pct=merged)
    save()
else:
    print('The scoring process failed: paste the output above (especially the last lines before the error) to Claude.')

"""## 6. Sec. 3.3: model vs thresholding on unseen frames (+ noise-estimate check)"""

# ================= SEC. 3.3: model vs plain thresholding on frames neither has seen =================
rng = random.Random(5); unseen = []
while len(unseen) < N_UNSEEN:
    i = rng.randint(1, TOTAL_FRAMES); f = f'frame_{i:04d}.png'
    if f in SEEN or f in unseen or np.abs(HELD - i).min() <= GAP or not os.path.exists(f'{FRAMES_DIR}/{f}'): continue
    unseen.append(f)
rows = []
for k, f in enumerate(unseen):
    img, gray = load_frame(f); mm = (predict_prob(img) > THR).astype(np.uint8); tm, noise = auto_label(gray, P)
    row = dict(frame=f, model_raw=count_blobs(mm), thr_raw=count_blobs(tm), thr_noise=noise, model_dark_frac=float(mm.mean()))
    for h in H_LIST: row[f'model_h{h}'] = count_blobs(split_touching(mm, h)); row[f'thr_h{h}'] = count_blobs(split_touching(tm, h))
    rows.append(row)
    if (k + 1) % 5 == 0: print(f'{k+1}/{len(unseen)} frames done', flush=True)
df = pd.DataFrame(rows); df.to_csv(f'{RESULT_DIR}/unseen_counts.csv', index=False)

print(f'\nMean objects per frame over {len(df)} unseen frames:')
print(f"  before splitting: model {df.model_raw.mean():.1f} | thresholding {df.thr_raw.mean():.1f}")
for h in H_LIST: print(f"  h={h}: model {df[f'model_h{h}'].mean():.1f} | thresholding {df[f'thr_h{h}'].mean():.1f}")
d = (df.thr_raw - df.model_raw).values; bs = [np.mean(np.random.default_rng(s).choice(d, len(d))) for s in range(5000)]
print(f'thresholding minus model, objects/frame: {d.mean():.1f}  95% CI [{np.percentile(bs,2.5):.1f}, {np.percentile(bs,97.5):.1f}]  (more in thresholding in {(d>0).sum()}/{len(d)} frames)')
rho = spearmanr(df.thr_noise, df.model_dark_frac)
print(f'noise estimate vs. dark-pixel fraction: Spearman rho = {rho.statistic:.2f}, p = {rho.pvalue:.3g}')
RES['unseen'] = dict(n=len(df), model_raw=df.model_raw.mean(), thr_raw=df.thr_raw.mean(), diff_mean=d.mean(),
                     diff_ci=[np.percentile(bs, 2.5), np.percentile(bs, 97.5)], frames_thr_more=int((d > 0).sum()),
                     noise_vs_dark_rho=rho.statistic, noise_vs_dark_p=rho.pvalue,
                     by_h={str(h): dict(model=df[f'model_h{h}'].mean(), thr=df[f'thr_h{h}'].mean()) for h in H_LIST})
save()

"""## 7. Frame-to-frame stability of the count"""

# ================= FRAME-TO-FRAME STABILITY of the bubble count (consecutive unseen frames) =================
avail = set(os.listdir(FRAMES_DIR))     # ONE directory listing instead of thousands of slow Drive lookups
def ok(i):
    f = f'frame_{i:04d}.png'
    return f in avail and f not in SEEN and np.abs(HELD - i).min() > GAP
s = STAB_START
while not all(ok(i) for i in range(s, s + N_CONSEC)): s += 1
fr = [f'frame_{i:04d}.png' for i in range(s, s + N_CONSEC)]
print('consecutive window:', fr[0], 'to', fr[-1])
cm, ct = [], []
for k, f in enumerate(fr):
    img, gray = load_frame(f)
    cm.append(count_blobs(split_touching((predict_prob(img) > THR).astype(np.uint8), SPLIT_H)))
    ct.append(count_blobs(split_touching(auto_label(gray, P)[0], SPLIT_H)))
    if (k + 1) % 20 == 0: print(f'{k+1}/{len(fr)}', flush=True)
cm, ct = np.array(cm), np.array(ct)
for name, v in [('model', cm), ('thresholding', ct)]:
    print(f'{name}: mean count {v.mean():.1f} | std of frame-to-frame change {np.diff(v).std(ddof=1):.2f} | relative {100*np.diff(v).std(ddof=1)/v.mean():.1f}%')
pd.DataFrame(dict(frame=fr, model=cm, thresholding=ct)).to_csv(f'{RESULT_DIR}/stability_counts.csv', index=False)
RES['stability'] = dict(window=[fr[0], fr[-1]], model_mean=cm.mean(), model_step_std=np.diff(cm).std(ddof=1),
                        thr_mean=ct.mean(), thr_step_std=np.diff(ct).std(ddof=1))
save()
print('\nDone. Paste everything printed in cells 4-7 back to Claude.')
