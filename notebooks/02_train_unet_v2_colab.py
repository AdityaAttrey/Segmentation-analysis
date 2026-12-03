# -*- coding: utf-8 -*-
"""step2_train_v2_colab.py

# Step 2 of 2: Train the improved model and compare it with plain thresholding

Runtime -> Change runtime type -> **T4 GPU**. Training resumes automatically if Colab disconnects.
"""

from google.colab import drive
drive.mount('/content/drive')
!pip -q install segmentation-models-pytorch albumentations

import os, json, random, re, time, shutil
import numpy as np, cv2
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold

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

def outline(rgb, mask, color):
    out = rgb.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 1)
    return out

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

import torch, torch.nn as nn, pandas as pd
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from IPython.display import display, Image

# ------------------------- CONFIG -------------------------
DRIVE_DIR  = '[put info here]'
V2_DIR     = f'{DRIVE_DIR}/v2'                                  # labels made in Step 1
FRAMES_DIR = '[put info here]'
OUT_DIR    = f'{DRIVE_DIR}/model_output_v2'
OLD_SPLIT  = f'{DRIVE_DIR}/model_output/split.json'             # reuse old train/val/test frame split if present
LOCAL      = '/content/v2_local'
ENCODER, UP, CROP = 'resnet34', 2, 512
BATCH, REPEAT, LR = 8, 4, 4e-4
MAX_EPOCHS, PATIENCE = 120, 20
SEED, SMALL_PX, GAP = 42, 30, 5

# PASTE THE SAME NUMBERS YOU USED IN STEP 1 HERE
P = dict(DENOISE_SIGMA=1.0, K_LOW=2.5, K_HIGH=7.0, MIN_AREA=6, BORDER_LEVEL=10, EDGE_MARGIN=3)
# ----------------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '(switch runtime to T4 GPU!)')
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

for sub in ['images', 'masks']:
    if not os.path.isdir(f'{LOCAL}/{sub}'):
        shutil.copytree(f'{V2_DIR}/{sub}', f'{LOCAL}/{sub}')
names = sorted(n for n in os.listdir(f'{LOCAL}/images') if n.endswith('.png'))
def num(n): return int(re.findall(r'\d+', n)[0])

# Split: test/val frames stay the same ones as before (never trained on).
# Extra auto-labeled frames go to training only, and any frame within GAP frames of a val/test frame is dropped (they look nearly identical).
if os.path.exists(OLD_SPLIT):
    old = json.load(open(OLD_SPLIT))
    held = old['val'] + old['test']
    held_nums = np.array([num(n) for n in held])
    known = set(old['train'] + held)
    extra = [n for n in names if n not in known and np.abs(held_nums - num(n)).min() > GAP]
    split = {'train': [n for n in old['train'] if n in names] + extra, 'val': old['val'], 'test': old['test']}
else:
    shuf = names.copy(); random.Random(SEED).shuffle(shuf)
    a, b = round(.7 * len(shuf)), round(.85 * len(shuf))
    split = {'train': shuf[:a], 'val': shuf[a:b], 'test': shuf[b:]}
json.dump(split, open(f'{OUT_DIR}/split.json', 'w'), indent=1)
print({k: len(v) for k, v in split.items()})

def load_native(n):
    img = cv2.cvtColor(cv2.imread(f'{LOCAL}/images/{n}', cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    msk = (cv2.imread(f'{LOCAL}/masks/{n}', cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
    return img, msk
def upscale(img, msk=None):
    img = cv2.resize(img, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC) if UP != 1 else img
    if msk is None: return img
    return img, (cv2.resize(msk, None, fx=UP, fy=UP, interpolation=cv2.INTER_NEAREST) if UP != 1 else msk)

train_tfm = A.Compose([
    A.PadIfNeeded(CROP, CROP), A.RandomCrop(CROP, CROP),
    A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.2),
    A.RandomBrightnessContrast(0.25, 0.25, p=0.5),
    A.GaussNoise(p=0.5),                       # practise on grainy images
    A.GaussianBlur(blur_limit=(3, 3), p=0.2),  # and slightly soft ones
    A.Normalize(), ToTensorV2()])
eval_tfm = A.Compose([
    A.PadIfNeeded(min_height=None, min_width=None, pad_height_divisor=32, pad_width_divisor=32),
    A.Normalize(), ToTensorV2()])

class CavDS(Dataset):
    def __init__(self, files, tfm, repeat=1): self.files, self.tfm, self.repeat = files, tfm, repeat
    def __len__(self): return len(self.files) * self.repeat
    def __getitem__(self, i):
        img, msk = upscale(*load_native(self.files[i % len(self.files)]))
        out = self.tfm(image=img, mask=msk.astype(np.float32))
        return out['image'], out['mask'].unsqueeze(0)

train_dl = DataLoader(CavDS(split['train'], train_tfm, REPEAT), batch_size=BATCH, shuffle=True, num_workers=2, drop_last=True)
val_dl   = DataLoader(CavDS(split['val'], eval_tfm), batch_size=1, shuffle=False, num_workers=2)

model = smp.Unet(ENCODER, encoder_weights='imagenet', in_channels=3, classes=1).to(dev)
bce  = smp.losses.SoftBCEWithLogitsLoss(pos_weight=torch.tensor([3.0], device=dev))      # a missed bubble pixel costs 3x
tver = smp.losses.TverskyLoss('binary', from_logits=True, alpha=0.3, beta=0.7)           # missing bubbles hurts more than over-marking
def loss_fn(lo, y): return bce(lo, y) + tver(lo, y)

@torch.no_grad()
def evaluate(model, loader):
    model.eval(); tp = fp = fn = tn = 0; ls = 0.0; n = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')): lo = model(x)
        lo = lo.float(); ls += loss_fn(lo, y).item() * x.size(0); n += x.size(0)
        p = lo > 0; t = y > 0.5
        tp += (p & t).sum().item(); fp += (p & ~t).sum().item(); fn += (~p & t).sum().item(); tn += (~p & ~t).sum().item()
    e = 1e-9
    return dict(loss=ls/n, acc=(tp+tn)/(tp+tn+fp+fn+e), iou=tp/(tp+fp+fn+e), prec=tp/(tp+fp+e), rec=tp/(tp+fn+e))

"""## Train (about the same speed as before; resumes automatically)"""

opt = torch.optim.Adam(model.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=8)
scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda'))
last_ckpt, best_ckpt = f'{OUT_DIR}/last.pt', f'{OUT_DIR}/best.pt'
start_ep, best_iou, bad, hist = 0, 0.0, 0, []
if os.path.exists(last_ckpt):
    ck = torch.load(last_ckpt, map_location=dev)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    start_ep, best_iou, bad, hist = ck['epoch'] + 1, ck['best_iou'], ck['bad'], ck['hist']
    print(f'Resumed from epoch {start_ep}, best val IoU {best_iou:.4f}')

for ep in range(start_ep, MAX_EPOCHS):
    t0 = time.time(); model.train(); run = 0.0
    for x, y in train_dl:
        x, y = x.to(dev), y.to(dev); opt.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')): lo = model(x)
        loss = loss_fn(lo.float(), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += loss.item()
    v = evaluate(model, val_dl); sched.step(v['iou'])
    hist.append(dict(epoch=ep, train_loss=run/len(train_dl), **{f'val_{k}': x for k, x in v.items()}))
    if v['iou'] > best_iou: best_iou, bad = v['iou'], 0; torch.save(model.state_dict(), best_ckpt)
    else: bad += 1
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    epoch=ep, best_iou=best_iou, bad=bad, hist=hist), last_ckpt)
    print(f"ep {ep:3d} | train {run/len(train_dl):.4f} | val IoU {v['iou']:.4f} prec {v['prec']:.3f} rec {v['rec']:.3f} | best {best_iou:.4f} | {time.time()-t0:.0f}s")
    if bad >= PATIENCE: print('Early stopping (no improvement for a while).'); break
json.dump(hist, open(f'{OUT_DIR}/history.json', 'w'), indent=1)

"""## Pick the best cut-off, then score on the held-out test frames"""

model.load_state_dict(torch.load(best_ckpt, map_location=dev)); model.eval()

@torch.no_grad()
def predict_prob(img_rgb):
    """Enlarge, predict, shrink back: returns a probability map at the ORIGINAL frame size."""
    big = upscale(img_rgb)
    x = eval_tfm(image=big)['image'].unsqueeze(0).to(dev)
    with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')): lo = model(x)
    p = torch.sigmoid(lo[0, 0].float()).cpu().numpy()[:big.shape[0], :big.shape[1]]
    return cv2.resize(p, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_AREA) if UP != 1 else p

val_probs = {n: predict_prob(load_native(n)[0]) for n in split['val']}
best_t, best_v = 0.5, -1
for t in np.arange(0.1, 0.91, 0.05):
    tp = fp = fn = 0
    for n, p in val_probs.items():
        gt = load_native(n)[1] > 0; pr = p > t
        tp += (pr & gt).sum(); fp += (pr & ~gt).sum(); fn += (~pr & gt).sum()
    iou = tp / (tp + fp + fn + 1e-9)
    if iou > best_v: best_v, best_t = iou, float(t)
THR = round(best_t, 2)
json.dump({'threshold': THR, 'encoder': ENCODER, 'upscale': UP}, open(f'{OUT_DIR}/threshold.json', 'w'))
print('Best cut-off on validation frames:', THR, '(val IoU', round(best_v, 4), ')')

tp = fp = fn = tn = 0; obj = dict(n_gt=0, n_gt_hit=0, n_pred=0, n_pred_hit=0, n_small=0, n_small_hit=0)
for n in split['test']:
    img, gt = load_native(n); pr = predict_prob(img) > THR; g = gt > 0
    tp += (pr & g).sum(); fp += (pr & ~g).sum(); fn += (~pr & g).sum(); tn += (~pr & ~g).sum()
    for k, v in object_scores(pr, g, SMALL_PX).items(): obj[k] += v
e = 1e-9
res = dict(pixel_accuracy=(tp+tn)/(tp+tn+fp+fn+e), pixel_iou=tp/(tp+fp+fn+e), pixel_precision=tp/(tp+fp+e), pixel_recall=tp/(tp+fn+e),
           bubbles_found_pct=100*obj['n_gt_hit']/max(obj['n_gt'], 1),
           predicted_bubbles_real_pct=100*obj['n_pred_hit']/max(obj['n_pred'], 1),
           small_bubbles_found_pct=100*obj['n_small_hit']/max(obj['n_small'], 1), **obj)
res = {k: round(float(v), 4) for k, v in res.items()}
json.dump(res, open(f'{OUT_DIR}/test_metrics.json', 'w'), indent=1)
for k, v in res.items(): print(f'{k:28s} {v}')
print(f"\n'small' = bubbles under {SMALL_PX} pixels. NOTE: the answer key here is the threshold+hand labels from Step 1, "
      "so these scores say how well the model agrees with it; the visual comparison below is the real test.")

"""## The real test: frames the model has never seen

Each image: **left = original, middle = plain thresholding (red), right = trained model (red)**.
"""

N_VIEW = 12
os.makedirs(f'{OUT_DIR}/compare', exist_ok=True)
all_frames = sorted(f for f in os.listdir(FRAMES_DIR) if f.endswith('.png'))
unseen = [f for f in all_frames if f not in set(names) and np.abs(np.array([num(n) for n in split['val'] + split['test']]) - num(f)).min() > GAP]
view = sorted(random.Random(11).sample(unseen, min(N_VIEW, len(unseen))))
for f in view:
    img = cv2.cvtColor(cv2.imread(f'{FRAMES_DIR}/{f}', cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thr_mask, _ = auto_label(gray, P); mod_mask = predict_prob(img) > THR
    rgb = stretch_rgb(gray)
    side = side_by_side(rgb, outline(rgb, thr_mask, (255, 0, 0)), outline(rgb, mod_mask, (255, 0, 0)))
    cv2.imwrite(f'{OUT_DIR}/compare/{f}', cv2.cvtColor(side, cv2.COLOR_RGB2BGR))
    print(f'{f} | threshold found {count_blobs(thr_mask)} bubbles | model found {count_blobs(mod_mask)} bubbles')
    display(Image(filename=f'{OUT_DIR}/compare/{f}'))
print('Saved to', f'{OUT_DIR}/compare')

"""## Run the chosen method on the WHOLE video (set `RUN_ALL = True`)

Saves a mask per frame plus `bubbles.csv`: one row per bubble per frame (position, area in pixels, equivalent diameter in pixels).
That table is what you use for the physics (size distributions, counts over time, collapse tracking). Convert pixels to mm using your camera calibration.
Set `METHOD` to `'model'` or `'threshold'`.
"""

RUN_ALL, METHOD = False, 'model'
if RUN_ALL:
    out_masks = f'{OUT_DIR}/predicted_masks_{METHOD}'; os.makedirs(out_masks, exist_ok=True)
    rows = []
    for i, f in enumerate(all_frames):
        img = cv2.cvtColor(cv2.imread(f'{FRAMES_DIR}/{f}', cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if METHOD == 'model': m = (predict_prob(img) > THR).astype(np.uint8)
        else: m, _ = auto_label(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), P)
        cv2.imwrite(f'{out_masks}/{f}', m)
        n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for j in range(1, n):
            a = int(st[j, cv2.CC_STAT_AREA])
            if a >= P['MIN_AREA']:
                rows.append(dict(frame=num(f), x_px=round(float(cen[j][0]), 1), y_px=round(float(cen[j][1]), 1),
                                 area_px=a, eq_diameter_px=round(float(2 * np.sqrt(a / np.pi)), 2)))
        if i % 200 == 0: print(i, '/', len(all_frames))
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/bubbles_{METHOD}.csv', index=False)
    print('Done ->', out_masks, 'and bubbles csv')
else:
    print('RUN_ALL is False: set it to True to process every frame.')
