# -*- coding: utf-8 -*-
"""step1_auto_label_colab.ipynb

# Step 1: Find ALL bubbles automatically (including the tiny ones)

**What this does for you** Your frames are dark bubbles on a uniform gray background. A computer can find
dark spots like that directly: it measures how much darker than the background each pixel is, and marks anything
that is clearly darker than the frame's own grain. Because "clearly darker than the grain" is measured **per frame**,
grainy frames are handled automatically.

CPU is fine, no GPU needed.
"""

from google.colab import drive
drive.mount('/content/drive')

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


# ------------------------- CONFIG -------------------------
FRAMES_DIR  = '/content/drive/MyDrive/cavitation_frames'     # ALL extracted frames
DATASET_DIR = '/content/drive/MyDrive/cavitation_dataset'    # your 100 hand-annotated frames
V2_DIR      = f'{DATASET_DIR}/v2'                            # new, improved labels go here
N_EXTRA     = 100          # extra unseen frames to auto-label (more variety = better model)
SEED        = 7
USE_HAND_UNION = True      # keep your hand-clicked big bubbles AND add the auto-found ones

# THE KNOBS (see the guide in the next cell)
P = dict(
    DENOISE_SIGMA = 1.0,   # smoothing before measuring darkness (more = less grain, but tiny bubbles blur away)
    K_LOW         = 2.5,   # how dark (in "grain units") a pixel must be to belong to a bubble that is already confirmed
    K_HIGH        = 7.0,   # how dark a bubble core must be to be confirmed at all
    MIN_AREA      = 6,     # ignore specks smaller than this many pixels
    BORDER_LEVEL  = 10,    # rows/columns darker than this are treated as the black frame border
    EDGE_MARGIN   = 3,     # pixels to ignore next to that border
)

"""## Tune by looking (this is the only manual part)

Run the next cell. For 6 of your hand-annotated frames you will see **left: your hand labels (green)** and **right: the automatic result (red)**.

| If you see... | Change |
|---|---|
| Red outlines on grain / noise specks | raise `K_HIGH` (try 7-8) and/or `MIN_AREA` (try 6-8) |
| Small real bubbles still missed | lower `K_HIGH` (try 4-5) |
| Bubble outlines too small / ragged | lower `K_LOW` (try 2.0-2.5) |
| Faint blurry blobs being included that you don't want | raise `K_LOW` (try 3.5-4) |
| Very grainy frames producing junk | raise `DENOISE_SIGMA` to 1.5 |

Re-run the config cell, then the preview cell, until it looks right. Good = nearly every dark bubble outlined, almost no noise outlined.
"""

from IPython.display import display, Image
os.makedirs(f'{V2_DIR}/preview', exist_ok=True)
ann = sorted(f for f in os.listdir(f'{DATASET_DIR}/images') if f.endswith('.png'))
for f in random.Random(1).sample(ann, 6):
    gray = cv2.imread(f'{DATASET_DIR}/images/{f}', cv2.IMREAD_GRAYSCALE)
    hand = cv2.imread(f'{DATASET_DIR}/masks/{f}', cv2.IMREAD_GRAYSCALE) > 0
    auto, noise = auto_label(gray, P)
    rgb = stretch_rgb(gray)
    side = side_by_side(outline(rgb, hand, (0, 200, 0)), outline(rgb, auto, (255, 0, 0)))
    cv2.imwrite(f'{V2_DIR}/preview/{f}', cv2.cvtColor(side, cv2.COLOR_RGB2BGR))
    rec = (auto.astype(bool) & hand).sum() / max(hand.sum(), 1)
    print(f'{f} | hand-labeled bubbles: {count_blobs(hand)} | auto-found: {count_blobs(auto)} | '
          f'{100*rec:.0f}% of your hand-labeled area recovered | frame grain level: {noise:.1f}')
    display(Image(filename=f'{V2_DIR}/preview/{f}'))

"""## Happy with the previews? Label everything

This labels your 100 annotated frames plus `N_EXTRA` new random frames, and saves them as the improved training set in `cavitation_dataset/v2/`.
Flip through `v2/review/` afterwards to spot-check.
"""

import pandas as pd
for sub in ['images', 'masks', 'review']:
    os.makedirs(f'{V2_DIR}/{sub}', exist_ok=True)

all_frames = sorted(f for f in os.listdir(FRAMES_DIR) if f.endswith('.png'))
unseen = [f for f in all_frames if f not in set(ann)]
extra = sorted(random.Random(SEED).sample(unseen, min(N_EXTRA, len(unseen))))
jobs = [(f, DATASET_DIR, True) for f in ann] + [(f, FRAMES_DIR, False) for f in extra]

rows = []
for i, (f, src, is_hand) in enumerate(jobs):
    gray = cv2.imread(f'{src}/{f}' if is_hand is False else f'{DATASET_DIR}/images/{f}', cv2.IMREAD_GRAYSCALE)
    auto, noise = auto_label(gray, P)
    mask = auto.astype(bool)
    if is_hand and USE_HAND_UNION:
        mask |= cv2.imread(f'{DATASET_DIR}/masks/{f}', cv2.IMREAD_GRAYSCALE) > 0
    shutil.copy(f'{src}/{f}' if is_hand is False else f'{DATASET_DIR}/images/{f}', f'{V2_DIR}/images/{f}')
    cv2.imwrite(f'{V2_DIR}/masks/{f}', mask.astype(np.uint8))
    rgb = stretch_rgb(gray)
    cv2.imwrite(f'{V2_DIR}/review/{f}', cv2.cvtColor(side_by_side(rgb, outline(rgb, mask, (255, 0, 0))), cv2.COLOR_RGB2BGR))
    rows.append(dict(frame=f, hand_annotated=is_hand, blobs=count_blobs(mask), grain_level=round(noise, 2)))
    if i % 25 == 0: print(i, '/', len(jobs))

df = pd.DataFrame(rows); df.to_csv(f'{V2_DIR}/labeling_summary.csv', index=False)
print(df.groupby('hand_annotated')[['blobs', 'grain_level']].mean().round(1))
print('Saved', len(jobs), 'labeled frames to', V2_DIR)

"""**Next:** open **Step 2** (`step2_train_v2_colab.ipynb`). IMPORTANT: copy the final `P = dict(...)` numbers you settled on into Step 2's config so both steps use the same settings."""
