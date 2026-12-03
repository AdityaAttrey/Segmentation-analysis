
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
