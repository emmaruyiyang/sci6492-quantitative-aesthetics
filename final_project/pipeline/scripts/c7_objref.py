"""Step 2c - C7: the classifier on the Object Reference (networks at three scales). R7.

The Object Reference was never used for training, so the production model is
used directly.
(1) whole image: P(link) per image, per scale.
(2) heatmaps: every image is cut into overlapping windows (side = 1/4 of the
    short side, stride = half a window); each window is classified; the map
    of P(link) is drawn over the image.
(3) the hypothesis "junctions read as nodes, segments read as links",
    tested automatically instead of by hand annotation (plan C7 said "a few
    hand-annotated junctions and segments"; an automatic, reproducible proxy
    is used instead and the substitution is logged):
      network mask  = colour distance from the image's own border colour
                      (as extract_cells.foreground), blurred, thresholded at Otsu
      skeleton      = Zhang-Suen thinning of the mask
      junction px   = skeleton pixels with >= 3 skeleton neighbours (clustered)
      window class  = JUNCTION window if a junction lies in its central half,
                      SEGMENT window if skeleton passes through its central half
                      and no junction lies anywhere in it; others ignored.
    Images whose mask covers < 3% or > 45% of the frame are skipped (no
    usable skeleton). Statistic: AUC of P(node) = 1 - P(link) for junction vs
    segment windows (0.5 = no difference), per scale and pooled, with a
    permutation p-value.
Outputs report/classifier/c7_*.png|jpg, results.json["c7"].
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent)); import f1_embed as F

FINAL = Path(__file__).resolve().parents[1]; D = FINAL / 'data'; OUT = FINAL / 'report' / 'classifier'
PATCH = D / 'object_ref_patches'; PATCH.mkdir(exist_ok=True)
LONG = 672

def zhang_suen(m):
    m = m.copy().astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P = np.pad(m, 1)
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(n.astype(int) for n in nb)
            A = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0) if step == 0 else (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            rm = (m == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if rm.any(): m[rm] = 0; changed = True
        if not changed: return m.astype(bool)

def otsu(v):
    h, e = np.histogram(v, 64, (0, 1)); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); mu = np.cumsum(h * c)
    between = (mu[-1] * w / w[-1] - mu) ** 2 / np.maximum(w * (w[-1] - w), 1); return c[np.argmax(between)]

def network(im, work=192):
    """mask + pruned skeleton + junction zones, computed at a coarse WORK resolution
    (fine resolution gives a junction at every bump of the mask edge), returned
    in the coordinates of im."""
    k = work / max(im.size); sm = im.resize((max(8, int(im.width * k)), max(8, int(im.height * k))), Image.LANCZOS)
    a = np.asarray(sm, np.float32) / 255; bw = max(2, int(min(a.shape[:2]) * .06))
    ring = np.concatenate([a[:bw].reshape(-1, 3), a[-bw:].reshape(-1, 3), a[:, :bw].reshape(-1, 3), a[:, -bw:].reshape(-1, 3)])
    d = np.sqrt(((a - np.median(ring, 0)) ** 2).sum(2)); d = ndi.gaussian_filter(d / max(np.percentile(d, 98), 1e-3), 1.2).clip(0, 1)
    m = d > otsu(d); m = ndi.binary_closing(ndi.binary_opening(m, iterations=1), iterations=1)
    lab0, n0 = ndi.label(m)
    if n0:
        sz = ndi.sum(m, lab0, range(1, n0 + 1)); m = np.isin(lab0, 1 + np.where(sz >= .004 * m.size)[0])
    sk = zhang_suen(m); K = np.ones((3, 3), int)
    for _ in range(6):                      # prune spurs shorter than 6 px (= ~3% of the frame)
        nbr = ndi.convolve(sk.astype(int), K, mode='constant') - sk; ends = sk & (nbr <= 1)
        if not ends.any(): break
        sk = sk & ~ends
    nbr = ndi.convolve(sk.astype(int), K, mode='constant') - sk
    junc = sk & (nbr >= 3)
    lab, n = ndi.label(ndi.binary_dilation(junc, iterations=3))   # merge junction pixels within ~3 px into one zone
    cent = np.array(ndi.center_of_mass(junc, lab, range(1, n + 1))).reshape(-1, 2) / k if n else np.zeros((0, 2))
    up = lambda x: np.asarray(Image.fromarray(x.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)) > 0
    return up(m), up(ndi.binary_dilation(sk, iterations=0) if False else sk), cent

def main():
    res = json.load(open(OUT / 'results.json')); mdl = json.load(open(FINAL / 'models' / 'classifier' / 'node_link.json'))
    w, b0 = np.array(mdl['coef']), mdl['intercept']; bk = mdl['backbone']
    plink = lambda X: 1 / (1 + np.exp(-(X @ w + b0)))
    imgs = []
    for sc in ['micro', 'meso', 'macro']:
        for l in (D / 'object_ref' / sc / 'meta.jsonl').read_text().splitlines():
            imgs.append((sc, D / 'object_ref' / sc / json.loads(l)['file']))
    whole = plink(F.embed(bk, [str(p) for _, p in imgs])[:, 0])
    R = dict(whole={sc: dict(n=int(sum(s == sc for s, _ in imgs)), mean_plink=float(np.mean([v for (s, _), v in zip(imgs, whole) if s == sc])),
                             link_share=float(np.mean([v >= .5 for (s, _), v in zip(imgs, whole) if s == sc]))) for sc in ['micro', 'meso', 'macro']})
    win_rows = []; maps = {}
    F.EMB = FINAL / 'data' / 'emb_patches'; F.EMB.mkdir(exist_ok=True)
    for (sc, p), wv in zip(imgs, whole):
        im = F.open_rgb(p); k = LONG / max(im.size); im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))))
        W = min(im.size) // 4; st = W // 2
        ys = list(range(0, im.height - W + 1, st)); xs = list(range(0, im.width - W + 1, st))
        files = []
        for y in ys:
            for x in xs:
                f = PATCH / f'{p.stem}_{y}_{x}.jpg'
                if not f.exists(): im.crop((x, y, x + W, y + W)).save(f, quality=90)
                files.append(str(f))
        pv = plink(F.embed(bk, files)[:, 0]).reshape(len(ys), len(xs))
        mask, sk, junc = network(im); cov = mask.mean()
        maps[str(p)] = (sc, im, pv, W, st, sk, junc, cov, wv)
        if not (.03 <= cov <= .45): continue
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                c0, c1 = y + W // 4, y + 3 * W // 4; d0, d1 = x + W // 4, x + 3 * W // 4
                jin = [(a, b) for a, b in junc if c0 <= a < c1 and d0 <= b < d1]; jany = [(a, b) for a, b in junc if y <= a < y + W and x <= b < x + W]
                skc = sk[c0:c1, d0:d1].sum()
                kind = 'junction' if jin else ('segment' if skc > 0 and not jany else None)
                if kind: win_rows.append((sc, kind, float(pv[i, j]), str(p)))
    # statistics
    rng = np.random.RandomState(0); R['junction_vs_segment'] = {}
    for sc in ['micro', 'meso', 'macro', 'all']:
        rows = [r for r in win_rows if sc == 'all' or r[0] == sc]
        yj = np.array([r[1] == 'junction' for r in rows]); pn = 1 - np.array([r[2] for r in rows])
        if yj.sum() < 5 or (~yj).sum() < 5: R['junction_vs_segment'][sc] = dict(n_junction=int(yj.sum()), n_segment=int((~yj).sum()), auc=None); continue
        auc = roc_auc_score(yj, pn); perm = [roc_auc_score(rng.permutation(yj), pn) for _ in range(2000)]
        R['junction_vs_segment'][sc] = dict(n_images=len(set(r[3] for r in rows)), n_junction=int(yj.sum()), n_segment=int((~yj).sum()), auc_pnode=float(auc),
                                            p_perm=float((np.sum(np.array(perm) >= auc) + 1) / 2001),
                                            mean_plink_junction=float(1 - pn[yj].mean()), mean_plink_segment=float(1 - pn[~yj].mean()))
    # windows of one image overlap and are not independent: also an IMAGE-level paired test
    from scipy.stats import wilcoxon
    for sc in ['micro', 'meso', 'macro', 'all']:
        diffs = []
        for img in set(r[3] for r in win_rows if sc == 'all' or r[0] == sc):
            js = [r[2] for r in win_rows if r[3] == img and r[1] == 'junction']; ss = [r[2] for r in win_rows if r[3] == img and r[1] == 'segment']
            if js and ss: diffs.append(np.mean(ss) - np.mean(js))      # > 0: segments more link-like than junctions
        if len(diffs) >= 5:
            R['junction_vs_segment'][sc]['image_level'] = dict(n_images_with_both=len(diffs), share_segment_more_link=float(np.mean(np.array(diffs) > 0)),
                                                              median_diff=float(np.median(diffs)), wilcoxon_p=float(wilcoxon(diffs, alternative='greater').pvalue))
    print(json.dumps(R, indent=1))
    res['c7'] = R; json.dump(res, open(OUT / 'results.json', 'w'), indent=1)
    # figures: heatmaps, 6 per scale
    fig, axes = plt.subplots(3, 6, figsize=(22, 11))
    for r, sc in enumerate(['micro', 'meso', 'macro']):
        ks = [k for k, v in maps.items() if v[0] == sc]; ks = ks[:: max(1, len(ks) // 6)][:6]
        for c in range(6):
            a = axes[r, c]; a.axis('off')
            if c >= len(ks): continue
            sc_, im, pv, W, st, sk, junc, cov, wv = maps[ks[c]]
            a.imshow(im); H = np.kron(pv, np.ones((st, st)))[:im.height, :im.width]
            a.imshow(H, cmap='coolwarm', vmin=0, vmax=1, alpha=.45, extent=(W // 4, W // 4 + H.shape[1], W // 4 + H.shape[0], W // 4))
            if len(junc): a.scatter(junc[:, 1], junc[:, 0], s=6, c='yellow', marker='x', lw=.6)
            a.set_xlim(0, im.width); a.set_ylim(im.height, 0); a.set_title(f'{sc}: whole-image P(link)={wv:.2f}', fontsize=9)
    plt.suptitle('Object Reference: P(link) per window (red = link, blue = node); yellow x = skeleton junctions', fontsize=12)
    plt.tight_layout(); plt.savefig(OUT / 'c7_heatmaps.png', dpi=100); plt.close()

if __name__ == '__main__':
    main()
