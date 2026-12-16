"""E6: each member's river, chosen by their river RankNet, with a node/link map.

For each member: the 48 river candidates ranked by their river taste
(data/scores/taste_<m>_river.json); the top one is that world's river. The
classifier calls 99.6% of whole river photos "link", so to show that a river
also has nodes (confluences, islands, lakes) and links (channels), the chosen
photo is cut into overlapping windows (side = 1/6 of the short side, stride
= half a window, the C7 method) and every window gets P(link) from the
production classifier.

Output handoff/river_package/:
  README.txt
  rivers.json                 per member: chosen, taste, runners_up, all 48 ranked,
                              model + CV numbers, node/link grid summary
  <member>/river.jpg          the chosen photograph (long side 2048)
  <member>/plink_grid.json    {rows, cols, win, stride, image_w, image_h, p_link[rows][cols]}
  <member>/plink_overlay.jpg  photo with the grid tinted (blue = node, red = link)
  <member>/top5.jpg           the member's five favourite rivers
  overview.jpg                the three rivers side by side with their overlays
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent)); import f1_embed as F, d4_ranknet as R

FINAL = Path(__file__).resolve().parents[1]; D = FINAL / 'data'; OUT = FINAL / 'handoff' / 'river_package'
PATCH = D / 'river_patches'; LONG = 1024

def main():
    OUT.mkdir(parents=True, exist_ok=True); PATCH.mkdir(exist_ok=True)
    clf = json.load(open(FINAL / 'models' / 'classifier' / 'node_link.json')); w, b0 = np.array(clf['coef']), clf['intercept']
    plink = lambda X: 1 / (1 + np.exp(-(X @ w + b0)))
    res = json.load(open(FINAL / 'report' / 'ranknet' / 'results.json'))['river']
    names, paths = R.pool('river'); summary = {}; tiles = []
    for m, label in R.MEMBERS.items():
        tj = json.load(open(D / 'scores' / f'taste_{m}_river.json')); assert tj['names'] == names
        t = np.array(tj['taste']); o = np.argsort(-t); i0 = int(o[0]); md = OUT / m; md.mkdir(exist_ok=True)
        big = F.open_rgb(paths[i0]); big.thumbnail((2048, 2048)); big.save(md / 'river.jpg', quality=92)
        im = F.open_rgb(paths[i0]); k = LONG / max(im.size); im = im.resize((int(im.width * k), int(im.height * k)))
        W = min(im.size) // 6; st = W // 2; ys = list(range(0, im.height - W + 1, st)); xs = list(range(0, im.width - W + 1, st)); files = []
        for y in ys:
            for x in xs:
                f = PATCH / f'{Path(paths[i0]).stem}_{y}_{x}.jpg'
                if not f.exists(): im.crop((x, y, x + W, y + W)).save(f, quality=90)
                files.append(str(f))
        G = plink(F.embed(clf['backbone'], files)[:, 0]).reshape(len(ys), len(xs))
        json.dump(dict(image_w=im.width, image_h=im.height, win=W, stride=st, rows=len(ys), cols=len(xs),
                       note='window (r,c) covers x in [c*stride, c*stride+win), y in [r*stride, r*stride+win) of an image resized to image_w x image_h',
                       p_link=np.round(G, 4).tolist()), open(md / 'plink_grid.json', 'w'))
        ov = overlay(im, G, W, st); ov.save(md / 'plink_overlay.jpg', quality=88)
        strip(paths, o[:5], t, md / 'top5.jpg', f'{label}: five favourite rivers (taste z)')
        r = res[m]; ch = r['chosen']
        summary[m] = dict(member=label, chosen=names[i0], source_path=paths[i0], taste=round(float(t[i0]), 3),
                          runners_up=[names[j] for j in o[1:5]], ranking=[dict(id=names[j], taste=round(float(t[j]), 3)) for j in o],
                          model=dict(variant=ch, cv_agreement=r['cv'][ch]['mean'] if ch in r['cv'] else None, self_consistency=r['self_consistency'],
                                     ceiling=r['ceiling']['implied_ceiling'], pairs=r['pairs']),
                          node_link_grid=dict(windows=int(G.size), link_share=float((G >= .5).mean()), mean_p_link=float(G.mean())))
        tiles.append((label, big.copy(), ov))
        print(m, names[i0], f'taste {t[i0]:+.2f}', f'windows {G.size}, link share {(G >= .5).mean():.0%}')
    rr = json.load(open(FINAL / 'report' / 'ranknet' / 'results.json'))['river']
    summary['_between_members'] = {k: rr[k] for k in rr if k not in R.MEMBERS}
    json.dump(summary, open(OUT / 'rivers.json', 'w'), indent=1)
    overview(tiles); readme()

def overlay(im, G, W, st):
    a = np.asarray(im, np.float32) / 255; acc = np.zeros(a.shape[:2]); cnt = np.zeros(a.shape[:2])
    for r in range(G.shape[0]):
        for c in range(G.shape[1]): acc[r * st:r * st + W, c * st:c * st + W] += G[r, c]; cnt[r * st:r * st + W, c * st:c * st + W] += 1
    P = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    col = np.stack([P, np.zeros_like(P) + .25, 1 - P], -1); col = np.nan_to_num(col, nan=0)
    m = (cnt > 0)[..., None] * .42
    return Image.fromarray((np.clip(a * (1 - m) + col * m, 0, 1) * 255).astype(np.uint8))

def strip(paths, idx, t, out, title, h=220):
    ims = [F.open_rgb(paths[j]) for j in idx]; ims = [x.resize((int(x.width * h / x.height), h)) for x in ims]
    S = Image.new('RGB', (sum(x.width for x in ims) + 10 * len(ims) + 10, h + 40), (16, 16, 20)); d = ImageDraw.Draw(S); d.text((8, 6), title, fill=(240, 220, 120)); x0 = 10
    for x, j in zip(ims, idx): S.paste(x, (x0, 30)); d.text((x0 + 4, h + 14), f'{Path(paths[j]).name} {t[j]:+.2f}', fill=(255, 255, 255)); x0 += x.width + 10
    S.save(out, quality=88)

def overview(tiles, h=420):
    cols = []
    for label, big, ov in tiles:
        a = big.resize((int(big.width * h / big.height), h)); b = ov.resize((int(ov.width * h / ov.height), h)); cols.append((label, a, b))
    W_ = sum(max(a.width, b.width) for _, a, b in cols) + 20 * (len(cols) + 1)
    S = Image.new('RGB', (W_, 2 * h + 80), (16, 16, 20)); d = ImageDraw.Draw(S); x0 = 20
    for label, a, b in cols:
        d.text((x0, 8), f"{label}'s river", fill=(240, 220, 120))
        S.paste(a, (x0, 30)); S.paste(b, (x0, 50 + h)); x0 += max(a.width, b.width) + 20
    d.text((20, 2 * h + 58), 'top: the river each taste model chose; bottom: node/link classifier per window (red = link, blue = node)', fill=(200, 200, 200))
    S.save(OUT / 'overview.jpg', quality=88)

def readme():
    (OUT / 'README.txt').write_text("""River package - each member's river, chosen by their river taste RankNet
=========================================================================
rivers.json            per member: chosen photo, taste z, runners-up, all 48 ranked,
                       model numbers (CV agreement, self-consistency, ceiling, pairs),
                       node/link grid summary
<member>/river.jpg     the chosen river photograph (long side 2048)
<member>/top5.jpg      the member's five favourite rivers
<member>/plink_grid.json
                       node/link map of the chosen river: the photo resized to
                       image_w x image_h, cut into overlapping square windows
                       (win px, step stride px); p_link[r][c] = classifier P(link)
                       of the window at x = c*stride, y = r*stride. >= 0.5 -> link
                       (channel), < 0.5 -> node (confluence, island, lake, bend).
<member>/plink_overlay.jpg
                       the same map drawn on the photo (red = link, blue = node)
overview.jpg           the three rivers side by side

How the models were made: final_project/pipeline/report/LOG.md
(rankings: 48 river candidates, 120-156 pairs per member, rank_river.html).
""")



# ---------------------------------------------------------------------------
# put each member's river into their world folder (scaleviz/public/worlds/<m>/river/)
# and record it in decisions.json; called by main() and by e5_assemble.py, so a
# rebuild of the worlds keeps the river.
SV_WORLDS = Path('/Users/wxz/code/course/qa/sci6492-quantitative-aesthetics/final_project/scaleviz/public/worlds')

def add_to_worlds():
    import shutil
    S = json.load(open(OUT / 'rivers.json'))
    for m, label in R.MEMBERS.items():
        s = S[m]; src = OUT / m; dst = SV_WORLDS / m / 'river'
        if not (SV_WORLDS / m / 'decisions.json').exists(): continue
        dst.mkdir(parents=True, exist_ok=True)
        im = Image.open(src / 'river.jpg'); im.thumbnail((1600, 1600)); im.save(dst / 'river.jpg', quality=88)
        for f in ['plink_grid.json', 'plink_overlay.jpg', 'top5.jpg']: shutil.copy(src / f, dst / f)
        dec = json.load(open(SV_WORLDS / m / 'decisions.json'))
        mo = s['model']; v = mo['variant']
        dec['models']['taste_river'] = dict(name=f'taste_{m}_river_{v}', backbone={'ensemble': 'CLIP ViT-L/14 + DINOv2 ViT-L/14 (mean of z-scores)', 'clip_l14_dc': 'CLIP ViT-L/14 datacomp', 'dinov2_l14': 'DINOv2 ViT-L/14'}[v],
                                            val_agreement=mo['cv_agreement'], self_consistency=mo['self_consistency'], ceiling=mo['ceiling'], pairs=mo['pairs'], learnable=True, note='')
        nl = s['node_link_grid']
        dec['river'] = dict(chosen=s['chosen'], image='river/river.jpg', taste=s['taste'], rank=1, of=len(s['ranking']), runners_up=s['runners_up'],
                            node_link=dict(grid='river/plink_grid.json', overlay='river/plink_overlay.jpg', windows=nl['windows'], link_share=round(nl['link_share'], 4)),
                            top5='river/top5.jpg',
                            reason=f"Ranked first of {len(s['ranking'])} river candidates by {label}'s river taste model; "
                                   f"the classifier reads {round(100 * (1 - nl['link_share']))}% of its windows as nodes (islands, bends, pools) and the rest as links (channels).")
        json.dump(dec, open(SV_WORLDS / m / 'decisions.json', 'w'), indent=1)
        print('  river ->', dst)


if __name__ == '__main__':
    main(); add_to_worlds()
