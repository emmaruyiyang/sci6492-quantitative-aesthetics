"""Step 2b - C6: the node/link classifier applied to the Components (R7).

Production model: chosen backbone + C from report/classifier/results.json,
trained with augmentation on ALL labelled images. Saved as JSON
(models/classifier/node_link.json: backbone, preprocessing, coef, intercept).

Leakage rule (plan C6): an image that was labelled - or a cell tile cut out of
a labelled photograph - is scored only by a model that never saw it:
  * labelled image          -> its out-of-fold prediction (oof.json)
  * tile from a labelled src -> the fold model whose validation fold held that src
  * anything else           -> the production model
Items: cell tiles (data/pool/cells + data/pool/link_tiles if present), galaxy
candidates, and every non-excluded component image (cell_new, cell _original,
river, galaxy). Output data/scores/plink.json  {path: {p_link, how}} and
report/classifier/c6_* (histograms, extremes per dataset).
"""
import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent)); import f1_embed as F, c2_classifier as C2

FINAL = Path(__file__).resolve().parents[1]; D = FINAL / 'data'; OUT = FINAL / 'report' / 'classifier'
TOPO = '/Users/wxz/Downloads/topography'

def main():
    res = json.load(open(OUT / 'results.json')); oof = json.load(open(OUT / 'oof.json'))
    b, Cb = res['c5']['chosen'], res['c5']['C']
    paths = oof['paths']; y = np.array(oof['y']); fold = np.array(oof['fold'])
    X8 = F.embed(b, paths, views=8)
    prod = C2.fit(X8, y, Cb, True)
    folds = {f: C2.fit(X8[fold != f], y[fold != f], Cb, True) for f in sorted(set(fold))}
    (FINAL / 'models' / 'classifier').mkdir(parents=True, exist_ok=True)
    json.dump(dict(name='node_link', backbone=b, C=Cb, classes=['node', 'link'], preprocessing='letterbox to 224 with border colour (f1_embed.py), L2-normalised features',
                   trained_on=f'{len(y)} images labelled by Xiaozao (labels_xiaozao.json), 8 augmented views each',
                   coef=prod.coef_[0].tolist(), intercept=float(prod.intercept_[0]),
                   cv=dict(test_auc=res['test']['auc'], test_acc=res['test']['acc'], test_within_scale_auc=res['test']['within_scale_auc_mean'])),
              open(FINAL / 'models' / 'classifier' / 'node_link.json', 'w'))
    oof_p = dict(zip(paths, oof['p_oof'])); fold_of = dict(zip(paths, fold.tolist()))

    items = []   # (path, dataset, source_path_or_None)
    for t in json.load(open(D / 'pool' / 'cells_pool.json')):
        items.append((str(D / 'pool' / 'cells' / t['id']), 'cell_tiles', f"{TOPO}/cell_new/{t['src']}"))
    lt = D / 'pool' / 'link_tiles.json'
    if lt.exists():
        for t in json.load(open(lt)): items.append((str(D / 'pool' / 'link_tiles' / t['id']), 'link_tiles', t['src_path']))
    for g in json.load(open(D / 'pool' / 'galaxy_pool.json')): items.append((g['path'], 'galaxy_pool', None))
    for r in csv.DictReader(open(D / 'manifest.csv')):
        if r['dataset'] == 'components' and r['subset'] != 'cell_tiles' and not r['excluded']: items.append((r['path'], r['subset'], None))
    uniq = {}
    for p, ds, src in items: uniq.setdefault(p, (ds, src))
    P = list(uniq); X = F.embed(b, P)[:, 0]
    pp = prod.predict_proba(X)[:, 1]
    out, hows = {}, Counter()
    for i, p in enumerate(P):
        ds, src = uniq[p]
        if p in oof_p: v, how = oof_p[p], 'out-of-fold (labelled image)'
        elif src and src in fold_of: v, how = float(folds[fold_of[src]].predict_proba(X[i:i + 1])[0, 1]), f'fold model without its source photo'
        else: v, how = float(pp[i]), 'production model'
        out[p] = dict(p_link=float(v), how=how, dataset=ds); hows[(ds, how)] += 1
    json.dump(out, open(D / 'scores' / 'plink.json', 'w'))
    print('scored', len(out), dict(hows))

    dss = ['cell_tiles'] + (['link_tiles'] if lt.exists() else []) + ['cell_new', 'cell _original', 'river', 'galaxy', 'galaxy_pool']
    fig, ax = plt.subplots(1, len(dss), figsize=(3.1 * len(dss), 3), sharey=False)
    summ = {}
    for a, ds in zip(ax, dss):
        v = np.array([o['p_link'] for o in out.values() if o['dataset'] == ds])
        a.hist(v, bins=20, range=(0, 1), color='#2b7bd9'); a.set_title(f'{ds}\nn={len(v)}, link share {np.mean(v >= .5):.0%}', fontsize=9); a.set_xlabel('P(link)')
        summ[ds] = dict(n=int(len(v)), link_share=float(np.mean(v >= .5)), mean=float(v.mean()))
        ps = [p for p, o in out.items() if o['dataset'] == ds]; vs = np.array([out[p]['p_link'] for p in ps]); o_ = np.argsort(vs)
        extremes([ps[i] for i in o_[:12]] + [ps[i] for i in o_[::-1][:12]], [vs[i] for i in o_[:12]] + [vs[i] for i in o_[::-1][:12]],
                 OUT / f'c6_extremes_{ds.replace(" ", "_")}.jpg', f'{ds}: most NODE (top row) / most LINK (bottom row), P(link)')
    plt.tight_layout(); plt.savefig(OUT / 'c6_distributions.png', dpi=120); plt.close()
    res['c6'] = dict(summary=summ, how=Counter(o['how'] for o in out.values())); json.dump(res, open(OUT / 'results.json', 'w'), indent=1)
    print(json.dumps(summ, indent=0))

def extremes(paths, vals, out, title, n=12, t=110):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (n * t, 2 * t + 26), (16, 16, 20)); d = ImageDraw.Draw(im); d.text((6, 6), title, fill=(240, 220, 120))
    for k, (p, v) in enumerate(zip(paths, vals)):
        x = F.open_rgb(p); x.thumbnail((t - 4, t - 16)); X0, Y0 = (k % n) * t, 26 + (k // n) * t
        im.paste(x, (X0 + 2, Y0 + 2)); d.text((X0 + 4, Y0 + t - 14), f'{v:.2f}', fill=(255, 255, 255))
    im.save(out, quality=88)

if __name__ == '__main__':
    main()
