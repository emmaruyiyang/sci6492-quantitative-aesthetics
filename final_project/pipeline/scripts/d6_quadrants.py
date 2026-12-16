"""D6 (second half): taste x classifier, on Components and on the Object Reference. R7.

(1) Quadrants: for each member, every cell-pool tile (320 round + 200 link)
    placed by taste z (y) and P(link) (x). Counts per quadrant
    (liked node / liked link / disliked node / disliked link) and Spearman.
(2) Object Reference: each member's CELL taste model (the chosen variant;
    ensemble = mean of the two backbones' z-scores, standardised against the
    cell pool so the numbers are comparable) applied to the 77 network images.
    Top/bottom 6 per member, Spearman of taste with whole-image P(link), and
    agreement between members on these unseen images.
Outputs report/ranknet/d6_quadrants.png, d6_objref_<member>.jpg, results.json["d6"].
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent)); import d4_ranknet as R, f1_embed as F, c6_apply as C6

FINAL = Path(__file__).resolve().parents[1]; OUT = FINAL / 'report' / 'ranknet'

def head(member, b):
    f = FINAL / 'models' / 'ranknet' / f'taste_{member}_cells_{b}'; cfg = json.load(open(f / 'config.json'))
    h = R.Head(cfg['embed_dim']); h.load_state_dict(torch.load(f / 'weights.pt')); h.eval(); return h

def main():
    res = json.load(open(OUT / 'results.json')); pl = json.load(open(FINAL / 'data' / 'scores' / 'plink.json'))
    mdl = json.load(open(FINAL / 'models' / 'classifier' / 'node_link.json')); w, b0 = np.array(mdl['coef']), mdl['intercept']
    names, paths = R.pool('cells'); P = np.array([pl[str(p)]['p_link'] for p in paths]); islink = np.array(['link_' in n for n in names])
    obj = []
    for sc in ['micro', 'meso', 'macro']:
        for l in (FINAL / 'data' / 'object_ref' / sc / 'meta.jsonl').read_text().splitlines(): obj.append(str(FINAL / 'data' / 'object_ref' / sc / json.loads(l)['file']))
    Pobj = 1 / (1 + np.exp(-(F.embed(mdl['backbone'], obj)[:, 0] @ w + b0)))
    D = dict(quadrants={}, objref={}); fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); objz = {}
    for a, m in zip(ax, R.MEMBERS):
        t = np.array(json.load(open(FINAL / 'data' / 'scores' / f'taste_{m}_cells.json'))['taste'])
        q = dict(liked_node=int(((t > 0) & (P < .5)).sum()), liked_link=int(((t > 0) & (P >= .5)).sum()),
                 disliked_node=int(((t <= 0) & (P < .5)).sum()), disliked_link=int(((t <= 0) & (P >= .5)).sum()))
        D['quadrants'][m] = dict(counts=q, spearman_taste_plink=float(spearmanr(t, P).correlation),
                                 spearman_within_round=float(spearmanr(t[~islink], P[~islink]).correlation),
                                 spearman_within_linktiles=float(spearmanr(t[islink], P[islink]).correlation))
        a.scatter(P[~islink], t[~islink], s=8, c='#d9822b', alpha=.6, label='round tiles (B3)'); a.scatter(P[islink], t[islink], s=8, c='#2b7bd9', alpha=.6, label='link tiles (B3b)')
        a.axvline(.5, c='k', lw=.8); a.axhline(0, c='k', lw=.8); a.set_xlabel('classifier P(link)'); a.set_ylabel('taste (z)')
        for (x, y), k in zip([(.25, 2.6), (.75, 2.6), (.25, -2.6), (.75, -2.6)], q): a.text(x, y, f'{k.replace("_", " ")}\n{q[k]}', ha='center', fontsize=8, transform=a.transData)
        a.set_ylim(-3.2, 3.2); a.set_xlim(0, 1); a.set_title(f'{R.MEMBERS[m]}: rho = {D["quadrants"][m]["spearman_taste_plink"]:.2f}'); a.legend(fontsize=7, loc='center right')
        # object reference
        ch = res['cells'][m]['chosen']; bks = ['clip_l14_dc', 'dinov2_l14'] if ch == 'ensemble' else [ch]; zs = []
        for bk in bks:
            h = head(m, bk); sp = R.scores(h, F.embed(bk, [str(p) for p in paths])[:, 0]); so = R.scores(h, F.embed(bk, obj)[:, 0])
            zs.append((so - sp.mean()) / sp.std())
        zo = np.mean(zs, 0); objz[m] = zo
        D['objref'][m] = dict(variant=ch, mean_z=float(zo.mean()), spearman_taste_plink=float(spearmanr(zo, Pobj).correlation),
                              by_scale={sc: float(np.mean([z for z, p in zip(zo, obj) if f'/{sc}/' in p])) for sc in ['micro', 'meso', 'macro']})
        o = np.argsort(-zo); C6.extremes([obj[i] for i in list(o[:6]) + list(o[-6:][::-1])], [zo[i] for i in list(o[:6]) + list(o[-6:][::-1])],
                                         OUT / f'd6_objref_{m}.jpg', f'{R.MEMBERS[m]} cell-taste on the Object Reference: top 6 | bottom 6 (z vs cell pool)', n=12)
    plt.tight_layout(); plt.savefig(OUT / 'd6_quadrants.png', dpi=120); plt.close()
    ms = list(R.MEMBERS); D['objref_between_members'] = {f'{a}~{b}': float(spearmanr(objz[a], objz[b]).correlation) for i, a in enumerate(ms) for b in ms[i + 1:]}
    res['d6'] = D; json.dump(res, open(OUT / 'results.json', 'w'), indent=1); print(json.dumps(D, indent=1))

if __name__ == '__main__':
    main()
