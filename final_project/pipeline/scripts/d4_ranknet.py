"""Step 3 - the chorus of RankNets: D4 training, D5 evaluation, D6 extremes, D7 transfer control.

One RankNet per member x set (cells, galaxy) x backbone (CLIP ViT-L/14
datacomp, DINOv2 ViT-L/14 - the A8 pair). Architecture, loss and optimiser
are the course's own (ranknet/ranknet_model.py, training_engine.py):
    head  embed -> 128 -> ReLU -> Dropout .3 -> 64 -> ReLU -> 1
    loss  BCE-with-logits on (s_a - s_b), target (pref+1)/2  (ties = 0.5)
    Adam lr 1e-3, weight decay 1e-3, batch 64, cosine schedule, <=200 epochs
One deliberate change (plan D4): EARLY STOPPING. 15% of the training pairs
are a validation set; the weights of the epoch with the best validation loss
are kept (Ruyi's A8 models kept the last epoch and over-fitted).

Data: every ranking_<member>*.json of the set is merged by image NAME (the
web page on port 5281 and the offline page used different image lists).
Self-consistency = share of repeated pairs answered the same way (course
definition, rankings.self_consistency) - the ceiling for any model.

D5 evaluation, all on pairs the model never trained on:
  * 5-fold CV over pairs (inside each fold: 15% of the rest for early
    stopping). Agreement = share of strict test pairs ordered as answered.
  * clip, dino, and their ensemble (mean of z-scored scores); the variant
    with the best CV agreement becomes the member's taste for that set.
  * agreement vs self-consistency; agreement of the two backbones on the
    pool (Spearman); between members: Spearman of their final scores over
    the pool, and a cross-prediction matrix (member A's model scored on
    member B's answers).
D6: best / worst 12 of each member (contact sheets).
D7: Ruyi's three A8 RankNets (trained on abstract paintings) applied to the
    same pool and tested on Ruyi's own answers here: domain transfer.
Outputs: models/ranknet/<member>_<set>_<backbone>/ (course format: config.json,
weights.pt, <name>.ranknet.json), data/scores/taste_*.json, report/ranknet/*
"""
import glob, json, random, sys
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).parent)); import f1_embed as F

FINAL = Path(__file__).resolve().parents[1]; D = FINAL / 'data'
OUT = FINAL / 'report' / 'ranknet'; OUT.mkdir(parents=True, exist_ok=True)
MOD = FINAL / 'models' / 'ranknet'; SCO = D / 'scores'; SCO.mkdir(exist_ok=True)
COURSE = Path('/Users/wxz/code/course/qa/sci6492-quantitative-aesthetics/08_ranknet_taste/08_ranknet_scripts/08_ranknet_scripts')
MEMBERS = {'xiaozao': 'Xiaozao', 'hongyuyue': 'Hongyu', 'ruyi': 'Ruyi'}
BACKBONES = {'clip_l14_dc': 'clip~ViT-L-14~datacomp_xl_s13b_b90k', 'dinov2_l14': 'dino~dinov2_vitl14'}
EPOCHS, LR, WD, BS, HID, DROP, VAL = 200, 1e-3, 1e-3, 64, 128, 0.3, 0.15

def SETS():
    """cells and galaxy always; river once anybody's river rankings have been imported (d3)"""
    return ['cells', 'galaxy'] + (['river'] if glob.glob(str(D / 'rankings' / 'river' / 'ranking_*.json')) else [])

def pool(set_):
    """the images the RankNet scores: every cell tile (incl. link tiles if present) / every galaxy candidate"""
    if set_ == 'cells':
        names = [t['id'] for t in json.load(open(D / 'pool' / 'cells_pool.json'))]
        paths = [str(D / 'pool' / 'cells' / n) for n in names]
        lt = D / 'pool' / 'link_tiles.json'
        if lt.exists():
            for t in json.load(open(lt)): names.append(t['id']); paths.append(str(D / 'pool' / 'link_tiles' / t['id']))
    else:
        g = json.load(open(D / 'pool' / f'{set_}_pool.json')); names = [x['id'] for x in g]; paths = [x['path'] for x in g]   # galaxy / river
    return names, paths

def load_rankings(member, set_, names):
    idx = {n: i for i, n in enumerate(names)}; pairs, reps, files = [], [], []
    for f in sorted(glob.glob(str(D / 'rankings' / set_ / f'ranking_{member}*.json'))):
        d = json.load(open(f)); im = d['images']; files.append(Path(f).name)
        pairs += [[idx[im[a]], idx[im[b]], v] for a, b, v in d['pairs'] if im[a] in idx and im[b] in idx]
        reps += [[idx[im[r[0]]], idx[im[r[1]]], r[2], r[3]] for r in d.get('repeats', []) if im[r[0]] in idx and im[r[1]] in idx]
    sign = lambda v: (v > 0) - (v < 0)
    cons = sum(sign(r[2]) == sign(r[3]) for r in reps) / len(reps) if reps else None
    return np.array(pairs), reps, cons, files

class Head(torch.nn.Module):
    """identical to the course's ranknet_model.ScoreHead (same state_dict keys net.*)"""
    def __init__(self, d):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, HID), torch.nn.ReLU(), torch.nn.Dropout(DROP), torch.nn.Linear(HID, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def loss_fn(a, b, p): return torch.nn.functional.binary_cross_entropy_with_logits(a - b, (p + 1.0) / 2.0)

def agreement(s, P):
    P = P[P[:, 2] != 0]
    return float(((s[P[:, 0]] > s[P[:, 1]]) == (P[:, 2] > 0)).mean()) if len(P) else float('nan')

def train(X, P, seed=0):
    """train with early stopping on a 15% validation split; returns (head, history, best_epoch)"""
    g = torch.Generator().manual_seed(seed); rng = np.random.RandomState(seed)
    perm = rng.permutation(len(P)); nv = max(8, int(VAL * len(P)))
    Pv, Pt = P[perm[:nv]], P[perm[nv:]]
    Xt = torch.tensor(X); h = Head(X.shape[1]); torch.manual_seed(seed)
    opt = torch.optim.Adam(h.parameters(), lr=LR, weight_decay=WD); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    T = torch.tensor(Pt, dtype=torch.long); V = torch.tensor(Pv, dtype=torch.long)
    best = (1e9, None, -1); hist = []
    for ep in range(EPOCHS):
        h.train(); order = torch.randperm(len(T), generator=g); tl = 0
        for i in range(0, len(T), BS):
            bt = T[order[i:i + BS]]; l = loss_fn(h(Xt[bt[:, 0]]), h(Xt[bt[:, 1]]), bt[:, 2].float())
            opt.zero_grad(); l.backward(); opt.step(); tl += l.item() * len(bt)
        sch.step(); h.eval()
        with torch.no_grad():
            s = h(Xt); vl = loss_fn(s[V[:, 0]], s[V[:, 1]], V[:, 2].float()).item()
            hist.append(dict(train_loss=tl / len(T), val_loss=vl, train_agree=agreement(s.numpy(), Pt), val_agree=agreement(s.numpy(), Pv)))
        if vl < best[0]: best = (vl, {k: v.clone() for k, v in h.state_dict().items()}, ep)
    h.load_state_dict(best[1]); h.eval(); return h, hist, best[2]

def scores(h, X):
    with torch.no_grad(): return h(torch.tensor(X)).numpy()

def z(s): return (s - s.mean()) / (s.std() + 1e-9)

def bradley_terry(P, n):
    """scores straight from the answers (no image features): logistic regression on e_a - e_b,
    ties counted half each way. Used only when a RankNet cannot learn the taste."""
    from sklearn.linear_model import LogisticRegression
    A, y, w = [], [], []
    for a, b, v in P:
        e = np.zeros(n); e[a], e[b] = 1, -1
        for sgn, t, wt in ((1, 1, 1.0 if v > 0 else (.5 if v == 0 else 0.)), (1, 0, 1.0 if v < 0 else (.5 if v == 0 else 0.))):
            if wt: A.append(e); y.append(t); w.append(wt)
    A = np.array(A); A = np.vstack([A, -A]); y = np.r_[y, 1 - np.array(y)]; w = np.r_[w, w]
    return LogisticRegression(C=1.0, fit_intercept=False, max_iter=5000).fit(A, y, sample_weight=w).coef_[0]

def ceiling(cons, n):
    """if each answer matches a stable preference with prob q, self-consistency c = q^2+(1-q)^2,
    so the best possible agreement is q = (1+sqrt(2c-1))/2. 95% Wilson interval on c from n repeats."""
    if cons is None or n == 0: return None
    zz = 1.96; den = 1 + zz * zz / n; mid = (cons + zz * zz / (2 * n)) / den; half = zz * np.sqrt(cons * (1 - cons) / n + zz * zz / (4 * n * n)) / den
    q = lambda c: (1 + np.sqrt(max(0.0, 2 * c - 1))) / 2
    return dict(self_consistency=cons, ci95=[float(mid - half), float(mid + half)], implied_ceiling=float(q(cons)),
                implied_ceiling_ci95=[float(q(mid - half)), float(q(mid + half))])

def cv(Xs, P, folds=5, seed=0):
    """5-fold CV over pairs for each backbone and the ensemble; returns agreement per variant"""
    # folds are grouped by UNORDERED PAIR: the pages occasionally asked the same pair twice,
    # and both copies must sit on the same side of a split
    rng = np.random.RandomState(seed); keys = [tuple(sorted(p[:2])) for p in P]; uk = sorted(set(keys)); rng.shuffle(uk)
    fold_of = {k: i % folds for i, k in enumerate(uk)}; fid = np.array([fold_of[k] for k in keys])
    res = {k: [] for k in list(Xs) + ['ensemble']}; epochs = {k: [] for k in Xs}
    for f in range(folds):
        te = np.where(fid == f)[0]; tr = np.where(fid != f)[0]; zs = []
        for b, X in Xs.items():
            h, _, be = train(X, P[tr], seed=f); s = scores(h, X); res[b].append(agreement(s, P[te])); zs.append(z(s)); epochs[b].append(be)
        res['ensemble'].append(agreement(np.mean(zs, 0), P[te]))
    return {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), folds=[float(x) for x in v]) for k, v in res.items()}, {k: [int(e) for e in v] for k, v in epochs.items()}

def save_course_format(h, b, member, set_, files, n_pairs, cons, hist, best_ep, cvres):
    name = f'taste_{member}_{set_}_{b}'; folder = MOD / name; folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(model_type='ranknet', version='1.0', model_ids=[BACKBONES[b]], normalize=[True], embed_dim=int(h.net[0].in_features),
               hidden_dim=HID, dropout=DROP, trained_on=dict(dataset=f'qa_final_{set_}', ranking='+'.join(files)))
    torch.save(h.state_dict(), folder / 'weights.pt'); (folder / 'config.json').write_text(json.dumps(cfg, indent=2))
    (folder / 'history.json').write_text(json.dumps(hist))
    try:
        sys.path.insert(0, str(COURSE)); from ranknet import model_card
        state = {k: (list(t.shape), t.detach().flatten().tolist()) for k, t in h.state_dict().items()}
        training = dict(pairs=int(n_pairs), self_consistency=cons, best_epoch=best_ep, cv_agreement=cvres[b]['mean'], early_stopping='best validation loss')
        model_card.write_card(model_card.card_path(folder), model_card.make_card(cfg, state, training))
    except Exception as e:
        print('  (course card not written:', e, ')')
    return name

def main():
    R = {}; final = {}
    for set_ in SETS():
        names, paths = pool(set_)
        Xs = {b: F.embed(b, paths)[:, 0] for b in BACKBONES}
        R[set_] = {}
        for m in MEMBERS:
            P, reps, cons, files = load_rankings(m, set_, names)
            print(f'{set_} {m}: {len(P)} pairs from {files}, {int((P[:, 2] != 0).sum())} strict, self-consistency {cons}')
            cvres, eps = cv(Xs, P)
            best = max(cvres, key=lambda k: cvres[k]['mean'])
            full = {}
            for b, X in Xs.items():
                h, hist, be = train(X, P, seed=0); full[b] = (h, z(scores(h, X)), be, hist)
                save_course_format(h, b, m, set_, files, len(P), cons, hist, be, cvres)
            zs = {b: full[b][1] for b in Xs}; zs['ensemble'] = z(np.mean([zs[b] for b in Xs], 0))
            # learnable? the best variant must beat chance clearly: mean - sd > 0.55
            learnable = cvres[best]['mean'] - cvres[best]['sd'] > 0.55
            source = f'RankNet ({best})'
            if not learnable:
                ranked = set(P[:, 0]) | set(P[:, 1])
                if len(ranked) == len(names):
                    zs['bradley_terry'] = z(bradley_terry(P, len(names))); best = 'bradley_terry'
                    source = 'Bradley-Terry fit of the member\'s own answers (RankNet could not learn this taste)'
            final[(m, set_)] = zs[best]
            R[set_][m] = dict(files=files, pairs=int(len(P)), strict_pairs=int((P[:, 2] != 0).sum()), ties=int((P[:, 2] == 0).sum()),
                              repeats=len(reps), self_consistency=cons, cv=cvres, cv_best_epochs=eps, chosen=best,
                              full_best_epoch={b: full[b][2] for b in Xs},
                              backbone_spearman_on_pool=float(spearmanr(zs['clip_l14_dc'], zs['dinov2_l14']).correlation),
                              train_agreement_full={b: agreement(full[b][1], P) for b in Xs},
                              learnable=bool(learnable), taste_source=source, ceiling=ceiling(cons, len(reps)),
                              duplicate_pairs=int(len(P) - len(set(tuple(sorted(p[:2])) for p in P))))
            print('   CV agreement', {k: round(v['mean'], 3) for k, v in cvres.items()}, '-> chosen', best, '| learnable', learnable)
            out = dict(member=m, set=set_, chosen=best, source=source, learnable=bool(learnable), names=names, taste=[float(v) for v in zs[best]],
                       by_backbone={k: [float(v) for v in zs[k]] for k in zs}, self_consistency=cons, cv_agreement=cvres[best]['mean'] if best in cvres else None)
            json.dump(out, open(SCO / f'taste_{m}_{set_}.json', 'w'))
            # learning curves of the full models
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
            for b in Xs:
                hst = full[b][3]; ax[0].plot([h_['train_loss'] for h_ in hst], label=f'{b} train'); ax[0].plot([h_['val_loss'] for h_ in hst], '--', label=f'{b} val')
                ax[0].axvline(full[b][2], c='k', lw=.6, ls=':'); ax[1].plot([h_['val_agree'] for h_ in hst], label=f'{b} val agreement')
            if cons: ax[1].axhline(cons, c='r', ls=':', label='self-consistency')
            ax[0].set_title(f'{MEMBERS[m]} / {set_}: loss (dotted = kept epoch)'); ax[0].legend(fontsize=7); ax[1].legend(fontsize=7); ax[1].set_title('validation agreement')
            plt.tight_layout(); plt.savefig(OUT / f'curves_{m}_{set_}.png', dpi=110); plt.close()
            extremes(paths, zs[best], OUT / f'extremes_{m}_{set_}.jpg', f'{MEMBERS[m]} - {set_}: top 12 (top row) and bottom 12 (bottom row) by taste ({best})')
        # between members
        ms = list(MEMBERS)
        R[set_]['between_members_spearman'] = {f'{a}~{b}': float(spearmanr(final[(a, set_)], final[(b, set_)]).correlation) for i, a in enumerate(ms) for b in ms[i + 1:]}
        cross = {}
        for a in ms:
            for b in ms:
                P, _, _, _ = load_rankings(b, set_, names)
                cross[f'{a}->{b}'] = (R[set_][a]['cv'][R[set_][a]['chosen']]['mean'] if R[set_][a]['chosen'] in R[set_][a]['cv'] else None) if a == b else agreement(final[(a, set_)], P)
        R[set_]['cross_prediction'] = cross
        print(set_, 'between members', R[set_]['between_members_spearman'])
    # D7: Ruyi's A8 models on our cells and galaxies, tested on Ruyi's own answers here
    sys.path.insert(0, str(COURSE)); from ranknet import model_card
    d7 = {}
    for mname, bks in [('taste_ruyi_clip_datacomp', ['clip_l14_dc']), ('taste_ruyi_dinov2l', ['dinov2_l14']), ('taste_ruyi_dinoB_clipL', ['dinov2_b14', 'clip_l14_dc'])]:
        card = model_card.read_card(COURSE / 'models' / mname / f'{mname}.ranknet.json')
        h = Head(int(card['embed_dim']))
        h.load_state_dict({k: torch.tensor(model_card.decode_array(v)[1], dtype=torch.float32).reshape(model_card.decode_array(v)[0]) for k, v in card['weights'].items()}); h.eval()
        d7[mname] = {}
        for set_ in SETS():
            names, paths = pool(set_); X = np.concatenate([F.embed(b, paths)[:, 0] for b in bks], 1)
            s = scores(h, X); P, _, _, _ = load_rankings('ruyi', set_, names)
            d7[mname][set_] = dict(agreement_with_ruyi_answers_here=agreement(s, P),
                                   spearman_with_ruyi_new_model=float(spearmanr(s, final[('ruyi', set_)]).correlation))
    R['d7_transfer'] = d7; print('D7', json.dumps(d7, indent=0))
    json.dump(R, open(OUT / 'results.json', 'w'), indent=1)
    summary_plot(R)

def extremes(paths, s, out, title, n=12, t=110):
    from PIL import Image, ImageDraw
    o = np.argsort(-s); idx = list(o[:n]) + list(o[-n:][::-1])
    im = Image.new('RGB', (n * t, 2 * t + 26), (5, 6, 10)); d = ImageDraw.Draw(im); d.text((6, 6), title, fill=(240, 220, 120))
    for k, i in enumerate(idx):
        x = F.open_rgb(paths[i]); x.thumbnail((t - 4, t - 4)); im.paste(x, ((k % n) * t + 2, 26 + (k // n) * t + 2))
    im.save(out, quality=88)

def summary_plot(R):
    sets = [x for x in SETS() if x in R]; fig, ax = plt.subplots(1, len(sets), figsize=(6 * len(sets), 4)); ax = np.atleast_1d(ax)
    for a, set_ in zip(ax, sets):
        ms = list(MEMBERS); x = np.arange(len(ms)); w = .2
        for k, (v, col) in enumerate([('clip_l14_dc', '#2b7bd9'), ('dinov2_l14', '#d9822b'), ('ensemble', '#3aa655')]):
            a.bar(x + (k - 1) * w, [R[set_][m]['cv'][v]['mean'] for m in ms], w, yerr=[R[set_][m]['cv'][v]['sd'] for m in ms], color=col, label=v, capsize=3)
        ce = [R[set_][m]['ceiling'] for m in ms]; ic = np.array([c['implied_ceiling'] for c in ce]); lo = np.array([c['implied_ceiling_ci95'][0] for c in ce]); hi = np.array([c['implied_ceiling_ci95'][1] for c in ce])
        a.errorbar(x + 1.75 * w, ic, yerr=[ic - lo, hi - ic], fmt='_', ms=14, c='r', capsize=3, label='ceiling implied by self-consistency (95% CI)')
        a.scatter(x + 1.75 * w, [R[set_][m]['self_consistency'] for m in ms], marker='.', c='r', s=25, label='raw self-consistency')
        a.axhline(.5, c='k', ls=':', lw=.8); a.set_xticks(x); a.set_xticklabels([MEMBERS[m] for m in ms]); a.set_ylim(.3, 1); a.set_title(f'{set_}: 5-fold CV pair agreement'); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / 'd5_agreement.png', dpi=130); plt.close()

if __name__ == '__main__':
    main()
