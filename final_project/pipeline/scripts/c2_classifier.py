"""Step 2a - node vs link classifier: B8 split, B9 dataset check, C1-C5.

Data      data/semantic/labels_xiaozao.json (single annotator, U5), node / link only
          ("neither" = excluded). Scale and background from data/manifest.csv.
Groups    near-duplicate clusters (manifest 'near-duplicate of X') share a group,
          so a picture and its re-crop never sit on both sides of a split.
B8        20% held-out TEST set, stratified by scale x label, grouped. Never
          used for any choice; touched once at the end.
C1        three frozen backbones (course A5 set): CLIP ViT-B/32 datacomp,
          DINOv2 ViT-B/14, ResNet-50 ImageNet, each + a linear head
          (logistic regression, class_weight=balanced).
C2        augmentation = 8 cached views per training image (orig, grayscale,
          inverted, flip+rot90, 4 random crop/rotate/jitter). Evaluation uses
          the original view only. Ablation: same head trained on view 0 only.
C3        5-fold grouped CV on the 80% (accuracy, balanced accuracy, AUC,
          confusion), then the chosen config refit on the 80% and scored on TEST.
          Subgroups: scale x background (6). Key number: WITHIN-SCALE AUC -
          because label and scale are correlated in the data (meso is mostly
          link, macro/micro mostly node), a model could score well by
          recognising the scale. Within-scale AUC cannot be earned that way.
C4        confounds: (a) a scale-only and a background-only baseline (predict
          the label from scale / background alone); (b) a linear probe for
          scale on the same features, and the angle between the node/link
          direction and the scale directions; (c) correlation of P(link) with
          mean luminance; (d) invariance: does the prediction survive
          grayscale and inversion of the TEST images.
C5        choice of backbone: highest mean within-scale CV AUC, ties broken by
          the worst subgroup; written to results.json with the reason.
Outputs   report/classifier/*.png, report/classifier/results.json
"""
import csv, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent)); import f1_embed as F
FINAL = Path(__file__).resolve().parents[1]; D = FINAL / 'data'; OUT = FINAL / 'report' / 'classifier'; OUT.mkdir(parents=True, exist_ok=True)
BACKBONES = {'clip_b32_dc': 'CLIP ViT-B/32 (datacomp)', 'dinov2_b14': 'DINOv2 ViT-B/14', 'resnet50': 'ResNet-50 (ImageNet)'}
CS = [0.03, 0.1, 0.3, 1.0, 3.0]
SCALES = ['micro', 'meso', 'macro']

# ---------------------------------------------------------------- data
def load_data():
    L = json.load(open(D / 'semantic' / 'labels_xiaozao.json'))
    cand = {c['id']: c for c in json.load(open(D / 'semantic' / 'candidates.json'))}
    man = {r['path']: r for r in csv.DictReader(open(D / 'manifest.csv'))}
    # near-duplicate groups (union-find over manifest notes, keyed by file name within a folder)
    parent = {}
    def find(x):
        while parent.get(x, x) != x: x = parent[x]
        return x
    for r in man.values():
        m = re.match(r'near-duplicate of (.+)', r['excluded'])
        if m:
            a = r['path']; b = str(Path(r['path']).parent / m.group(1)); parent[find(a)] = find(b)
    rows = []
    for k, v in L.items():
        if v not in ('node', 'link'): continue
        c = cand[k]; p = c['path']; r = man.get(p, {})
        rows.append(dict(id=k, path=p, y=int(v == 'link'), scale=c['scale'], bg=r.get('background') or 'dark', group=find(p),
                         source='supplement' if k.startswith('supplement') else k.split('/')[0]))
    return rows

def lum(p):
    a = np.asarray(F.open_rgb(p).resize((64, 64)), np.float32) / 255
    return float((0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).mean())

# ---------------------------------------------------------------- model
def fit(X8, y, C, aug=True):
    if aug: Xt = X8.reshape(-1, X8.shape[-1]); yt = np.repeat(y, X8.shape[1])
    else: Xt = X8[:, 0]; yt = y
    return LogisticRegression(C=C, class_weight='balanced', max_iter=5000).fit(Xt, yt)

def within_scale_auc(p, y, sc):
    out = {}
    for s in SCALES:
        m = sc == s
        if m.sum() and len(set(y[m])) == 2: out[s] = roc_auc_score(y[m], p[m])
    return out

def metrics(p, y, sc, bg):
    pred = (p >= .5).astype(int)
    ws = within_scale_auc(p, y, sc)
    sub = {}
    for s in SCALES:
        for b in ['dark', 'light']:
            m = (sc == s) & (bg == b)
            if m.sum(): sub[f'{s}/{b}'] = dict(n=int(m.sum()), acc=float(accuracy_score(y[m], pred[m])),
                                              n_node=int((y[m] == 0).sum()), n_link=int((y[m] == 1).sum()))
    return dict(acc=float(accuracy_score(y, pred)), bacc=float(balanced_accuracy_score(y, pred)), auc=float(roc_auc_score(y, p)),
                within_scale_auc={k: float(v) for k, v in ws.items()}, within_scale_auc_mean=float(np.mean(list(ws.values()))),
                confusion=confusion_matrix(y, pred).tolist(), subgroups=sub)

def cv_predict(X8, y, groups, strat, C, aug=True, seed=0):
    p = np.zeros(len(y)); fold = np.zeros(len(y), int)
    for f, (tr, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X8, strat, groups)):
        p[va] = fit(X8[tr], y[tr], C, aug).predict_proba(X8[va, 0])[:, 1]; fold[va] = f
    return p, fold

# ---------------------------------------------------------------- main
def main():
    rows = load_data(); N = len(rows)
    y = np.array([r['y'] for r in rows]); sc = np.array([r['scale'] for r in rows]); bg = np.array([r['bg'] for r in rows])
    groups = np.array([r['group'] for r in rows]); strat = np.array([f"{r['scale']}_{r['y']}" for r in rows])
    R = dict(n=N, counts={f'{s}/{"link" if l else "node"}': int(((sc == s) & (y == l)).sum()) for s in SCALES for l in (0, 1)},
             counts_bg={f'{s}/{b}': int(((sc == s) & (bg == b)).sum()) for s in SCALES for b in ('dark', 'light')},
             n_groups=int(len(set(groups))), sources=dict(Counter(r['source'] for r in rows)))
    print('data', R['counts'], 'groups', R['n_groups'])

    # B8: held-out test split (one fold of a 5-fold stratified grouped split)
    tr_idx, te_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(np.zeros(N), strat, groups))
    assert not set(groups[tr_idx]) & set(groups[te_idx])
    R['split'] = dict(train=len(tr_idx), test=len(te_idx), test_counts=dict(Counter(strat[te_idx])))
    json.dump(dict(train=[rows[i]['id'] for i in tr_idx], test=[rows[i]['id'] for i in te_idx]), open(OUT / 'split.json', 'w'), indent=0)

    feats = {b: F.embed(b, [r['path'] for r in rows], views=8) for b in BACKBONES}
    lums = np.array([lum(r['path']) for r in rows])

    # B9: is the dataset organised by label, or by scale / background?
    from sklearn.decomposition import PCA
    import umap
    Z = feats['clip_b32_dc'][:, 0]
    U = umap.UMAP(random_state=0, n_neighbors=15, min_dist=.2).fit_transform(Z)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for a, (name, vals, cmap) in zip(ax, [('label (node / link)', np.where(y, 'link', 'node'), {'node': '#d9822b', 'link': '#2b7bd9'}),
                                          ('scale', sc, {'micro': '#3aa655', 'meso': '#2b7bd9', 'macro': '#8e44ad'}),
                                          ('background', bg, {'dark': '#333333', 'light': '#d9b82b'})]):
        for k, col in cmap.items():
            m = vals == k; a.scatter(U[m, 0], U[m, 1], s=9, c=col, label=f'{k} ({m.sum()})', alpha=.75)
        a.set_title(f'UMAP of CLIP ViT-B/32 features, coloured by {name}'); a.legend(fontsize=8); a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(OUT / 'b9_umap.png', dpi=130); plt.close()
    # how linearly decodable is each factor? (5-fold, balanced accuracy)
    dec = {}
    for b in BACKBONES:
        X = feats[b][:, 0]; dec[b] = {}
        for name, t in [('label', y), ('scale', sc), ('background', bg)]:
            acc = []
            for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(X, t, groups):
                acc.append(balanced_accuracy_score(t[va], LogisticRegression(C=1, max_iter=5000, class_weight='balanced').fit(X[tr], t[tr]).predict(X[va])))
            dec[b][name] = float(np.mean(acc))
    R['b9_decodability_bacc'] = dec
    print('B9 decodability', dec)

    # C1-C3: CV on the training 80%, per backbone, per C, with and without augmentation
    Rtr = {}
    for b in BACKBONES:
        X8 = feats[b][tr_idx]; yt = y[tr_idx]
        best = None
        for aug in (True, False):
            for C in CS:
                p, _ = cv_predict(X8, yt, groups[tr_idx], strat[tr_idx], C, aug)
                m = metrics(p, yt, sc[tr_idx], bg[tr_idx]); key = f'aug={aug},C={C}'
                Rtr.setdefault(b, {})[key] = dict(auc=m['auc'], bacc=m['bacc'], ws=m['within_scale_auc_mean'],
                                                  worst_sub=min(v['acc'] for v in m['subgroups'].values() if v['n'] >= 8))
                if aug and (best is None or m['within_scale_auc_mean'] > best[1]['within_scale_auc_mean'] + 1e-9): best = (C, m, p)
        Rtr[b]['best_aug'] = dict(C=best[0], **{k: best[1][k] for k in ('acc', 'bacc', 'auc', 'within_scale_auc', 'within_scale_auc_mean', 'confusion', 'subgroups')})
        print(b, 'best C', best[0], 'CV auc %.3f within-scale %.3f bacc %.3f' % (best[1]['auc'], best[1]['within_scale_auc_mean'], best[1]['bacc']))
    R['cv'] = Rtr

    # C5: choose backbone
    def worst(b): return min(v['acc'] for v in Rtr[b]['best_aug']['subgroups'].values() if v['n'] >= 8)
    ranked = sorted(BACKBONES, key=lambda b: (-round(Rtr[b]['best_aug']['within_scale_auc_mean'], 3), -worst(b)))
    chosen = ranked[0]; Cbest = Rtr[chosen]['best_aug']['C']
    R['c5'] = dict(chosen=chosen, C=Cbest, ranking=[dict(backbone=b, within_scale_auc=Rtr[b]['best_aug']['within_scale_auc_mean'],
                                                       auc=Rtr[b]['best_aug']['auc'], worst_subgroup_acc=worst(b)) for b in ranked],
                   rule='highest mean within-scale CV AUC (augmented), ties by worst subgroup accuracy')
    print('C5 chosen', chosen, 'C', Cbest)

    # C3 test: refit chosen config on all of the 80%, score the 20% once
    X8 = feats[chosen]
    clf = fit(X8[tr_idx], y[tr_idx], Cbest, True)
    pt = clf.predict_proba(X8[te_idx, 0])[:, 1]
    R['test'] = metrics(pt, y[te_idx], sc[te_idx], bg[te_idx])
    # ablation on test: no augmentation
    pt_na = fit(X8[tr_idx], y[tr_idx], Cbest, False).predict_proba(X8[te_idx, 0])[:, 1]
    R['test_no_aug'] = {k: v for k, v in metrics(pt_na, y[te_idx], sc[te_idx], bg[te_idx]).items() if k != 'subgroups'}
    print('TEST', {k: R['test'][k] for k in ('acc', 'bacc', 'auc', 'within_scale_auc_mean')})

    # C4 confounds (on the TEST set, chosen model)
    yte, ste, bte = y[te_idx], sc[te_idx], bg[te_idx]
    def baseline(attr_tr, attr_te):
        rate = {a: y[tr_idx][attr_tr == a].mean() for a in set(attr_tr)}
        s = np.array([rate.get(a, .5) for a in attr_te]); return dict(auc=float(roc_auc_score(yte, s)), bacc=float(balanced_accuracy_score(yte, (s >= .5).astype(int))))
    c4 = dict(scale_only_baseline=baseline(sc[tr_idx], ste), background_only_baseline=baseline(bg[tr_idx], bte))
    # scale probe and angle between directions
    probe = LogisticRegression(C=1, max_iter=5000, class_weight='balanced').fit(X8[tr_idx, 0], sc[tr_idx])
    c4['scale_probe_test_bacc'] = float(balanced_accuracy_score(ste, probe.predict(X8[te_idx, 0])))
    w = clf.coef_[0] / np.linalg.norm(clf.coef_[0])
    c4['cos_link_direction_vs_scale_directions'] = {s: float(w @ (v / np.linalg.norm(v))) for s, v in zip(probe.classes_, probe.coef_)}
    # luminance
    from scipy.stats import spearmanr
    c4['spearman_plink_vs_luminance'] = float(spearmanr(pt, lums[te_idx]).correlation)
    c4['spearman_label_vs_luminance'] = float(spearmanr(yte, lums[te_idx]).correlation)
    c4['spearman_plink_vs_luminance_within_class'] = {('link' if l else 'node'): float(spearmanr(pt[yte == l], lums[te_idx][yte == l]).correlation) for l in (0, 1)}
    # invariance to grayscale (view 1) and inversion (view 2)
    for k, name in [(1, 'grayscale'), (2, 'inverted')]:
        pv = clf.predict_proba(X8[te_idx, k])[:, 1]
        c4[f'agreement_with_{name}'] = float(((pv >= .5) == (pt >= .5)).mean()); c4[f'auc_on_{name}'] = float(roc_auc_score(yte, pv))
        pv_na = fit(X8[tr_idx], y[tr_idx], Cbest, False).predict_proba(X8[te_idx, k])[:, 1]
        c4[f'auc_on_{name}_no_aug'] = float(roc_auc_score(yte, pv_na))
    # luminance again, but stratified (pooled correlations mix scales - Simpson's paradox);
    # out-of-fold predictions over ALL labelled images, chosen config
    p_oof, fold_oof = cv_predict(X8, y, groups, strat, Cbest, True, seed=7)
    strat_l = {}
    for s_ in SCALES:
        for l in (0, 1):
            m = (sc == s_) & (y == l)
            strat_l[f'{s_}/{"link" if l else "node"}'] = dict(n=int(m.sum()), rho_plink_lum=float(spearmanr(p_oof[m], lums[m]).correlation),
                                                             mean_plink=float(p_oof[m].mean()))
    c4['luminance_stratified_oof'] = strat_l
    c4['oof_auc_all'] = float(roc_auc_score(y, p_oof)); c4['oof_within_scale_auc'] = within_scale_auc(p_oof, y, sc)
    json.dump(dict(ids=[r['id'] for r in rows], paths=[r['path'] for r in rows], y=y.tolist(), p_oof=p_oof.tolist(), fold=fold_oof.tolist(),
                   groups=groups.tolist(), backbone=chosen, C=Cbest), open(OUT / 'oof.json', 'w'))
    R['c4'] = c4; print('C4', json.dumps(c4, indent=0))

    # figures: ROC (test) per backbone refit on 80%, subgroup bars, confusion
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for b in BACKBONES:
        pb = fit(feats[b][tr_idx], y[tr_idx], Rtr[b]['best_aug']['C'], True).predict_proba(feats[b][te_idx, 0])[:, 1]
        fpr, tpr, _ = roc_curve(yte, pb); ax[0].plot(fpr, tpr, label=f'{BACKBONES[b]}  AUC {roc_auc_score(yte, pb):.3f}', lw=2 if b == chosen else 1)
        R.setdefault('test_by_backbone', {})[b] = metrics(pb, yte, ste, bte)['within_scale_auc_mean']
    ax[0].plot([0, 1], [0, 1], 'k:', lw=.8); ax[0].set_title('TEST ROC, node vs link'); ax[0].set_xlabel('false positive rate'); ax[0].set_ylabel('true positive rate'); ax[0].legend(fontsize=8)
    subs = R['test']['subgroups']; ks = list(subs)
    ax[1].bar(range(len(ks)), [subs[k]['acc'] for k in ks], color=['#3aa655', '#3aa655', '#2b7bd9', '#2b7bd9', '#8e44ad', '#8e44ad'][:len(ks)])
    for i, k in enumerate(ks): ax[1].text(i, subs[k]['acc'] + .01, f"n={subs[k]['n']}\n{subs[k]['n_node']}N/{subs[k]['n_link']}L", ha='center', fontsize=7)
    ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels(ks, rotation=30, fontsize=8); ax[1].set_ylim(0, 1.1); ax[1].axhline(.5, ls=':', c='k', lw=.8)
    ax[1].set_title(f'TEST accuracy by scale x background ({BACKBONES[chosen]})')
    cm = np.array(R['test']['confusion']); ax[2].imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2): ax[2].text(j, i, cm[i, j], ha='center', va='center', fontsize=14)
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(['pred node', 'pred link']); ax[2].set_yticks([0, 1]); ax[2].set_yticklabels(['true node', 'true link']); ax[2].set_title('TEST confusion')
    plt.tight_layout(); plt.savefig(OUT / 'c3_test.png', dpi=130); plt.close()

    # contact sheet: test errors (what the bias gets wrong)
    err = [i for i, p in zip(te_idx, pt) if (p >= .5) != y[i]]
    sheet(err, rows, {i: p for i, p in zip(te_idx, pt)}, OUT / 'c3_test_errors.jpg', 'TEST errors: true label / P(link)')
    json.dump(R, open(OUT / 'results.json', 'w'), indent=1)
    print('wrote', OUT / 'results.json')

def sheet(idx, rows, P, out, title, s=150, cols=10):
    from PIL import ImageDraw
    n = max(1, len(idx)); H = (n + cols - 1) // cols
    im = Image.new('RGB', (cols * s, H * s + 30), (16, 16, 20)); d = ImageDraw.Draw(im); d.text((8, 8), title, fill=(240, 220, 120))
    for k, i in enumerate(idx):
        t = F.open_rgb(rows[i]['path']); t.thumbnail((s - 6, s - 22)); x, y0 = (k % cols) * s, 30 + (k // cols) * s
        im.paste(t, (x + 3, y0 + 3)); d.text((x + 4, y0 + s - 17), f"{'link' if rows[i]['y'] else 'node'} {rows[i]['scale']} P={P[i]:.2f}", fill=(255, 255, 255))
    im.save(out, quality=88)

if __name__ == '__main__':
    main()
