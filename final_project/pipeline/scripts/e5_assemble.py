"""E1, E2, E4, E5: the models select and assemble one world per member (R3, R8, R9).

For every member:
  cells (E1)  candidates = the 520-tile pool (320 round B3 tiles + 200 link-shaped
              B3b tiles). The classifier sets each tile's role (link if
              P(link) >= 0.5, the decision threshold it was tested at). The river
              needs link tissue, so a fixed quota is reserved: N_LINK = 36 of 144
              (25%); the other 108 are node tiles. WITHIN each role the member's
              taste model chooses: highest taste first, at most 2 tiles per source
              photograph (so one slide cannot fill a tissue). The quota is the one
              hand-set number; taste and classifier decide everything else.
  galaxy (E2) the member's top-taste image among the 48 galaxy candidates; its
              fields are re-extracted with the V8 extractor (tools/extract_fields.py,
              unchanged except for its input/output paths). The river reference is
              shared by all worlds (river_ref.jpg, the V8 one), so the river shape is
              constant and only what it is made of changes.
  atlas (E4)  12 x 12 x 128 px RGBA, cells.json in V8 format + roles/p_link/taste.
              No normal map: the cell_new photographs have no depth maps (WORLDS.md:
              absent -> flat). Hue grouping is done by the frontend (content.js
              tilesByHue, inside each role subset).
  decisions (E5) decisions.json: every tile's taste rank, P(link), role and a
              one-sentence reason; the galaxy, its rank and runners-up; model cards.
Writes scaleviz/public/worlds/<member>/ and updates worlds/index.json.
"""
import json, math, re, shutil, sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent)); import d4_ranknet as R

FINAL = Path(__file__).resolve().parents[1]; D = FINAL / 'data'
SV = Path('/Users/wxz/code/course/qa/sci6492-quantitative-aesthetics/final_project/scaleviz'); W = SV / 'public' / 'worlds'
COLS = ROWS = 12; N = COLS * ROWS; N_LINK = 36; N_NODE = N - N_LINK; TILE = 128; PER_SRC = 2
BLURB = {
    'xiaozao': "Xiaozao's taste model favours saturated red and orange fluorescence with ragged, irregular outlines, and turns away from grey electron and phase-contrast images.",
    'hongyuyue': "Hongyu's taste model favours soft, glowing, saturated round cells, and dislikes textured grey sections - it is the taste that pulls hardest against the river's link tiles.",
    'ruyi': "Ruyi's taste model favours smooth, solid, simple single bodies - even grey ones - and turns away from busy, striped tissue sections; her galaxy is chosen straight from her own answers, because no feature model could learn that taste.",
}

def rel_src(p):
    p = Path(p); return f'{p.parent.name}/{p.name}'

# The V8 extractor stretches the glow with a fixed exponent (d ** 1.45) after
# normalising to the brightest pixel. A galaxy with a small bright core in a dark
# frame (Ruyi's galaxy_0491) then puts nearly all its density - and so all the
# additive points - on the core, which renders as one over-bright blob. Rule, the
# same for every world: keep V8's exponent 1.45 unless the mean feathered glow
# would fall below GLOW_TARGET; then lower the exponent (not below 0.35) until it
# reaches it, so the points spread over the arms instead of piling on the core.
# 0.15 is about where Xiaozao's and Hongyu's galaxies sit at 1.45 (0.19, 0.16).
GLOW_TARGET = 0.15
GLOW_RULE = 'glow exponent lowered from 1.45 only if needed so the mean glow is at least 0.15 (e5_assemble.extract_galaxy_fields)'
GLOW_PATCH = """
_dn = d.copy()
_yy = np.linspace(-1, 1, lum.shape[0])[:, None]; _xx = np.linspace(-1, 1, lum.shape[1])[None, :]
_fe = np.clip(np.minimum(1 - np.abs(_yy), 1 - np.abs(_xx)) / 0.18, 0, 1) ** 1.5
if GLOW_TARGET is None:
    GLOW_GAMMA = 1.45
else:
    _lo, _hi = 0.35, 1.45
    if float((np.power(_dn, _hi) * _fe).mean()) >= GLOW_TARGET: GLOW_GAMMA = _hi
    else:
        for _ in range(40):
            _mid = (_lo + _hi) / 2
            if float((np.power(_dn, _mid) * _fe).mean()) < GLOW_TARGET: _hi = _mid
            else: _lo = _mid
        GLOW_GAMMA = (_lo + _hi) / 2
GLOW_MEAN = float((np.power(_dn, GLOW_GAMMA) * _fe).mean())
print(f"glow exponent {GLOW_GAMMA:.3f} mean {GLOW_MEAN:.4f}")
d = np.power(d, GLOW_GAMMA)
"""

def glow_target():
    return GLOW_TARGET

def extract_galaxy_fields(img, out):
    """run tools/extract_fields.py with the galaxy input and the output folder redirected"""
    g = _run_extract(img, out, glow_target())
    return g['_log']

def _run_extract(img, out, target):
    src = (SV / 'tools' / 'extract_fields.py').read_text()
    assert src.count('d = np.power(d, 1.45)') == 1, 'extract_fields.py changed - glow patch point not found'
    src = src.replace('d = np.power(d, 1.45)', GLOW_PATCH)
    src2 = src.replace('os.path.join(REFS, "galaxy_ref.jpg")', repr(str(img)))
    src2 = re.sub(r'^OUT = .*$', f'OUT = {str(out)!r}', src2, count=1, flags=re.M)
    assert src2.count(repr(str(img))) == 1 and f'OUT = {str(out)!r}' in src2, 'extract_fields.py changed - patch points not found'
    out.mkdir(parents=True, exist_ok=True)
    g = dict(__file__=str(SV / 'tools' / 'extract_fields.py'), __name__='__main__', GLOW_TARGET=target)
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(compile(src2, 'extract_fields(patched)', 'exec'), g)
    g['_log'] = buf.getvalue(); return g

def main():
    res_c = json.load(open(FINAL / 'report' / 'classifier' / 'results.json')); res_r = json.load(open(FINAL / 'report' / 'ranknet' / 'results.json'))
    clf = json.load(open(FINAL / 'models' / 'classifier' / 'node_link.json')); pl = json.load(open(D / 'scores' / 'plink.json'))
    names, paths = R.pool('cells'); n_pool = len(names)
    meta_t = {t['id']: dict(t, src_path=f"/Users/wxz/Downloads/topography/cell_new/{t['src']}", family='round cell (B3)') for t in json.load(open(D / 'pool' / 'cells_pool.json'))}
    meta_t.update({t['id']: dict(t, family='link-shaped cut (B3b)') for t in json.load(open(D / 'pool' / 'link_tiles.json'))})
    P = np.array([pl[p]['p_link'] for p in paths]); role = np.where(P >= .5, 'link', 'node')
    gnames, gpaths = R.pool('galaxy')
    index = json.loads((W / 'index.json').read_text()); log = {}
    for m, label in R.MEMBERS.items():
        tc = json.load(open(D / 'scores' / f'taste_{m}_cells.json')); assert tc['names'] == names, 'taste file is stale (pool changed)'
        t = np.array(tc['taste']); rank_all = np.empty(n_pool, int); rank_all[np.argsort(-t)] = np.arange(1, n_pool + 1)
        picked, per_src = {'node': [], 'link': []}, Counter()
        for i in np.argsort(-t):
            r = role[i]; cap = N_LINK if r == 'link' else N_NODE
            src = meta_t[names[i]]['src_path']
            if len(picked[r]) >= cap or per_src[src] >= PER_SRC: continue
            picked[r].append(int(i)); per_src[src] += 1
        assert len(picked['link']) == N_LINK and len(picked['node']) == N_NODE, (m, {k: len(v) for k, v in picked.items()})
        n_role = Counter(role.tolist()); rank_role = {}
        for r in ('node', 'link'):
            idx = np.where(role == r)[0]; o = idx[np.argsort(-t[idx])]
            rank_role.update({int(i): k + 1 for k, i in enumerate(o)})
        order = picked['node'] + picked['link']
        # --- atlas + cells.json
        out = W / m; (out / 'cells').mkdir(parents=True, exist_ok=True)
        atlas = Image.new('RGBA', (COLS * TILE, ROWS * TILE), (0, 0, 0, 0)); means = []
        for k, i in enumerate(order):
            tile = Image.open(paths[i]).convert('RGBA'); assert tile.size == (TILE, TILE)
            atlas.paste(tile, ((k % COLS) * TILE, (k // COLS) * TILE)); means.append(meta_t[names[i]]['mean'])
        atlas.save(out / 'cells' / 'cell_atlas.png', optimize=True)
        if (out / 'cells' / 'cell_normal.png').exists(): (out / 'cells' / 'cell_normal.png').unlink()
        cj = dict(tile=TILE, cols=COLS, rows=ROWS, count=N, means=means, sources=[rel_src(meta_t[names[i]]['src_path']) for i in order],
                  scores=[round(float(meta_t[names[i]]['score']), 4) for i in order], roles=[str(role[i]) for i in order],
                  p_link=[round(float(P[i]), 4) for i in order], taste=[round(float(t[i]), 4) for i in order])
        (out / 'cells' / 'cells.json').write_text(json.dumps(cj))
        # --- galaxy
        tg = json.load(open(D / 'scores' / f'taste_{m}_galaxy.json')); assert tg['names'] == gnames
        gt = np.array(tg['taste']); go = np.argsort(-gt); gi = int(go[0])
        flog = extract_galaxy_fields(gpaths[gi], out / 'fields')
        # river: shared, copied from V8 (the patched extractor also rewrote it from the same river_ref.jpg)
        for f in ['river_mask.bin', 'river_dist.bin', 'river_spine.json']:
            a, b = (SV / 'public' / 'fields' / f).read_bytes(), (out / 'fields' / f).read_bytes()
            if a != b: print(f'  note: {f} differs from V8 copy ({len(a)} vs {len(b)} bytes) - using V8 copy'); (out / 'fields' / f).write_bytes(a)
        g = Image.open(gpaths[gi]).convert('RGB'); g.thumbnail((640, 640)); g.save(out / 'galaxy.jpg', quality=88)
        # --- decisions.json
        rr = res_r['cells'][m]; rg = res_r['galaxy'][m]
        def card(r, set_):
            ch = r['chosen']; name = f'taste_{m}_{set_}_{ch}' if ch in ('clip_l14_dc', 'dinov2_l14') else (f'taste_{m}_{set_}_ensemble' if ch == 'ensemble' else f'bradley_terry_{m}_{set_}')
            bk = {'clip_l14_dc': 'CLIP ViT-L/14 datacomp', 'dinov2_l14': 'DINOv2 ViT-L/14', 'ensemble': 'CLIP ViT-L/14 + DINOv2 ViT-L/14 (mean of z-scores)',
                  'bradley_terry': 'none - fitted on the answers directly'}[ch]
            return dict(name=name, backbone=bk, val_agreement=(r['cv'][ch]['mean'] if ch in r['cv'] else None), self_consistency=r['self_consistency'],
                        ceiling=r['ceiling']['implied_ceiling'] if r.get('ceiling') else None, pairs=r['pairs'], learnable=r.get('learnable', True),
                        note=r.get('taste_source', ''))
        cells = []
        for k, i in enumerate(order):
            r = str(role[i]); fam = meta_t[names[i]]['family']
            use = 'laid along the river (link tissue)' if r == 'link' else 'grows the cell tissue and the river hubs (node tissue)'
            reason = (f"{label}'s taste ranks it {rank_role[i]} of {n_role[r]} {r} candidates (z {t[i]:+.2f}); "
                      f"the classifier reads it as {r.upper()} (P(link) {P[i]:.2f}), so it {use}.")
            cells.append(dict(tile=k, id=names[i], source=rel_src(meta_t[names[i]]['src_path']), family=fam, taste=round(float(t[i]), 4),
                              taste_rank=int(rank_all[i]), of=n_pool, role_rank=rank_role[i], role_of=n_role[r], p_link=round(float(P[i]), 4), role=r, reason=reason))
        how = 'the Bradley-Terry fit of her own answers' if tg['chosen'] == 'bradley_terry' else f"{label}'s galaxy taste model"
        dec = dict(schema='qa-final.decisions/1', world=m, member=label, placeholder=False,
                   models=dict(classifier=dict(name='node_link', backbone='CLIP ViT-B/32 datacomp + logistic regression', cv_auc=res_c['cv'][clf['backbone']][f"aug=True,C={float(clf['C'])}"]['auc'],
                                               test_auc=clf['cv']['test_auc'], test_within_scale_auc=clf['cv']['test_within_scale_auc'],
                                               note='trained on 474 images labelled node / link by Xiaozao across cell, river and galaxy; role = link if P(link) >= 0.5'),
                               taste_cells=card(rr, 'cells'), taste_galaxy=card(rg, 'galaxy')),
                   galaxy=dict(chosen=gnames[gi], image='galaxy.jpg', glow_rule=GLOW_RULE, taste=round(float(gt[gi]), 4), rank=1, of=len(gnames),
                               runners_up=[gnames[j] for j in go[1:4]],
                               reason=f'Ranked first of {len(gnames)} galaxy candidates by {how}; its light becomes the star field.'),
                   cells=cells,
                   summary=dict(n_cells=N, n_link=N_LINK, n_node=N_NODE, pool=n_pool, link_quota=f'{N_LINK} of {N} tiles reserved for link-role tiles (river)',
                                families=dict(Counter(c['family'] for c in cells)), mean_taste_rank=float(np.mean([c['taste_rank'] for c in cells])),
                                distinct_sources=len({c['source'] for c in cells})))
        (out / 'decisions.json').write_text(json.dumps(dec, indent=1))
        log[m] = dec['summary'] | dict(galaxy=gnames[gi], link_candidates=n_role['link'],
                                       median_rank_node=float(np.median([c['role_rank'] for c in cells if c['role'] == 'node'])),
                                       median_rank_link=float(np.median([c['role_rank'] for c in cells if c['role'] == 'link'])))
        worlds = [w for w in index['worlds'] if w['id'] != m]; worlds.append(dict(id=m, label=f"{label}'s world", member=label, blurb=BLURB[m])); index['worlds'] = worlds
        print(m, json.dumps(log[m]))
    ids = ['default'] + list(R.MEMBERS); index['worlds'].sort(key=lambda w: ids.index(w['id']) if w['id'] in ids else 99)
    (W / 'index.json').write_text(json.dumps(index, indent=1))
    # overlap between worlds
    sets = {m: set(c['id'] for c in json.load(open(W / m / 'decisions.json'))['cells']) for m in R.MEMBERS}
    ms = list(R.MEMBERS); ov = {f'{a}~{b}': len(sets[a] & sets[b]) for i, a in enumerate(ms) for b in ms[i + 1:]}
    json.dump(dict(worlds=log, overlap_tiles=ov), open(FINAL / 'report' / 'e5_assembly.json', 'w'), indent=1); print('overlap', ov)
    sheet(ms)
    # river (e6_river.py): keep each member's river in the rebuilt worlds
    if (FINAL / 'handoff' / 'river_package' / 'rivers.json').exists():
        import e6_river; e6_river.add_to_worlds()

def sheet(ms, t=40):
    im = Image.new('RGB', (len(ms) * (COLS * t + 20) + 20 + len(ms) * 0, ROWS * t + 260), (5, 6, 10))
    from PIL import ImageDraw; d = ImageDraw.Draw(im)
    for k, m in enumerate(ms):
        x0 = 20 + k * (COLS * t + 20); a = Image.open(W / m / 'cells' / 'cell_atlas.png').resize((COLS * t, ROWS * t))
        bg = Image.new('RGB', a.size, (5, 6, 10)); bg.paste(a, mask=a.split()[3]); im.paste(bg, (x0, 30)); d.text((x0, 8), f'{R.MEMBERS[m]}: 108 node (top 9 rows) + 36 link (bottom 3)', fill=(240, 220, 120))
        g = Image.open(W / m / 'galaxy.jpg'); g.thumbnail((COLS * t, 210)); im.paste(g, (x0, 40 + ROWS * t))
    im.save(FINAL / 'report' / 'figs' / 'e5_worlds.jpg', quality=88)

if __name__ == '__main__':
    main()
