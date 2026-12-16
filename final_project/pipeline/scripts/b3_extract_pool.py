"""B3: cut a pool of single-cell tiles out of topography/cell_new.

Reuses the detector/cutter of Ruyi's scaleviz/tools/extract_cells.py unchanged,
but instead of baking one fixed 100-tile atlas it writes every accepted tile to
data/pool/cells/ so the models (classifier + RankNets) can choose the atlas.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

FINAL = Path(__file__).resolve().parents[1]
EXT = Path('/Users/wxz/code/course/qa/sci6492-quantitative-aesthetics/final_project/scaleviz/tools/extract_cells.py')
SRC = Path('/Users/wxz/Downloads/topography/cell_new')
OUT = FINAL / 'data' / 'pool' / 'cells'
N_POOL = 320
PER_IMAGE = 2

spec = importlib.util.spec_from_file_location('ec', EXT)
ec = importlib.util.module_from_spec(spec); spec.loader.exec_module(ec)
ec.SRC_DEPTH = Path('/nonexistent')        # cell_new has no depth maps yet -> flat normals

files = sorted(SRC.glob('*.jpg')) + sorted(SRC.glob('*.png'))
cands = []
for n, f in enumerate(files):
    if n % 50 == 0: print(f'{n}/{len(files)} scanned, {len(cands)} candidates', flush=True)
    try: rgb = ec.load(f)
    except Exception as e: print('skip', f.name, e); continue
    fg, bg = ec.foreground(rgb)
    if fg is None: continue
    lum = (rgb * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=2)
    lap = np.abs(ndi.laplace(ndi.gaussian_filter(lum, 1.0)))
    taken = []
    for (y, x, r, _) in ec.blobs(fg):
        if len(taken) >= PER_IMAGE: break
        if any((y-ty)**2 + (x-tx)**2 < (r+tr)**2 for ty, tx, tr in taken): continue
        s = ec.score(rgb, fg, lap, y, x, r)
        if s is None or s < 0.06: continue
        got = ec.cut(rgb, fg, y, x, r)
        if got is None: continue
        tile, alpha, R = got
        taken.append((y, x, r))
        cands.append(dict(score=float(s), src=f.name, y=y, x=x, r=float(r), tile=tile))

# best tile of every photograph first, then second tiles, until N_POOL
cands.sort(key=lambda c: -c['score'])
first, seen, rest = [], set(), []
for c in cands:
    (rest if c['src'] in seen else first).append(c); seen.add(c['src'])
pool = (first + rest)[:N_POOL]
OUT.mkdir(parents=True, exist_ok=True)
for p in OUT.glob('*.png'): p.unlink()
meta = []
for i, c in enumerate(pool):
    name = f'tile_{i:04d}.png'
    Image.fromarray(c['tile'], 'RGBA').save(OUT / name)
    t = c['tile'].astype(np.float32) / 255; a = t[..., 3]; w = max(float(a.sum()), 1e-6)
    mean = [round(float((t[..., k] * a).sum() / w), 4) for k in range(3)]
    meta.append(dict(id=name, src=c['src'], y=c['y'], x=c['x'], r=round(c['r'], 2),
                     score=round(c['score'], 4), mean=mean))
(OUT.parent / 'cells_pool.json').write_text(json.dumps(meta, indent=1))
print(f'{len(cands)} candidates from {len(seen)} photos -> pool {len(pool)} '
      f'({len(first)} photos with >=1 tile)')
