"""D1: pick the ranking set - 120 representative cell tiles out of the 320 pool.

Follows the course RankNet guide's Sampler idea: cluster by a model's vectors
and take a few images from every cluster - its most typical one and the ones
most different from it - so the set is small enough to see each image several
times (300 pairs ~ 2.5 x 120 images) yet covers the whole pool. The trained
RankNet then scores all 320 tiles.

Tiles are composited on the piece's background colour (#05060a) before
embedding, since that is how they are seen.
"""
import json
from pathlib import Path
import numpy as np, torch, open_clip
from PIL import Image
from sklearn.cluster import KMeans

FINAL = Path(__file__).resolve().parents[1]; POOL = FINAL / 'data' / 'pool'
N, K, PER = 120, 40, 3
tiles = json.loads((POOL / 'cells_pool.json').read_text())

m, _, pre = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); m = m.to('mps').eval()
def on_bg(p):
    t = Image.open(p).convert('RGBA'); bg = Image.new('RGBA', t.size, (5, 6, 10, 255))
    return Image.alpha_composite(bg, t).convert('RGB')
with torch.no_grad():
    E = []
    for i in range(0, len(tiles), 64):
        x = torch.stack([pre(on_bg(POOL / 'cells' / t['id'])) for t in tiles[i:i+64]]).to('mps')
        E.append(torch.nn.functional.normalize(m.encode_image(x), dim=-1).cpu())
E = torch.cat(E).numpy()

km = KMeans(K, n_init=10, random_state=0).fit(E)
picked = []
for c in range(K):
    idx = np.where(km.labels_ == c)[0]
    if not len(idx): continue
    d = np.linalg.norm(E[idx] - km.cluster_centers_[c], axis=1)
    typical = idx[d.argmin()]; sel = [typical]
    # then the members most different from what is already chosen
    while len(sel) < min(PER, len(idx)):
        rest = [i for i in idx if i not in sel]
        far = max(rest, key=lambda i: min(np.linalg.norm(E[i] - E[j]) for j in sel))
        sel.append(far)
    picked += [int(i) for i in sel]
# small clusters leave a shortfall: fill with the pool tiles farthest from everything picked
while len(picked) < N:
    rest = [i for i in range(len(tiles)) if i not in picked]
    picked.append(max(rest, key=lambda i: min(np.linalg.norm(E[i] - E[j]) for j in picked)))
picked = sorted(picked[:N])
out = [dict(id=tiles[i]['id'], cluster=int(km.labels_[i])) for i in picked]
(POOL / 'rank_cells120.json').write_text(json.dumps(out, indent=1))
print(len(out), 'tiles from', len(set(o['cluster'] for o in out)), 'clusters')

s, cols = 64, 15
im = Image.new('RGB', (cols * s, (N // cols) * s), (5, 6, 10))
for k, o in enumerate(out):
    t = Image.open(POOL / 'cells' / o['id']).resize((s, s)); im.paste(t, ((k % cols) * s, (k // cols) * s), t)
im.save('/private/tmp/claude-501/s/255070119138/scratchpad/rank120.jpg')
