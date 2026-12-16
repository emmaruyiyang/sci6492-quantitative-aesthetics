"""D8: the river candidate pool for a river taste RankNet (one per member).

Like the galaxy set: a small, diverse set of whole river photographs that
each member ranks pairwise; a member's river RankNet can then choose that
world's river reference (the shape the river field is extracted from) the
same way the galaxy RankNet chooses the galaxy.

Selection: the 456 non-excluded river images of the manifest (duplicates,
maps and illustrations already removed in B1), CLIP ViT-B/32 (datacomp)
embeddings, k-means with K = 48 (same size as the galaxy pool), and from each
cluster the image nearest its centre (the most typical member). So the pool
covers every kind of river picture in the collection - meanders, braided
channels, deltas, aerial and satellite, day and night - in proportion to
nothing but its own variety, and no two candidates are near-copies.
Output data/pool/river_pool.json  [{id, path, cluster, cluster_size}],
contact sheet report/figs/d8_river_pool.jpg.
"""
import csv, json, math, sys
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent)); import f1_embed as F

FINAL = Path(__file__).resolve().parents[1]; D = FINAL / 'data'; K = 48

def main():
    rows = [r for r in csv.DictReader(open(D / 'manifest.csv')) if r['subset'] == 'river' and not r['excluded']]
    paths = [r['path'] for r in rows]; X = F.embed('clip_b32_dc', paths)[:, 0]
    km = KMeans(K, n_init=20, random_state=0).fit(X)
    pool = []
    for k in range(K):
        idx = np.where(km.labels_ == k)[0]; d = ((X[idx] - km.cluster_centers_[k]) ** 2).sum(1)
        i = idx[np.argmin(d)]; pool.append(dict(id=Path(paths[i]).name, path=paths[i], cluster=k, cluster_size=int(len(idx))))
    pool.sort(key=lambda p: p['id'])
    (D / 'pool' / 'river_pool.json').write_text(json.dumps(pool, indent=1))
    sizes = sorted(p['cluster_size'] for p in pool)
    print(f'{len(rows)} river images -> {len(pool)} candidates; cluster sizes {sizes[0]}-{sizes[-1]} (median {sizes[len(sizes)//2]})')
    cols, t = 12, 150; im = Image.new('RGB', (cols * t, math.ceil(len(pool) / cols) * t), (16, 16, 20)); dr = ImageDraw.Draw(im)
    for n, p in enumerate(pool):
        x = F.open_rgb(p['path']); x.thumbnail((t - 6, t - 18)); X0, Y0 = (n % cols) * t, (n // cols) * t
        im.paste(x, (X0 + 3, Y0 + 3)); dr.text((X0 + 4, Y0 + t - 14), f"{p['id']}  n={p['cluster_size']}", fill=(230, 230, 230))
    im.save(FINAL / 'report' / 'figs' / 'd8_river_pool.jpg', quality=85)

if __name__ == '__main__':
    main()
