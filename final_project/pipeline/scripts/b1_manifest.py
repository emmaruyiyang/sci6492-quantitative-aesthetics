"""B1 + B-0: clean the component sets and write data/manifest.csv.

One row per image across all three datasets:
  components   topography/{cell_new, cell _original, river, galaxy} + the cell tile pool
  semantic     node/link candidates (labels filled in later by c1_*)
  object_ref   cross-scale network images (test only, never trained on)

Exclusions: a hand-checked junk list (from the earlier contact-sheet review) plus
automatic near-duplicates inside one folder: 16x16 difference-hash Hamming
distance <= 20, or <= 50 together with CLIP ViT-B/32 cosine >= 0.975 (catches
re-crops). CLIP alone is NOT used: above 0.95 it groups images of the same style
(e.g. two different spiral galaxies), which was checked by eye and rejected.
The later file of each pair is excluded.
"""
import csv, json, re
from pathlib import Path
import numpy as np, torch, open_clip
from PIL import Image

FINAL = Path(__file__).resolve().parents[1]; DATA = FINAL / 'data'
TOPO = Path('/Users/wxz/Downloads/topography')
num = lambda x: (re.findall(r'\d{4}', x) or [''])[-1]

JUNK = {
 'river': {'0322': 'exact duplicate of 0350', '0169': 'collage', '0170': 'collage', '0255': 'collage',
           '0400': 'collage', '0266': 'map/illustration', '0420': 'map/illustration', '0490': 'map/illustration'},
 'galaxy': {'0007': 'Milky Way landscape', '0144': 'Milky Way landscape', '0174': 'Milky Way landscape',
            '0300': 'Milky Way landscape', '0348': 'Milky Way landscape', '0171': 'star trails',
            '0131': 'comet', '0268': 'comet', '0255': 'telescope', '0465': 'telescope',
            '0330': 'Messier chart', '0407': 'render', '0322': 'render'},
 'cell_new': {}, 'cell _original': {},
}
SCALE = {'cell_new': 'micro', 'cell _original': 'micro', 'river': 'meso', 'galaxy': 'macro'}

m, _, pre = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); m = m.to('mps').eval()

def embed(paths):
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = torch.stack([pre(Image.open(p).convert('RGB')) for p in paths[i:i+32]]).to('mps')
            out.append(torch.nn.functional.normalize(m.encode_image(x), dim=-1).cpu())
    return torch.cat(out)

def dhash(path, n=16):
    a = np.asarray(Image.open(path).convert('L').resize((n + 1, n), Image.BILINEAR), dtype=np.float32)
    return (a[:, 1:] > a[:, :-1]).ravel()

def background(path):
    """dark / light from the median luminance of a 6% border ring"""
    a = np.asarray(Image.open(path).convert('L').resize((128, 128))).astype(np.float32) / 255
    b = 8; ring = np.concatenate([a[:b].ravel(), a[-b:].ravel(), a[:, :b].ravel(), a[:, -b:].ravel()])
    return 'dark' if np.median(ring) < 0.35 else 'light'

rows = []
for folder in ['cell_new', 'cell _original', 'river', 'galaxy']:
    files = sorted(p for p in (TOPO / folder).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'))
    E = embed(files); S = (E @ E.T).numpy(); np.fill_diagonal(S, 0)
    Hh = np.stack([dhash(f) for f in files]).astype(np.int16)
    D = (Hh[:, None, :] != Hh[None, :, :]).sum(-1)
    dup = {}
    for i in range(1, len(files)):
        hit = np.where((D[i, :i] <= 20) | ((D[i, :i] <= 50) & (S[i, :i] >= 0.975)))[0]
        if len(hit): dup[i] = files[int(hit[0])].name
    nd = 0
    for i, f in enumerate(files):
        reason = JUNK[folder].get(num(f.name), '')
        if not reason and i in dup: reason = f'near-duplicate of {dup[i]}'; nd += 1
        rows.append(dict(file=f'topography/{folder}/{f.name}', path=str(f), dataset='components', subset=folder,
                         scale=SCALE[folder], background=background(f), label='', source='team (Pinterest/Wellcome)',
                         page='', credit='', excluded=reason))
    print(f'{folder}: {len(files)} files, {sum(1 for r in rows if r["subset"]==folder and r["excluded"])} excluded ({nd} near-dup)')

for t in json.loads((DATA / 'pool' / 'cells_pool.json').read_text()):
    p = DATA / 'pool' / 'cells' / t['id']
    rows.append(dict(file=f'pool/cells/{t["id"]}', path=str(p), dataset='components', subset='cell_tiles', scale='micro',
                     background='tile (alpha)', label='', source=f'cut from cell_new/{t["src"]}', page='', credit='', excluded=''))

for c in json.loads((DATA / 'semantic' / 'candidates.json').read_text()):
    rows.append(dict(file=c['id'], path=c['path'], dataset='semantic', subset='candidate', scale=c['scale'],
                     background=background(c['path']), label='', source=c.get('source', 'topography'),
                     page=c.get('page', ''), credit=c.get('credit', ''), excluded=''))

for sc in ['micro', 'meso', 'macro']:
    d = DATA / 'object_ref' / sc
    for l in (d / 'meta.jsonl').read_text().splitlines():
        it = json.loads(l); p = d / it['file']
        rows.append(dict(file=f'object_ref/{sc}/{it["file"]}', path=str(p), dataset='object_ref', subset=sc, scale=sc,
                         background=background(p), label='', source=it['source'], page=it['page'],
                         credit=it['credit'], excluded=''))

with open(DATA / 'manifest.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
print(Counter((r['dataset'], r['scale'], r['background']) for r in rows if not r['excluded']))
print('rows', len(rows), 'excluded', sum(1 for r in rows if r['excluded']))
