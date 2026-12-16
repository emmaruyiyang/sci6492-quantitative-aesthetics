"""Apply the eye screening (rank numbers read off the contact sheets) and file
the kept downloads into the datasets. Near-duplicates (CLIP cosine > 0.95) are dropped."""
import json, shutil, torch, open_clip
from pathlib import Path
from PIL import Image
FINAL = Path(__file__).resolve().parents[1]; RAW = FINAL / 'data' / 'raw_downloads'
KEEP = {
 ('meso_node', 'semantic/supplement/meso_node'): [0,1,2,3,4,5,6,8,9,10,12,14,16,17,21,22,23,24,26,29,31,36,37,38,41,42,43,44,45,46,49,52,53,54,59,70,73,75,76,79,80,81,86,91,95,102,103,133,145,148,149,165,171,175,186,193],
 ('macro_link', 'semantic/supplement/macro_link'): [0,1,2,6,7,9,10,11,12,14,16,17,18,21,22,23,31,33,36,42,45,50,53,58,62,75,81,86,89,94],
 ('macro_link', 'object_ref/macro'): [28,43,51,110],
 ('obj_micro', 'object_ref/micro'): [2,3,6,10,15,20,21,22,23,26,27,28,29,35,38,40,51,54,55,59,60,83],
 ('obj_meso', 'object_ref/meso'): [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,16,18,19,20,21,22,23,24,25,27,29,30,32,34,35,36,40,42,45,47,48,49,50,56,60,61,63,72,73,74,85,86,90,101,102],
 ('obj_macro', 'object_ref/macro'): [0,2,3,4,6,7,9,10,11,13,14,22,26,27,42,46,48,55,80],
 ('obj_micro2', 'object_ref/micro'): [0,3,4,5,6,7,8,9,11,13,15,16,17,18,19,20,26,27,28,29,35],
 ('obj_macro2', 'object_ref/macro'): [0,1,2,3,4,12,15,18,20,41,46],
}
m, _, pre = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); m = m.to('mps').eval()
def emb(paths):
    with torch.no_grad():
        x = torch.stack([pre(Image.open(p).convert('RGB')) for p in paths]).to('mps')
        return torch.nn.functional.normalize(m.encode_image(x), dim=-1).cpu()
by_dest = {}
for (bucket, dest), ranks in KEEP.items():
    meta = {json.loads(l)['rank']: json.loads(l) for l in (RAW / bucket / 'meta.jsonl').read_text().splitlines()}
    for r in ranks:
        it = dict(meta[r]); it['bucket'] = bucket; by_dest.setdefault(dest, []).append(it)
for dest, items in by_dest.items():
    E = emb([RAW / it['bucket'] / it['file'] for it in items])
    keep, kept_e = [], []
    for it, e in zip(items, E):
        if kept_e and max(float(e @ k) for k in kept_e) > 0.95: continue
        keep.append(it); kept_e.append(e)
    out = FINAL / 'data' / dest
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    for it in keep:
        shutil.copy(RAW / it['bucket'] / it['file'], out / it['file'])
    (out / 'meta.jsonl').write_text('\n'.join(json.dumps(k) for k in keep))
    print(f'{dest}: {len(items)} picked -> {len(keep)} after near-dup removal')
