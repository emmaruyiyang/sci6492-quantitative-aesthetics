"""Step 1 - embedding cache shared by the classifier (C) and the RankNets (D).

Backbones are the course's own choices:
  classifier (A5 setup): clip_b32_dc  CLIP ViT-B/32 datacomp_xl_s13b_b90k (A5 default)
                         dinov2_b14   DINOv2 ViT-B/14
                         resnet50     torchvision ResNet-50 ImageNet (fc removed, 2048-d)
  RankNet (A8 setup):    clip_l14_dc  CLIP ViT-L/14 datacomp_xl_s13b_b90k
                         dinov2_l14   DINOv2 ViT-L/14
All features are L2-normalised (the course RankNet config has normalize=true).

Preprocessing differs from the course in one deliberate way: images are
LETTERBOXED to a square (padded with their own median border colour) instead of
centre-cropped. A centre crop cuts the ends off long thin things, and long thin
vs compact is exactly what the classifier must see. Padding with the image's
own border colour avoids adding a black/white frame that could leak the
background. Cell tiles (RGBA) are composited on the piece's background
#05060a first, because that is how they are seen.

Augmented views (for classifier training only; a frozen backbone means the
augmentation has to be done by caching several views):
  v0 original | v1 grayscale | v2 inverted | v3 hflip+rot90 | v4..v7 random
  resized crop (scale .6-1) + rotation + colour jitter
The grayscale and inverted views are the deliberate anti-shortcut augmentation
of plan C2 (no deciding by brightness or hue).

Cache: data/emb/<backbone>.npz  {key -> vector}, key = "<path>#v<k>".
Usage: f1_embed.embed(backbone, paths, views=1) -> np.ndarray [N, views, D]
"""
import hashlib, os, json, random, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageOps, ImageEnhance

FINAL = Path(__file__).resolve().parents[1]; EMB = FINAL / 'data' / 'emb'; EMB.mkdir(parents=True, exist_ok=True)
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
MEAN_IN, STD_IN = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MEAN_CLIP, STD_CLIP = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
BG = (5, 6, 10)

def _load(name):
    if name.startswith('clip'):
        import open_clip
        arch = {'clip_b32_dc': 'ViT-B-32', 'clip_l14_dc': 'ViT-L-14'}[name]
        m = open_clip.create_model(arch, pretrained='datacomp_xl_s13b_b90k')
        f = lambda x: m.encode_image(x); return m, f, MEAN_CLIP, STD_CLIP
    if name.startswith('dinov2'):
        repo = Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'
        m = torch.hub.load(str(repo), {'dinov2_b14': 'dinov2_vitb14', 'dinov2_l14': 'dinov2_vitl14'}[name], source='local')
        return m, m, MEAN_IN, STD_IN
    if name == 'resnet50':
        import torchvision
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2); m.fc = torch.nn.Identity()
        return m, m, MEAN_IN, STD_IN
    raise ValueError(name)

def open_rgb(p):
    im = Image.open(p)
    if im.mode in ('RGBA', 'LA', 'P'):
        im = im.convert('RGBA'); bg = Image.new('RGBA', im.size, BG + (255,)); im = Image.alpha_composite(bg, im)
    return im.convert('RGB')

def border_colour(im):
    a = np.asarray(im); b = max(2, min(a.shape[:2]) // 16)
    ring = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(ring, 0))

def letterbox(im, size=224):
    col = border_colour(im)
    im = im.copy(); im.thumbnail((size, size), Image.BICUBIC)
    out = Image.new('RGB', (size, size), col); out.paste(im, ((size - im.width) // 2, (size - im.height) // 2)); return out

def view(im, k, seed):
    if k == 0: return im
    if k == 1: return ImageOps.grayscale(im).convert('RGB')
    if k == 2: return ImageOps.invert(im)
    if k == 3: return ImageOps.mirror(im).rotate(90, expand=True)
    r = random.Random(seed * 101 + k)
    w, h = im.size; s = r.uniform(.6, 1.0); cw, ch = int(w * s ** .5), int(h * s ** .5)
    x, y = r.randint(0, w - cw), r.randint(0, h - ch)
    im = im.crop((x, y, x + cw, y + ch)).rotate(r.uniform(-30, 30), expand=True, fillcolor=border_colour(im))
    im = ImageEnhance.Brightness(im).enhance(r.uniform(.75, 1.25)); im = ImageEnhance.Contrast(im).enhance(r.uniform(.75, 1.25))
    return ImageEnhance.Color(im).enhance(r.uniform(.6, 1.4))

_models = {}
def embed(name, paths, views=1, bs=32):
    f = EMB / f'{name}.npz'
    cache = dict(np.load(f)) if f.exists() else {}
    # the cache is keyed by path, so a file re-written under the same name (re-cut tiles)
    # would silently keep its old vector: a sidecar of mtimes invalidates changed files
    sf = EMB / f'{name}.stamps.json'; stamps = json.loads(sf.read_text()) if sf.exists() else {}
    for p in map(str, paths):
        t = os.stat(p).st_mtime_ns
        if stamps.get(p) not in (None, t):
            for k in list(cache):
                if k.startswith(p + '#v'): del cache[k]
        stamps[p] = t
    sf.write_text(json.dumps(stamps))
    keys = [[f'{p}#v{k}' for k in range(views)] for p in map(str, paths)]
    todo = [(p, k) for p, ks in zip(map(str, paths), keys) for k, kk in enumerate(ks) if kk not in cache]
    if todo:
        if name not in _models: m, fn, mu, sd = _load(name); m.to(DEV).eval(); _models[name] = (fn, mu, sd)
        fn, mu, sd = _models[name]
        mu = torch.tensor(mu).view(1, 3, 1, 1).to(DEV); sd = torch.tensor(sd).view(1, 3, 1, 1).to(DEV)
        for i in range(0, len(todo), bs):
            chunk = todo[i:i + bs]; ims = []
            for p, k in chunk:
                seed = int(hashlib.md5(p.encode()).hexdigest()[:8], 16)
                ims.append(np.asarray(letterbox(view(open_rgb(p), k, seed)), np.float32) / 255)
            x = (torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).to(DEV) - mu) / sd
            with torch.no_grad(): z = torch.nn.functional.normalize(fn(x).float(), dim=-1).cpu().numpy()
            for (p, k), v in zip(chunk, z): cache[f'{p}#v{k}'] = v.astype(np.float16)
            if (i // bs) % 20 == 0: print(f'  {name}: {i + len(chunk)}/{len(todo)}', flush=True)
        np.savez(f, **cache)
    return np.stack([[cache[k].astype(np.float32) for k in ks] for ks in keys])

if __name__ == '__main__':
    import csv, json
    D = FINAL / 'data'
    man = [r for r in csv.DictReader(open(D / 'manifest.csv'))]
    L = json.load(open(D / 'semantic' / 'labels_xiaozao.json'))
    cand = {c['id']: c for c in json.load(open(D / 'semantic' / 'candidates.json'))}
    labeled = [cand[k]['path'] for k, v in L.items() if v in ('node', 'link')]
    tiles = [str(D / 'pool' / 'cells' / t['id']) for t in json.load(open(D / 'pool' / 'cells_pool.json'))]
    gal = [g['path'] for g in json.load(open(D / 'pool' / 'galaxy_pool.json'))]
    comps = [r['path'] for r in man if r['dataset'] == 'components' and r['subset'] != 'cell_tiles' and not r['excluded']]
    objref = sorted(str(p) for p in (D / 'object_ref').rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    print('labeled', len(labeled), 'tiles', len(tiles), 'galaxy', len(gal), 'components', len(comps), 'object_ref', len(objref))
    which = sys.argv[1:] or ['clip_b32_dc', 'dinov2_b14', 'resnet50', 'clip_l14_dc', 'dinov2_l14']
    for b in which:
        if b in ('clip_b32_dc', 'dinov2_b14', 'resnet50'):
            embed(b, labeled, views=8); embed(b, tiles + gal + comps + objref, views=1)
        else:
            embed(b, tiles + gal, views=1)
        print('done', b, flush=True)
