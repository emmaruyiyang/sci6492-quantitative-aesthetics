"""B3b: cut LINK-shaped tiles (fibres, axons, filaments, vessels) out of the
cell photographs.

Why: C6 showed the 320-tile pool is 99% node-shaped (round cells) - the B3
detector only looks for round blobs. The river is drawn out of cell tiles,
so without link fragments the classifier's role assignment has nothing to
assign "link" to.

Method (reuses extract_cells.load / foreground unchanged, so tiles match the
existing ones in exposure and size):
  mask        fg > 0.45 (the same threshold extract_cells uses for "fill")
  windows     square, side 64 / 96 / 128 px at WORK = 420, stride side/2
  shape test  inside the central disc of the window: coverage 6-45%,
              largest connected piece >= 60% of the mask,
              PCA elongation sqrt(l1/l2) >= 3  (a line, not a blob)
  orientation the window is re-cut from a larger patch rotated so the major
              axis is horizontal (river tiles are laid along the flow)
  alpha       fg x a soft disc window (same as cut()), so tiles composite
              exactly like the round ones
  exposure    same gain cap / shoulder / desaturation as cut()
  score       elongation x contrast x (0.15 + detail)  (cf. extract_cells.score)
At most 2 tiles per photograph, non-overlapping; best first across photos.
Sources: topography/cell_new and cell _original (both micro).
Output: data/pool/link_tiles/*.png + data/pool/link_tiles.json, contact sheet
report/figs/b3b_link_tiles.jpg.
"""
import importlib.util, json, math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

FINAL = Path(__file__).resolve().parents[1]
EXT = Path('/Users/wxz/code/course/qa/sci6492-quantitative-aesthetics/final_project/scaleviz/tools/extract_cells.py')
SRCS = [Path('/Users/wxz/Downloads/topography/cell_new'), Path('/Users/wxz/Downloads/topography/cell _original')]
OUT = FINAL / 'data' / 'pool' / 'link_tiles'
N_MAX, PER_IMAGE, TILE = 200, 2, 128
spec = importlib.util.spec_from_file_location('ec', EXT); ec = importlib.util.module_from_spec(spec); spec.loader.exec_module(ec)


def shape_stats(m):
    """m: boolean window. Returns (coverage, elongation, angle_deg, connected_share) inside the central disc."""
    S = m.shape[0]; rr = ec.disc(m.shape, S / 2 - .5, S / 2 - .5, S / 2); m = m & (rr < 1)
    cov = m.sum() / (rr < 1).sum()
    if cov < .06 or cov > .45: return cov, 0, 0, 0
    lab, n = ndi.label(m); sz = ndi.sum(m, lab, range(1, n + 1)); share = sz.max() / m.sum()
    ys, xs = np.nonzero(lab == 1 + np.argmax(sz)); c = np.cov(np.vstack([xs, ys]))
    w, v = np.linalg.eigh(c); el = math.sqrt(w[1] / max(w[0], 1e-6)); vx, vy = v[:, 1]
    # a LINE, not the edge of a tissue region: thin (minor sd < 12% of the window) and
    # with background on both sides (no more than 15% of the mask in either outer quarter
    # across the major axis)
    if math.sqrt(w[0]) > .12 * S: return cov, 0, 0, 0
    ys0, xs0 = np.nonzero(m); d = (xs0 - S / 2) * -vy + (ys0 - S / 2) * vx
    if (d < -S / 4).mean() > .15 or (d > S / 4).mean() > .15: return cov, 0, 0, 0
    return cov, el, math.degrees(math.atan2(vy, vx)), share


def cut_link(rgb, fg, cy, cx, S, ang):
    """Rotate a 1.5x patch so the major axis is horizontal, cut the central S, build RGBA."""
    R = int(S * .75); y0, x0 = cy - R, cx - R
    if y0 < 0 or x0 < 0 or y0 + 2 * R > rgb.shape[0] or x0 + 2 * R > rgb.shape[1]: return None
    P = Image.fromarray((np.clip(rgb[y0:y0 + 2 * R, x0:x0 + 2 * R], 0, 1) * 255).astype(np.uint8)).rotate(ang, Image.BICUBIC)
    Fp = Image.fromarray((fg[y0:y0 + 2 * R, x0:x0 + 2 * R] * 255).astype(np.uint8)).rotate(ang, Image.BILINEAR)
    o = R - S // 2; box = (o, o, o + S, o + S)
    col = np.asarray(P.crop(box).resize((TILE, TILE), Image.LANCZOS)).astype(np.float32) / 255
    fv = np.asarray(Fp.crop(box).resize((TILE, TILE), Image.LANCZOS)).astype(np.float32) / 255
    # alpha from the ABSOLUTE foreground level (0.30 -> 0, 0.55 -> 1), not relative to the
    # tile's own 80th percentile as cut() does: a line tile is mostly background, and the
    # relative rule turned surrounding tissue opaque (first run, rejected)
    a = np.clip((fv - .30) / .25, 0, 1)
    rr = ec.disc((TILE, TILE), TILE / 2 - .5, TILE / 2 - .5, TILE * .5); win = np.clip((1 - rr) / .16, 0, 1); a = a * win * win * (3 - 2 * win)
    if a.max() < .35 or (a > .5).mean() < .04 or (a > .5).mean() > .40: return None
    lum = (col * np.array([.2126, .7152, .0722])).sum(2); m = float((lum * a).sum() / max(a.sum(), 1e-6))
    if m < .02: return None
    col = col * float(np.clip(ec.TARGET_LUM / m, .55, ec.MAX_GAIN)); K = .8
    col = np.where(col > K, K + (1 - K) * (1 - np.exp(-(col - K) / (1 - K))), col)
    mx2, mn2 = col.max(2, keepdims=True), col.min(2, keepdims=True); g = np.clip(((mx2 - mn2) / np.maximum(mx2, 1e-3) - .8) / .2, 0, 1)
    l2 = (col * np.array([.2126, .7152, .0722], np.float32)).sum(2, keepdims=True); col = col * (1 - .45 * g) + l2 * (.45 * g)
    return (np.clip(np.concatenate([col, a[..., None]], 2), 0, 1) * 255).astype(np.uint8)


def main():
    files = [f for d in SRCS for f in sorted(d.iterdir()) if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    cands = []
    for n, f in enumerate(files):
        if n % 100 == 0: print(f'{n}/{len(files)} scanned, {len(cands)} candidates', flush=True)
        try: rgb = ec.load(f)
        except Exception as e: print('skip', f.name, e); continue
        fg, bg = ec.foreground(rgb)
        if fg is None: continue
        mask = ndi.binary_opening(fg > .45)
        lum = (rgb * np.array([.2126, .7152, .0722], np.float32)).sum(2); lap = np.abs(ndi.laplace(ndi.gaussian_filter(lum, 1.0)))
        found = []
        for S in (64, 96, 128):
            for y in range(0, rgb.shape[0] - S + 1, S // 2):
                for x in range(0, rgb.shape[1] - S + 1, S // 2):
                    cov, el, ang, share = shape_stats(mask[y:y + S, x:x + S])
                    if el < 3 or share < .6: continue
                    win = mask[y:y + S, x:x + S]; fi = fg[y:y + S, x:x + S][win].mean(); fo = fg[y:y + S, x:x + S][~win].mean()
                    detail = float(lap[y:y + S, x:x + S][win].mean()) / max(fi, 1e-3)
                    s = min(el, 8) / 3 * (fi - fo) * (.15 + min(2.2, detail / .045))
                    found.append((s, y + S // 2, x + S // 2, S, ang, el, cov))
        found.sort(key=lambda t: -t[0]); taken = []
        for s, cy, cx, S, ang, el, cov in found:
            if len(taken) >= PER_IMAGE: break
            if any(abs(cy - ty) < (S + tS) / 2 and abs(cx - tx) < (S + tS) / 2 for ty, tx, tS in taken): continue
            t = cut_link(rgb, fg, cy, cx, S, ang)
            if t is None: continue
            taken.append((cy, cx, S))
            cands.append(dict(score=float(s), src=f.name, src_path=str(f), y=int(cy), x=int(cx), side=int(S), angle=round(ang, 1),
                              elongation=round(el, 2), coverage=round(float(cov), 3), tile=t))
    cands.sort(key=lambda c: -c['score'])
    first, seen, rest = [], set(), []
    for c in cands: (rest if c['src_path'] in seen else first).append(c); seen.add(c['src_path'])
    pool = (first + rest)[:N_MAX]
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob('*.png'): p.unlink()
    meta = []
    for i, c in enumerate(pool):
        name = f'link_{i:04d}.png'; Image.fromarray(c['tile'], 'RGBA').save(OUT / name)
        t = c['tile'].astype(np.float32) / 255; a = t[..., 3]; w = max(float(a.sum()), 1e-6)
        meta.append(dict(id=name, **{k: v for k, v in c.items() if k != 'tile'}, mean=[round(float((t[..., k] * a).sum() / w), 4) for k in range(3)]))
    (OUT.parent / 'link_tiles.json').write_text(json.dumps(meta, indent=1))
    print(f'{len(cands)} candidates from {len(seen)} photos -> {len(pool)} link tiles ({len(first)} photos with >= 1)')
    sheet(meta)


def sheet(meta, cols=20, t=72):
    rows = math.ceil(len(meta) / cols); im = Image.new('RGB', (cols * t, rows * t), (5, 6, 10))
    for i, m in enumerate(meta):
        x = Image.open(OUT / m['id']).resize((t - 2, t - 2)); bgc = Image.new('RGB', x.size, (5, 6, 10)); bgc.paste(x, mask=x.split()[3])
        im.paste(bgc, ((i % cols) * t + 1, (i // cols) * t + 1))
    (FINAL / 'report' / 'figs').mkdir(parents=True, exist_ok=True); im.save(FINAL / 'report' / 'figs' / 'b3b_link_tiles.jpg', quality=88)


if __name__ == '__main__':
    main()
