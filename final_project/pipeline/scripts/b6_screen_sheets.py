"""Sort each download bucket by CLIP relevance and draw numbered contact sheets for eye screening."""
import json, sys, torch, open_clip
from pathlib import Path
from PIL import Image, ImageDraw
FINAL = Path(__file__).resolve().parents[1]; RAW = FINAL / 'data' / 'raw_downloads'
SHEETS = Path('/private/tmp/claude-501/s/255070119138/scratchpad/screen'); SHEETS.mkdir(exist_ok=True)
PROMPT = {'obj_macro3': 'a simulation image of the cosmic web of filaments and nodes'}
OLD2 = {'obj_micro2': 'a microscope image of a branching network of fibers, neurons or vessels', 'obj_macro2': 'a simulation image of the cosmic web of filaments and nodes'}
OLD = {'meso_node': 'an aerial or satellite photo of a single round lake, crater, atoll or circular field',
          'macro_link': 'an astronomical photo of a long thin glowing filament, jet or streak in space',
          'obj_micro': 'a microscope image of a branching network of fibers, neurons or vessels',
          'obj_meso': 'a branching network of rivers, veins, lightning or roads',
          'obj_macro': 'a simulation image of the cosmic web of filaments and nodes'}
m, _, pre = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); m = m.to('mps').eval()
tok = open_clip.get_tokenizer('ViT-B-32')
for b, prompt in PROMPT.items():
    meta = [json.loads(l) for l in (RAW / b / 'meta.jsonl').read_text().splitlines()]
    with torch.no_grad():
        t = torch.nn.functional.normalize(m.encode_text(tok([prompt]).to('mps')), dim=-1)
        sims = []
        for i in range(0, len(meta), 32):
            x = torch.stack([pre(Image.open(RAW / b / it['file']).convert('RGB')) for it in meta[i:i+32]]).to('mps')
            sims += (torch.nn.functional.normalize(m.encode_image(x), dim=-1) @ t.T).squeeze(1).tolist()
    for it, s in zip(meta, sims): it['clip'] = round(s, 4)
    meta.sort(key=lambda it: -it['clip'])
    for k, it in enumerate(meta): it['rank'] = k
    (RAW / b / 'meta.jsonl').write_text('\n'.join(json.dumps(k) for k in meta))
    s, cols = 96, 14
    for page in range(0, len(meta), 140):
        chunk = meta[page:page+140]; rows = (len(chunk) + cols - 1) // cols
        im = Image.new('RGB', (cols*s, rows*s), (20, 20, 20)); d = ImageDraw.Draw(im)
        for j, it in enumerate(chunk):
            t_ = Image.open(RAW / b / it['file']).convert('RGB'); t_.thumbnail((s-2, s-2))
            x, y = (j % cols)*s, (j // cols)*s; im.paste(t_, (x+1, y+1))
            d.rectangle([x, y, x+22, y+11], fill=(0, 0, 0)); d.text((x+1, y), str(it['rank']), fill=(255, 255, 0))
        im.save(SHEETS / f'{b}_{page//140}.jpg', quality=85)
    print(b, len(meta))
