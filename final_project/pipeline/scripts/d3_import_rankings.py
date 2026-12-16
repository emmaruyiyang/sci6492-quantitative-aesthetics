"""D3: file teammates' results from tools/rank_offline.html.

Put the files they send (ranking_<name>.json) into data/rankings/inbox/ and run:
    python scripts/d3_import_rankings.py
Each set is written to data/rankings/<set>/ranking_<name>_offline.json (course schema
diffdraw.taste.samples/1), and the pair count and self-consistency are printed.
An existing file for the same person and set is kept as .bak before being replaced.
"""
import json, shutil
from pathlib import Path

import sys
R = Path(__file__).resolve().parents[1] / 'data' / 'rankings'; INBOX = R / (sys.argv[1] if len(sys.argv) > 1 else 'inbox')
INBOX.mkdir(parents=True, exist_ok=True)
files = sorted(INBOX.glob('*.json'))
if not files: print(f'no files in {INBOX}')
for f in files:
    d = json.loads(f.read_text()); user = d['user']
    for s, x in d['sets'].items():
        if not x['pairs']: print(f'{user} {s}: empty, skipped'); continue
        pool = ([c['id'] for c in json.loads((R.parent / 'pool' / 'rank_cells120.json').read_text())] if s == 'cells'
                else [g['id'] for g in json.loads((R.parent / 'pool' / f'{s}_pool.json').read_text())])   # galaxy / river
        if x['images'] != pool: print(f'{user} {s}: image list differs from the current pool (old page?) - NOT imported'); continue
        # never overwrite data that came from another tool (e.g. the 5281 server): offline results get their own file;
        # all ranking_<user>*.json files of one person are merged at training time
        dst = R / s / f'ranking_{user}_offline.json'; dst.parent.mkdir(exist_ok=True)
        if dst.exists(): shutil.copy(dst, dst.with_suffix('.json.bak'))
        dst.write_text(json.dumps(x))
        rep = x['repeats']; agree = sum(r[2] == r[3] for r in rep)
        print(f'{user} {s}: {len(x["pairs"])} pairs, self-consistency {agree}/{len(rep)} -> {dst.relative_to(R.parent.parent)}')
