"""D2: build tools/rank_offline.html - a single self-contained ranking page for teammates.

All images are embedded (base64), so the file works offline by double-click,
with no server and no network. Answers are kept in the browser's localStorage
(closing the tab loses nothing); "Download results" saves ranking_<name>.json,
which the teammate sends back. scripts/d3_import_rankings.py files it into
data/rankings/<set>/ranking_<name>.json in the course schema.

Page template: scripts/d2_rank_page.html. Questions form a numbered list, so a
teammate can go back (previous / next / jump to number) and change an answer.
Least-shown images first; about every 9th question after 20 repeats an earlier
pair (sides swapped at random), capped at target/10.
"""
import base64, io, json, sys
from pathlib import Path
from PIL import Image

FINAL = Path(__file__).resolve().parents[1]; DATA = FINAL / 'data'

def b64(path, max_side, fmt):
    im = Image.open(path); im.thumbnail((max_side, max_side))
    if fmt == 'JPEG': im = im.convert('RGB')
    buf = io.BytesIO(); im.save(buf, fmt, **({'quality': 85} if fmt == 'JPEG' else {'optimize': True}))
    return f'data:image/{fmt.lower()};base64,' + base64.b64encode(buf.getvalue()).decode()

def build_set(s):
    if s == 'cells':
        cells = json.loads((DATA / 'pool' / 'rank_cells120.json').read_text())
        return dict(names=[c['id'] for c in cells], target=300, question='Which cell do you like more?',
                    imgs=[b64(DATA / 'pool' / 'cells' / c['id'], 320, 'PNG') for c in cells])
    pool = json.loads((DATA / 'pool' / f'{s}_pool.json').read_text())     # galaxy_pool.json / river_pool.json
    return dict(names=[g['id'] for g in pool], target=120, question=f'Which {s} do you like more?',
                imgs=[b64(g['path'], 720, 'JPEG') for g in pool])

# usage: d2_build_offline_rank.py            -> tools/rank_offline.html (cells + galaxy, the first round)
#        d2_build_offline_rank.py river      -> tools/rank_river.html   (river only, the second round)
which = sys.argv[1:] or ['cells', 'galaxy']
SETS = {s: build_set(s) for s in which}
PAGE = (Path(__file__).resolve().parent / 'd2_rank_page.html').read_text()
out = FINAL / 'tools' / ('rank_offline.html' if which == ['cells', 'galaxy'] else f"rank_{'_'.join(which)}.html")
out.write_text(PAGE.replace('__SETS__', json.dumps(SETS)))
print(out, round(out.stat().st_size / 1e6, 1), 'MB')
