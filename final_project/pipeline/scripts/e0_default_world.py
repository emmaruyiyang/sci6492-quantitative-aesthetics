"""E0: write public/worlds/default from V8's own assets, with PLACEHOLDER model
fields, so the frontend can be built against the worlds contract (WORLDS.md)
before the real models exist. e5_assemble.py later writes the member worlds."""
import json, shutil
from pathlib import Path

SV = Path('/Users/wxz/code/course/qa/sci6492-quantitative-aesthetics/final_project/scaleviz')
W = SV / 'public' / 'worlds'; D = W / 'default'
for sub in ['cells', 'fields']:
    if (D / sub).exists(): shutil.rmtree(D / sub)
    shutil.copytree(SV / 'public' / sub, D / sub)
meta = json.loads((D / 'cells' / 'cells.json').read_text()); n = meta['count']
meta['roles'] = ['link' if i % 2 else 'node' for i in range(n)]
meta['p_link'] = [0.75 if i % 2 else 0.25 for i in range(n)]
meta['taste'] = [None] * n
(D / 'cells' / 'cells.json').write_text(json.dumps(meta))
dec = dict(schema='qa-final.decisions/1', world='default', member=None, placeholder=True,
           models=dict(classifier=None, taste_cells=None, taste_galaxy=None),
           galaxy=dict(chosen='refs/galaxy_ref.jpg', taste=None, rank=None, of=None, runners_up=[],
                       reason='V8 default: hand-picked reference photograph.'),
           cells=[dict(tile=i, id=f'v8_tile_{i:03d}', source=(meta.get('sources') or [None] * n)[i], taste=None,
                       taste_rank=None, of=n, p_link=meta['p_link'][i], role=meta['roles'][i],
                       reason='PLACEHOLDER - roles alternate by index until the classifier runs.') for i in range(n)],
           summary=dict(n_cells=n, n_link=n // 2, n_node=n - n // 2))
(D / 'decisions.json').write_text(json.dumps(dec, indent=1))
idx = W / 'index.json'
worlds = json.loads(idx.read_text())['worlds'] if idx.exists() else []
worlds = [w for w in worlds if w['id'] != 'default']
worlds.insert(0, dict(id='default', label='Default (V8)', member=None, blurb='The original V8 assets; no model choices.'))
idx.write_text(json.dumps(dict(schema='qa-final.worlds/1', worlds=worlds), indent=1))
print('wrote', D, n, 'tiles')
