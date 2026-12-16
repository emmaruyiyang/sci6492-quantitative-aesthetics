"""B6 / B10: fetch supplementary images from open image libraries.

Over-collects (about 3x the target) into data/raw_downloads/<bucket>/ with a
meta.jsonl per bucket (source, query, title, page, url). Everything downloaded
is screened afterwards (CLIP + eye) before it may enter any dataset.

Sources: NASA Image and Video Library API, Wellcome Collection catalogue API,
Wikimedia Commons API. All requests carry a generic User-Agent.
"""
import concurrent.futures as cf, hashlib, io, json, sys, time, urllib.parse, urllib.request
from pathlib import Path
from PIL import Image

FINAL = Path(__file__).resolve().parents[1]
OUT = FINAL / 'data' / 'raw_downloads'
UA = {'User-Agent': 'qa-dataset-fetch/0.1 (course project)'}

QUERIES = {
    # Semantic Reference gaps
    'meso_node': [('nasa', 'crater lake'), ('nasa', 'meteor crater'), ('nasa', 'atoll'),
                  ('nasa', 'center pivot irrigation'), ('nasa', 'caldera'), ('nasa', 'impact crater earth'),
                  ('wiki', 'crater lake aerial'), ('wiki', 'atoll aerial view'),
                  ('wiki', 'center pivot irrigation aerial'), ('wiki', 'cenote aerial'),
                  ('wiki', 'round pond aerial view')],
    'macro_link': [('nasa', 'Veil Nebula'), ('nasa', 'Cygnus Loop'), ('nasa', 'Herbig-Haro jet'),
                   ('nasa', 'galaxy jet'), ('nasa', 'edge-on galaxy'), ('nasa', 'tidal tail galaxies'),
                   ('nasa', 'nebula filaments'), ('nasa', 'supernova remnant filaments'),
                   ('wiki', 'cosmic web simulation'), ('wiki', 'galaxy filament simulation')],
    # Object Reference: cross-scale networks
    'obj_micro': [('wellcome', 'neurons network'), ('wellcome', 'mycelium'), ('wellcome', 'capillaries'),
                  ('wellcome', 'blood vessels network'), ('wellcome', 'nerve fibres'),
                  ('wiki', 'Physarum polycephalum network'), ('wiki', 'mycelium network'),
                  ('wiki', 'neuronal culture network microscopy')],
    'obj_meso': [('nasa', 'river delta'), ('nasa', 'braided river'), ('nasa', 'city lights at night from space'),
                 ('wiki', 'leaf venation'), ('wiki', 'leaf skeleton macro'), ('wiki', 'lightning branching'),
                 ('wiki', 'river delta aerial'), ('wiki', 'dendritic drainage pattern aerial')],
    'obj_macro': [('wiki', 'cosmic web'), ('wiki', 'Millennium Simulation'), ('wiki', 'large-scale structure of the universe'),
                  ('wiki', 'dark matter distribution simulation'), ('wiki', 'IllustrisTNG'),
                  ('nasa', 'cosmic web'), ('nasa', 'dark matter map'), ('nasa', 'galaxy filament')],
}
PER_QUERY = 30


def get_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def search(src, q):
    qq = urllib.parse.quote(q)
    out = []
    if src == 'nasa':
        d = get_json(f'https://images-api.nasa.gov/search?q={qq}&media_type=image&page_size={PER_QUERY}')
        for it in d['collection']['items'][:PER_QUERY]:
            if not it.get('links'): continue
            href = it['links'][0]['href'].replace('~thumb', '~medium')
            meta = it['data'][0]
            out.append(dict(url=href, title=meta.get('title', ''), page=f"https://images.nasa.gov/details/{meta.get('nasa_id')}",
                            credit=meta.get('center', 'NASA')))
    elif src == 'wellcome':
        d = get_json(f'https://api.wellcomecollection.org/catalogue/v2/images?query={qq}&pageSize={PER_QUERY}&include=source.contributors')
        for it in d.get('results', [])[:PER_QUERY]:
            info = it['thumbnail']['url']
            lic = (it.get('locations') or [{}])[0].get('license', {}).get('id', '')
            out.append(dict(url=info.replace('/info.json', '/full/640,/0/default.jpg'),
                            title=it.get('source', {}).get('title', ''),
                            page=f"https://wellcomecollection.org/works/{it.get('source', {}).get('id', '')}", credit=f'Wellcome Collection {lic}'))
    elif src == 'wiki':
        d = get_json('https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search'
                     f'&gsrnamespace=6&gsrsearch={qq}&gsrlimit={PER_QUERY}&prop=imageinfo&iiprop=url|mime|extmetadata&iiurlwidth=640')
        for p in (d.get('query', {}).get('pages', {}) or {}).values():
            ii = (p.get('imageinfo') or [{}])[0]
            if not ii.get('thumburl') or ii.get('mime', '') in ('image/svg+xml', 'application/pdf', 'image/gif'): continue
            lic = ii.get('extmetadata', {}).get('LicenseShortName', {}).get('value', '')
            out.append(dict(url=ii['thumburl'], title=p.get('title', ''), page=ii.get('descriptionurl', ''), credit=f'Wikimedia Commons {lic}'))
    return out


def fetch(item, folder):
    name = hashlib.sha1(item['url'].encode()).hexdigest()[:12] + '.jpg'
    path = folder / name
    if path.exists(): return name
    for attempt in range(3):
        try:
            req = urllib.request.Request(item['url'], headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
            im = Image.open(io.BytesIO(raw)).convert('RGB')     # validates it is an image
            if min(im.size) < 200: return None
            im.save(path, quality=92)
            return name
        except urllib.error.HTTPError as e:
            if e.code == 429: time.sleep(3 * (attempt + 1)); continue
            return None
        except Exception:
            return None
    return None


def main(buckets):
    for b in buckets:
        folder = OUT / b; folder.mkdir(parents=True, exist_ok=True)
        items, seen = [], set()
        for src, q in QUERIES[b]:
            try: res = search(src, q)
            except Exception as e: print(f'  search failed {src} {q}: {e}'); res = []
            for it in res:
                if it['url'] in seen: continue
                seen.add(it['url']); it.update(source=src, query=q); items.append(it)
        t0 = time.time()
        with cf.ThreadPoolExecutor(4) as ex:
            names = list(ex.map(lambda it: fetch(it, folder), items))
        kept = []
        for it, n in zip(items, names):
            if n: it['file'] = n; kept.append(it)
        (folder / 'meta.jsonl').write_text('\n'.join(json.dumps(k) for k in kept))
        print(f'{b}: {len(items)} found, {len(kept)} saved in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or list(QUERIES))
