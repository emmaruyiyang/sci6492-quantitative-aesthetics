"""Local annotation server for the QA final project.

  /rank?set=cells&user=xiaozao     pairwise taste ranking (RankNet training data)
  /rank?set=galaxy&user=xiaozao
  /label?user=xiaozao              node / link labelling (classifier training data)

Rankings are written in the course's format (schema diffdraw.taste.samples/1,
see 08_ranknet_scripts/ranknet/rankings.py) to
  data/rankings/<set>/ranking_<user>.json
Labels go to data/semantic/labels_<user>.json. Every answer is saved at once,
so closing the tab loses nothing and reopening resumes.

Run:  python tools/annotate_server.py   then open http://127.0.0.1:5280
"""
import io, json, mimetypes, re, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FINAL = Path(__file__).resolve().parents[1]
DATA = FINAL / 'data'
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5280
SCHEMA = 'diffdraw.taste.samples/1'

def load_sets():
    # ranking set = 120 representative tiles (scripts/d1_rank_sample.py); the RankNet later scores all 320
    cells = json.loads((DATA / 'pool' / 'rank_cells120.json').read_text())
    gal = json.loads((DATA / 'pool' / 'galaxy_pool.json').read_text())
    cand = json.loads((DATA / 'semantic' / 'candidates.json').read_text())
    return {
        'cells': {'names': [c['id'] for c in cells],
                  'paths': [str(DATA / 'pool' / 'cells' / c['id']) for c in cells],
                  'target': 300, 'question': 'Which cell do you like more?'},
        'galaxy': {'names': [g['id'] for g in gal], 'paths': [g['path'] for g in gal],
                   'target': 120, 'question': 'Which galaxy do you like more?'},
        'label': {'names': [c['id'] for c in cand], 'paths': [c['path'] for c in cand]},
    }

SETS = load_sets()
LOCK = threading.Lock()
USER_RE = re.compile(r'^[A-Za-z0-9_-]{1,32}$')

def rank_file(s, user):
    p = DATA / 'rankings' / s / f'ranking_{user}.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def label_file(user):
    return DATA / 'semantic' / f'labels_{user}.json'

PAGE_RANK = r"""<!doctype html><meta charset=utf-8><title>rank</title>
<style>body{margin:0;background:#0b0c10;color:#cfd8e3;font:14px ui-monospace,Menlo,monospace;height:100vh;display:flex;flex-direction:column}
#top{padding:10px 16px;display:flex;gap:24px;align-items:center}#bar{flex:1;height:6px;background:#223;border-radius:3px}#fill{height:100%;background:#6ea8c7;border-radius:3px;width:0}
#pair{flex:1;display:flex;gap:16px;padding:16px;min-height:0}.side{flex:1;display:flex;align-items:center;justify-content:center;background:#05060a;border:2px solid #1c2230;border-radius:8px;cursor:pointer;min-height:0}
.side:hover{border-color:#6ea8c7}.side img{max-width:100%;max-height:100%;object-fit:contain}#help{padding:8px 16px;opacity:.7}#done{display:none;padding:40px;font-size:18px}</style>
<div id=top><span id=q></span><div id=bar><div id=fill></div></div><span id=cnt></span></div>
<div id=pair><div class=side id=L><img id=A></div><div class=side id=R><img id=B></div></div>
<div id=help>← / A = left is better · → / D = right is better · ↓ / S = about the same · Z = undo · saved after every answer</div>
<div id=done>Done — thank you. You can keep going (more pairs = better model) or close the tab.</div>
<script>
const P=new URLSearchParams(location.search),SET=P.get('set'),USER=P.get('user');
let st,N,target,shown,pairs=[],repeats=[],cur=null,pendingRepeat=null,hist=[];
const rnd=n=>Math.floor(Math.random()*n);
async function init(){st=await (await fetch(`/api/rank?set=${SET}&user=${USER}`)).json();
 N=st.names.length;target=st.target;pairs=st.pairs;repeats=st.repeats;document.getElementById('q').textContent=st.question+'  ['+USER+']';
 shown=new Array(N).fill(0);for(const p of pairs){shown[p[0]]++;shown[p[1]]++;}next();}
function pickLeast(ex){let m=Infinity;for(let i=0;i<N;i++)if(i!==ex&&shown[i]<m)m=shown[i];const c=[];for(let i=0;i<N;i++)if(i!==ex&&shown[i]<=m+1)c.push(i);return c[rnd(c.length)];}
let lastRepeatAt=-1;
function next(){const n=pairs.length;pendingRepeat=null;
 if(n>=20&&n%10===0&&n!==lastRepeatAt&&repeats.length<Math.ceil(target/10)){lastRepeatAt=n;const k=rnd(pairs.length);const p=pairs[k];pendingRepeat=k;cur=Math.random()<.5?[p[0],p[1],false]:[p[1],p[0],true];}
 else{const a=pickLeast(-1),b=pickLeast(a);cur=[a,b,false];}
 document.getElementById('A').src=`/img?set=${SET}&i=${cur[0]}`;document.getElementById('B').src=`/img?set=${SET}&i=${cur[1]}`;
 document.getElementById('cnt').textContent=`${pairs.length} / ${target} pairs  (${repeats.length} repeats)`;
 document.getElementById('fill').style.width=Math.min(100,100*pairs.length/target)+'%';
 document.getElementById('done').style.display=pairs.length>=target?'block':'none';}
let saving=Promise.resolve();function save(){const body=JSON.stringify({pairs,repeats,images:st.names});const go=()=>fetch(`/api/rank?set=${SET}&user=${USER}`,{method:'POST',body}).then(r=>{if(!r.ok)throw 0;});saving=saving.then(go).catch(()=>new Promise(r=>setTimeout(r,800)).then(go)).catch(()=>{document.title='SAVE FAILED - reload';});}
function answer(v){ // v: 1 left better, -1 right better, 0 same  (in screen order)
 let [a,b,flip]=cur;if(pendingRepeat!==null){const p=pairs[pendingRepeat];const second=flip?-v:v;repeats.push([p[0],p[1],p[2],second]);hist.push(['r']);}
 else{pairs.push([a,b,v]);shown[a]++;shown[b]++;hist.push(['p']);}
 save();next();}
function undo(){const h=hist.pop();if(!h)return;if(h[0]==='r')repeats.pop();else{const p=pairs.pop();shown[p[0]]--;shown[p[1]]--;}save();next();}
document.getElementById('L').onclick=()=>answer(1);document.getElementById('R').onclick=()=>answer(-1);
addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(k==='arrowleft'||k==='a')answer(1);else if(k==='arrowright'||k==='d')answer(-1);else if(k==='arrowdown'||k==='s')answer(0);else if(k==='z')undo();});
init();</script>"""

PAGE_LABEL = r"""<!doctype html><meta charset=utf-8><title>node / link</title>
<style>body{margin:0;background:#0b0c10;color:#cfd8e3;font:14px ui-monospace,Menlo,monospace;height:100vh;display:flex;flex-direction:column}
#top{padding:10px 16px;display:flex;gap:24px;align-items:center}#bar{flex:1;height:6px;background:#223;border-radius:3px}#fill{height:100%;background:#c79a6e;border-radius:3px;width:0}
#view{flex:1;display:flex;align-items:center;justify-content:center;min-height:0;padding:12px}#view img{max-width:100%;max-height:calc(100vh - 130px);min-height:40vh;object-fit:contain}
#help{padding:8px 16px;line-height:1.7}#last{opacity:.6}b{color:#fff}</style>
<div id=top><span>node / link  [<span id=u></span>]</span><div id=bar><div id=fill></div></div><span id=cnt></span></div>
<div id=view><img id=I></div>
<div id=help><b>N</b> = node (one compact, bounded form; roughly round; length &lt; 2× width) ·
<b>L</b> = link (elongated or branching; length ≫ width, or runs across the frame) ·
<b>X</b> = neither (texture, collage, text, unclear) · <b>Z</b> = undo · <span id=last></span></div>
<script>
const P=new URLSearchParams(location.search),USER=P.get('user');let st,labels,order,idx=0,hist=[];
async function init(){st=await (await fetch(`/api/label?user=${USER}`)).json();labels=st.labels;document.getElementById('u').textContent=USER;
 order=[...Array(st.names.length).keys()];show();}
function nextIdx(){for(let k=0;k<order.length;k++)if(!(st.names[order[k]] in labels))return k;return -1;}
function show(){idx=nextIdx();const n=Object.keys(labels).length;const R=Math.min(240,st.names.length);document.getElementById('cnt').textContent=n>=R?`${n} labelled - required part DONE (more is optional)`:`${n} / ${R} required`;
 document.getElementById('fill').style.width=(100*n/st.names.length)+'%';
 if(idx<0){document.getElementById('I').removeAttribute('src');document.getElementById('view').textContent='All done — thank you.';return;}
 document.getElementById('I').src=`/img?set=label&i=${order[idx]}`;}
let saving=Promise.resolve();function save(){const body=JSON.stringify(labels);const go=()=>fetch(`/api/label?user=${USER}`,{method:'POST',body}).then(r=>{if(!r.ok)throw 0;});saving=saving.then(go).catch(()=>new Promise(r=>setTimeout(r,800)).then(go)).catch(()=>{document.title='SAVE FAILED - reload';});}
function put(v){if(idx<0)return;const name=st.names[order[idx]];labels[name]=v;hist.push(name);document.getElementById('last').textContent='last: '+v;save();show();}
function undo(){const n=hist.pop();if(!n)return;delete labels[n];save();show();}
addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(k==='n')put('node');else if(k==='l')put('link');else if(k==='x')put('neither');else if(k==='z')undo();});
init();</script>"""

INDEX = """<!doctype html><meta charset=utf-8><title>QA final annotation</title>
<style>body{background:#0b0c10;color:#cfd8e3;font:15px ui-monospace,Menlo,monospace;padding:40px;line-height:2}a{color:#6ea8c7}</style>
<h2>QA final — annotation</h2>
<p>1. <a href="/rank?set=cells&user=xiaozao">Rank cells</a> (~300 pairs, ~20 min)</p>
<p>2. <a href="/rank?set=galaxy&user=xiaozao">Rank galaxies</a> (~120 pairs, ~8 min)</p>
<p>3. <a href="/label?user=xiaozao">Label node / link</a> (first 240 required, ~18 min; the rest optional)</p>
<p style="opacity:.6">Other members: change user= in the address (e.g. user=hongyu, user=ruyi).</p>"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, body, ctype='text/html; charset=utf-8', code=200):
        if isinstance(body, str): body = body.encode()
        self.send_response(code); self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store')
        self.end_headers(); self.wfile.write(body)

    def q(self):
        u = urllib.parse.urlparse(self.path)
        return u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}

    def user(self, q):
        u = q.get('user', '')
        if not USER_RE.match(u): raise ValueError('bad user')
        return u

    def do_GET(self):
        path, q = self.q()
        try:
            if path == '/': return self.send(INDEX)
            if path == '/rank': return self.send(PAGE_RANK)
            if path == '/label': return self.send(PAGE_LABEL)
            if path == '/img':
                s = SETS[q['set']]; p = Path(s['paths'][int(q['i'])])
                ctype = mimetypes.guess_type(p.name)[0] or 'image/jpeg'
                return self.send(p.read_bytes(), ctype)
            if path == '/api/rank':
                s, user = q['set'], self.user(q); S = SETS[s]; f = rank_file(s, user)
                pairs, repeats = [], []
                if f.exists():
                    d = json.loads(f.read_text())
                    idx = {n: i for i, n in enumerate(S['names'])}; old = d['images']
                    pairs = [[idx[old[a]], idx[old[b]], v] for a, b, v in d['pairs'] if old[a] in idx and old[b] in idx]
                    repeats = [[idx[old[r[0]]], idx[old[r[1]]], r[2], r[3]] for r in d.get('repeats', []) if old[r[0]] in idx and old[r[1]] in idx]
                return self.send(json.dumps(dict(names=S['names'], target=S['target'], question=S['question'],
                                                 pairs=pairs, repeats=repeats)), 'application/json')
            if path == '/api/label':
                f = label_file(self.user(q))
                labels = json.loads(f.read_text()) if f.exists() else {}
                return self.send(json.dumps(dict(names=SETS['label']['names'], labels=labels)), 'application/json')
            self.send('not found', code=404)
        except Exception as e:
            self.send(f'error: {e}', 'text/plain', 400)

    def do_POST(self):
        with LOCK:
            self._post()

    def _post(self):
        path, q = self.q()
        try:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            if path == '/api/rank':
                s, user = q['set'], self.user(q); S = SETS[s]; f = rank_file(s, user)
                if body.get('images') != S['names']:  # page loaded an older image list: refuse, never mis-index
                    return self.send('image list changed - reload the page', 'text/plain', 409)
                created = json.loads(f.read_text()).get('created', now) if f.exists() else now
                data = dict(schema=SCHEMA, question=S['question'], created=created, updated=now,
                            images=S['names'], pairs=body['pairs'], repeats=body['repeats'])
                tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(data)); tmp.replace(f)
                return self.send('{"ok":true}', 'application/json')
            if path == '/api/label':
                f = label_file(self.user(q)); f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(body, indent=0)); tmp.replace(f)
                return self.send('{"ok":true}', 'application/json')
            self.send('not found', code=404)
        except Exception as e:
            self.send(f'error: {e}', 'text/plain', 400)

if __name__ == '__main__':
    print(f'http://127.0.0.1:{PORT}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
