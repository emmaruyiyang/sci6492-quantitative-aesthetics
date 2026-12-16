// The overlay that makes the models legible: which world (whose taste) is on
// screen, why a fragment is where it is, and the node/link bias.
//
// Plain DOM, styles injected from here, so the piece's own index.html stays
// as it was and a later visual port can replace this file wholesale.

import { asset } from './assets.js';
import { cellMeta, cellAtlasPath, cellRoles } from './cells.js';
import { tileDecision } from './world.js';
import { ROLE_NODE, ROLE_LINK } from './content.js';

const CSS = `
#wui { position:fixed; right:12px; top:12px; z-index:20; display:flex; flex-direction:column;
       align-items:flex-end; gap:6px; font:11px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
       color:#9fb3c8; }
#wui .bar { display:flex; gap:6px; }
#wui button { font:inherit; color:#cfe3ef; background:rgba(5,6,10,.6);
       border:1px solid rgba(159,179,200,.22); border-radius:6px; padding:4px 9px; cursor:pointer;
       backdrop-filter:blur(6px); }
#wui button:hover { border-color:rgba(159,179,200,.5); color:#fff; }
#wui button[aria-pressed="true"] { border-color:#e0a46a; color:#fff;
       background:linear-gradient(90deg, rgba(224,128,51,.28), rgba(56,168,255,.28)); }
#wui button:disabled { opacity:.4; cursor:default; }
#wui .menu { background:rgba(5,6,10,.85); border:1px solid rgba(159,179,200,.22);
       border-radius:6px; padding:4px; width:260px; backdrop-filter:blur(8px); }
#wui .menu[hidden] { display:none; }
#wui .menu a { display:block; padding:6px 8px; border-radius:4px; color:#cfe3ef;
       text-decoration:none; cursor:pointer; }
#wui .menu a:hover { background:rgba(110,168,199,.14); }
#wui .menu a.cur { box-shadow:inset 2px 0 0 #6ea8c7; }
#wui .menu a small { display:block; color:#7f93a7; white-space:normal; }
#wpanel { position:fixed; right:12px; top:52px; z-index:19; width:320px; max-height:calc(100vh - 120px);
       overflow:auto; background:rgba(5,6,10,.86); border:1px solid rgba(159,179,200,.22);
       border-radius:8px; padding:12px 14px; color:#9fb3c8; backdrop-filter:blur(8px);
       font:11px/1.55 ui-monospace, SFMono-Regular, Menlo, monospace; }
#wpanel[hidden] { display:none; }
#wpanel h3 { margin:0 22px 8px 0; font-size:12px; color:#e6edf3; font-weight:600; }
#wpanel h4 { margin:12px 0 4px; font-size:11px; color:#cfe3ef; font-weight:600;
       text-transform:uppercase; letter-spacing:.06em; opacity:.8; }
#wpanel .x { position:absolute; right:8px; top:6px; background:none; border:0; color:#9fb3c8;
       font:16px/1 ui-monospace, Menlo, monospace; cursor:pointer; }
#wpanel .x:hover { color:#fff; }
#wpanel dl { display:grid; grid-template-columns:auto 1fr; gap:2px 10px; margin:0; }
#wpanel dt { color:#7f93a7; }
#wpanel dd { margin:0; color:#cfe3ef; word-break:break-word; }
#wpanel p { margin:6px 0; }
#wpanel .why { color:#e6edf3; }
#wpanel .warn { color:#d9b36b; }
#wpanel .muted { color:#6b7d8f; }
#wpanel .row { display:flex; gap:10px; align-items:flex-start; }
#wpanel .thumb { flex:none; width:88px; height:88px; border-radius:6px; background-color:#0c0f16;
       background-repeat:no-repeat; border:1px solid rgba(159,179,200,.18); }
#wpanel .thumbs { display:flex; flex-wrap:wrap; gap:6px; margin-top:4px; }
#wpanel .thumbs .thumb { width:44px; height:44px; cursor:pointer; }
#wpanel .thumbs .thumb:hover { border-color:#cfe3ef; }
#wpanel .chip { display:inline-block; padding:0 6px; border-radius:3px; font-weight:600;
       color:#05060a; }
#wpanel .chip.node { background:#e08033; }
#wpanel .chip.link { background:#38a8ff; }
#wpanel .meter { position:relative; height:6px; margin:3px 0 2px; border-radius:3px;
       background:linear-gradient(90deg, #e08033, #555 50%, #38a8ff); }
#wpanel .meter i { position:absolute; top:-3px; width:2px; height:12px; background:#fff;
       margin-left:-1px; }
#wpanel .meter + small { display:flex; justify-content:space-between; color:#6b7d8f; }
#wlegend { position:fixed; left:50%; bottom:14px; transform:translateX(-50%); z-index:10;
       font:11px ui-monospace, Menlo, monospace; color:#cfe3ef; background:rgba(5,6,10,.6);
       border:1px solid rgba(159,179,200,.18); border-radius:6px; padding:4px 10px;
       backdrop-filter:blur(6px); pointer-events:none; }
#wlegend[hidden] { display:none; }
#wlegend b { display:inline-block; width:9px; height:9px; border-radius:50%; margin:0 4px -1px 0; }
`;

const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const num = (v, d = 2) => (v == null || !Number.isFinite(+v) ? null : Number.isInteger(+v) ? String(+v) : (+v).toFixed(d));
const signed = (v, d = 2) => { const s = num(v, d); return s == null ? null : (+v >= 0 ? '+' : '') + s; };

function el(tag, attrs = {}, html = '') {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v; else e.setAttribute(k, v);
  }
  if (html) e.innerHTML = html;
  return e;
}

function dl(rows) {
  const r = rows.filter(([, v]) => v != null && v !== '');
  if (!r.length) return '';
  return '<dl>' + r.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join('') + '</dl>';
}

export function initUI({ base, world, cascade, onSwitchWorld }) {
  document.head.appendChild(el('style', {}, CSS));
  const W = world;
  const D = W.decisions;
  const roles = cellRoles();
  const meta = cellMeta() || { cols: 1, rows: 1, count: 0 };
  const atlasURL = asset(base, cellAtlasPath());

  /* ---- top-right bar ---- */
  const root = el('div', { id: 'wui' });
  const bar = el('div', { class: 'bar' });
  const label = (W.entry && W.entry.label) || W.id;
  const bWorld = el('button', { title: 'Switch world (whose taste chose the fragments)',
                                'aria-haspopup': 'true', 'aria-expanded': 'false' },
                    `world: ${esc(label)} ▾`);
  const bAbout = el('button', { title: 'About this world [i]' }, 'about');
  const bRole = el('button', { title: 'Node/link view: tint every fragment by the classifier\'s reading [v]',
                               'aria-pressed': 'false' }, 'node/link [v]');
  if (!cascade.hasRoles()) {
    bRole.disabled = true;
    bRole.title = 'This world carries no classifier roles';
  }
  bar.append(bWorld, bAbout, bRole);
  const menu = el('div', { class: 'menu', role: 'menu', hidden: '' });
  const list = W.list.length ? W.list : [{ id: W.id, label, blurb: '' }];
  for (const w of list) {
    const a = el('a', { role: 'menuitem', class: w.id === W.id ? 'cur' : '', tabindex: '0' },
      `${esc(w.label || w.id)}${w.blurb ? `<small>${esc(w.blurb)}</small>` : ''}`);
    const go = () => { menu.hidden = true; if (w.id !== W.id) onSwitchWorld(w.id); };
    a.addEventListener('click', go);
    a.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') go(); });
    menu.appendChild(a);
  }
  root.append(bar, menu);
  document.body.appendChild(root);
  bWorld.addEventListener('click', () => {
    menu.hidden = !menu.hidden;
    bWorld.setAttribute('aria-expanded', String(!menu.hidden));
  });

  /* ---- panel ---- */
  const panel = el('div', { id: 'wpanel', hidden: '', role: 'dialog' });
  document.body.appendChild(panel);
  let panelKind = null;
  function show(kind, html) {
    panelKind = kind;
    panel.innerHTML = `<button class="x" title="Close [Esc]" aria-label="Close">×</button>${html}`;
    panel.querySelector('.x').addEventListener('click', close);
    panel.querySelectorAll('[data-tile]').forEach((t) =>
      t.addEventListener('click', () => explainTile(+t.dataset.tile, lastCtx)));
    panel.hidden = false;
    menu.hidden = true;
  }
  function close() { panel.hidden = true; panelKind = null; }

  /* ---- legend for the node/link view ---- */
  const legend = el('div', { id: 'wlegend', hidden: '' },
    '<b style="background:#e08033"></b>node fragment &nbsp; ' +
    '<b style="background:#38a8ff"></b>link fragment &nbsp; ' +
    '<span style="opacity:.6">stronger tint = more confident classifier</span>');
  document.body.appendChild(legend);

  function setRoleView(on) {
    const v = cascade.setRoleView(on);
    bRole.setAttribute('aria-pressed', String(!!v));
    legend.hidden = !v;
  }
  bRole.addEventListener('click', () => setRoleView(!cascade.roleView));

  /* ---- pieces of text ---- */
  const thumb = (t, cls = 'thumb') => {
    const cx = t % meta.cols, cy = Math.floor(t / meta.cols);
    const px = meta.cols > 1 ? (cx / (meta.cols - 1)) * 100 : 0;
    const py = meta.rows > 1 ? (cy / (meta.rows - 1)) * 100 : 0;
    return `<div class="${cls}" data-tile="${t}" title="fragment ${t}" style="` +
      `background-image:url('${atlasURL}');background-size:${meta.cols * 100}% ${meta.rows * 100}%;` +
      `background-position:${px}% ${py}%"></div>`;
  };
  const roleOf = (t) => {
    const d = tileDecision(t);
    if (d && d.role) return d.role;
    if (roles) return roles.isLink[t] ? 'link' : 'node';
    return null;
  };
  const pLinkOf = (t) => {
    const d = tileDecision(t);
    if (d && d.p_link != null) return +d.p_link;
    return roles ? roles.pLink[t] : null;
  };
  const chip = (r) => (r ? `<span class="chip ${r}">${r.toUpperCase()}</span>` : '');

  function modelsHTML(compact) {
    if (!D || !D.models) return '<p class="muted">No model summary in this world (no decisions.json).</p>';
    const m = D.models;
    const line = (name, o, keys) => {
      if (!o) return [name, '<span class="muted">none (not run for this world)</span>'];
      const bits = [o.name, o.backbone].filter(Boolean).map(esc).join(' · ');
      const stats = keys.map(([k, lab]) => (o[k] != null ? `${lab} ${esc(num(o[k]) ?? o[k])}` : null))
        .filter(Boolean).join(', ');
      const note = !compact && o.note ? `<br><span class="muted">${esc(o.note)}</span>` : '';
      return [name, (bits || '<span class="muted">unnamed</span>') + (stats ? `<br>${stats}` : '') + note];
    };
    return dl([
      line('node/link', m.classifier, [['cv_auc', 'CV AUC']]),
      line('taste: cells', m.taste_cells, [['val_agreement', 'val agree'], ['self_consistency', 'self-consist.'], ['pairs', 'pairs']]),
      line('taste: galaxy', m.taste_galaxy, [['val_agreement', 'val agree'], ['self_consistency', 'self-consist.'], ['pairs', 'pairs']]),
      ...(m.taste_river ? [line('taste: river', m.taste_river, [['val_agreement', 'val agree'], ['self_consistency', 'self-consist.'], ['pairs', 'pairs']])] : []),
    ]);
  }

  function galaxyHTML() {
    const gx = D && D.galaxy;
    if (!gx) return '<p class="muted">No galaxy decision recorded.</p>';
    const rank = gx.rank != null ? `#${esc(gx.rank)}${gx.of != null ? ' of ' + esc(gx.of) : ''}` : null;
    return dl([
      ['chosen', esc(gx.chosen)],
      ['taste', signed(gx.taste)],
      ['rank', rank],
      ['runners-up', (gx.runners_up || []).length ? gx.runners_up.map(esc).join(', ') : null],
    ]) + (gx.reason ? `<p class="why">${esc(gx.reason)}</p>` : '');
  }

  function riverHTML() {
    const rv = D && D.river;
    if (!rv) return '';
    const rank = rv.rank != null ? `#${esc(rv.rank)}${rv.of != null ? ' of ' + esc(rv.of) : ''}` : null;
    const img = rv.image && W.prefix ? `<img src="${esc(W.prefix + rv.image)}" style="width:100%;margin:6px 0;border-radius:4px" alt="chosen river">` : '';
    return `<h4>river</h4>` + img + dl([
      ['chosen', esc(rv.chosen)],
      ['taste', signed(rv.taste)],
      ['rank', rank],
      ['node / link', rv.node_link ? `${esc(Math.round(100 * (1 - rv.node_link.link_share)))}% node / ${esc(Math.round(100 * rv.node_link.link_share))}% link windows` : null],
      ['runners-up', (rv.runners_up || []).length ? rv.runners_up.map(esc).join(', ') : null],
    ]) + (rv.reason ? `<p class="why">${esc(rv.reason)}</p>` : '');
  }

  const placeholderNote = () => (D && D.placeholder
    ? '<p class="warn">Placeholder world: the model fields are stand-ins until the real models run.</p>' : '');

  function placementHTML(ctx) {
    if (!ctx || ctx.node == null) return '';
    const where = ctx.role === ROLE_NODE
      ? `inside the hub zone of river node ${ctx.node} (a ${ctx.hub ? 'confluence or outlet' : 'junction'}), where the tissue is woven from <b>node</b> fragments`
      : ctx.role === ROLE_LINK
        ? `along the channel at river node ${ctx.node}, where the tissue is woven from <b>link</b> fragments`
        : `at river node ${ctx.node}; this world has no roles, so the tissue draws on every fragment`;
    return `<h4>why here</h4><p>Station ${ctx.station}, ${where}. ` +
      'Within that role, the palette is the run of fragments whose hue matches the galaxy\'s warmth at this spot.</p>';
  }

  /* ---- panels ---- */
  let lastCtx = null;

  function explainTile(t, ctx) {
    const d = tileDecision(t);
    const role = roleOf(t);
    const pl = pLinkOf(t);
    const of = d && d.of != null ? ` of ${esc(d.of)}` : '';
    const taste = d && d.taste != null
      ? `${signed(d.taste)} z${d.taste_rank != null ? ` · rank #${esc(d.taste_rank)}${of}` : ''}`
      : '<span class="muted">no taste model in this world</span>';
    const memberName = (D && D.member) || (W.entry && W.entry.member);
    const src = d ? d.source : (meta.sources ? meta.sources[t] : null);
    const meter = pl == null ? '' :
      `<div class="meter"><i style="left:${(pl * 100).toFixed(1)}%"></i></div>` +
      '<small><span>node</span><span>link</span></small>';
    show('tile',
      `<h3>fragment ${t} ${chip(role)}</h3>` +
      `<div class="row">${thumb(t)}<div style="flex:1">` +
      dl([
        ['file', d ? esc(d.id) : null],
        ['source', esc(src)],
        ['p(link)', num(pl)],
      ]) + meter + '</div></div>' +
      `<h4>taste${memberName ? ' · ' + esc(memberName) : ''}</h4><p>${taste}</p>` +
      (d && d.reason ? `<p class="why">${esc(d.reason)}</p>` : '') +
      placementHTML(ctx) +
      placeholderNote() +
      `<h4>models</h4>${modelsHTML(true)}`);
  }

  function explainTissue(pick) {
    const r = pick.role === ROLE_NODE ? 'node' : pick.role === ROLE_LINK ? 'link' : null;
    show('tissue',
      `<h3>river tissue ${chip(r)}</h3>` +
      (pick.approx ? '<p class="muted">Nearest river node to the click.</p>' : '') +
      '<p>At this zoom the river is drawn as baked patches of cell tissue. ' +
      'These are the fragments the tissue here is made of; pick one, or zoom in and click a single cell.</p>' +
      `<div class="thumbs">${pick.palette.map((t) => thumb(t)).join('')}</div>` +
      placementHTML(pick) + placeholderNote() + `<h4>models</h4>${modelsHTML(true)}`);
  }

  function explainGalaxy() {
    show('galaxy', '<h3>galaxy</h3>' +
      '<p>Out here every point is light sampled from one galaxy photograph, which this world\'s galaxy taste model chose.</p>' +
      galaxyHTML() + placeholderNote());
  }

  function about() {
    const sm = (D && D.summary) || {};
    let nNode = sm.n_node, nLink = sm.n_link;
    if (roles && (nNode == null || nLink == null)) {
      nLink = roles.isLink.reduce((a, b) => a + b, 0);
      nNode = roles.isLink.length - nLink;
    }
    show('about',
      `<h3>${esc(label)}</h3>` +
      (W.entry && W.entry.blurb ? `<p>${esc(W.entry.blurb)}</p>` : '') +
      dl([
        ['member', esc((D && D.member) || (W.entry && W.entry.member) || '—')],
        ['world id', esc(W.id)],
        ['assets', W.prefix ? esc(W.prefix) : 'V8 paths (no world folder)'],
        ['fragments', esc(sm.n_cells ?? meta.count)],
        ['node / link', nNode != null ? `${esc(nNode)} / ${esc(nLink)}` : '<span class="muted">no roles</span>'],
      ]) +
      placeholderNote() +
      `<h4>models</h4>${modelsHTML(false)}` +
      `<h4>galaxy</h4>${galaxyHTML()}` +
      riverHTML() +
      '<h4>how to read it</h4><p class="muted">Click any fragment to see why it is there. ' +
      '[v] tints every fragment by the classifier\'s node/link reading. ' +
      'Switch worlds to see the same structure assembled by another member\'s taste.</p>');
  }
  bAbout.addEventListener('click', () => (panelKind === 'about' ? close() : about()));

  function explain(pick) {
    lastCtx = pick;
    if (pick.kind === 'cell') explainTile(pick.tile, pick);
    else if (pick.kind === 'tissue') explainTissue(pick);
    else explainGalaxy();
  }

  window.addEventListener('keydown', (ev) => {
    if (ev.target && /INPUT|TEXTAREA/.test(ev.target.tagName)) return;
    if (ev.key === 'v' || ev.key === 'V') setRoleView(!cascade.roleView);
    if (ev.key === 'i') (panelKind === 'about' ? close() : about());
    if (ev.key === 'Escape') { close(); menu.hidden = true; }
  });

  return { explain, setRoleView, about, close };
}
