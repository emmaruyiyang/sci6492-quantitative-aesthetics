// Worlds: which member's model output is on screen (see WORLDS.md).
//
// The models run offline. What reaches the browser is one folder per world,
// public/worlds/<id>/, holding the same cells/ and fields/ files V8 read from
// the site root, plus decisions.json - the reason every fragment is where it
// is. `?world=<id>` picks one; with no parameter the first entry of
// worlds/index.json opens. If a world's folder (or the whole worlds/ tree) is
// missing, the loaders fall back to the V8 paths, so an old build still runs.
//
// This module only resolves WHERE things are and keeps the decisions file.
// It does not touch three.js, so content.js and the UI can both import it.

import { asset } from './assets.js';

const W = {
  id: 'default',
  list: [],          // index.json "worlds"
  entry: null,       // this world's index entry
  prefix: '',        // 'worlds/<id>/' or '' (V8 layout)
  decisions: null,   // decisions.json, or null
};

async function json(base, path) {
  try {
    const r = await fetch(asset(base, path));
    if (!r.ok) return null;
    return await r.json();
  } catch (e) {
    return null;
  }
}

export async function resolveWorld(base = '/') {
  const idx = await json(base, 'worlds/index.json');
  const list = (idx && Array.isArray(idx.worlds)) ? idx.worlds : [];
  W.list = list;
  let want = null;
  try { want = new URLSearchParams(location.search).get('world'); } catch (e) { /* no location */ }
  const entry = list.find((w) => w.id === want) || list[0] || null;
  W.entry = entry;
  W.id = entry ? entry.id : (want || 'default');
  if (want && entry && entry.id !== want) {
    console.warn(`[world] "${want}" is not in worlds/index.json; opening "${entry.id}"`);
  }

  // The folder counts as present if its cells.json loads. Anything less and
  // the V8 paths are the safer bet than half a world.
  W.prefix = '';
  if (entry) {
    const probe = await json(base, `worlds/${entry.id}/cells/cells.json`);
    if (probe) W.prefix = `worlds/${entry.id}/`;
    else console.warn(`[world] worlds/${entry.id}/ is missing; using the V8 cells/ and fields/`);
  }
  W.decisions = W.prefix ? await json(base, W.prefix + 'decisions.json') : null;
  return W;
}

export function world() { return W; }

// The decisions.json entry for one atlas tile, or null.
export function tileDecision(tile) {
  const c = W.decisions && W.decisions.cells;
  if (!c) return null;
  if (c[tile] && c[tile].tile === tile) return c[tile];
  return c.find((e) => e.tile === tile) || null;
}
