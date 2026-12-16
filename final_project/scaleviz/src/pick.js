// Click-to-explain: which fragment is under the pointer?
//
// Cells are point sprites in thousands of chunks, many of them drawn only as
// baked stand-ins, so there is nothing to ray-cast against. But every chunk
// is deterministic - the same (node, station) always builds the same cells -
// so picking is done on the CPU against the CONTENT, not against the GPU:
// find the cell-chunk stations under the click, rebuild those chunks, and
// take the cell whose disc holds the point. That is also what you would see
// if you zoomed in, which is the honest answer when what is on screen is a
// stand-in.

import { getRiverGraph, getCellOrigins, buildChunk, LEVELS, LEVEL_EXTENT,
         CELL_CHUNK_SPAN, stationRole, cellPalette, isHubNode,
         ROLE_ANY } from './content.js';

const CELL_UNIT = LEVELS[0].unit;
const RIVER_UNIT = LEVELS[1].unit;
// A cell chunk's ink reaches ~1.06 units from its station (content.js).
const STATION_R = 0.5 * CELL_CHUNK_SPAN;
// Below this a cell is too small on screen to point at; answer with the
// tissue (the chunk's palette) instead of one photograph.
const MIN_CELL_PX = 5;
const MAX_CHUNKS = 14;

// ax, ay: the click in absolute units. pxPerUnit: screen px per absolute unit.
// galaxyWeight: the galaxy level's opacity now; once it dominates, what the
// viewer is looking at is the galaxy, not a river under it.
export function pickAt(ax, ay, pxPerUnit, galaxyWeight = 0) {
  if (galaxyWeight > 0.5) return { kind: 'galaxy' };
  const g = getRiverGraph();
  const reach = RIVER_UNIT * LEVEL_EXTENT[1] * 1.6;
  const reach2 = reach * reach;
  // A river node's stand-in is a quad LEVEL_EXTENT[1] river units in
  // half-size, centred on the node, and it is a baked picture of a
  // representative node, not of this one - so its ink need not lie on this
  // node's stations. A click inside it that misses every station still
  // means "this river here".
  const quad = RIVER_UNIT * LEVEL_EXTENT[1];
  const cands = [];
  let best = null, near = null, nearD2 = Infinity;
  for (let i = 0; i < g.n; i++) {
    if (!g.active[i]) continue;
    const dx = g.pos[i * 3] - ax, dy = g.pos[i * 3 + 1] - ay;
    const nd2 = dx * dx + dy * dy;
    if (nd2 > reach2) continue;
    if (Math.abs(dx) < quad && Math.abs(dy) < quad && nd2 < nearD2) { nearD2 = nd2; near = i; }
    const { origins, count } = getCellOrigins(i);
    for (let j = 0; j < count; j++) {
      const ex = origins[j * 3] - ax, ey = origins[j * 3 + 1] - ay;
      const d2 = ex * ex + ey * ey;
      if (d2 > STATION_R * STATION_R) continue;
      const c = { node: i, station: j, d2, x: origins[j * 3], y: origins[j * 3 + 1] };
      cands.push(c);
      if (!best || d2 < best.d2) best = c;
    }
  }
  if (!best && near !== null) {
    const { origins, count } = getCellOrigins(near);
    let bj = -1, bd = Infinity;
    for (let j = 0; j < count; j++) {
      const d2 = (origins[j * 3] - ax) ** 2 + (origins[j * 3 + 1] - ay) ** 2;
      if (d2 < bd) { bd = d2; bj = j; }
    }
    if (bj >= 0) {
      const role = stationRole(near, bj);
      return { kind: 'tissue', approx: true, node: near, station: bj, role,
               hub: isHubNode(near), palette: cellPalette(near, role) };
    }
  }
  if (!best) return { kind: 'galaxy' };

  const role = stationRole(best.node, best.station);
  const tissue = {
    kind: 'tissue', node: best.node, station: best.station, role,
    hub: isHubNode(best.node), palette: cellPalette(best.node, role),
  };

  // Typical big cell is ~0.1 units across; if that is under a few px, a
  // single photograph is not something the viewer can have aimed at.
  if (0.1 * CELL_UNIT * pxPerUnit < MIN_CELL_PX) return tissue;

  cands.sort((a, b) => a.d2 - b.d2);
  let hit = null;
  for (const c of cands.slice(0, MAX_CHUNKS)) {
    const data = buildChunk(0, c.node, c.station);
    const n = data.size.length;
    for (let k = 0; k < n; k++) {
      const px = c.x + data.pos[k * 3] * CELL_UNIT;
      const py = c.y + data.pos[k * 3 + 1] * CELL_UNIT;
      // size is the sprite's side; the photographed cell fills ~0.9 of it
      const r = 0.45 * data.size[k] * CELL_UNIT;
      const d = Math.hypot(px - ax, py - ay);
      if (d > r) continue;
      // Later points draw over earlier ones within a chunk; across chunks
      // the order is not known, so prefer the cell the click is most
      // centred in, and the bigger one on a tie.
      const score = d / r - 0.02 * data.size[k] / 0.1;
      if (!hit || score < hit.score) {
        hit = { score, node: c.node, station: c.station,
                tile: Math.floor(data.aux[k] / 8 + 1e-4) };
      }
    }
  }
  if (!hit) return tissue;
  const r = stationRole(hit.node, hit.station);
  return {
    kind: 'cell', tile: hit.tile, node: hit.node, station: hit.station,
    role: r, hub: isHubNode(hit.node), palette: cellPalette(hit.node, r),
  };
}

export { ROLE_ANY };
