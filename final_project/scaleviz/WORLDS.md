# Worlds: the contract between the offline model pipeline and the frontend

The models (a node-vs-link classifier and one RankNet per team member) run
offline in Python (`/Users/wxz/code/course/qa/final/scripts/`). They do not
run in the browser. What the browser gets is one folder per **world**: one
world per team member (their RankNet chose the fragments) plus `default`
(the original V8 assets).

```
public/worlds/
  index.json                      list of worlds, first = default to open
  <id>/
    cells/cell_atlas.png          RGBA atlas, same layout rules as V8 (tile px, cols x rows)
    cells/cell_normal.png         optional (cells.json "normals"); absent -> flat
    cells/cells.json              V8 cells.json + per-tile model fields (below)
    fields/fields.json + *.bin    V8 fields format (galaxy_* from this world's galaxy, river_* shared)
    decisions.json                why every fragment is where it is (click-to-explain)
    galaxy.jpg                    the chosen galaxy photo (640 px)
    river/river.jpg               the river this member's river RankNet ranked first (1600 px)
    river/plink_grid.json         node/link map of that river: P(link) per overlapping window
    river/plink_overlay.jpg       the same map drawn on the photo (red = link, blue = node)
    river/top5.jpg                the member's five favourite rivers
```

## index.json
```json
{ "schema": "qa-final.worlds/1",
  "worlds": [ { "id": "default", "label": "Default (V8)", "member": null, "blurb": "..." },
              { "id": "xiaozao", "label": "Xiaozao's world", "member": "Xiaozao", "blurb": "..." } ] }
```

## cells/cells.json (V8 keys kept, new keys added)
V8 keys: `tile, cols, rows, count, means[count][3], normals?, sources[count], scores[count]`.
New, one entry per tile, same order as the atlas:
- `roles[count]`  `"node"` or `"link"` - the classifier's decision.
  `link` tiles are meant for the river (along the flow); `node` tiles for the cell scale and for hubs/confluences.
- `p_link[count]` classifier probability of "link", 0..1.
- `taste[count]`  this member's RankNet score, z-scored over the candidate pool (higher = preferred). `null` in `default`.

## decisions.json
```json
{ "schema": "qa-final.decisions/1",
  "world": "xiaozao", "member": "Xiaozao", "placeholder": false,
  "models": {
    "classifier":   { "name": "...", "backbone": "...", "cv_auc": 0.0, "note": "..." },
    "taste_cells":  { "name": "...", "backbone": "...", "val_agreement": 0.0, "self_consistency": 0.0, "pairs": 0 },
    "taste_galaxy": { "...": "same keys" } },
  "galaxy": { "chosen": "galaxy_0489.jpg", "taste": 1.2, "rank": 1, "of": 48,
              "runners_up": ["...", "..."], "reason": "one sentence" },
  "cells": [ { "tile": 0, "id": "tile_0123.png", "source": "cell_new/xyz.jpg",
               "taste": 1.3, "taste_rank": 4, "of": 400,
               "p_link": 0.83, "role": "link",
               "reason": "one sentence, shown on click" } ],
  "summary": { "n_cells": 144, "n_link": 60, "n_node": 84 } }
```
Extra keys written by e5_assemble.py (additive, safe to ignore):
`cells[i].family` ("round cell (B3)" / "link-shaped cut (B3b)"), `cells[i].role_rank`/`role_of`
(taste rank inside its role), `galaxy.image` (a 640 px copy of the chosen photo, `worlds/<id>/galaxy.jpg`),
and `summary.pool`, `summary.link_quota`, `summary.families`, `summary.distinct_sources`.
Member worlds have no `cell_normal.png` (no depth maps for cell_new) -> flat.

### River (member worlds)
`decisions.river`: `{chosen, image: "river/river.jpg", taste, rank, of, runners_up,
node_link: {grid: "river/plink_grid.json", overlay, windows, link_share}, top5, reason}`
and `decisions.models.taste_river` (same keys as taste_galaxy).
`plink_grid.json`: `{image_w, image_h, win, stride, rows, cols, p_link[rows][cols]}` -
window (r, c) covers x in [c*stride, c*stride+win), y in [r*stride, r*stride+win)
of the photo resized to image_w x image_h. p_link >= 0.5 = link (channel),
< 0.5 = node (island, bend, pool). Use it e.g. to arrange node tiles where the
river's nodes are and link tiles along its channels.
The `default` world has no river entry (V8 river_ref.jpg).

`cells[i].tile` is the atlas index used by the renderer, so a clicked sprite's
tile index looks up its entry directly.

## Status
- `default` is generated now from V8's own assets by
  `qa/final/scripts/e0_default_world.py`. Its model fields are PLACEHOLDERS
  (`"placeholder": true`, roles alternate by tile index) so the frontend can be
  built and tested before the real models finish.
- `xiaozao`, `hongyuyue`, `ruyi` are written by `qa/final/scripts/e5_assemble.py`
  into the same paths, same schema. Nothing in the frontend should need to
  change when they land, except that they appear in index.json.
