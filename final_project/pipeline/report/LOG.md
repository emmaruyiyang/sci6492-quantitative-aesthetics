# Process log (steps 1-5, 2026-12-14)

Every step: what was done, the exact script, the numbers, what was checked, and
which brief requirement (R1-R9, see PLAN.md section 0) it serves.

## Inputs received
- Node/link labels (single annotator, Xiaozao, U5): 479 answers, 474 usable
  (5 "neither"). Per cell: micro 97 node / 59 link, meso 52 / 116, macro 105 / 45.
  Every cell >= 45 (plan B7 asked >= 40).
- Rankings (`scripts/d3_import_rankings.py`):
  | member | cells pairs | consistency | galaxy pairs | consistency |
  |---|---|---|---|---|
  | Hongyu (`hongyuyue`) | 303 | 26/30 | 132 | 8/12 |
  | Ruyi | 456 | 18/30 | 129 | 10/12 |
  | Xiaozao | 350 (+20 on the 320-tile page) | 19/30 | 154 (+1) | 11/12 |

## Step 0 - Object Reference cleanup (approved by the user)
- Removed 27 images with a written reason each (`data/object_ref/_removed/removed.jsonl`,
  files moved, not deleted): 5 brain-tractography / no-network micro images;
  12 meso (a duplicate, a two-panel composite, 10 of 15 city-light images);
  11 macro (duplicates, nebulae, diagrams with text, a planetarium photo).
- Re-searched Wikimedia + NASA for cosmic-web simulations (`obj_macro3`, 85 hits):
  almost all were the same few images again; 2 new ones passed the duplicate
  check (CLIP cosine < 0.95). Final Object Reference: micro 25, meso 36,
  macro 16 = 77. Macro is below the 25 target - the open libraries are
  exhausted for this subject; quality was preferred over padding.

## Step 1 - embedding cache (`scripts/f1_embed.py`)
- Backbones exactly as the course: classifier = CLIP ViT-B/32 datacomp (A5
  default), DINOv2 ViT-B/14, ResNet-50; RankNet = CLIP ViT-L/14 datacomp and
  DINOv2 ViT-L/14 (A8 pair). L2-normalised (course RankNet normalize=true).
- Deliberate change: letterbox to square with the image's own border colour
  instead of centre-crop (a centre crop cuts the ends off long thin things -
  precisely the node/link evidence). RGBA tiles composited on the piece's
  background #05060a.
- Augmentation for a frozen backbone = cached views: original, grayscale,
  inverted, flip+rot90, 4 random crop/rotate/colour-jitter. Checked visually
  (first version filled rotated corners with the mean colour -> a fake frame
  around dark tiles; fixed to the border colour, re-checked).
- Result: 5,445 vectors per classifier backbone (474 labelled x 8 views + 1,619
  components + 320 tiles + 48 galaxies + Object Reference), 368 per RankNet
  backbone (320 tiles + 48 galaxies). Checked: unit norm, no NaN, cache
  round-trip identical.
- One failure, fixed: the first run crashed because Object Reference files
  were moved during the run; the re-run resumed from cache.

## Step 2 - node vs link classifier (R4 deliberate bias, R6b, R7)
Scripts: `c2_classifier.py` (B8, B9, C1-C5), `c6_apply.py` (C6), `c7_objref.py` (C7).
Results: `report/classifier/results.json`, figures in `report/classifier/`.

- **B8 split**: 20% held-out test (95 images), stratified by scale x label,
  grouped by near-duplicate cluster (none of the 474 labelled images turned out
  to share a cluster). Test set used once, at the end.
- **B9 dataset check** (`b9_umap.png`): the features form three islands = the
  three scales; node/link separates inside each island. Linear decodability
  (5-fold balanced accuracy, CLIP B/32): scale 0.996, background 0.882,
  label 0.855. => scale is the dominant axis, so the headline metric must be
  WITHIN-SCALE AUC (cannot be earned by recognising the scale).
- **C1-C3 CV on the 80%** (best C per backbone, augmented):
  | backbone | CV AUC | within-scale AUC | balanced acc | worst subgroup acc |
  |---|---|---|---|---|
  | CLIP ViT-B/32 datacomp | 0.948 | **0.926** | 0.892 | 0.850 |
  | DINOv2 ViT-B/14 | 0.942 | 0.917 | 0.867 | 0.783 |
  | ResNet-50 | 0.892 | 0.879 | 0.792 | 0.742 |
- **C5 choice**: CLIP ViT-B/32 datacomp, C = 1 (rule: highest within-scale CV
  AUC, ties by worst subgroup). Same backbone as the course A5 default.
- **Test (once)**: accuracy 0.884, balanced 0.886, AUC 0.932, within-scale AUC
  0.890. Confusion: 45/7 node, 4/39 link. Subgroups: micro/dark 0.87,
  micro/light 0.81, meso/dark 1.00, meso/light 1.00, macro/dark 0.80;
  macro/light does not exist in the data (all 150 macro images are dark) -
  reported as a limitation. Out-of-fold over all 474: AUC 0.945,
  within-scale micro 0.91, meso 0.98, macro 0.86.
- **C2 augmentation pays**: test accuracy 0.884 with vs 0.832 without; AUC on
  inverted test images 0.910 vs 0.880 without augmentation; predictions agree
  with the grayscale version 95%, with the inverted 91%.
- **C4 confounds**: scale-only baseline test AUC 0.673 and background-only
  0.480 - the classifier (0.932, within-scale 0.890) is far above both.
  Scale probe on the same features: 0.99 balanced accuracy, yet the
  link direction is nearly orthogonal to the scale directions (cos -0.09,
  +0.10, -0.02). Luminance: pooled test correlation of P(link) with brightness
  looked high inside the link class (+0.59) but stratified by scale x class
  (out-of-fold, n = 45-116 each) it is -0.08 to -0.38 - the pooled number was
  Simpson's paradox (bright aerial rivers vs dark galaxies). No brightness
  shortcut. Weak spot: macro links (edge-on galaxies, filaments) average
  P(link) 0.53 only.
- **Test errors** (`c3_test_errors.jpg`, 11): mostly genuinely ambiguous
  labels (hair-like microvilli and fibre bundles labelled node, a tilted
  galaxy disc labelled link).
- **C6 components** (`c6_distributions.png`, `c6_extremes_*.jpg`; leakage rule:
  390 labelled images use out-of-fold predictions, 82 cell tiles use the fold
  model that never saw their source photo, 1,467 others the production model):
  cell tiles 0.6% link (!), cell_new 29%, cell _original 23%, river 99.6%,
  galaxy 11%, galaxy candidates 8%. => the tile pool has almost no link
  fragments; step 4 is needed.
  Production model saved: `models/classifier/node_link.json`.
- **C7 Object Reference** (`c7_heatmaps.png`): whole images read as link more
  often than not (micro 72%, meso 78%, macro 56%). Junction-vs-segment test:
  plan C7 asked for hand-annotated junctions; replaced by an automatic,
  reproducible proxy (mask -> Zhang-Suen skeleton at 192 px -> spur pruning
  -> junction zones). Two earlier versions gave a junction at every edge bump
  (1,814 junction vs 4 segment windows) and were rejected after visual
  inspection. Final: 63 images, 1,007 junction / 138 segment windows. Window
  level: junction windows are more node-like (AUC of P(node) 0.59 pooled,
  micro 0.62, meso 0.54, macro 0.66). But windows of one image are not
  independent; at IMAGE level (39 images with both kinds) the difference is
  not significant (Wilcoxon p = 0.27; 54% of images). Conclusion for the
  report: the classifier reads the overall gestalt of a fragment (blob vs
  line), not where a junction sits inside a network.

## Step 4 - link-shaped tiles (B3b)
Script: `b3b_link_tiles.py`. Output: `data/pool/link_tiles/` (200 tiles),
`data/pool/link_tiles.json`, sheet `report/figs/b3b_link_tiles.jpg`.

- Why: C6 put only 0.6% of the 320 round-cell tiles on the link side; the
  B3 detector only finds blobs, so the river had no link fragments to use.
- Method: reuses `extract_cells.load/foreground` (same exposure, same 128 px
  tiles). Sliding windows (64/96/128 px at 420 px), shape test inside the
  central disc: mask coverage 6-45%, largest piece >= 60%, PCA elongation
  >= 3, thin (minor sd < 12% of the window) and background on both sides.
  The window is rotated so the line runs horizontally (river tiles follow the
  flow). At most 2 per photograph, best first across photos.
- Iterations (each judged on the contact sheet):
  1. relative alpha (as `cut()`): surrounding tissue became opaque and tissue
     EDGES passed the elongation test -> rejected.
  2. absolute alpha (fg 0.30-0.55) + thinness + both-sides test: clean
     fibres, axons, vessels, filaments. Kept. 497 candidates from 319 photos;
     the top 200 kept (cap raised from 120 so the classifier has more to choose
     from).
- Classifier on the 200 (C6 rule, production model): 54 have P(link) >= 0.5,
  93 >= 0.35 (vs 2 of the 320 round tiles). The most link-like are clean
  single strands; the least are textured discs or curved membranes - the
  classifier does the final filtering, as intended.
- Bug found and fixed on the way: the embedding cache was keyed by path only,
  so re-cut tiles under the same file names kept stale vectors. `f1_embed`
  now stores file mtimes in `data/emb/<backbone>.stamps.json` and drops
  changed files; stale link-tile entries purged and re-embedded. (The first
  120 tiles of the 200-run are the same selection as the 120-run by
  construction - deterministic ranking, only the cap changed - and the
  re-scored numbers came out identical, which confirms it.) Leakage rule:
  60 link tiles come from labelled photos and are scored by the fold model
  that never saw that photo.

## Step 3 - taste RankNets, one per member (D4-D7, R5)
Script: `d4_ranknet.py`. Results `report/ranknet/results.json`, figures
`report/ranknet/`, scores `data/scores/taste_<member>_<set>.json`, models in
course format `models/ranknet/taste_<member>_<set>_<backbone>/`
(config.json, weights.pt, .ranknet.json card).

- Course recipe unchanged (head 128-64-1, dropout 0.3, Adam 1e-3, wd 1e-3,
  batch 64, cosine, 200 epochs), early stopping on a 15% validation split
  (`curves_*.png`: validation loss bottoms out at epoch 13-50 for cells,
  then over-fits - stopping is needed).
- Two changes made after the first run, before reading final numbers:
  1. CV folds are now grouped by unordered pair - the pages asked 1-11 pairs
     twice per member and a copy on each side of a split leaks.
  2. "Learnable" rule fixed in advance: best variant mean - sd > 0.55. If not
     learnable, the member's own answers are fitted directly (Bradley-Terry);
     no feature model is pretended.
- Ceiling: self-consistency c is not itself the ceiling; if each answer
  follows a stable preference with probability q, c = q^2 + (1-q)^2, so the
  ceiling is q = (1 + sqrt(2c-1)) / 2, with a 95% Wilson interval (only 12-30
  repeats, so the intervals are wide). `d5_agreement.png` redrawn with it.

| member | set | pairs | CV agreement (chosen) | ceiling (95% CI) |
|---|---|---|---|---|
| Xiaozao | cells | 370 | 0.800 ensemble | 0.74 (0.50-0.86) |
| Hongyu | cells | 303 | 0.792 ensemble | 0.93 (0.82-0.97) |
| Ruyi | cells | 456 | 0.721 DINOv2-L | 0.72 (0.50-0.86) |
| Xiaozao | galaxy | 155 | 0.779 ensemble | 0.96 (0.77-0.99) |
| Hongyu | galaxy | 132 | 0.778 ensemble | 0.79 (0.50-0.93) |
| Ruyi | galaxy | 129 | 0.574 best -> NOT learnable -> Bradley-Terry | 0.91 (0.66-0.98) |

  Xiaozao/cells sits above its point ceiling but inside the interval: her 30
  repeats happen to be harder pairs than average. Ruyi/galaxy is consistent
  (10/12) yet no feature model reaches 0.6 - with 48 images seen ~5 times
  each, her galaxy taste is not something CLIP/DINO features carry; her
  galaxy choice therefore uses her answers directly.
- **D5 three tastes really differ**: cross-prediction (model of A scored on
  B's answers) 0.54-0.63 for cells vs 0.72-0.80 on own answers; Spearman
  between members' cell scores 0.21 (Xiaozao~Ruyi) to 0.63 (Hongyu~Ruyi);
  galaxy Xiaozao~Hongyu 0.02.
- **D6 what each taste likes** (`extremes_*.jpg`): Hongyu - soft, saturated,
  glowing round blobs; dislikes textured grey sections. Xiaozao - saturated
  red/orange fluorescence with irregular, ragged outlines; dislikes grey EM
  and phase-contrast. Ruyi - smooth, solid, simple single bodies (even
  grey ones); dislikes busy, striped tissue sections. Ruyi's galaxies
  (Bradley-Terry): face-on and edge-on discs rank high, crowded fields low.
- **Link tiles are an extrapolation**: nobody ranked them (the pages were
  built before step 4). Their taste scores are the models' guess; mean z of
  link tiles vs round tiles: Xiaozao -0.15 vs +0.09, Hongyu -0.71 vs +0.44,
  Ruyi -0.43 vs +0.27. Top-144 by taste alone would contain 34 / 3 / 14 link
  tiles - so step 5 needs a role quota for the river (logged there).
- **D7 control - Ruyi's abstract-painting models (A8) on this domain**: on
  Ruyi's own cell answers they reach 0.61-0.66 (vs 0.72 for her new model);
  galaxy 0.49-0.59. Spearman with the new cell model 0.51-0.55. => taste
  transfers partly across domains; a domain-specific model is still better.
- **D6 taste x classifier** (`d6_quadrants.py`, `d6_quadrants.png`): on the
  520-tile pool, quadrant counts (liked node / liked link / disliked node /
  disliked link): Xiaozao 253/23/211/33, Hongyu 228/11/236/45, Ruyi
  223/27/241/29. Taste and P(link) correlate -0.09 / -0.38 / -0.24, almost
  entirely BETWEEN tile families (within round tiles |rho| <= 0.09): the
  tastes do not "see" node vs link, they see the soft-colour look of the
  round tiles. Hongyu's taste and the classifier pull hardest against each
  other - his world will have the least willing river.
- **D6 Object Reference** (`d6_objref_<member>.jpg`): cell-taste models
  applied to the 77 network images (never seen). Ruyi's model likes the
  cosmic-web renders (macro mean z +0.66) and dislikes aerial meso networks;
  Xiaozao's likes micro (+0.44); Hongyu's dislikes all of it (mean -0.55,
  matching his preference for soft blobs). Members agree weakly here too
  (rho 0.06-0.22). Taste is unrelated to whole-image P(link) (|rho| <= 0.11).

## Self-check after steps 1-4 (against the brief and PLAN)
| req | evidence now | status |
|---|---|---|
| R4 own classifier as deliberate bias | node vs link, 474 own labels, 3 backbones compared, test 0.932 AUC / within-scale 0.890, confounds checked (scale, background, luminance) | done |
| R5 RankNet chorus | 3 members x 2 sets, course format + cards, CV vs implied ceiling, between-member disagreement measured; one set (Ruyi/galaxy) honestly declared not learnable | done |
| R6a Components | manifest 2,649 rows, 320 round + 200 link tiles, 48 galaxy candidates | done |
| R6b Semantic reference | 474 labels, >= 45 per scale x class, UMAP check | done |
| R6c Object Reference | 77 network images, 3 scales, cleaned | done (macro only 16 - limitation) |
| R7 models on Components and Objects | C6 distributions, C7 heatmaps + junction test, D6 extremes, quadrants, Object Reference taste | done |
| R3/R8/R9 models select and assemble | step 5 | next |
| R2 found fragments only | unchanged (F3 later) | open |
Deviations from PLAN, all logged above: C7 junctions found automatically
instead of by hand; RankNet early stopping + pair-grouped folds; Bradley-Terry
fallback for Ruyi/galaxy; link tiles (B3b) are taste-extrapolated.

## Step 5 - models select and assemble the worlds (E1, E2, E4, E5; R3, R8, R9)
Script: `e5_assemble.py`. Output: `scaleviz/public/worlds/{xiaozao,hongyuyue,ruyi}/`
(cells/cell_atlas.png 12x12, cells/cells.json, fields/, galaxy.jpg,
decisions.json) and `worlds/index.json`; summary `report/e5_assembly.json`,
sheet `report/figs/e5_worlds.jpg`.

- Rule (E1): pool = 520 tiles. Role = classifier decision (link if
  P(link) >= 0.5) -> 56 link candidates, 464 node. One hand-set number: 36 of
  the 144 atlas slots are reserved for link tiles (the river must have link
  tissue; Hongyu's taste alone would give it 3). Inside each role the
  member's taste picks best-first, max 2 tiles per source photograph.
- Result: 108 node + 36 link per world; 125-138 distinct source photos.
  Families: Xiaozao 54 link-cut tiles / 90 round, Hongyu 34 / 110, Ruyi
  39 / 105 (link-cut tiles that the classifier reads as node also enter the
  node tissue when taste likes them - most of all for Xiaozao). Worlds really
  differ: shared tiles Xiaozao~Hongyu 80, Xiaozao~Ruyi 56, Hongyu~Ruyi 91
  of 144.
- Galaxy (E2): top taste of 48. Xiaozao galaxy_0486 (warm face-on spiral),
  Hongyu galaxy_0484 (barred spiral), Ruyi galaxy_0491 (Bradley-Terry; small
  tilted spiral on a tall dark frame). Fields re-extracted by running V8's
  `tools/extract_fields.py` unchanged except for its galaxy input and output
  folder (string-patched, asserted). The river fields it re-derives from the
  shared river_ref.jpg came out byte-identical to V8's - checked.
- decisions.json (E5): per tile taste rank (overall and within role),
  P(link), role and a one-sentence reason; galaxy rank, runners-up, reason;
  model cards (classifier CV/test AUC; taste CV agreement, self-consistency,
  ceiling, pairs; Ruyi/galaxy marked not learnable).
- Checked in the browser (frontend at localhost:5273, built by the parallel
  frontend session): Hongyu's and Ruyi's worlds load with no console errors;
  galaxy, river (link tiles along the flow) and cell scales render; the about
  panel shows the models and galaxy.
- Not done / limitations: colour grouping is left to the frontend's hue
  palettes (no extra v10 step - v10 source not available, E3 deferred);
  Ruyi's galaxy renders as a small over-bright core (the V8 extractor
  normalises to the image maximum; a tall dark frame concentrates it); the
  about panel prints "pairs 456.00" (frontend number format); no normal maps
  for the new tiles.

## River RankNet - ranking tool (team decision 2026-12-16)
The team decided to add a river taste model, so each member's river RankNet
can choose that world's river reference the way the galaxy RankNet chooses
the galaxy.
- `d8_river_pool.py`: 48 candidates (same size as the galaxy pool) from the
  456 non-excluded river images: CLIP B/32 k-means, K = 48, the most typical
  image of each cluster (cluster sizes 2-23). Sheet `report/figs/d8_river_pool.jpg`:
  meanders, braided channels, deltas, marsh networks, canyons, snow, night.
- `d2_build_offline_rank.py river` -> `tools/rank_river.html` (4.9 MB, works
  offline by double-click): question "Which river do you like more?", target
  120 pairs, same page and controls as the first round; downloads
  `ranking_<name>_river.json` so it cannot be confused with round 1.
- `d3_import_rankings.py` accepts the river set; `d4_ranknet.py` trains river
  automatically once any river ranking is imported (`SETS()`); CLIP-L and
  DINOv2-L embeddings of the 48 are already cached.
- Tested in the browser: answering, keys A/B/S, progress, export (course
  schema), and the importer on a throwaway copy. Test answers deleted.
- Not done yet: e5_assemble does not yet use a river choice - the river field
  needs a river photo it can extract (extract_fields expects one channel on a
  plain ground); to be decided once rankings arrive.

## River RankNets and each member's river (2026-12-16)
- Rankings (rank_river.html): Xiaozao 120 pairs (repeats 9/12), Hongyu 156
  (8/12), Ruyi 120 (11/12). The page's name box was typed "xiaozao2"/"ruyi2"
  (so round-1 answers in the same browser stayed apart); mapped to member ids
  on import (originals kept in data/rankings/raw_river/).
- `d4_ranknet.py` (now with river): CV agreement Xiaozao 0.82 (ensemble),
  Hongyu 0.85 (DINOv2-L), Ruyi 0.88 (ensemble); ceilings 0.85 / 0.79 / 0.96.
  Retraining reproduced the cell and galaxy scores exactly (max difference 0),
  so the worlds are unchanged; CV means moved in the third decimal (thread
  non-determinism in CV only).
- River tastes split two against one: Xiaozao~Hongyu rho +0.86, both vs Ruyi
  -0.86 / -0.80; cross-prediction onto Ruyi 0.14-0.23 (below chance = the
  opposite taste). Xiaozao and Hongyu prefer branching deltas, braided and
  marsh networks; Ruyi prefers single meandering channels through forest.
- `e6_river.py`: top river per member - Xiaozao river_0290 (tidal marsh
  network), Hongyu river_0269 (braided river with islands), Ruyi river_0081
  (single forest meander). Node/link map of each (C7 window method, 1/6 short
  side): link share 96% / 61% / 86% - Hongyu's braided river has the most
  node windows (islands, bars). Package: `handoff/river_package/` (+ .zip).
- Not yet in the frontend worlds: how the river reference enters the zoom is
  being decided with the visualization (V8 extract_fields expects a single
  channel on a plain ground; these are aerial photos).

## Frontend update (2026-12-16)
- Each member's river is now part of their world: `worlds/<m>/river/` (photo,
  node/link grid, overlay, top 5) and `decisions.river` + `models.taste_river`
  (`e6_river.add_to_worlds`, also called by e5 so a rebuild keeps it). WORLDS.md documents it.
- Ruyi's galaxy (galaxy_0491: small core in a tall dark frame) rendered as one
  white blob because the points are sampled from the glow and nearly all landed
  on the core. Rule for every world (e5 `extract_galaxy_fields`): keep V8's glow
  exponent 1.45 unless the mean glow falls below 0.15, then lower it until it
  reaches 0.15. Only Ruyi's changes (Xiaozao 0.19, Hongyu 0.16 at 1.45); arms
  and tidal tails now show. Cell selections unchanged.
- About panel: integers no longer print as "456.00"; river model and river
  decision shown.
- `public/results.html`: one page with the three worlds (clickable fragments),
  galaxy and river choices, all taste and classifier figures.
