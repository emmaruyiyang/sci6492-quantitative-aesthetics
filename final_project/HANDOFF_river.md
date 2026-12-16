# Handoff: river data + website update / 河流数据和网页更新

Branch `final-integration` on XiaozaoWang's fork (in the PR). Run `npm run dev` in `final_project/scaleviz/`.
分支 `final-integration`（在 PR 里）。在 `final_project/scaleviz/` 里运行 `npm run dev`。

## What's new on the website / 网页更新了什么
- **`localhost:5273/results.html`**: one page with everything / 一页看全部成果
  - the three worlds' 144 fragments; click one to see why it was chosen / 三个世界的 144 个碎片，点一下看为什么选它
  - each member's galaxy and river, plus their river's node/link map / 每人选中的星系和河流，以及河流的节点/连接分区图
  - taste-model accuracy and each person's favourite and least favourite images / 口味模型准确率，每人最喜欢和最不喜欢的图
  - classifier results and the network heatmaps / 分类器结果和网络热力图
- **About panel [i]**: now shows the river model and the chosen river; `pairs 456.00` is fixed to `456` / 关于面板显示河流模型和选中的河流；`pairs 456.00` 已改为 `456`
- **Ruyi's galaxy**: no longer a white blob; arms and tails are visible. Only her `fields/` changed / 如意的星系不再是一团白，能看到旋臂和尾巴；只改了她的 `fields/`
- Cells, roles and the other two galaxies are unchanged / 细胞、角色和另外两个星系都没变

## River data / 河流数据
Each world has its own river, picked first of 48 candidates by that member's river taste model.
每个世界都有自己的河流：由这个人的河流口味模型从 48 张候选里排第一选出。

| world | river | what it looks like / 样子 | node / link |
|---|---|---|---|
| xiaozao | river_0290 | tidal marsh network / 潮沼水网 | 4% / 96% |
| hongyuyue | river_0269 | braided river with islands / 带岛的辫状河 | 39% / 61% |
| ruyi | river_0081 | single meander through forest / 森林里的单条蛇曲 | 14% / 86% |

**Files / 文件**: `public/worlds/<id>/river/`
- `river.jpg`: the chosen photo, 1600 px / 选中的河流照片（1600 px）
- `plink_grid.json`: the node/link map / 节点/连接地图
- `plink_overlay.jpg`: the map drawn on the photo, red = link, blue = node / 画在照片上的地图，红 = 连接，蓝 = 节点
- `top5.jpg`: the member's five favourite rivers / 这个人最喜欢的 5 条河

**In `decisions.json`**:
- `river` holds the chosen river, taste, rank, runners-up, file paths and a one-line reason. / `river` 里有选中的河、口味分、排名、备选、文件路径和一句理由。
- `models.taste_river` holds the river model's accuracy, self-consistency and number of pairs. / `models.taste_river` 里有河流模型的准确率、自洽度和对数。

**Reading `plink_grid.json` / 怎么读 `plink_grid.json`**:
```
{ image_w, image_h, win, stride, rows, cols, p_link[rows][cols] }
```
- Window `(r, c)` covers `x = c*stride … c*stride+win` and `y = r*stride … r*stride+win`, measured on the photo resized to `image_w × image_h`. / 格子 `(r, c)` 覆盖的范围同上，坐标按缩放到 `image_w × image_h` 的照片算。
- `p_link ≥ 0.5` → link (channel) / 连接（河道）
- `p_link < 0.5` → node (island, bend, pool) / 节点（岛、弯、水塘）

## How you could use it / 可以怎么用
1. **River shape**: use `river.jpg` in place of V8's `river_ref.jpg`, so each world zooms into its own river. / **河流形状**：用 `river.jpg` 替换 V8 的 `river_ref.jpg`，每个世界缩放进自己的河。
   - Caveat: V8's `extract_fields.py` expects one channel on a plain background, and these are aerial photos. / 注意：V8 的 `extract_fields.py` 要求白底单条河道，而这些是航拍照片。
   - Ruyi's single meander works most easily; the other two are networks. / 如意的单条蛇曲最好处理，另外两张是网状的。
2. **Place fragments by role**: put node fragments in windows where `p_link < 0.5` and link fragments where `p_link ≥ 0.5`. The fragments then arrange themselves into that member's river. This fits the "three layers" idea best. / **按角色摆碎片**：节点碎片放进 `p_link < 0.5` 的格子，连接碎片放进 `≥ 0.5` 的格子，碎片就会排成这个人的河。最贴合"三层"方案。
3. **Simplest**: show `river.jpg` or `plink_overlay.jpg` as a background or a transition frame at the river scale. / **最简单**：在河流层把 `river.jpg` 或 `plink_overlay.jpg` 当背景或过渡画面。
4. **In the info panel**: show `decisions.river.reason` and `top5.jpg` when someone clicks at the river scale. / **说明面板**：在河流层点击时显示 `decisions.river.reason` 和 `top5.jpg`。

Something worth saying in the talk: Xiaozao and Hongyu both picked rivers that are already networks, and Ruyi picked a single line. Her river taste is almost the opposite of theirs (ρ ≈ −0.86).
讲的时候可以提：Xiaozao 和 Hongyu选的河本身就是网络，Ruyi 选的是一条线，她的河流口味和另外两人几乎相反（ρ ≈ −0.86）。

More: `WORLDS.md` (file format / 格式), `pipeline/handoff/river_package/` (2048 px originals + all 48 ranked / 2048 px 原图和全部 48 张的排序), `pipeline/models/ranknet/taste_*_river_*` (the models / 模型)
