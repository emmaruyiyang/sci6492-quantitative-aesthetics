# Final project handoff / 交接说明

*scaleviz - one continuous zoom from cell to river to galaxy, built only from
found fragments; models choose and place every fragment.*
*scaleviz：从细胞到河流到星系的连续缩放，只用找来的碎片拼成，每一块碎片由模型挑选和摆放。*

---

## 1. Look at it / 怎么看

```bash
cd final_project/scaleviz
npm install
npm run dev
```

Open / 打开 `http://localhost:5273/?world=xiaozao` - or `hongyuyue`, `ruyi`, `default`.

| key / 操作 | what / 作用 |
|---|---|
| top-right "world" / 右上 world | switch world (whose taste chose the fragments) / 切换世界（谁的口味挑的碎片） |
| `i` / "about" | models and galaxy of this world / 这个世界用的模型和星系 |
| click a fragment / 点碎片 | why it is here (taste rank, P(link), role) / 它为什么在这里 |
| `v` | node/link view: tint by the classifier / 按分类器的判断上色 |
| wheel, drag, space / 滚轮、拖动、空格 | zoom, pan, tour / 缩放、平移、自动巡游 |

## 2. What the models do / 模型在作品里管什么

- **Classifier = deliberate bias / 分类器（刻意的偏见）**: node vs link, trained on
  474 images labelled by Xiaozao across cell, river, galaxy. It decides each
  fragment's ROLE: link -> laid along the river; node -> cell tissue and river hubs.
  节点 vs 连接，用Xiaozao 标的 474 张图（细胞、河流、星系）训练；决定每块碎片的角色：连接去铺河道，节点去长细胞组织和河流枢纽。
- **RankNet chorus / RankNet 合唱**: one taste model per member, trained on each
  member's own pairwise answers. It decides WHICH fragments and WHICH galaxy.
  每人一个口味模型，用本人的两两比较答案训练；决定选哪些碎片、选哪张星系。
- Rule / 规则 (`pipeline/scripts/e5_assemble.py`): 144 tiles per world = 108 node +
  36 link (the only hand-set number: the river must have link tissue); inside
  each role the member's taste picks best-first, max 2 tiles per photo.
  每个世界 144 块 = 108 节点 + 36 连接（唯一人为设定的数，保证河流有材料）；每类里按本人口味从高到低挑，每张照片最多 2 块。

## 3. Where things are / 东西在哪

| what / 内容 | where / 位置 |
|---|---|
| full process log, every number / 完整过程和所有数字 | `pipeline/report/LOG.md` (**start here / 先看这个**) |
| plan + brief requirements R1-R9 / 计划和 brief 要求 | `pipeline/PLAN.md` |
| report figures / 报告图 | `pipeline/report/classifier/`, `pipeline/report/ranknet/`, `pipeline/report/figs/` |
| models / 模型 | `pipeline/models/` (classifier JSON, RankNets in course format / 课程格式) |
| labels, rankings, scores / 标注、排序、分数 | `pipeline/data/` |
| world files / 世界文件 | `scaleviz/public/worlds/<id>/` (`decisions.json` = every decision / 每个决定) |
| frontend <-> pipeline contract / 前后端约定 | `scaleviz/WORLDS.md` |
| source images, tiles (not in git) / 原图和切块（不在 git 里） | `qa_final_data.zip` on the shared drive / 共享网盘（189 MB） |
| **browse everything / 一页看全部成果** | `npm run dev` in `scaleviz/`, then open `localhost:5273/results.html` - three worlds (click any fragment), galaxy + river choices, every model figure / 三个世界（可点碎片）、星系和河流选择、所有模型图 |
| river inside each world / 每个世界里的河流 | `scaleviz/public/worlds/<id>/river/` + `decisions.json` → `river` (format in `WORLDS.md`) |
| **river models / 河流模型** | `pipeline/models/ranknet/taste_<member>_river_<backbone>/` (config.json, weights.pt, `.ranknet.json` card - loads in the course RankNet tools / 可以直接在课程的 RankNet 工具里加载) |
| **each member's river + node/link map / 每人选中的河流和节点/连接分区** | `pipeline/handoff/river_package/` (README inside / 里面有说明) |
| river scores for all 48 candidates / 48 张候选河流的口味分 | `pipeline/data/scores/taste_<member>_river.json` |
| presentation script / 讲稿 | `pipeline/report/presentation_script.md` |

River models / 河流模型: Xiaozao ensemble (CLIP-L + DINOv2-L) CV 0.82, Hongyu DINOv2-L 0.85, Ruyi ensemble 0.88.
For an ensemble, score with both backbones, z-score each over the 48 candidates, and average.
ensemble 的用法：两个 backbone 各打一次分，各自在 48 张候选上标准化，再取平均。
Chosen rivers / 选中的河流: Xiaozao river_0290 (tidal marsh network / 潮沼水网), Hongyu river_0269 (braided, islands / 带岛的辫状河), Ruyi river_0081 (single forest meander / 森林里的单条蛇曲).

Best figures for the report / 报告最该用的图:
`report/figs/e5_worlds.jpg` (three worlds / 三个世界), `classifier/c3_test.png`
(test results / 测试结果), `classifier/c7_heatmaps.png` (networks / 网络热力图),
`ranknet/d5_agreement.png` (taste accuracy vs ceiling / 口味模型准确率与上限),
`ranknet/d6_quadrants.png` (taste x classifier / 口味×分类器四象限),
`ranknet/extremes_*.jpg` (what each of us likes / 每人最喜欢和最不喜欢的).

## 4. Brief requirements: status / 对照 brief 的状态

| | requirement / 要求 | status / 状态 |
|---|---|---|
| R1 | team <= 4 / 不超过 4 人 | done: 3 / 完成 |
| R2 | made **solely** of found fragments / 只由找来的碎片构成 | **to check layer by layer / 需要逐层自检** |
| R3 | models select and assemble / 模型挑选和组装 | done / 完成 |
| R4 | own classifier as deliberate bias / 自己训练的分类器 | done: test AUC 0.93, within-scale 0.89 / 完成 |
| R5 | RankNet per member / 每人一个 RankNet | done: CV 0.72-0.80 / 完成 |
| R6 | Components, Semantic Reference, Object Reference | done (macro Object Ref only 16 images / 宏观只有 16 张) |
| R7 | models applied to Components and Objects / 模型用在组件和对象上 | done / 完成 |
| R8 | models drive constructive generation / 模型驱动建构性生成 | partly: selection + placement + galaxy fields / 部分完成 |
| R9 | uses course methods / 用课上的方法 | done / 完成 |

## 5. What is left - suggested owners / 还剩什么，建议分工

| task / 任务 | suggested / 建议 |
|---|---|
| R2 audit: list every render layer and where its pixels come from (are galaxy stars procedural dots?) / R2 自检：列出每个绘制层的像素来源（星系的点是不是程序生成的？） | Ruyi (knows the renderer / 最熟渲染) |
| Fix: Ruyi's galaxy renders as an over-bright core; About panel shows "pairs 456.00" / 修：如意星系过亮；面板显示 "456.00" | Ruyi or Xiaozao |
| Report text (all figures and numbers are ready) / 报告正文（图和数字都已齐全） | data + classifier: Xiaozao; RankNets + taste differences: Hongyu; assembly + frontend: Ruyi |
| Demo video, slides, rehearsal / 演示视频、展示稿、排练 | Hongyu |
| Optional: more constructive generation (A7 remap / A9 optimisation) / 可选：更建构性的生成 | if time / 看时间 |
| Performance check on the new worlds / 新世界的性能检查 | Ruyi |

## 6. Things to know / 注意事项

- Link-shaped tiles were cut after we ranked, so their taste scores are the
  models' extrapolation. / 连接切块是排序之后才切的，它们的口味分是模型推测的。
- Ruyi's galaxy taste could not be learned from image features (CV 0.57), so
  her galaxy is ranked straight from her own answers (Bradley-Terry); said so
  in the About panel. / 如意的星系口味学不出来（0.57），星系直接用她自己的答案排序；About 面板里写明了。
- Our three tastes really differ: one member's model predicts another's
  answers at only 0.54-0.63. That is a finding, not a bug. / 三人口味确实不同，互相预测只有 0.54–0.63，这是结论，不是错误。
- Scripts use absolute paths from Xiaozao's machine; change the constants at
  the top to re-run. / 脚本里是Xiaozao 电脑上的绝对路径，换电脑跑要改开头的路径常量。
- Images: course use only, do not redistribute; copyright is being handled
  by Xiaozao. / 图片仅限课程内部使用，不要外传；版权由Xiaozao 处理。
