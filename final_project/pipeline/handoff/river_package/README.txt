River package - each member's river, chosen by their river taste RankNet
=========================================================================
rivers.json            per member: chosen photo, taste z, runners-up, all 48 ranked,
                       model numbers (CV agreement, self-consistency, ceiling, pairs),
                       node/link grid summary
<member>/river.jpg     the chosen river photograph (long side 2048)
<member>/top5.jpg      the member's five favourite rivers
<member>/plink_grid.json
                       node/link map of the chosen river: the photo resized to
                       image_w x image_h, cut into overlapping square windows
                       (win px, step stride px); p_link[r][c] = classifier P(link)
                       of the window at x = c*stride, y = r*stride. >= 0.5 -> link
                       (channel), < 0.5 -> node (confluence, island, lake, bend).
<member>/plink_overlay.jpg
                       the same map drawn on the photo (red = link, blue = node)
overview.jpg           the three rivers side by side

How the models were made: final_project/pipeline/report/LOG.md
(rankings: 48 river candidates, 120-156 pairs per member, rank_river.html).
