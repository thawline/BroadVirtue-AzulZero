# BroadVirtue-AzulZero v4.7-s1002 · Continuous PUCT

沿用第 5 轮权重，在同一棵树上持续追加搜索，跨步保留可复用子树。独立复测不含初筛。配对重采样的 95% 区间为 58.40% 至 66.60%，仍包含低于 60% 的值。

This edition retains the round 5 weights. Search extends the live tree across checkpoints and reuses compatible subtrees. Effort is set to 3.25. The 512-game validation excludes the 128-game screen. The observed 62.50% has a paired bootstrap 95% interval of 58.40% to 66.60%. It does not establish a long-run rate above 60%.

**Opponent** · [ladrilho Master · twelfth 120](https://github.com/gcangussu/ladrilho/tree/4469b797747ab225ad43754c813823fd7e40a253)

| Sample | Wins / draws / losses | Strict wins | Half-draw points | Wins starting / responding |
|---|---:|---:|---:|---:|
| [validation](validation.csv) | 320 / 17 / 175 | 62.50% | 64.16% | 187 / 133 |

Master uses its 10,000-visit setting. BroadVirtue stops adaptively. Wall time and simulation counts differ. Each opening is played twice with seats exchanged. Draws remain in the denominator. Different runs have different openings. Only the two-player colored-wall game was tested.

[Run locally](../../README.md) · [Parameters and hashes](model.json) · [Leaf weights](../../nets/n46/weights.pt) · [Search source](../../src/reuse47)

```bash
python editions/play.py v4.7-s1002
python editions/play.py v4.7-s1002 --search --seed 1961026560
```

The first command tests the leaf model on CPU. The second runs the search after building the optional extensions. The reported matches ran on the original batched system. This single-board port is for local inference and inspection. Small numerical differences can change search paths.
