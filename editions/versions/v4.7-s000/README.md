# BroadVirtue-AzulZero v4.7-s000 · Full-tree PUCT

沿用第 5 轮权重，改为全树 PUCT。单树达到一万次后，可以继续合并新树结果。

The frozen round 5 leaf evaluator now drives PUCT throughout the tree. The exploration coefficient is 2 and the first-play penalty is 0.12. Beyond 10,000 visits, the controller combines successive trees.

**Opponent** · [ladrilho Master · twelfth 120](https://github.com/gcangussu/ladrilho/tree/4469b797747ab225ad43754c813823fd7e40a253)

| Sample | Wins / draws / losses | Strict wins | Half-draw points | Wins starting / responding |
|---|---:|---:|---:|---:|
| [validation](validation.csv) | 286 / 22 / 204 | 55.86% | 58.01% | 169 / 117 |

Master uses its 10,000-visit setting. BroadVirtue stops adaptively. Wall time and simulation counts differ. Each opening is played twice with seats exchanged. Draws remain in the denominator. Different runs have different openings. Only the two-player colored-wall game was tested.

[Run locally](../../README.md) · [Parameters and hashes](model.json) · [Leaf weights](../../nets/n46/weights.pt) · [Search source](../../src/puct47)

```bash
python editions/play.py v4.7-s000
python editions/play.py v4.7-s000 --search --seed 1960000512
```

The first command tests the leaf model on CPU. The second runs the search after building the optional extensions. The reported matches ran on the original batched system. This single-board port is for local inference and inspection. Small numerical differences can change search paths.
