# BroadVirtue-AzulZero v4.6-r005 · Hybrid leaf evaluation

第 5 轮策略与胜平负估值配合快速评估和动态搜索。对手切换到 Master，这 128 局用于初筛。

Round 5 combines an updated policy and WDL head, tactical scouting, a reply model and adaptive search. This 128-game screen against a new opponent was used for selection. Treat it as exploratory.

**Opponent** · [ladrilho Master · twelfth 120](https://github.com/gcangussu/ladrilho/tree/4469b797747ab225ad43754c813823fd7e40a253)

| Sample | Wins / draws / losses | Strict wins | Half-draw points | Wins starting / responding |
|---|---:|---:|---:|---:|
| [screen](screen.csv) | 68 / 4 / 56 | 53.12% | 54.69% | 39 / 29 |

Master uses its 10,000-visit setting. BroadVirtue stops adaptively. Wall time and simulation counts differ. Each opening is played twice with seats exchanged. Draws remain in the denominator. Different runs have different openings. Only the two-player colored-wall game was tested.

[Run locally](../../README.md) · [Parameters and hashes](model.json) · [Leaf weights](../../nets/n46/weights.pt) · [Search source](../../src/fast443)

```bash
python editions/play.py v4.6-r005
python editions/play.py v4.6-r005 --search --seed 1860010240
```

The first command tests the leaf model on CPU. The second runs the search after building the optional extensions. The reported matches ran on the original batched system. This single-board port is for local inference and inspection. Small numerical differences can change search paths.
