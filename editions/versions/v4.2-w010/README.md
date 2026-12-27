# BroadVirtue-AzulZero v4.2-w010 · First paired benchmark

第 10 轮学生对第 2300 代的首个千局验证。纯胜率 49.30%，平局折半得分率 51.05%。

Wave 10 is the first student in this series with a 1,000-game validation. The smaller screen is excluded. Its 49.30% strict win rate and 51.05% half-draw score describe the same games.

**Opponent** · [grzhx / generation 2300](https://github.com/grzhx/azul-alpha-zero/releases/tag/v2300.1)

| Sample | Wins / draws / losses | Strict wins | Half-draw points | Wins starting / responding |
|---|---:|---:|---:|---:|
| [validation](validation.csv) | 493 / 35 / 472 | 49.30% | 51.05% | 284 / 209 |

Both sides use 2,048 new visits per ordinary choice. Each opening is played twice with seats exchanged. Draws remain in the denominator. Different runs have different openings. Only the two-player colored-wall game was tested.

[Run locally](../../README.md) · [Parameters and hashes](model.json) · [Leaf weights](../../nets/n10/weights.pt) · [Search source](../../src/duel4)

```bash
python editions/play.py v4.2-w010
python editions/play.py v4.2-w010 --search --seed 1700100000
```

The first command tests the leaf model on CPU. The second runs the search after building the optional extensions. The reported matches ran on the original batched system. This single-board port is for local inference and inspection. Small numerical differences can change search paths.
