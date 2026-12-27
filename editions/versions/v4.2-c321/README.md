# BroadVirtue-AzulZero v4.2-c321 · Refill search

第 74 轮学生配合第 321 项搜索。补砖分支扩展系数为 0.8，两批独立千局分别记录。

Experiment 321 uses the wave 74 student, end-of-round features, corrected refill values and a fixed 0.8 widening multiplier. Two fresh blocks of 1,000 games are reported separately.

**Opponent** · [grzhx / generation 2300](https://github.com/grzhx/azul-alpha-zero/releases/tag/v2300.1)

| Sample | Wins / draws / losses | Strict wins | Half-draw points | Wins starting / responding |
|---|---:|---:|---:|---:|
| [validation](validation.csv) | 600 / 23 / 377 | 60.00% | 61.15% | 343 / 257 |
| [replication](replication.csv) | 607 / 17 / 376 | 60.70% | 61.55% | 362 / 245 |

Both sides use 2,048 new visits per ordinary choice. Each opening is played twice with seats exchanged. Draws remain in the denominator. Different runs have different openings. Only the two-player colored-wall game was tested.

[Run locally](../../README.md) · [Parameters and hashes](model.json) · [Leaf weights](../../nets/n74/weights.pt) · [Search source](../../src/widen319)

```bash
python editions/play.py v4.2-c321
python editions/play.py v4.2-c321 --search --seed 2003500000
```

The first command tests the leaf model on CPU. The second runs the search after building the optional extensions. The reported matches ran on the original batched system. This single-board port is for local inference and inspection. Small numerical differences can change search paths.
