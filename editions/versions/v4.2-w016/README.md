# BroadVirtue-AzulZero v4.2-w016 · Branch evaluation

第 16 轮加入分支估值。双方每次普通决策各新增 2,048 次模拟，换用新的开局。

Wave 16 adds a learned branch evaluation. The two agents use the same 2,048 new simulations per ordinary choice. The opening set differs from wave 10.

**Opponent** · [grzhx / generation 2300](https://github.com/grzhx/azul-alpha-zero/releases/tag/v2300.1)

| Sample | Wins / draws / losses | Strict wins | Half-draw points | Wins starting / responding |
|---|---:|---:|---:|---:|
| [validation](validation.csv) | 565 / 18 / 417 | 56.50% | 57.40% | 323 / 242 |

Both sides use 2,048 new visits per ordinary choice. Each opening is played twice with seats exchanged. Draws remain in the denominator. Different runs have different openings. Only the two-player colored-wall game was tested.

[Run locally](../../README.md) · [Parameters and hashes](model.json) · [Leaf weights](../../nets/n16/weights.pt) · [Search source](../../src/duel4)

```bash
python editions/play.py v4.2-w016
python editions/play.py v4.2-w016 --search --seed 1700160000
```

The first command tests the leaf model on CPU. The second runs the search after building the optional extensions. The reported matches ran on the original batched system. This single-board port is for local inference and inspection. Small numerical differences can change search paths.
