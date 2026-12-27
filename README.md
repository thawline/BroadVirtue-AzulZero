# BroadVirtue-AzulZero · 博德

Two-player Azul agents with frozen weights, offline search and paired match records. The original V2.1 release below also supports three and four players.

[中文说明](README.zh-CN.md) · [Run an edition](editions/README.md) · [Releases](https://github.com/thawline/BroadVirtue-AzulZero/releases)

| Edition | Opponent | Sample | W / D / L | Strict wins |
|---|---|---|---:|---:|
| [v4.2-w010](editions/versions/v4.2-w010) · First paired benchmark | Gen 2300 · 2,048 | [validation](editions/versions/v4.2-w010/validation.csv) | 493 / 35 / 472 | **49.30%** |
| [v4.2-w016](editions/versions/v4.2-w016) · Branch evaluation | Gen 2300 · 2,048 | [validation](editions/versions/v4.2-w016/validation.csv) | 565 / 18 / 417 | **56.50%** |
| [v4.2-c321](editions/versions/v4.2-c321) · Refill search | Gen 2300 · 2,048 | [validation](editions/versions/v4.2-c321/validation.csv) | 600 / 23 / 377 | **60.00%** |
| [v4.2-c321](editions/versions/v4.2-c321) · Refill search | Gen 2300 · 2,048 | [replication](editions/versions/v4.2-c321/replication.csv) | 607 / 17 / 376 | **60.70%** |
| [v4.6-r005](editions/versions/v4.6-r005) · Hybrid leaf evaluation | Master · 10,000 | [screen](editions/versions/v4.6-r005/screen.csv) | 68 / 4 / 56 | **53.12%** |
| [v4.7-s000](editions/versions/v4.7-s000) · Full-tree PUCT | Master · 10,000 | [validation](editions/versions/v4.7-s000/validation.csv) | 286 / 22 / 204 | **55.86%** |
| [v4.7-s1002](editions/versions/v4.7-s1002) · Continuous PUCT | Master · 10,000 | [validation](editions/versions/v4.7-s1002/validation.csv) | 320 / 17 / 175 | **62.50%** |

Wins are divided by all games. Each opening is played with both seat assignments. The budgets above are the opponent settings. Screens, validations and replications are kept separate.

This edition retains the round 5 weights. Search extends the live tree across checkpoints and reuses compatible subtrees. Effort is set to 3.25. The 512-game validation excludes the 128-game screen. The observed 62.50% has a paired bootstrap 95% interval of 58.40% to 66.60%. It does not establish a long-run rate above 60%.

```bash
python -m pip install -r requirements.txt
python editions/play.py v4.7-s1002
python editions/check.py
```

## Original V2.1 release

**An 811,405-parameter PyTorch agent for 2–4 player Azul.** Run the released policy on a CPU, inspect a move, or build the C++ search extension to train and evaluate your own agent.

**博德 · 花砖物语 AI** 用一个小模型处理双人、三人和四人局。仓库提供 5 万局训练结束时的权重、三个开局示例、训练代码和 4,000 局双人测试记录。

[中文指南](README.zh-CN.md) · [Model card](MODEL_CARD.md) · [Download weights](weights/azulzero-v2.1-50k.pt) · [Game scores](benchmarks/games.csv)

## Try a move

Use Python 3.11 in a fresh virtual environment. The three example positions run on CPU with PyTorch. No compiler, account or training run is required.

```bash
git clone https://github.com/thawline/BroadVirtue-AzulZero.git
cd BroadVirtue-AzulZero
python -m pip install -r requirements.txt
python predict.py --players 2
python predict.py --players 3
python predict.py --players 4
```

In the [two-player example](examples/opening-2p.json), factory 3 has three blue tiles and a black tile. The top action is **take all three blue tiles and fill pattern line 3**. The policy assigns that move about 74.8% of the probability mass across legal actions. The separate `seat_shares` output estimates each seat's share of first place, beginning with the player to move.

Pass `--input position.json` to evaluate a different encoded position. See the [input format](MODEL_CARD.md#interface) for the observation layout and action IDs.

## What the agent learns

- **One network for three table sizes.** Factory features share weights. A residual trunk and player-count adjustments produce a masked policy and a value for each active seat.
- **Search across rounds.** Each player selects moves using their own value estimate. Chance nodes sample replenishment from the remaining supply, including recycled tiles when needed.
- **More search at selected decisions.** During training, the usual 128 simulations rise to 512 on sampled moves, 1,024 for contested tiles and 2,048 for potential endings. The last two budgets each have a two-move cap per game.
- **Two training-only predictions.** The learner estimates next-round color supply and the next player's color choice in the current round. The inference export omits these auxiliary heads.

## Two-player evaluation

The released round 507 model played two older checkpoints under equal budgets. Each row covers **500 deal seeds × 2 seat rotations**. A win requires the higher final score or, on equal scores, more complete horizontal rows.

| Opponent | New simulations per move, both sides | Wins | Draws | Losses | Win rate | Mean margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early PPO | 64 | 785 | 21 | 194 | 78.5% | +11.50 |
| Early V2.0 | 64 | 709 | 7 | 284 | 70.9% | +7.68 |
| Early PPO | 0 | 727 | 12 | 261 | 72.7% | +10.88 |
| Early V2.0 | 0 | 680 | 8 | 312 | 68.0% | +7.98 |

These are internal comparisons against earlier models in the same project. Human strength and rankings remain untested. Use `python benchmarks/verify.py` to recompute the results from the scores, including paired 95% intervals. The [model card](MODEL_CARD.md#evaluation) describes both opponents.

## Build search and training

The optional extension uses [Ceramic](https://github.com/Swynfel/ceramic), a separate GPLv3 dependency. The following commands use its exact training revision. Windows x64 with CPython 3.11 and Zig 0.13.0 was tested locally. The Unix build path uses a C++17 compiler and Python headers and is untested.

```bash
python -m pip install -r requirements-native.txt
git clone https://github.com/Swynfel/ceramic.git .deps/ceramic
git -C .deps/ceramic checkout --detach 09033bf775034266403f22de18b0d3857553848d
python build_native.py
python -m unittest -v test_release test_training test_search test_v2 test_v21
python train_v21.py --device cpu --smoke
```

The smoke run starts from the public weights with small budgets. It runs 13 training games, three validation games, one optimizer update and a nine-game evaluation. A new run directory appears in `az21_runs/`. Full training uses larger budgets. To run one standard iteration or inspect a supply forecast, run the corresponding command.

```bash
python train_v21.py --iterations 1
python tile_forecast.py
```

See [training and resume instructions](MODEL_CARD.md#training) for full experiments. The optional local training dashboard runs with `python dashboard.py --v21` at `http://127.0.0.1:8767/`. Keep it local.

## Name, credits and license

**BroadVirtue** renders 博德, the idea of virtue broad in scope. AzulZero refers to Azul and the AlphaZero-style self-play approach. This independent research project has no affiliation with the game's publisher or Google DeepMind.

The project code, released model and evaluation data are provided under [GNU GPL v3.0](LICENSE). [Ceramic](https://github.com/Swynfel/ceramic/tree/09033bf775034266403f22de18b0d3857553848d) by Quentin Gendre and Tomoyuki Kaneko retains its upstream license. See [dependency notes](MODEL_CARD.md#native-dependency) for build-time changes.
