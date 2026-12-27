# Two-player editions · 双人版

The source archive includes the student weights. Download a tagged ZIP or check out the tag, then run these commands from the repository root. A newer tag also contains the preceding editions. Use the edition identifier from the [results table](../README.md).

从版本页下载 ZIP，解压后在仓库根目录运行。每个版本包含截至当时的学生权重。以下示例使用 Python 3.11 和 CPU。第一条推理命令返回神经网络先验和胜平负估值，完整搜索需要下面的编译步骤。

## Quick check

```bash
python -m pip install -r requirements.txt
python editions/play.py v4.7-s1002
python editions/check.py
```

The quick check evaluates the first of three bundled positions. The prior is masked over the supplied legal actions. The WDL vector is in win, draw, loss order from the mover's perspective. The reported match results used tree search. The check script verifies the leaf tensor digest, policy and value reference vectors and every row of the score tables. It does not rerun opponents.

## Offline search · 运行实际搜索

Use a fresh checkout and a Python 3.11 virtual environment. Native builds were tested on Windows x64 with Zig 0.13.0. The Unix path needs Python development headers and a C++20 compiler and has not been tested. No account or teacher weights are required to select a move.

```bash
python -m pip install -r requirements-native.txt
git clone https://github.com/Swynfel/ceramic.git .deps/ceramic
git -C .deps/ceramic checkout --detach 09033bf775034266403f22de18b0d3857553848d
git clone https://github.com/grzhx/azul-alpha-zero.git .deps/azul-alpha-zero
git -C .deps/azul-alpha-zero checkout --detach ad1985c532d67312d6cadf3cf1640b65fd99ff7c
python build_native.py
python build_native.py --endgame
python editions/build.py
python editions/play.py v4.7-s1002 --search --seed 1961026560
```

The example searches a single board, one leaf at a time. On CPU a long decision may take minutes. Use `--moves` followed by integer public action IDs to replay a prefix after the seed. This reconstructs the board from scratch. A fresh invocation does not inherit the search history of an earlier invocation. To retain compatible trees in a session, keep one Search instance per player, call observe before every move, choose only on the player's turn, then apply the actual move to the referee and commit it to both instances. When using an earlier installed extension, ensure the project root and editions directory have no stale binaries.

历史成绩来自原始批量对战。这里在 CPU 上逐局搜索，单步可能需要几分钟。已有依赖时可设置 CERAMIC_ROOT 指向 Ceramic 仓库，AZUL_ROOT 指向另一个仓库的 include 目录。学生推理不需要联网。重复调用命令会从头恢复公开棋盘。长对局若要复用树，请保留同一个 Search 实例。

## Inputs and scores

- In a prior-only run, `--input` accepts one JSON object with an x array of 172 floats and a legal array of action indices. See each net's vectors.json. The board uses the acting player's view in the upstream engine's observation format. Entries 0–29 describe the five factories then center, 30–153 the two player boards, and the remaining entries the supply and turn information. The internal legal list uses six sources, five colors and six destinations, with center and floor last. It is for draft states only.
- The displayed action is in the public Ceramic order, with center first and floor first. Decode it as 30 × source + 6 × color + destination. Source 0 is center and 1–5 are factories, color is 0–4 and destination 0 is floor, 1–5 are pattern lines.
- Each CSV gives the opening seed, student seat (0 starts), both final point totals and completed rows, and result (+1, 0, −1). Ties in points compare completed rows. Strict wins count a draw as zero. Half-draw points count it as 0.5. The same opening is played twice with seats exchanged. Later refills follow the remaining supply in each game.
- Each model.json records the exact search parameters, result counts and hashes of relevant source artifacts. The published weight file is a portable tensor export, so its digest differs from the training file. The Python evaluation graph was generated with PyTorch FX for a single board. names.json maps tensor aliases to the originating layers where available. Each exported leaf was compared with the original on 122 draft states and 45 refill states. A portable CPU build may diverge numerically from GPU batches. The package is for inference and checking scores. It omits optimizers, training corpora and external agents.

## Dependencies and attribution

The [Ceramic environment](https://github.com/Swynfel/ceramic/tree/09033bf775034266403f22de18b0d3857553848d) supplies the referee. The public observation format, end features, upstream search dependency and generation 2300 benchmark come from [grzhx/azul-alpha-zero](https://github.com/grzhx/azul-alpha-zero/tree/ad1985c532d67312d6cadf3cf1640b65fd99ff7c). The build checks the exact upstream header IDs and applies edition-specific search changes locally. The student learned from teacher signals and game records. The repository distributes the exported student parameters and integration code. Upstream projects and external weights remain separate. See [license](../LICENSE).


## Adaptive editions · 自主搜索

The V4.6 round 5 network combines a frozen backbone with policy and value residuals. Its additional artifacts are stored in extended. The rapid evaluator is an NNUE, and the rank and routing graphs control candidate selection and early checkpoints. The stopping rule inspects agreement, value movement and visit distributions. The effort factor changes when another search stage is worthwhile. It does not impose a total simulation count. Proofs and forced choices can finish before any tree simulation.

The opponent in this group is [ladrilho Master](https://github.com/gcangussu/ladrilho/tree/4469b797747ab225ad43754c813823fd7e40a253), twelfth generation 120, configured for 10,000 visits. The student used Master supervision during development. At play time the student sees only its own search and public observations. These experiments compare configured playing strength, with no equal-time claim.

这一组对战 Master 的一万次配置。学生自主决定搜索量，双方没有统一耗时。模型编号同时标识参数和搜索算法，同一套神经网络可以对应多种搜索版本。
