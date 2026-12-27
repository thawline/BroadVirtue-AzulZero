# 博德 · BroadVirtue-AzulZero

双人版模型档案。每个版本均附推理权重、搜索配置、棋盘示例和逐局结果。原 V2.1 仍支持 2 至 4 人。

[English](README.md) · [运行说明](editions/README.md) · [版本下载](https://github.com/thawline/BroadVirtue-AzulZero/releases)

| 版本 | 对手 | 样本 | 胜 / 平 / 负 | 纯胜率 |
|---|---|---|---:|---:|
| [v4.2-w010](editions/versions/v4.2-w010) · 首次千局验证 | Gen 2300 · 2,048 | [验证](editions/versions/v4.2-w010/validation.csv) | 493 / 35 / 472 | **49.30%** |
| [v4.2-w016](editions/versions/v4.2-w016) · 分支估值 | Gen 2300 · 2,048 | [验证](editions/versions/v4.2-w016/validation.csv) | 565 / 18 / 417 | **56.50%** |
| [v4.2-c321](editions/versions/v4.2-c321) · 补砖搜索 | Gen 2300 · 2,048 | [验证](editions/versions/v4.2-c321/validation.csv) | 600 / 23 / 377 | **60.00%** |
| [v4.2-c321](editions/versions/v4.2-c321) · 补砖搜索 | Gen 2300 · 2,048 | [复测](editions/versions/v4.2-c321/replication.csv) | 607 / 17 / 376 | **60.70%** |
| [v4.6-r005](editions/versions/v4.6-r005) · 混合估值 | Master · 10,000 | [初筛](editions/versions/v4.6-r005/screen.csv) | 68 / 4 / 56 | **53.12%** |
| [v4.7-s000](editions/versions/v4.7-s000) · 全树 PUCT | Master · 10,000 | [验证](editions/versions/v4.7-s000/validation.csv) | 286 / 22 / 204 | **55.86%** |
| [v4.7-s1002](editions/versions/v4.7-s1002) · 连续搜索 | Master · 10,000 | [验证](editions/versions/v4.7-s1002/validation.csv) | 320 / 17 / 175 | **62.50%** |

纯胜率按胜场除以全部对局数计算。每个开局交换先后手。表中次数是对手的搜索设置，不同开局和对手的胜率不能直接比较。

沿用第 5 轮权重，在同一棵树上持续追加搜索，跨步保留可复用子树。独立复测不含初筛。配对重采样的 95% 区间为 58.40% 至 66.60%，仍包含低于 60% 的值。

```bash
python -m pip install -r requirements.txt
python editions/play.py v4.7-s1002
python editions/check.py
```

## 原 V2.1 版本

[English](README.md) · [模型说明](MODEL_CARD.md) · [下载 5 万局模型](weights/azulzero-v2.1-50k.pt) · [逐局比分](benchmarks/games.csv)

博德是一款面向《花砖物语》标准彩墙版的离线研究模型。**同一套 811,405 个参数**可以处理双人、三人、四人对局。BroadVirtue 取“博大的美德”之意。

## 第一次运行

准备一个 Python 3.11 虚拟环境，执行以下命令即可在 CPU 上看模型如何选择第一手。示例直接读取仓库中的权重和开局数据，无需编译。

```bash
git clone https://github.com/thawline/BroadVirtue-AzulZero.git
cd BroadVirtue-AzulZero
python -m pip install -r requirements.txt
python predict.py --players 2
```

把最后的 `2` 改成 `3` 或 `4`，可以查看另外两种人数的开局。默认列出三个候选动作。

| 双人示例输出 | 怎样理解 |
| --- | --- |
| `source = 3` | 从 3 号工厂盘拿砖。0 表示中央 |
| `color = blue` | 选蓝色，这个盘上有三块蓝砖，全部拿走 |
| `row = 3` | 放入容量为三块的第三条备砖行。0 表示地板 |
| `probability ≈ 0.748` | 模型分给这个动作的策略概率，不能当作获胜概率 |
| `seat_shares` | 从当前行动者开始，依次预测各座位的冠军份额 |

## 这版模型如何训练

模型先用 PPO 学习，再进入树搜索自我对弈阶段。5 万局是搜索训练阶段的累计局数，包含与冻结旧版的混合对局。另有独立验证和内部晋级赛。

- 双人、三人、四人局各有独立的经验池，每次更新等量抽样。
- 跨轮搜索根据袋中余砖与弃砖回收规则抽样。模型无法读取未来真实发砖顺序。
- 训练时对稀缺颜色争夺和可能结束比赛的局面分配更多搜索次数。
- 辅助任务学习下一轮五色供应比例和本轮下家的取色。发布的推理文件只保留策略与价值网络。

本次发布的是第 507 轮的最终模型。三种人数综合晋级赛的内部守擂者停留在第 444 轮。两者的选取标准不同。

## 双人对战成绩

每项测试都用 500 组发砖种子，交换先后手，共 1,000 局。表中胜率只统计获胜的局数，分数打平时先比完整横排数。

| 对手 | 双方每手新增搜索次数 | 胜 / 平 / 负 | 纯胜率 | 平均分差 |
| --- | ---: | ---: | ---: | ---: |
| 早期 PPO | 64 | 785 / 21 / 194 | 78.5% | +11.50 |
| 早期 V2.0 | 64 | 709 / 7 / 284 | 70.9% | +7.68 |
| 早期 PPO | 0 | 727 / 12 / 261 | 72.7% | +10.88 |
| 早期 V2.0 | 0 | 680 / 8 / 312 | 68.0% | +7.98 |

`python benchmarks/verify.py` 会从 4,000 局比分重新计算胜平负、分差与置信区间。对手均为同一项目的历史版本，尚未测定对人类玩家的胜率。

## 编译与训练

进一步训练需要 C++ 搜索模块。以下流程在 Windows x64、Python 3.11 环境测试。依赖库固定到训练所用的版本。

```bash
python -m pip install -r requirements-native.txt
git clone https://github.com/Swynfel/ceramic.git .deps/ceramic
git -C .deps/ceramic checkout --detach 09033bf775034266403f22de18b0d3857553848d
python build_native.py
python -m unittest -v test_release test_training test_search test_v2 test_v21
python train_v21.py --device cpu --smoke
```

最后一条命令用小预算跑通采样、学习、评测和保存。正式微调可运行 `python train_v21.py --iterations 1`。所有输出写入新的 `az21_runs/` 子目录，原始权重保持不变。

`python dashboard.py --v21` 可以启动本机训练面板，地址为 `http://127.0.0.1:8767/`。发布权重不包含历史优化器和回放池，微调从新计数开始。自己训练生成的 `last.pt` 支持续训。

## 许可与致谢

代码、发布权重和评测数据采用 [GNU GPL v3.0](LICENSE)。搜索与训练使用 Quentin Gendre 和 Tomoyuki Kaneko 的 [Ceramic](https://github.com/Swynfel/ceramic) 研究库。构建时在临时副本上修正连续计分、跨袋补砖与终局判定，保留上游源码。项目独立开发，与游戏出版方和 Google DeepMind 均无隶属关系。
