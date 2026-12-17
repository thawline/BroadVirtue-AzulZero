# BroadVirtue-AzulZero V2.1

| Item | Release |
| --- | --- |
| Model | [Round 507 inference export](weights/azulzero-v2.1-50k.pt) |
| Size | 811,405 parameters, 3,260,716 bytes |
| SHA-256 | `0b28bd6d907889da63942fb7e3663f31dca46b02f436c4877ed8637f1f9496c4` |
| Use | Offline research, move comparisons and fine-tuning for fixed colored walls, two to four players |
| Framework | PyTorch, float32, format `ceramic-09033bf7-v3-refill` |
| License | [GPL-3.0-only](LICENSE) |

The policy and seat value heads share a 256-wide trunk with five residual blocks. Each factory uses the same encoder. The model receives separate indicators for the center and the number of players. Training-only heads and optimizer state are excluded. The public export is the final student. The run's last successful multi-mode promotion was at round 444.

## Interface

`predict.py` accepts `players`, `observation` and `legal_actions` in a JSON file. The examples include their seed for provenance. The policy receives a batch of 280 float values per state and a 300-entry boolean action mask. See [bindings.cpp](bindings.cpp) for the exact encoding.

| Index range (end excluded) | Observation |
| --- | --- |
| 0–50 | Center, then up to nine factories. Five counts each divided by four |
| 50–60 | Bag and discard color counts divided by twenty |
| 60–64 | First-player marker availability and the one-hot table size |
| 64–280 | Four 54-value blocks starting at the acting player. Each has 25 wall cells, 25 pattern counts divided by five, floor divided by seven, score divided by 100, marker and presence flags |

Action ID = `30 × source + 6 × color + row`. Source 0 is the center. Color indices 0 through 4 encode blue, yellow, red, black and white. Row 0 sends the tiles to the floor. The policy logits are masked before normalization. Seat outputs estimate first-place shares, splitting unresolved ties. These estimates have no human calibration.

## Training

The PPO warm start used 53 iterations of 96 games. The subsequent 50,000 games comprise 5,088 V2.0 games and 44,912 V2.1 games. This includes 10,827 games with a historical opponent. The search phase collected 3,357,222 student positions and performed 21,368 optimizer updates. Its 3,042 validation games and 17,712 internal evaluation games are counted separately.

During V2.1, each iteration generated 112 training games. The extra game rotated between player counts. The replay buffer held 24,000 positions per mode. Each of 48 AdamW updates sampled 64 positions per mode. The learning rate was 0.000075. See [training configuration](train_v21.py), [self-play](az21_selfplay.py) and [losses](az21_learning.py).

After building the optional extension, start a fresh experiment with `python train_v21.py --iterations 1`. The public model seeds the student, champion and initial frozen opponent. Optimizer, training counters and replay start fresh. To continue your own training, replace RUN_ID with the output directory name.

```bash
python train_v21.py --resume az21_runs/RUN_ID/last.pt --iterations 5
```

For research on the original three-stage pipeline, the following commands show the training schedule. Replace PPO_ID and V2_ID with the newly created run IDs. This is an expensive training recipe. Hardware, floating point, the exact run boundaries and random sampling can change the learned policy.

```bash
python train.py --games 32 --iterations 53
python train_v2.py --init runs/PPO_ID/weights.pt --iterations 106 --eval-every 2
python train_v21.py --from-v2 az_runs/V2_ID/last.pt --iterations 401
```

The migration path reads the V2.0 checkpoint and sibling evaluation snapshots from rounds 70, 86 and 106. The public model can be used without any of these intermediate files.

## Evaluation

[Game-level results](benchmarks/games.csv) and [summary](benchmarks/summary.json) cover four match configurations with shared starting seeds. The PPO baseline was trained for 960 games. The V2.0 baseline had 960 search-training games after the PPO warm start. Both are historical checkpoints. This release includes the final model and score records, without the original baseline weights.

The two-player test used starting seeds 1735106000 through 1735106499, search seed 92503671, batches of 32 pairs, search width 8 and PUCT coefficient 1.35. Each pair exchanged opening seats. Search retained a separate tree per seat. Later deals can diverge if prior choices affect recycling. Budget 0 takes the highest-probability legal action. The verifier resamples whole seed pairs 10,000 times to estimate 95% intervals for outright wins. Score reconstruction needs no model or simulator.

The figures cannot establish skill against human players, other engines or other player counts. The training data came from simulation. Finite search samples only part of the space of future deals.

## Native dependency

[Upstream Ceramic](https://github.com/Swynfel/ceramic/tree/09033bf775034266403f22de18b0d3857553848d) is fetched separately. The [build script](build_native.py) creates a local build copy with three changes to the specified revision.

1. Stop adjacency scans at empty wall cells.
2. Preserve the first part of a factory when drawing across a bag refill.
3. End on a completed horizontal row. The absence of one color is insufficient.

Read [README](README.md) for build commands. Prebuilt native libraries, private paths, development environments and training checkpoints are excluded.
