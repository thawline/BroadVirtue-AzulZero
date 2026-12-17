"""Re-score 4,000 matches from final points and full rows, with paired intervals."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
data = defaultdict(dict)
with (root / "games.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = csv.reader(f)
    next(rows)
    for opponent, sims, seed, seat, rounds, pts, full, old_pts, old_full, label in rows:
        pair = data[opponent, int(sims)]
        key = int(seed), {"先手":0, "后手":1}[seat]
        assert key not in pair and int(rounds) > 0
        a, b = (int(pts), int(full)), (int(old_pts), int(old_full))
        v = int(a > b) - int(a < b)
        assert label == ("负", "平", "胜")[v+1]
        pair[key] = v, a[0] - b[0]

expected = json.loads((root / "summary.json").read_text())
assert len(data) == len(expected) == 4
for entry in expected:
    opp = {"ppo":"V1 PPO 第 10 轮", "az":"V2.0 第 20 轮"}[entry["opponent"]]
    pair = data.pop((opp, entry["budget"]))
    assert sorted(pair) == [(seed, seat) for seed in range(1735106000,1735106500) for seat in (0,1)]
    v, margins = np.array([pair[k] for k in sorted(pair)]).T
    wins, draws, losses = [int((v == i).sum()) for i in (1,0,-1)]
    assert [wins, draws, losses] == [entry[k] for k in ("wins","draws","losses")]
    assert (wins + 0.5*draws)/len(v) == entry["share"]
    assert wins/len(v) == entry["win_rate"] and margins.mean() == entry["mean_margin"]
    rates = (v == 1).reshape(-1,2).mean(axis=1)
    samples = np.random.default_rng(93250).choice(rates,(10000,len(rates))).mean(axis=1)
    np.testing.assert_allclose(np.quantile(samples,[0.025,0.975]),entry["interval"])
    print(f"{entry['opponent']}  sims={entry['budget']}  W/D/L={wins}/{draws}/{losses}  win={wins/len(v):.1%}")
