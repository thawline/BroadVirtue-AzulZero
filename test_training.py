"""CPU regression checks. Native import also checks isolated/connected scoring."""
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch

import ceramic_rl
from agent import Agent, MODES
from rollout import Episode, batch, collect, shares
from train import update
import records
from arena import RIVALS, SUITE, elo, evaluate, heuristic


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(617)
        torch.set_num_threads(2)

    def test_refill_and_scoring(self):
        # 3 player counts x (9 bag sizes x 8 lid sizes minus the 0/0 case).
        ceramic_rl._supply_checks()

    def test_start_and_action_masks(self):
        with self.assertRaises(ValueError):
            Episode(5, 1)
        for n in MODES:
            env = Episode(n, 77)
            x, m = env.observation()
            factories = 2*n+1
            supply = x[:50].reshape(10,5)
            np.testing.assert_array_equal(supply[1:factories+1].sum(1), np.ones(factories))
            self.assertFalse(m[:30].any())
            self.assertFalse(m[(factories+1)*30:].any())
            self.assertEqual(int(m.sum()), np.count_nonzero(supply)*6)
            with self.assertRaises(ValueError):
                env.step(0)
            np.testing.assert_array_equal(env.observation()[0], x)
            with self.assertRaises(RuntimeError):
                env.result()

    def test_winner_rotation_and_ties(self):
        np.testing.assert_equal(shares([(40,1),(40,2),(40,1)], 2), [0,0,1,0])
        np.testing.assert_equal(shares([(40,1),(40,2),(40,2)], 1), [.5,.5,0,0])
        np.testing.assert_equal(shares([(55,0),(48,2)]), [1,0,0,0])

    def test_round_boundary_and_terminal(self):
        repeat = 0
        for n in MODES:
            rng = np.random.default_rng(119)
            for seed in range(20):
                env = Episode(n, seed)
                first = None
                while True:
                    x, m = env.observation()
                    actor, current = env.actor, env.round_number
                    action = int(rng.choice(np.flatnonzero(m)))
                    if action < 30 and x[60] == 1:
                        first = actor
                    if env.step(action):
                        self.assertTrue(any(rows > 0 for _, rows in env.result()))
                        with self.assertRaises(RuntimeError):
                            env.observation()
                        break
                    if env.round_number != current:
                        if first is not None:
                            self.assertEqual(env.actor, first)
                        repeat += int(actor == env.actor)
                        first = None
                    else:
                        self.assertEqual(env.actor, (actor+1)%n)
                self.assertGreaterEqual(env.round_number,5)
        self.assertGreater(repeat,0)

    def test_permutation_and_padding(self):
        model = Agent().eval()
        x, legal = batch([Episode(n, 43) for n in MODES], "cpu")
        policy, value = model(x, legal)
        self.assertTrue((policy.softmax(1)[~legal] == 0).all())
        for i,n in enumerate(MODES):
            self.assertTrue((value.softmax(1)[i,n:] == 0).all())
        swap = [0,2,1,3,4,5,6,7,8,9]
        x[:, :50] = x[:, :50].reshape(-1,10,5)[:, swap].flatten(1)
        swapped = legal.reshape(-1,10,30)[:, swap].flatten(1)
        p2, v2 = model(x,swapped)
        torch.testing.assert_close(v2,value)
        torch.testing.assert_close(p2,policy.reshape(-1,10,30)[:, swap].flatten(1))

    def test_mixed_optimization(self):
        model = Agent()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        data, counters = collect(model, MODES, 2, 111, "cpu")
        self.assertEqual(set(counters), {"2","3","4"})
        x, legal, action, _, _, target = data
        self.assertTrue(legal.gather(1,action[:,None]).all())
        torch.testing.assert_close(target.sum(1), torch.ones(len(x)))
        self.assertTrue((target[x[:,64:].reshape(-1,4,54)[:,:,53] == 0] == 0).all())
        update(model,opt,data,MODES,epochs=1)
        self.assertTrue((model.mode.weight.reshape(3,-1).abs().sum(1) > 0).all())

    def test_rivals_and_reproducibility(self):
        envs = [Episode(n, 23) for n in MODES]
        for step in range(12):
            x, legal = batch(envs, "cpu")
            for rival in RIVALS:
                scores = heuristic(x, legal, rival)
                self.assertTrue((scores[~legal] < -1e8).all())
                self.assertTrue(torch.isfinite(scores[legal]).all())
            for e,a in zip(envs,scores.argmax(1).tolist()):
                self.assertFalse(e.step(a))
        m = Agent().eval()
        first = evaluate(m, 3, [180,181], "defender", "cpu")
        self.assertEqual(first, evaluate(m,3,[180,181],"defender","cpu"))
        self.assertEqual(first["games"],6)
        self.assertAlmostEqual(first["share"],np.mean(first["by_seat"]))

    def test_elo_and_history(self):
        self.assertEqual(SUITE,records.VERSION)
        for n in MODES:
            self.assertEqual(elo([.5]*16*n,n)["elo"],1500)
            hi = elo([1]*16*n,n)["elo"]
            lo = elo([0]*16*n,n)["elo"]
            self.assertGreater(hi,1500)
            self.assertAlmostEqual(hi+lo,3000)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with patch.object(records,"ROOT",root), patch.object(records,"RUNS",root):
                run=root/"one"
                run.mkdir()
                for i,(s,v,score) in enumerate([(16,SUITE,1550),(16,SUITE,1460),
                                               (32,SUITE,1700),(16,"old",1800)]):
                    records.put(run/f"arena-{i}.json",dict(suite=v,iteration=i,seeds=s,
                                total={"2":640},results={"2":{"greedy":{"elo":score}}}))
                rows=records.history(16)
                self.assertEqual(len(rows),2)
                self.assertEqual(records.best(rows,2)["rating"],1550)
                self.assertIsNone(records.best(rows,4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
