"""No GPU needed: independently check seat orientation, draws, terminal values and caches."""
import unittest
import numpy as np
import torch

from search import Engine, native
from search_match import DEFAULT, compare
from rollout import shares


def fake(x,m):
    # Assign the entire value to whichever player is acting at the leaf.
    p=m.astype(np.float32)
    p[:,::6]*=.01
    v=np.zeros((len(x),4),np.float32)
    v[:,0]=1.
    return np.concatenate((p,v),axis=1)


def choose(m, rng):
    ids=np.flatnonzero(m)
    nonfloor=ids[ids%6>0]
    return int(rng.choice(nonfloor if len(nonfloor) else ids))


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.engine=Engine(DEFAULT)

    def test_relative_to_absolute(self):
        for n in (2,3,4):
            e=native.Episode(n,37)
            for turn in range(n):
                t=native.SearchTree(e,95)
                r=native.search_many([t],1,fake)[0]
                self.assertEqual(e.actor,turn)
                self.assertEqual(r["net"][turn],1)
                self.assertEqual(r["q"][r["move"],(turn+1)%n],1)
                self.assertEqual(sum(r["visits"]),1)
                e.step(r["move"])

    def test_budget_masks_reuse(self):
        for n in (2,3,4):
            e=native.Episode(n,52)
            tree=native.SearchTree(e,601)
            x,mask=e.observation()
            raw=self.engine.infer(x[None],mask[None])[0]
            zero=self.engine.analyze([tree],0)[0]
            self.assertEqual(zero["move"],np.argmax(raw[:300]))
            self.assertEqual(sum(zero["visits"]),0)
            r=self.engine.analyze([tree],128)[0]
            self.assertEqual(sum(r["visits"]),128)
            self.assertFalse(any(np.array(r["visits"])[~mask]))
            self.assertEqual(r["expanded"]+r["terminals"],128)
            visits=np.array(r["visits"])>0
            np.testing.assert_allclose(r["q"][visits].sum(1),1.,atol=1e-6)
            np.testing.assert_equal(r["q"][:,n:],0)
            a=r["move"]
            self.assertFalse(e.step(a))
            self.assertTrue(tree.advance(a,e))
            rr=self.engine.analyze([tree],13)[0]
            self.assertEqual(rr["reuse"],r["visits"][a]-1)
            self.assertEqual(sum(rr["visits"]),rr["reuse"]+13)

    def test_real_episode_independence(self):
        # Play every real move in lockstep with an unsearched twin. A search
        # crossing a round must not move the twin's real RNG or alter its deal.
        repeated=0
        for n in (2,3,4):
            e,twin=native.Episode(n,23),native.Episode(n,23)
            tree=native.SearchTree(e,90001)
            rng=np.random.default_rng(73)
            sampled=0
            while True:
                x,m=e.observation()
                a=choose(m,rng)
                r=native.search_many([tree],20,fake,width=4)[0]
                sampled+=r["draws"]
                np.testing.assert_equal(e.observation()[0],x)
                self.assertEqual(e.actor,twin.actor)
                old=e.actor
                done=e.step(a)
                self.assertEqual(twin.step(a),done)
                if done:
                    self.assertEqual(e.result(),twin.result())
                    break
                repeated+=int(e.actor==old)
                tree.advance(a,e)
                np.testing.assert_equal(e.observation()[0],twin.observation()[0])
                np.testing.assert_equal(e.observation()[1],twin.observation()[1])
            self.assertGreater(sampled,1)
        self.assertGreater(repeated,0)

    def test_final_payoffs_and_independent_chance(self):
        for n in (2,3,4):
            e=native.Episode(n,313)
            rng=np.random.default_rng(65)
            draws=[]
            while True:
                x,m=e.observation()
                a=choose(m,rng)
                # Force the observed real move on a new tree to isolate a
                # single transition. A fresh root with one simulation has no
                # lookahead beyond the immediate successor.
                old=e.round_number
                copies=[native.SearchTree(e,s) for s in (99,100)]
                seen=[]
                def both(x,m):
                    seen.append(x.copy())
                    out=fake(x,m)
                    if len(seen)==1:
                        out[:,:300]=0
                        out[:,a]=1
                    return out
                r=native.search_many(copies,1,both)[0]
                self.assertEqual(r["move"],a)
                if e.step(a):
                    self.assertEqual(r["terminals"],1)
                    np.testing.assert_allclose(r["q"][a],shares(e.result()))
                    break
                if e.round_number!=old:
                    self.assertEqual(r["draws"],1)
                    draws.append(not np.array_equal(seen[1][0,:50],seen[1][1,:50]))
                    self.assertEqual(r["q"][a,e.actor],1)
                else:
                    np.testing.assert_equal(seen[1][0],e.observation()[0])
            self.assertTrue(any(draws))

    def test_batch_invariance_and_callback_error(self):
        envs=[native.Episode(n,39) for n in (2,3,4)]
        trees=[native.SearchTree(e,64) for e in envs]
        with self.assertRaises(ValueError):
            native.search_many(trees,4,lambda x,m: np.zeros((len(x),304)))
        with self.assertRaises(ValueError):
            native.search_many([trees[0],trees[0]],4,fake)
        both=native.search_many(trees,31,fake,width=5)
        for e,report in zip(envs,both):
            solo=native.search_many([native.SearchTree(e,64)],31,fake,width=5)[0]
            self.assertEqual(report["visits"],solo["visits"])
            np.testing.assert_equal(report["q"],solo["q"])

    def test_mixed_budgets(self):
        r=compare(self.engine,2,[181],9,4)
        for side,k in (("candidate",9),("opponents",4)):
            self.assertEqual(r[side]["simulations"],r[side]["moves"]*k)
        raw=compare(self.engine,3,[181],0)
        self.assertAlmostEqual(raw["share"],1/3)


if __name__=="__main__":
    unittest.main(verbosity=2)
