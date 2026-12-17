"""End-to-end CPU regressions for the V2 self-play loop."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import dashboard
import train_v2 as trainer
from az_learning import Learner, promotion
from az_selfplay import Replay, collect, outcome, search_step, visit_target
from search import Engine, native
from search_match import DEFAULT, compare
from train_v2 import Settings


class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg=Settings(games=1,holdout=1,sims=4,heavy=8,full_every=3,
                         per_mode=2,capacity=80,updates=1,groups=1,eval_sims=0,width=2,eval_every=1)
        cls.engine=Engine(DEFAULT,width=2)

    def test_visit_target(self):
        legal=np.array([True,False,True])
        np.testing.assert_equal(visit_target([2,0,3],legal,5),[2,0,3])
        for bad in ([1,1,3],[6,0,-1],[4,0,0],[2,3],[2.2,0,2.8]):
            with self.assertRaises(ValueError):
                visit_target(bad,legal,5)

    def test_terminal_relative(self):
        win,margin,left=outcome([(7,1),(4,0),(7,1)],2,4)
        np.testing.assert_equal(win,[.5,.5,0,0])
        self.assertEqual(margin[0],margin[1])
        self.assertLess(margin[2],0)
        self.assertEqual(margin[3],0)
        self.assertEqual(left,.5)
        np.testing.assert_equal(outcome([(7,2),(7,1)],1,0)[0],[0,1,0,0])
        with self.assertRaises(ValueError):
            outcome([(7,0),(0,0)],1,0)

    def test_root_noise_only_training(self):
        envs=[native.Episode(3,27) for _ in range(2)]
        x,m=envs[0].observation()
        plain=self.engine.infer(x[None],m[None])[0,:300]
        a,b=search_step(self.engine,envs,8,.3,[True,False],
                        np.random.default_rng(5),np.random.default_rng(17))
        np.testing.assert_allclose(b["prior"],plain,atol=1e-6)
        self.assertGreater(np.abs(np.asarray(a["prior"])-plain).sum(),.01)
        np.testing.assert_equal(np.asarray(a["prior"])[~m],0)
        self.assertAlmostEqual(sum(a["prior"]),1.,places=5)

    def test_collect_replay(self):
        fresh,valid,stats=collect(self.engine,self.cfg,1)
        self.assertEqual(stats["train_games"],3)
        self.assertEqual(stats["validation_games"],3)
        total=0
        for split in [fresh,valid]:
            for n,b in split.items():
                self.assertTrue((b["visits"][~b["legal"]]==0).all())
                self.assertTrue((b["winner"][:,n:]==0).all())
                self.assertTrue(torch.allclose(b["winner"].sum(1),torch.ones(len(b["x"]))))
                visits=b["visits"].sum(1)
                self.assertEqual(set(visits.tolist()),{4,8})
                total+=int(visits.sum())
        self.assertEqual(total,stats["simulations"])
        replay=Replay(5)
        replay.append(fresh)
        replay.append(fresh)
        self.assertEqual(replay.sizes(),{"2":5,"3":5,"4":5})
        for n in fresh:
            torch.testing.assert_close(replay.data[n]["x"],fresh[n]["x"][-5:])
        batch=replay.sample(7,torch.Generator().manual_seed(20))
        self.assertEqual(batch["x"][:,61:64].sum(0).tolist(),[7,7,7])

    def test_export(self):
        net=Learner()
        net.load_base(trainer.load(DEFAULT))
        self.assertTrue(any(k.startswith("aux.") for k in net.state_dict()))
        torch.testing.assert_close(net.export()["model"],self.engine.model.state_dict(),rtol=0,atol=0)

    def test_equal_budget_identity(self):
        other=Engine(DEFAULT,width=2)
        for n in [2,3,4]:
            r=compare(self.engine,n,[404],4,4,opponent_engine=other)
            self.assertAlmostEqual(r["share"],1/n)
            for key in ["candidate","opponents"]:
                self.assertEqual(r[key]["simulations"],4*r[key]["moves"])

    def test_promotion(self):
        def check(groups,four):
            return promotion([dict(n=n,per_seed=[share]*groups)
                              for n,share in [(2,.9),(3,.8),(4,four)]])["promoted"]
        self.assertFalse(check(15,.6))
        self.assertFalse(check(16,.1))
        self.assertTrue(check(16,.25))
        self.assertFalse(promotion([dict(n=2,per_seed=[0,1]*10)])["promoted"])

    def test_console_controls(self):
        with tempfile.TemporaryDirectory() as d, patch.object(dashboard.subprocess,"Popen") as spawn:
            root=Path(d)
            first=root/"20261201-101501-000000"
            first.mkdir()
            (first/"last.pt").touch()
            (first/"log.jsonl").write_text(
                '{"phase":"start","target":5,"version":"az2.0-test"}\n'
                '{"phase":"iteration","iteration":2,"before":{"overall":{}},'
                '"after":{"overall":{}},"match":null,"best_at":0}\n'
                '{"phase":"paused"}\n',encoding="utf8")
            with patch.multiple(dashboard,V2=True,RUNS=root,selected=first,worker=None,pending=False):
                spawn.return_value.poll.return_value=None
                dashboard.command("resume",100)
                args=spawn.call_args.args[0]
                self.assertIn("train_v2.py",args)
                self.assertEqual(args[args.index("--iterations")+1],"3")
                self.assertEqual(args[args.index("--resume")+1],str(first/"last.pt"))
                with self.assertRaises(ValueError):
                    dashboard.command("new",1)
                dashboard.selected.mkdir()
                dashboard.command("pause",None)
                self.assertTrue((dashboard.selected/"pause.request").exists())
                self.assertEqual(dashboard.state()["status"],"pausing")

    def test_pause_resume_identical(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root=Path(d)
            whole=root/"20261201-100000-000000"
            first=root/"20261201-100001-000000"
            again=root/"20261201-100002-000000"
            trainer.run(whole,2,"cpu",self.cfg)
            save=trainer.save
            def pause(path,content):
                save(path,content)
                if path.name=="last.pt":
                    (first/"pause.request").touch()
            with patch.object(trainer,"save",pause):
                trainer.run(first,2,"cpu",self.cfg)
            self.assertEqual(list(dashboard.events(first))[-1]["phase"],"paused")
            trainer.run(again,1,"cpu",resume=first/"last.pt")
            a,b=[trainer.load(f/"last.pt") for f in (whole,again)]
            self.assertEqual(b["iteration"],2)
            self.assertEqual(b["total"]["games"],6)
            self.assertEqual(b["total"]["arena_games"],18)
            for state in (a,b):
                self.assertEqual(state.pop("version"),trainer.VERSION)
                self.assertEqual(state.pop("origin"),str(trainer.ROOT/DEFAULT))
                self.assertEqual(state["champion"].pop("format"),trainer.FORMAT)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            with patch.multiple(dashboard,V2=True,RUNS=root,selected=None,worker=None):
                s=dashboard.state()
                self.assertTrue(s["can_resume"])
                self.assertEqual(s["status"],"complete")
                self.assertEqual([row["i"] for row in s["history"]],[1,2])


if __name__=="__main__":
    unittest.main()
