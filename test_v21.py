"""Training-only regression suite, using a temporary workspace on CPU."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from az21_selfplay import threats,collect21
import dashboard
from search import Engine
from tile_forecast import counts,draw_plan
import train_v21 as t


class Tests21(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg=t.Recipe(games=4,holdout=1,width=2,sims=4,heavy=8,
                          block_sims=12,end_sims=16,old_sims=2,groups=1,
                          eval_sims=0,updates=1,per_mode=3,capacity=400)
        cls.engine=Engine(t.WEIGHTS,width=2)

    def test_probabilities(self):
        p=draw_plan([6,4,4,3,3],[0]*5,4)
        self.assertAlmostEqual(p["next_tile"][0],.30)
        self.assertAlmostEqual(p["expected"][0],1.2)
        self.assertAlmostEqual(p["at_least_one"][0],1-(14*13*12*11)/(20*19*18*17))
        x=np.zeros(280)
        x[50:60]=np.array([1,0,0,0,0,0,1,1,1,0])/20
        r=draw_plan(*counts(x),3)
        np.testing.assert_allclose(r["expected"],[1,2/3,2/3,2/3,0])
        np.testing.assert_allclose(r["next_tile"],[1,0,0,0,0])
        p=draw_plan([0]*5,[0,1,2,0,0],5)
        self.assertEqual(p["drawn"],3)
        np.testing.assert_equal(p["at_least_one"],[0,1,1,0,0])
        np.testing.assert_allclose(p["next_tile"],[0,1/3,2/3,0,0])
        self.assertEqual(draw_plan([0]*5,[0]*5,4)["drawn"],0)

    def test_priority(self):
        x=np.zeros(280,np.float32)
        x[5]=.25
        self.assertEqual(threats(x),(False,False))
        x[64+54+25+5]=.2
        self.assertEqual(threats(x),(True,False))
        x[10]=.25
        self.assertEqual(threats(x),(False,False))
        x[65:69]=1
        self.assertEqual(threats(x),(False,True))

    def test_mixed_and_accounting(self):
        fresh,valid,s=collect21(self.engine,self.engine,self.cfg,107)
        self.assertEqual((s["train_games"],s["validation_games"],s["mixed"]),(13,3,3))
        for key in ("block","end","refills","old_moves","draws","decided"):
            self.assertGreater(s[key],0)
        positions=total=0
        for b in [*fresh.values(),*valid.values()]:
            sums=b["visits"].sum(1)
            self.assertTrue(set(sums.tolist())<={4,8,12,16})
            self.assertTrue(torch.equal(b["critical"],sums>=12))
            self.assertFalse(b["visits"][~b["legal"]].any())
            for label in ["supply","reply"]:
                mass=b[label].sum(1)
                self.assertTrue(torch.allclose(mass,mass.round(),atol=1e-5))
                self.assertGreater(mass.sum(),0)
                self.assertTrue((mass==0).any())
            positions+=len(sums)
            total+=int(sums.sum())
        self.assertEqual(positions+s["old_moves"],s["positions"])
        self.assertEqual(total+2*s["old_moves"],s["simulations"])

    def test_schedule(self):
        cfg=t.Recipe()
        self.assertEqual(5088+t.DEFAULT_ROUNDS*(len(cfg.players)*cfg.games+1),50000)
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(t.stop_reason(Path(d),100,99))
            self.assertEqual(t.stop_reason(Path(d),100,100),"timer")
            (Path(d)/"pause.request").touch()
            self.assertEqual(t.stop_reason(Path(d),200,101),"manual")

    def test_timer_resume_matches_continuous(self):
        cfg=t.replace(self.cfg,players=(2,),games=3)
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            root=Path(d)
            full,day1,day2=[root/f"20260101-12345{i}-000000" for i in range(3)]
            t.run(full,2,"cpu",cfg=cfg)
            clock=t.stop_reason
            def timer(folder,deadline):
                now=100 if any(e["phase"]=="iteration" for e in dashboard.events(folder)) else 99
                return clock(folder,100,now)
            with patch.object(t,"stop_reason",timer):
                t.run(day1,2,"cpu",cfg=cfg)
            self.assertEqual(list(dashboard.events(day1))[-1]["reason"],"timer")
            self.assertEqual(t.load(day1/"last.pt")["iteration"],1)
            t.run(day2,1,"cpu",resume=day1/"last.pt")
            a,b=[t.load(f/"last.pt") for f in (day2,full)]
            for key in ("student","optimizer","replay","total"):
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            torch.testing.assert_close(Engine(day2/"weights.pt").model.state_dict(),
                                       t.load(full/"weights.pt")["model"],rtol=0,atol=0)
            with patch.multiple(dashboard,RUNS=root,V2=True,V21=True,selected=None,worker=None):
                state=dashboard.state()
                self.assertEqual(state["status"],"complete")
                self.assertEqual([e["i"] for e in state["history"]],[1,2])


if __name__=="__main__":
    unittest.main()
