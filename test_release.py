"""Run with PyTorch only. A fresh clone does not need the native engine for these tests."""
import json
import unittest

from predict import ROOT, load_agent, predict


class PublicWeights(unittest.TestCase):
    def test_export(self):
        net = load_agent()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 811405)
        for n in (2, 3, 4):
            with self.subTest(players=n):
                x = json.loads((ROOT / f"examples/opening-{n}p.json").read_text())
                r = predict(net, x, top=300)
                self.assertEqual(len(r["seat_shares"]), n)
                self.assertAlmostEqual(sum(r["seat_shares"]), 1, places=5)
                self.assertAlmostEqual(sum(a["probability"] for a in r["policy"]), 1, places=5)
                self.assertEqual(set(x["legal_actions"]), {a["action"] for a in r["policy"]})
                if n == 2:
                    self.assertEqual(r["policy"][0]["action"], 93)

    def test_invalid_action(self):
        x = json.loads((ROOT / "examples/opening-2p.json").read_text())
        for bad in [[], [300], [-1], [2, 2]]:
            with self.assertRaises(ValueError):
                predict(load_agent(), dict(x, legal_actions=bad))


if __name__ == "__main__":
    unittest.main()
