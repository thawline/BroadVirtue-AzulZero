"""Run the released PyTorch policy on one public observation, without a compiler."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from agent import Agent, FORMAT

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights/azulzero-v2.1-50k.pt"
SHA256 = "0b28bd6d907889da63942fb7e3663f31dca46b02f436c4877ed8637f1f9496c4"
COLORS = ("blue", "yellow", "red", "black", "white")


def load_agent(path=WEIGHTS):
    path = Path(path)
    if path.resolve() == WEIGHTS and hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("The release checkpoint failed its SHA-256 check.")
    pack = torch.load(path, map_location="cpu", weights_only=True)
    if pack["format"] != FORMAT:
        raise ValueError("Incompatible observation or checkpoint format")
    net = Agent()
    net.load_state_dict(pack["model"], strict=True)
    return net.eval()


@torch.inference_mode()
def predict(model, record, top=3):
    x = torch.tensor(record["observation"], dtype=torch.float32)
    actions = record["legal_actions"]
    n = record["players"]
    if (n not in (2, 3, 4) or x.shape != (280,) or not torch.isfinite(x).all()
            or x[61:64].tolist() != [float(i == n) for i in (2, 3, 4)]
            or not actions or any(type(i) is not int or not 0 <= i < 300 for i in actions)
            or len(set(actions)) != len(actions) or top < 1):
        raise ValueError("Check the observation, player count, top-k and legal action IDs")
    mask = torch.zeros(300, dtype=torch.bool)
    mask[actions] = True
    p, v = model(x[None], mask[None])
    pi = p[0].softmax(-1)
    best = sorted(actions, key=lambda i: (-float(pi[i]), i))[:top]
    return {
        "players": n,
        "seat_shares": v[0].softmax(-1)[:n].tolist(),
        "policy": [
            {"action": i, "source": i // 30, "color": COLORS[i // 6 % 5],
             "row": i % 6, "probability": float(pi[i])}
            for i in best
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--players", type=int, choices=(2, 3, 4), default=2)
    source.add_argument("--input", type=Path, help="JSON in the same format as examples/opening-2p.json")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    path = args.input or ROOT / f"examples/opening-{args.players}p.json"
    print(json.dumps(predict(load_agent(args.weights), json.loads(path.read_text(encoding="utf8")), args.top), indent=2))
