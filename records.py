"""Shared offline report reader. Only JSON metadata is read by the dashboard."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
RUNS = ROOT/"runs"
ID = re.compile(r"\d{8}-\d{6}-\d{6}")
VERSION = "ceramic-09033bf7-v3-refill-arena1"


def put(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError,json.JSONDecodeError):
        return {}


def history(seeds):
    rows = []
    for path in sorted(RUNS.glob("*/arena-*.json")):
        data = read(path)
        if data.get("suite") == VERSION and data["seeds"] == seeds:
            for mode, stats in data["results"].items():
                rows.append(dict(run=path.parent.name, iteration=data["iteration"],
                                 players=int(mode), total=data["total"][mode],
                                 rating=stats["greedy"]["elo"], stats=stats,
                                 file=str(path.with_suffix(".pt").relative_to(ROOT))))
    return rows


def best(rows, n):
    return max((r for r in rows if r["players"]==n),key=lambda r:r["rating"],default=None)
