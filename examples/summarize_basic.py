"""Roll up per-trial ML-Agents exchange counters from a Basic JSON report."""

import argparse
import json
from pathlib import Path


def summarize(report):
    trials = report["trials"]
    total = sum(report["loop_seconds"].values())
    rows = {}
    for kind in ("ongoing", "terminal", "respawn"):
        parts = [trial["unity_exchanges"][kind] for trial in trials]
        calls = sum(part["calls"] for part in parts)
        seconds = sum(part["seconds"] for part in parts)
        rows[kind] = {
            "calls": calls,
            "mean_ms": round(seconds * 1000 / calls, 3) if calls else None,
            "loop_percent": round(100 * seconds / total, 2),
        }
    if rows["ongoing"]["calls"] + rows["terminal"]["calls"] != report["training_steps"]:
        raise ValueError("decision count does not match training steps")
    if rows["terminal"]["calls"] != report["training_episodes"]:
        raise ValueError("terminal count does not match training episodes")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(json.loads(args.report.read_text(encoding="utf-8"))), indent=2
        )
    )
