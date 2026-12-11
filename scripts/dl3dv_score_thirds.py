"""Select one interval per temporal third using cached CEF rendering statistics."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def select_intervals(rows):
    count = len(rows)
    if count < 3 or [row["index"] for row in rows] != list(range(count)):
        raise ValueError("Expected at least three consecutive intervals in trajectory order")
    candidates = []
    winners = [None, None, None]
    for row in rows:
        index = row["index"]
        third = (3 * (2 * index + 1)) // (2 * count)
        base, occlusion = row["global_risk"], row["score"]
        if not all(math.isfinite(value) for value in (base, occlusion)) or not 0 <= occlusion <= base:
            raise ValueError(f"Invalid risk components for interval {index}")
        score = base + occlusion
        candidate = dict(index=index, third=third, endpoints=row["endpoints"],
                         global_risk=base, occlusion_risk=occlusion, combined=score)
        candidates.append(candidate)
        # Chronological input gives the earlier interval priority in an exact tie.
        if winners[third] is None or score > winners[third]["combined"]:
            winners[third] = candidate
    return dict(rule="global_risk + occlusion_risk; argmax within each trajectory midpoint third",
                occlusion_weight=1, choices=[r["index"] for r in winners], candidates=candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.ranking.resolve() == args.output.resolve():
        parser.error("Output must differ from the source ranking")
    data = args.ranking.read_bytes()
    selection = select_intervals(json.loads(data)["rows"])
    selection["ranking_sha256"] = hashlib.sha256(data).hexdigest()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(selection["choices"])
