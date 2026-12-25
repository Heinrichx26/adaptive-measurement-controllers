"""Close remaining phase-capacity gaps by branching on completion indicators."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cadence import RESULTS, phases, profile, schedules
from phase_bound import improve


def unresolved(smoke):
    with (RESULTS / "phase_bounds.csv").open() as f:
        gaps = [r for r in csv.DictReader(f) if r["lower"] != r["selected"]]
    for family, name in [("patterns", "lifetime"), ("windows", "released")]:
        with (RESULTS / (name + ".csv")).open() as f:
            records = {}
            for record in csv.DictReader(f):
                key = record.get("key") or "_".join(
                    record[k]
                    for k in ("compiler", "family", "width", "seed", "schedule")
                )
                records[key] = record
        for row in gaps:
            if row["family"] != family:
                continue
            if smoke and row["key"] not in {
                "knn_n25_push",
                "oneq_qft_10_29_iterative",
                "oneq_rca_7_29_list",
            }:
                continue
            yield row, records[row["key"]]


def solve(task):
    row, record = task
    key, p, _ = schedules((row["family"], record))
    assert key == row["key"]
    period = int(row["interval"])
    lower, upper = int(row["lower"]), int(row["selected"])
    s = np.array(json.loads(row["times"]))
    assert upper == max(phases(profile(p, s), period))
    lo, hi, chosen, steps, nodes = improve(p, s, lower, upper, 256, period, branch=True)
    assert lower <= lo <= hi <= upper
    assert hi == max(phases(profile(p, chosen), period))
    print(
        key,
        period,
        lower,
        upper,
        "to",
        lo,
        hi,
        "passes",
        steps,
        "nodes",
        nodes,
        flush=True,
    )
    return dict(
        family=row["family"],
        key=key,
        depth=p.depth,
        interval=period,
        passes=steps,
        nodes=nodes,
        prior_lower=lower,
        prior=upper,
        lower=lo,
        selected=hi,
        times=chosen.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    tasks = sorted(unresolved(args.smoke), key=lambda pair: -int(pair[0]["projected"]))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(solve, tasks))
    print(
        "closed", sum(r["lower"] == r["selected"] for r in results), "of", len(results)
    )
    if not args.smoke:
        with (RESULTS / "phase_search.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "family",
                    "key",
                    "depth",
                    "interval",
                    "passes",
                    "nodes",
                    "prior_lower",
                    "prior",
                    "lower",
                    "selected",
                    "times",
                ],
            )
            writer.writeheader()
            writer.writerows(results)
