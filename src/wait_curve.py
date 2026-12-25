"""Compute the cost of tightening the maximum qubit wait at minimum bit count."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks import ROOT
from check_residence import profile
from frontends import resource
from lifetime import longest
from residence import Residence

RESULTS = ROOT / "results"


def evaluate(task):
    row, cap = task
    key = row["key"]
    p, _, _, neighbors = resource(*key.rsplit("_", 1))
    seed = np.array(json.loads(row["storage_times"]))
    assert longest(p, neighbors, seed) <= cap
    problem = Residence(p, neighbors, cap=cap)
    solution = problem.solve(seed)
    times = np.array(solution["times"])
    assert p.cost(times) == int(row["bits"])
    assert longest(p, neighbors, times) <= cap
    wait = profile(p, neighbors, times)[0]
    assert wait == solution["optimized"] == solution["lower"]
    assert (wait == int(row["wait"])) == (cap == int(row["both_cap"]))
    print(key, cap, wait, solution["passes"], flush=True)
    return dict(
        key=key,
        limit=cap,
        bits=solution["bits"],
        wait=wait,
        lower=solution["lower"],
        passes=solution["passes"],
        times=times.tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    tasks = []
    with (RESULTS / "lifetime.csv").open() as f:
        for row in csv.DictReader(f):
            lo, hi = int(row["storage_cap"]), int(row["both_cap"])
            if lo == hi:
                continue
            if args.smoke:
                if row["key"] not in ("hhl_n7_remove", "sat_n11_push"):
                    continue
                limits = [lo, (lo + hi) // 2, hi]
            else:
                limits = range(lo, hi + 1)
            tasks.extend((row, k) for k in limits)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(evaluate, tasks))
    for key in {row["key"] for row in rows}:
        waits = [row["wait"] for row in rows if row["key"] == key]
        assert all(a >= b for a, b in zip(waits, waits[1:]))
        assert np.all(np.diff(waits, n=2) >= 0)
    if not args.smoke:
        with (RESULTS / "wait_curve.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
