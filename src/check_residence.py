"""Verify the two objectives by a separate live-set sweep and enumeration."""

import argparse
import csv
import json
from itertools import product

import numpy as np

from benchmarks import ROOT
from frontends import resource
from linear import ranks


def profile(p, neighbors, x):
    p.feasible(x)
    active = set()
    done = set()
    peak = 0
    total = 0
    for t in range(p.depth):
        batch = set(np.flatnonzero(x == t).tolist())
        for i in batch:
            active.add(i)
            active.update(neighbors[i] - done)
        peak = max(peak, len(active))
        active -= batch
        done.update(batch)
        total += len(active)
    return total, max(peak, len(neighbors) - p.n)


def check(item):
    name, mode = item["name"], item["mode"]
    f = name + "_" + mode + ".json"
    p, _, _, neighbors = resource(name, mode)
    record = json.loads((ROOT / "results/residence" / f).read_text())
    times = json.loads((ROOT / "results/certified" / f).read_text())["times"]
    initial = np.array(times["joint"])
    refined = np.array(record["times"])
    assert record["initial"] == profile(p, neighbors, initial)[0]
    assert record["latest"] == profile(p, neighbors, p.late)[0]
    optimal, peak = profile(p, neighbors, refined)
    assert record["lower"] == optimal == record["optimized"]
    assert record["bits"] == sum(ranks(p.trace(refined))) == p.cost(initial)
    count = 0
    if np.prod(p.late - p.early + 1, dtype=object) <= 4096:
        values = []
        domains = [range(a, b + 1) for a, b in zip(p.early, p.late)]
        for x in product(*domains):
            if any(x[u] >= x[v] for u, v in p.edges):
                continue
            s = np.array(x)
            values.append((sum(ranks(p.trace(s))), profile(p, neighbors, s)[0]))
        assert min(values) == (record["bits"], optimal)
        assert min(v for _, v in values) == record["free"]
        count = len(values)
    return dict(
        name=name,
        mode=mode,
        live=peak,
        batch=int(max(np.bincount(refined))),
        enumerated=count,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with (ROOT / "results/residence.csv").open() as f:
        records = list(csv.DictReader(f))
    results = [
        check(item)
        for item in records
        if not args.smoke or item["name"] in ["adder_n4", "qft_n4"]
    ]
    print(
        len(results),
        "verified,",
        sum(r["enumerated"] for r in results),
        "placements checked",
    )
    if not args.smoke:
        with (ROOT / "results/residence_checks.csv").open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
