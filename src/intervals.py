"""Test whether a drop in throughput forces higher capacity even after scheduling."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cadence import RESULTS, phases, profile, schedules
from reuse import bits, lower_profiles, restricted_rank


def evaluate(task):
    family, record, known = task
    name, p, pool = schedules((family, record))
    assert all(r["key"] == name for r in known)
    pool.extend(np.asarray(json.loads(r["times"])) for r in known)
    profiles = [profile(p, s) for s in pool]
    minimum = min(map(sum, profiles))
    assert minimum == int(record["bits"])
    floor = lower_profiles(p, pool)
    for t in range(p.depth):
        required = bits(np.flatnonzero(p.late <= t))
        possible = bits(np.flatnonzero(p.early <= t))
        floor[t] = max(floor[t], restricted_rank(p, required, possible))
    assert np.all(np.asarray(profiles) >= np.asarray(floor))
    certified = {int(r["interval"]): int(r["lower"]) for r in known}
    results = []
    previous = None
    for period in range(1, p.depth + 1):
        loads = [max(phases(w, period)) for w in profiles]
        lower = max(
            max(phases(floor, period)),
            (minimum + period - 1) // period,
            certified.get(period, 0),
        )
        upper = min(loads)
        assert lower <= upper
        forced = previous is not None and lower > previous
        results.append(
            dict(
                family=family,
                key=name,
                depth=p.depth,
                interval=period,
                lower=lower,
                selected=upper,
                candidate=loads.index(upper),
                previous=previous,
                forced=forced,
            )
        )
        previous = upper
    return results


def inputs(smoke):
    bank = {}
    with (RESULTS / "phase_bounds.csv").open() as f:
        for r in csv.DictReader(f):
            bank.setdefault((r["family"], r["key"]), []).append(r)
    for family, name in [("patterns", "lifetime"), ("windows", "released")]:
        groups = [v for (category, _), v in bank.items() if category == family]
        with (RESULTS / (name + ".csv")).open() as f:
            for record, known in zip(csv.DictReader(f), groups, strict=True):
                if smoke and known[0]["key"] not in {
                    "basis_trotter_n4_push",
                    "qaoa_n6_push",
                    "oneq_rca_7_29_list",
                    "qft_n18_push",
                }:
                    continue
                yield family, record, known


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = [r for group in pool.map(evaluate, inputs(args.smoke)) for r in group]
    for family in ["patterns", "windows"]:
        rows = [r for r in results if r["family"] == family]
        forced = [r for r in rows if r["forced"]]
        print(
            family,
            len(rows),
            "exact",
            sum(r["lower"] == r["selected"] for r in rows),
            "forced",
            len(forced),
            "instances",
            len({r["key"] for r in forced}),
        )
    print(
        "Trotter",
        [
            (r["interval"], r["lower"], r["selected"])
            for r in results
            if r["key"] == "basis_trotter_n4_push"
        ],
    )
    if not args.smoke:
        with (RESULTS / "intervals.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
