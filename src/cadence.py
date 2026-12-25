"""Compute storage at every initiation interval on fixed, feasible schedules."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks import ROOT
from factor import backward
from linear import ranks, read, verify
from proxies import schedule
from released import program
from retime import Program

RESULTS = ROOT / "results"


def phases(widths, interval):
    return [sum(widths[h::interval]) for h in range(interval)]


def profile(p, times):
    p.feasible(times)
    tr = p.trace(times)
    widths = ranks(tr)
    assert len(widths) == p.depth and sum(widths) == p.cost(times)
    verify(tr, backward(tr.inputs, tr.outputs, tr.rows), widths)
    return widths


def schedules(item):
    family, row = item
    if family == "patterns":
        key = row["key"]
        p = Program(*read(ROOT / "data/patterns" / (key + ".json")))
        saved = json.loads((RESULTS / "certified" / (key + ".json")).read_text())[
            "times"
        ]
        times = [np.array(saved[s]) for s in ("early", "late", "raw", "partial")]
        final = np.array(json.loads(row["both_times"]))
    else:
        name = "_".join(row[k] for k in ("compiler", "family", "width", "seed"))
        key = name + "_" + row["schedule"]
        record = json.loads((ROOT / "data/compiled" / (name + ".json")).read_text())[
            row["schedule"]
        ]
        p, _ = program(record)
        times = [p.early, p.late, schedule(p, "raw"), schedule(p, "partial")]
        final = np.array(json.loads(row["times"]))
    return key, p, times + [final]


def evaluate(item):
    family, row = item
    key, p, times = schedules(item)
    final = times[-1]
    widths = [profile(p, t) for t in times]
    assert sum(widths[-1]) == int(row["bits"])
    tr = p.trace(final)
    prefix = [
        len({r & mask for r, d in zip(tr.rows, tr.outputs) if d >= t} - {0})
        for t, mask in enumerate(tr.prefix)
    ]
    assert all(r <= u for r, u in zip(widths[-1], prefix, strict=True))
    records = []
    for interval in range(1, p.depth + 1):
        native, late, raw, partial, optimized, shared = [
            max(phases(v, interval)) for v in [*widths, prefix]
        ]
        avg = (int(row["bits"]) + interval - 1) // interval
        assert optimized >= max(avg, max(widths[-1]))
        records.append(
            dict(
                family=family,
                key=key,
                depth=p.depth,
                interval=interval,
                native=native,
                late=late,
                raw=raw,
                partial=partial,
                final=optimized,
                shared=shared,
                average=avg,
                peak=max(widths[-1]),
            )
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    jobs = []
    for family, file in [("patterns", "lifetime.csv"), ("windows", "released.csv")]:
        with (RESULTS / file).open() as f:
            rows = list(csv.DictReader(f))
        jobs.extend((family, r) for r in (rows[:3] if args.smoke else rows))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        data = [row for records in pool.map(evaluate, jobs) for row in records]
    for label in ["patterns", "windows"]:
        sample = [
            r for r in data if r["family"] == label and r["interval"] == r["depth"]
        ]
        print(
            label,
            len(sample),
            {
                k: sum(r[k] for r in sample)
                for k in ["native", "late", "final", "shared"]
            },
        )
    if not args.smoke:
        with (RESULTS / "cadence.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
