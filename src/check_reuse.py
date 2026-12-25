"""Enumerate small measurement histories, overlapping copies and feasible schedules."""

import argparse
import csv
from itertools import product

import numpy as np

from cadence import RESULTS, phases
from crosscheck import instance
from phase_bound import improve
from reuse import graph, solve


def enumerate_loads(tr, interval):
    sizes = []
    for h in range(interval):
        responses = []
        for t in range(h, tr.rounds, interval):
            rows = [v for v, end in zip(tr.rows, tr.outputs) if end >= t]
            responses.append(
                {
                    tuple((x & r).bit_count() % 2 for r in rows)
                    for x in range(tr.prefix[t] + 1)
                }
            )
        count = len(set(product(*responses)))
        sizes.append((count - 1).bit_length())
    return max(sizes)


def test(p):
    times = [
        np.array(s)
        for s in product(range(p.depth), repeat=p.n)
        if all(s[u] < s[v] for v in range(p.n) for u in p.pred[v])
    ]
    layers, required = graph(p, times)
    traces = [p.trace(s) for s in times]
    values = []
    certificates = []
    for period in range(1, p.depth + 1):
        expected = min(enumerate_loads(t, period) for t in traces)
        best, path, _ = solve(layers, period, p.depth * p.n)
        assert max(phases(required, period)) <= best == expected
        chosen = np.array(
            [next(t for t, a in enumerate(path) if (a >> i) & 1) for i in range(p.n)]
        )
        p.feasible(chosen)
        assert enumerate_loads(p.trace(chosen), period) == expected
        values.append(expected)
        upper = enumerate_loads(p.trace(p.early), period)
        lower, selected, choice, _, _ = improve(
            p, p.early, 0, upper, 64, period, branch=True
        )
        assert lower <= expected <= selected == enumerate_loads(p.trace(choice), period)
        certificates.append([lower, selected])
    return len(times), values, certificates


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    graphs = [0, 3, 13, 26, 63] if args.smoke else range(64)
    rows = [(g, t, *test(instance(g, t))) for g in graphs for t in range(1, 16)]
    print(
        len(rows),
        sum(len(r[3]) for r in rows),
        sum(r[2] * len(r[3]) for r in rows),
        sum(a == b for r in rows for a, b in r[4]),
    )
    if not args.smoke:
        with (RESULTS / "reuse_checks.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["graph", "terminal", "schedules", "minima", "bounds"])
            writer.writerows(rows)
