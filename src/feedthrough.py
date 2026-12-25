"""Exact storage for a controller whose read logic can see current outcomes."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from benchmarks import ROOT
from crosscheck import histories, instance
from factor import compile_trace
from linear import Trace, ranks, read, verify, leading
from patterns import CACHE
from retime import Program

RESULTS = ROOT / "results"


class Feedthrough(Program):
    """Couple each read event to the target time with an integer offset."""

    def __init__(self, info, trace):
        super().__init__(info, trace)
        groups = self.consumed + [
            [1 << j for j, v in enumerate(self.targets) if v == self.n]
        ]
        self.readers = np.array(
            [i for i, group in enumerate(groups) if group], dtype=int
        )
        self.arrivals = self.columns + [0] * len(self.readers)
        self.retirements = [()] * self.n + [groups[v] for v in self.readers]

    def support(self, times, reverse):
        events = np.r_[times, np.append(times, self.depth)[self.readers] - 1]
        w = self.increments(events, self.arrivals, self.retirements, reverse)
        g = np.append(w[: self.n], 0)
        g[self.readers] += w[self.n :]
        # D - (s_v - 1) = D - s_v + 1, including terminal time D.
        return g[:-1], int(w[self.n :].sum())


def history(trace):
    """Restrict each request to earlier outcomes, preserving its original index."""
    ports, stops, rows = [], [], []
    current = []
    for j, (row, end) in enumerate(zip(trace.rows, trace.outputs, strict=True)):
        past = row & trace.prefix[end - 1] if end else 0
        if past:
            ports.append(j)
            stops.append(end - 1)
            rows.append(past)
        current.append(row ^ past)
    return Trace(trace.inputs, stops, rows), ports, current


def check_intervals(trace, direct_widths):
    factors = compile_trace(trace)
    carried = [0] * trace.rounds
    for u, v in factors:
        start = trace.inputs[leading(u)]
        last = trace.outputs[v.bit_length() - 1]
        for t in range(start, last):
            carried[t] += 1
    assert carried == direct_widths + [0] * (trace.rounds - len(direct_widths))
    assert sum(ranks(trace)) - sum(carried) == len(factors)


def check_small(smoke):
    cases = []
    for graph in [0, 3, 13, 26, 63] if smoke else range(64):
        for terminal in range(1, 16):
            p = instance(graph, terminal, Feedthrough)
            values = []
            for s in product(range(p.depth), repeat=p.n):
                if any(s[u] >= s[v] for v in range(p.n) for u in p.pred[v]):
                    continue
                x = np.array(s)
                trace = p.trace(x)
                h, _, _ = history(trace)
                widths = histories(h)
                check_intervals(trace, widths)
                verify(h, compile_trace(h), widths)
                assert sum(widths) == p.cost(x)
                values.append(sum(widths))
            _, a, b, _ = p.optimize()
            assert min(values) == a == b
            cases.append((graph, terminal, len(values), a))
    print(len(cases), "instances,", sum(c[2] for c in cases), "schedules", flush=True)
    if not smoke:
        with (RESULTS / "direct_checks.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["graph", "terminal", "schedules", "optimal"])
            writer.writerows(cases)


def evaluate(file):
    p = Feedthrough(*read(CACHE / file.name))
    x = np.array(json.loads(file.read_text())["times"])
    initial = [p.early, p.late, x]
    best, value, bound, passes = p.optimize(260)
    if bound != value:
        best, proved, steps = p.polish(min([best, *initial], key=p.cost), 1100)
        assert proved, file.name
        value = bound = p.cost(best)
        passes += steps
    assert value == bound <= min(p.cost(v) for v in initial)
    counts = []
    for times in initial + [best]:
        p.feasible(times)
        tr = p.trace(times)
        h, _, _ = history(tr)
        widths = ranks(h)
        verify(h, compile_trace(h), widths)
        assert sum(widths) == p.cost(times)
        counts.append(sum(widths))
    # Preserve the waiting-optimal placement in case of a tie.
    if counts[2] == value:
        best = x
    print(file.stem, counts, passes, flush=True)
    return dict(
        key=file.stem,
        early=counts[0],
        late=counts[1],
        refined=counts[2],
        direct=value,
        lower=bound,
        passes=passes,
        times=best.tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    check_small(args.smoke)
    files = sorted((RESULTS / "residence").glob("*.json"))
    if args.smoke:
        files = [
            f
            for f in files
            if f.stem
            in (
                "qft_n4_push",
                "qft_n4_remove",
                "multiplier_n15_push",
                "dnn_n8_remove",
                "qft_n18_push",
            )
        ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(evaluate, files))
    if not args.smoke:
        with (RESULTS / "direct.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
