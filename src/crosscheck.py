"""Independent enumeration of controls, schedules, and all input histories."""

import argparse
import csv
from itertools import product

import numpy as np

from benchmarks import ROOT
from factor import compile_trace
from linear import Trace, metrics, positions, ranks, read
from patterns import CACHE
from proxies import schedule
from references import pending, raw
from retime import Program


def histories(t):
    counts = []
    for k, prefix in enumerate(t.prefix):
        outputs = [row for row, stop in zip(t.rows, t.outputs) if stop >= k]
        patterns = {
            tuple((x & mask).bit_count() % 2 for mask in outputs)
            for x in range(prefix + 1)
        }
        counts.append(len(patterns).bit_length() - 1)
        assert 2 ** counts[-1] == len(patterns)
    return counts


def instance(graph, terminal, program=Program):
    depth = []
    ports = []
    index = 0
    for i in range(4):
        row = (graph >> index) & ((1 << i) - 1)
        index += i
        depth.append(max([depth[k] + 1 for k in positions(row)], default=0))
        if row:
            ports.append((depth[i] - 1, row, (i, "s")))
    order = sorted(range(4), key=depth.__getitem__)
    ports.append((max(depth), terminal, (4, "X")))
    ports.sort()
    info = dict(inputs=[(depth[v], v) for v in order], ports=[n for _, _, n in ports])
    t = Trace(
        sorted(depth),
        [d for d, _, _ in ports],
        [sum(1 << order.index(v) for v in positions(r)) for _, r, _ in ports],
    )
    return program(info, t)


def test(p):
    scores = []
    for s in product(range(p.depth), repeat=p.n):
        if any(s[u] >= s[v] for v in range(p.n) for u in p.pred[v]):
            continue
        t = p.trace(np.array(s))
        per = histories(t)
        assert ranks(t) == per
        m = metrics(t, compile_trace(t), per)
        scores.append(
            (m["bits"], metrics(t, raw(t))["bits"], metrics(t, pending(t))["bits"])
        )
    _, a, b, _ = p.optimize()
    assert a == b == min(r[0] for r in scores)
    x, success, _ = p.polish(p.early)
    assert success and p.cost(x) == a
    for i, (label, method) in enumerate([("raw", raw), ("partial", pending)], 1):
        v = p.trace(schedule(p, label))
        assert metrics(v, method(v))["bits"] == min(r[i] for r in scores)
    return len(scores), a


def diagnostic():
    with (ROOT / "results/diagnostic.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["name", "certified", "free", "negative_forward", "negative_reverse"]
        )
        for path in sorted(CACHE.glob("*.json")):
            p = Program(*read(path))
            free = p.late > p.early
            neg = [int(np.sum(p.gradient(p.late, k)[free] < 0)) for k in (False, True)]
            writer.writerow([path.stem, int(min(neg) == 0), int(sum(free)), *neg])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    records = [
        (g, t, *test(instance(g, t)))
        for g in ([0, 3, 13, 26, 63] if args.smoke else range(64))
        for t in range(1, 16)
    ]
    print(len(records), sum(r[2] for r in records))
    if not args.smoke:
        with (ROOT / "results/exhaustive.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["graph", "terminal", "schedules", "optimal"])
            writer.writerows(records)
        diagnostic()
