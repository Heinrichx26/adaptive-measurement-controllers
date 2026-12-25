"""Bound the longest individual qubit wait on two optimal schedule faces."""

import argparse
import csv
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import prod

import highspy
import numpy as np

from benchmarks import ROOT
from check_residence import profile
from frontends import resource
from linear import ranks
from residence import Residence

RESULTS = ROOT / "results"


def earliest_with_cap(p, neighbors, cap):
    """Close lower bounds along dependency arcs and both ends of resource edges."""
    successors = [[] for _ in neighbors]
    for v, pred in enumerate(p.pred):
        for i in pred:
            successors[i].append(v)
    t = [*p.early.tolist(), *([p.depth] * (len(neighbors) - p.n))]
    queue = deque(range(len(t)))
    while queue:
        i = queue.popleft()
        for group, limit in [(successors[i], t[i] + 1), (neighbors[i], t[i] - cap)]:
            for j in group:
                if j < p.n and t[j] < limit:
                    if limit > p.late[j]:
                        return None
                    t[j] = limit
                    queue.append(j)
    return np.array(t[: p.n])


def physical_floor(p, neighbors):
    lo, hi = -1, p.depth
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if earliest_with_cap(p, neighbors, mid) is None:
            lo = mid
        else:
            hi = mid
    return hi


def longest(p, neighbors, s):
    times = [*map(int, s), *([p.depth] * (len(neighbors) - p.n))]
    return max(
        (times[i] - times[j] for i, group in enumerate(neighbors) for j in group),
        default=0,
    )


class Lifetime(Residence):
    def __init__(self, p, neighbors, floor, seed, total):
        super().__init__(p, neighbors)
        self.neighbors = neighbors
        self.total = total
        self.seed = seed
        self.budget = p.cost(seed)
        self.ceiling = longest(p, neighbors, seed)
        size = len(self.coef)
        self.lo = np.append(self.lo, floor)
        self.hi = np.append(self.hi, self.ceiling)
        self.scale = 1000 * (p.depth * len(neighbors) + 1)
        self.model.addCol(self.scale, floor, self.ceiling, 0, [], [])
        self.price = np.append(self.coef, self.scale)
        self.extra = []
        for i in range(len(neighbors)):
            if i < p.n:
                self.extra.append(([i, p.n + i, size], [1, -1, -1], 0))
            else:
                self.extra.append(([p.n + i, size], [-1, -1], -p.depth))
        if total is not None:
            self.extra.append(
                (list(range(size)), self.coef.tolist(), total - self.constant)
            )
        for ids, vals, rhs in self.extra:
            self.model.addRow(-np.inf, rhs, len(ids), ids, vals)

    def minimize(self):
        best, upper = self.seed, self.ceiling
        if upper == self.lo[-1]:
            return best, upper, 0
        for trial in (best, self.p.late):
            for flip in (True, False):
                self.cut(trial, self.budget, flip)
        for step in range(1, 3001):
            self.model.run()
            assert self.model.getModelStatus() == highspy.HighsModelStatus.kOptimal
            sol = self.model.getSolution()
            x = np.array(sol.col_value[: self.p.n])
            for t in (np.floor(x + 1e-7), np.ceil(x - 1e-7)):
                s = t.astype(int)
                self.p.feasible(s)
                h = longest(self.p, self.neighbors, s)
                if h >= upper or self.p.cost(s) != self.budget:
                    continue
                if self.total is None or self.value(s) == self.total:
                    best, upper = s, h
            if sol.col_value[-1] > upper - 1:
                weighted = self.bound(
                    sol.row_dual,
                    objective=(self.constant, self.price),
                    extra=self.extra,
                )
                max_wait = (
                    self.total
                    if self.total is not None
                    else self.p.depth * len(self.neighbors)
                )
                lower = max(int(self.lo[-1]), -((max_wait - weighted) // self.scale))
                assert lower <= upper
                if lower == upper:
                    return best, lower, step
            if step % 250 == 0:
                print(
                    "lifetime",
                    self.p.n,
                    self.total,
                    step,
                    sol.col_value[-1],
                    upper,
                    flush=True,
                )
            self.cut(x, self.budget, False)
            self.cut(x, self.budget, True)
            if step >= 100:
                self.cut((self.p.depth + 1) * best + x, self.budget, step % 2)
        raise RuntimeError(f"Open lifetime gap to {upper}")


def enumerate_small(p, neighbors, result):
    if prod(int(b - a + 1) for a, b in zip(p.early, p.late)) > 4096:
        return 0
    triples = []
    domains = [range(a, b + 1) for a, b in zip(p.early, p.late)]
    for s in product(*domains):
        if any(s[u] >= s[v] for u, v in p.edges):
            continue
        t = np.array(s)
        triples.append(
            (
                sum(ranks(p.trace(t))),
                profile(p, neighbors, t)[0],
                longest(p, neighbors, t),
            )
        )
    assert min(h for _, _, h in triples) == result["floor"]
    assert min((c, h) for c, _, h in triples) == (result["bits"], result["storage_cap"])
    assert min(triples) == (result["bits"], result["wait"], result["both_cap"])
    return len(triples)


def evaluate(task):
    path, folder = task
    output = folder / path.name
    if output.exists():
        return json.loads(output.read_text())
    saved = json.loads(path.read_text())
    p, _, _, neighbors = resource(saved["name"], saved["mode"])
    x = np.array(saved["times"])
    floor = physical_floor(p, neighbors)
    feasible = earliest_with_cap(p, neighbors, floor)
    p.feasible(feasible)
    assert longest(p, neighbors, feasible) == floor
    wait = saved["optimized"]
    result = dict(
        key=path.stem,
        bits=saved["bits"],
        wait=wait,
        floor=floor,
        early=longest(p, neighbors, p.early),
        late=longest(p, neighbors, p.late),
        refined=longest(p, neighbors, x),
    )
    for label, total in [("storage", None), ("both", wait)]:
        model = Lifetime(p, neighbors, floor, x, total)
        t, lower, steps = model.minimize()
        p.feasible(t)
        assert sum(ranks(p.trace(t))) == result["bits"]
        assert longest(p, neighbors, t) == lower
        actual = profile(p, neighbors, t)[0]
        assert actual == model.value(t) and (total is None or actual == total)
        result[label + "_cap"] = lower
        result[label + "_wait"] = actual
        result[label + "_steps"] = steps
        result[label + "_times"] = t.tolist()
        floor = lower
    result["enumerated"] = enumerate_small(p, neighbors, result)
    output.with_suffix(".tmp").write_text(json.dumps(result))
    output.with_suffix(".tmp").replace(output)
    print(
        path.stem,
        *[
            result[k]
            for k in (
                "late",
                "refined",
                "both_cap",
                "storage_cap",
                "floor",
                "storage_steps",
                "both_steps",
            )
        ],
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    paths = sorted((RESULTS / "residence").glob("*.json"))
    if args.smoke:
        paths = [
            f
            for f in paths
            if f.stem
            in (
                "qft_n4_push",
                "qft_n4_remove",
                "multiplier_n15_push",
                "vqe_uccsd_n4_push",
                "sat_n11_push",
                "adder_n4_push",
            )
        ]
    folder = RESULTS / ("lifetime_trial" if args.smoke else "lifetime")
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(evaluate, [(p, folder) for p in paths]))
    if not args.smoke:
        with (RESULTS / "lifetime.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
