"""Certify all supported storage and waiting-time tradeoffs at minimum depth."""

import argparse
import csv
import json
from itertools import product
from math import gcd, prod

import highspy
import numpy as np

from benchmarks import ROOT
from check_residence import profile
from frontends import resource
from linear import ranks
from residence import Residence

RESULTS = ROOT / "results"


def normal(left, right):
    bit_price = left[1] - right[1]
    wait_price = right[0] - left[0]
    assert bit_price > 0 and wait_price > 0
    scale = gcd(bit_price, wait_price)
    return bit_price // scale, wait_price // scale


def score(point, prices):
    return point[0] * prices[0] + point[1] * prices[1]


class Tradeoff(Residence):
    """Extend the preparation-time model by a variable for register count."""

    def __init__(self, p, neighbors, first, schedule, minimum_wait):
        super().__init__(p, neighbors)
        self.solutions = {first: schedule}
        self.passes = 0
        self.model.run()
        assert self.model.getModelStatus() == highspy.HighsModelStatus.kOptimal
        sol = self.model.getSolution()
        free = np.rint(sol.col_value[: p.n]).astype(int)
        p.feasible(free)
        assert self.value(free) == self.bound(sol.row_dual) == minimum_wait
        other = (p.cost(free), minimum_wait)
        self.solutions[other] = free
        # A larger bit count would be dominated by this feasible schedule.
        self.lo = np.append(self.lo, first[0])
        self.hi = np.append(self.hi, other[0])
        self.model.addCol(1, first[0], other[0], 0, [], [])
        self.bit_index = len(self.lo) - 1
        for x in [schedule, free, p.late]:
            self.separate(x)

    def separate(self, times):
        for reverse in (False, True):
            gradient = self.p.gradient(times, reverse)
            rhs = -self.p.depth * int(gradient.sum())
            row = np.zeros_like(self.lo)
            row[: self.p.n] = gradient
            row[self.bit_index] = 1
            active = np.flatnonzero(row)
            self.model.addRow(
                -np.inf,
                rhs,
                len(active),
                active.astype(np.int32),
                -row[active].astype(float),
            )
            self.cuts.append((row, rhs))

    def minimize(self, prices):
        bit_price, wait_price = prices
        costs = np.append(wait_price * self.coef, bit_price)
        offset = wait_price * self.constant
        ids = np.arange(len(costs), dtype=np.int32)
        self.model.changeColsCost(len(ids), ids, costs.astype(float))
        best = min(self.solutions, key=lambda point: score(point, prices))
        for _ in range(2200):
            self.passes += 1
            self.model.run()
            assert self.model.getModelStatus() == highspy.HighsModelStatus.kOptimal
            sol = self.model.getSolution()
            x = np.array(sol.col_value[: self.p.n])
            for rounded in (np.floor(x + 1e-7), np.ceil(x - 1e-7)):
                times = rounded.astype(int)
                self.p.feasible(times)
                point = (self.p.cost(times), self.value(times))
                if score(point, prices) < score(best, prices):
                    best = point
                    self.solutions[best] = times
            if offset + self.model.getObjectiveValue() > score(best, prices) - 1:
                lower = self.bound(sol.row_dual, objective=(offset, costs))
                assert lower <= score(best, prices)
                if lower == score(best, prices):
                    return best
            self.separate(x)
        raise RuntimeError(f"Open certificate at prices {prices}")

    def vertices(self, first, minimum_wait):
        # One fewer qubit-round outweighs the entire feasible register range.
        priority = 1 + int(self.hi[-1] - self.lo[-1])
        last = self.minimize((1, priority))
        assert last[1] == minimum_wait
        pending = [(first, last)]
        points = {first, last}
        while pending:
            left, right = pending.pop()
            prices = normal(left, right)
            mid = self.minimize(prices)
            if score(mid, prices) < score(left, prices):
                points.add(mid)
                pending.extend([(left, mid), (mid, right)])
        # An intermediate optimum can lie inside a flat exposed segment.
        hull = []
        for point in sorted(points):
            while len(hull) > 1 and normal(hull[-2], hull[-1]) == normal(
                hull[-1], point
            ):
                hull.pop()
            hull.append(point)
        return hull


def enumerate_small(p, neighbors, vertices):
    if prod(int(b - a + 1) for a, b in zip(p.early, p.late)) > 4096:
        return 0
    values = []
    for s in product(*(range(a, b + 1) for a, b in zip(p.early, p.late))):
        if any(s[u] >= s[v] for u, v in p.edges):
            continue
        times = np.array(s)
        values.append((sum(ranks(p.trace(times))), profile(p, neighbors, times)[0]))
    assert min(values) == vertices[0]
    assert min(values, key=lambda pair: pair[::-1]) == vertices[-1]
    for left, right in zip(vertices, vertices[1:]):
        prices = normal(left, right)
        assert min(score(z, prices) for z in values) == score(left, prices)
    return len(values)


def evaluate(key):
    name, mode = key.rsplit("_", 1)
    r = json.loads((RESULTS / "residence" / (key + ".json")).read_text())
    p, _, _, neighbors = resource(name, mode)
    first = (r["bits"], r["optimized"])
    assert r["optimized"] == r["lower"]
    schedule = np.array(r["times"])
    if first[1] == r["free"]:
        hull = [first]
        solutions = {first: schedule}
        passes = 0
    else:
        model = Tradeoff(p, neighbors, first, schedule, r["free"])
        hull = model.vertices(first, r["free"])
        solutions = model.solutions
        passes = model.passes
    checked = enumerate_small(p, neighbors, hull)
    rows = []
    for point in hull:
        times = solutions[point]
        assert sum(ranks(p.trace(times))) == point[0]
        assert profile(p, neighbors, times)[0] == point[1]
        rows.append(
            dict(
                name=name, mode=mode, bits=point[0], wait=point[1], times=times.tolist()
            )
        )
    print(key, hull, passes, checked, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    keys = [f.stem for f in sorted((RESULTS / "residence").glob("*.json"))]
    if args.smoke:
        keys = [
            "fredkin_n3_push",
            "qft_n4_push",
            "ising_n10_remove",
            "vqe_uccsd_n4_remove",
            "adder_n4_push",
        ]
    rows = [row for key in keys for row in evaluate(key)]
    if not args.smoke:
        with (RESULTS / "tradeoffs.csv").open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
