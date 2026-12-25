"""Minimize quantum storage time at the certified classical optimum."""

import argparse
import csv
import json

import highspy
import numpy as np

from benchmarks import ROOT
from frontends import resource
from linear import ranks
from patterns import eligible


class Residence:
    def __init__(self, p, neighbors, *, cap=None):
        self.p = p
        count = len(neighbors)
        self.terms = [
            sorted(k for k in members | {i} if k < p.n)
            for i, members in enumerate(neighbors)
        ]
        self.edges = list(p.edges)
        self.edges.extend(
            (p.n + i, k) for i, group in enumerate(self.terms) for k in group
        )
        self.lo = np.r_[p.early, np.zeros(count, dtype=int)]
        self.hi = np.r_[p.late, np.full(count, p.depth, dtype=int)]
        self.coef = np.r_[np.ones(p.n, dtype=int), -np.ones(count, dtype=int)]
        self.constant = (count - p.n) * p.depth
        self.model = p.model()
        self.model.addVars(
            count, self.lo[p.n :].astype(float), self.hi[p.n :].astype(float)
        )
        ids = np.arange(len(self.coef), dtype=np.int32)
        self.model.changeColsCost(len(ids), ids, self.coef.astype(float))
        edges = self.edges[len(p.edges) :]
        size = len(edges)
        self.model.addRows(
            size,
            np.full(size, -np.inf),
            np.zeros(size),
            2 * size,
            np.arange(0, 2 * size, 2, dtype=np.int32),
            np.array(edges, dtype=np.int32).ravel(),
            np.tile([1.0, -1.0], size),
        )
        self.cuts = []
        self.wait_limits = []
        if cap is not None:
            for i in range(count):
                if i < p.n:
                    self.wait_limits.append(([i, p.n + i], [1, -1], cap))
                else:
                    self.wait_limits.append(([p.n + i], [-1], cap - p.depth))
            for ids, values, rhs in self.wait_limits:
                self.model.addRow(-np.inf, rhs, len(ids), ids, values)

    def value(self, x):
        starts = sum(
            min((int(x[k]) for k in group), default=self.p.depth)
            for group in self.terms
        )
        return self.constant + int(sum(x)) - starts

    def cut(self, x, budget, reverse):
        g = self.p.gradient(x, reverse)
        rhs = budget - self.p.depth * int(g.sum())
        active = np.flatnonzero(g)
        self.model.addRow(
            -np.inf, rhs, len(active), active.astype(np.int32), -g[active].astype(float)
        )
        self.cuts.append((g, rhs))

    def bound(self, duals, *, objective=None, extra=()):
        extra = self.wait_limits + list(extra)
        den = 10**8
        weights = [max(0, round(-v * den)) for v in duals]
        offset, costs = (self.constant, self.coef) if objective is None else objective
        b = offset * den
        c = [int(z) * den for z in costs]
        for idx, (i, j) in enumerate(self.edges):
            w = weights[idx]
            c[i] += w
            c[j] -= w
            if idx < len(self.p.edges):
                b += w
        start = len(self.edges)
        for w, (indices, values, rhs) in zip(
            weights[start : start + len(extra)], extra, strict=True
        ):
            if w:
                b -= w * int(rhs)
                for i, value in zip(indices, values, strict=True):
                    c[i] += w * int(value)
        for w, (g, rhs) in zip(weights[start + len(extra) :], self.cuts, strict=True):
            if w:
                b -= w * rhs
                for i in np.flatnonzero(g).tolist():
                    c[i] -= w * int(g[i])
        value = b + sum(
            a * int(lower if a > 0 else upper)
            for a, lower, upper in zip(c, self.lo, self.hi, strict=True)
        )
        return -(-value // den)

    def solve(self, schedule, limit=2200):
        p = self.p
        budget = p.cost(schedule)
        best = schedule.copy()
        incumbent = self.value(best)
        for step in range(limit):
            self.model.run()
            assert self.model.getModelStatus() == highspy.HighsModelStatus.kOptimal
            solution = self.model.getSolution()
            x = np.array(solution.col_value[: p.n])
            if not step:
                free = np.rint(x).astype(int)
                p.feasible(free)
                floor = self.value(free)
                assert self.bound(solution.row_dual) == floor
            for times in (
                np.floor(x + 1e-7).astype(int),
                np.ceil(x - 1e-7).astype(int),
            ):
                p.feasible(times)
                value = self.value(times)
                if value < incumbent and p.cost(times) == budget:
                    incumbent = value
                    best = times
            z = self.constant + self.model.getObjectiveValue()
            if z > incumbent - 1 or step == limit - 1:
                lower = self.bound(solution.row_dual)
                assert lower <= incumbent
                if lower == incumbent or step == limit - 1:
                    break
            self.cut(x, budget, False)
            self.cut(x, budget, True)
            if step >= 500:
                # At the known optimum, break simultaneous arrivals by the
                # proposed times to separate infeasible directions as well.
                near = (p.depth + 1) * schedule + x
                self.cut(near, budget, False)
                self.cut(near, budget, True)
        assert p.cost(best) == sum(ranks(p.trace(best))) == budget
        return dict(
            bits=budget,
            initial=self.value(schedule),
            latest=self.value(p.late),
            free=floor,
            free_bits=p.cost(free),
            optimized=incumbent,
            lower=lower,
            passes=step + 1,
            times=best.tolist(),
        )


def run(key, mode, smoke):
    name = key + "_" + mode
    out = ROOT / "results" / ("residence_trial" if smoke else "residence")
    out.mkdir(exist_ok=True)
    target = out / (name + ".json")
    if target.exists():
        last = json.loads(target.read_text())
        if last["optimized"] == last["lower"]:
            return last
    p, _, _, neighbors = resource(key, mode)
    info = json.loads((ROOT / "results/certified" / target.name).read_text())
    x = np.array(info["times"]["joint"])
    assert p.cost(x) == info["records"][-1]["bound"]
    data = Residence(p, neighbors).solve(x)
    data.update(name=key, mode=mode)
    target.write_text(json.dumps(data))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    names = ["qft_n4", "ising_n10", "vqe_uccsd_n4"] if args.smoke else eligible()
    results = []
    for key in names:
        for mode in ("push", "remove"):
            r = run(key, mode, args.smoke)
            r.pop("times")
            results.append(r)
            print(
                key,
                mode,
                r["initial"],
                r["optimized"],
                r["lower"],
                r["free"],
                r["passes"],
                flush=True,
            )
    if not args.smoke:
        with (ROOT / "results/residence.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
