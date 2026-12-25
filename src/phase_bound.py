"""Bound the peak phase load and evaluate every common threshold."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import highspy
import numpy as np

from cadence import RESULTS, phases, profile, schedules


def order_model(p):
    # The constant coordinates left and right of each window are implicit.
    times = np.arange(p.depth)[:, None]
    free = (times >= p.early) & (times < p.late)
    free[:, list(p.sources)] = False
    t, i = np.where(free)
    indexes = np.full((p.depth, p.n), -1, dtype=int)
    indexes[t, i] = np.arange(len(i))
    arcs = []
    for k, (step, v) in enumerate(zip(t, i)):
        if step > p.early[v]:
            arcs.append((indexes[step - 1, v], k))
        for u in sorted(p.pred[v]):
            if step - 1 < p.late[u] and u not in p.sources:
                assert step - 1 >= p.early[u]
                arcs.append((k, indexes[step - 1, u]))
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.addVars(len(i), np.zeros(len(i)), np.ones(len(i)))
    h.addCol(1, 0, np.inf, 0, [], [])
    if arcs:
        h.addRows(
            len(arcs),
            np.full(len(arcs), -np.inf),
            np.zeros(len(arcs)),
            2 * len(arcs),
            np.arange(0, 2 * len(arcs), 2, dtype=np.int32),
            np.array(arcs, dtype=np.int32).ravel(),
            np.tile([1.0, -1.0], len(arcs)),
        )
    return h, t, i, indexes, arcs


def bound(duals, arcs, cuts, n, node):
    # For any nonnegative weights, minimize the weighted sum over the unit box.
    weights = [max(0, round(-d * 10**8)) for d in duals]
    linear = [0] * n
    for w, (a, b) in zip(weights, arcs):
        linear[a] += w
        linear[b] -= w
    total = 0
    offset = 0
    for w, (fixed, ids, slopes) in zip(weights[len(arcs) :], cuts, strict=True):
        if not w:
            continue
        total += w
        offset += w * fixed
        for k, g in zip(ids, slopes):
            linear[k] += w * g
    if total == 0:
        return 0
    value = offset + sum(min(0, g) for g in linear)
    for k, choice in node.items():
        value += linear[k] * choice - min(0, linear[k])
    return -(-value // total)


def project(p, indexes):
    # A flexible source can move to one round before its earliest successor.
    links = []
    for source, targets in p.sources.items():
        assert not p.pred[source]
        for target in targets:
            lo = max(p.early[source], p.early[target] - 1)
            hi = p.late[source]
            if lo < hi:
                assert hi < p.late[target]
                links.extend((t, source, indexes[t + 1, target]) for t in range(lo, hi))
    return links


def threshold(z, marginals, fixed, period):
    t, i = np.nonzero((z > 0) & (z < 1))
    # Sweep all breakpoints together. The greedy vector is exact on this chain.
    loads = phases(fixed, period)
    candidates = sorted(range(len(t)), key=lambda k: -z[t[k], i[k]])
    best = int(max(loads))
    level = 1.0
    for pos, k in enumerate(candidates):
        value = z[t[k], i[k]]
        loads[t[k] % period] += marginals[t[k], i[k]]
        if pos + 1 < len(candidates):
            nxt = candidates[pos + 1]
            if value == z[t[nxt], i[nxt]]:
                continue
        cost = int(max(loads))
        if cost < best:
            best, level = cost, value
    return best, level


def add_plane(h, cuts, phase, period, indexes, fixed, marginals, size):
    coordinates = indexes[phase::period]
    increments = marginals[phase::period]
    active = (coordinates >= 0) & (increments != 0)
    gradient = np.bincount(coordinates[active], weights=increments[active]).astype(int)
    ids = np.flatnonzero(gradient).tolist()
    slopes = gradient[ids].tolist()
    offset = int(sum(fixed[phase::period]))
    cuts.append((offset, ids, slopes))
    h.addRow(-np.inf, -offset, len(ids) + 1, ids + [size], slopes + [-1])


def restore_node(h, previous, node):
    for k in previous.keys() - node.keys():
        h.changeColBounds(k, 0, 1)
    for k, value in node.items():
        if previous.get(k) != value:
            h.changeColBounds(k, value, value)


def improve(p, s, lower, upper, limit, period, *, branch=False):
    h, t, i, indexes, arcs = order_model(p)
    if branch:
        h.setOptionValue("simplex_iteration_limit", 4000)
    cuts = []
    required = np.arange(p.depth)[:, None] >= p.late
    links = project(p, indexes)
    x = (t >= s[i]).astype(float)
    estimate = -1
    alternate = s.copy()
    node = {}
    pending = []
    visited = 1
    marginals = np.empty_like(required, dtype=int)
    previous = None
    for iteration in range(1, limit + 1):
        # Keep variable values strictly inside the endpoints for threshold sweeps.
        z = required.astype(float)
        z[t, i] = np.clip(np.round(x, 7), 1e-8, 1 - 1e-8)
        active_index = indexes.copy()
        for step, source, k in links:
            assert k >= 0
            if z[t[k], i[k]] > z[step, source]:
                z[step, source] = z[t[k], i[k]]
                active_index[step, source] = k
        # Only changes in order can change a round's rank increments.
        order = np.argsort(-z, axis=1, kind="stable")
        changed = (
            range(p.depth)
            if previous is None
            else np.flatnonzero(np.any(previous != order, axis=1))
        )
        for step in changed:
            marginals[step] = p.gradient(-z[step])
        previous = order
        fixed = (required * marginals).sum(axis=1)
        peak, level = threshold(z, marginals, fixed, period)
        if peak < upper:
            trial = (z < level).sum(axis=0)
            p.feasible(trial)
            assert peak == max(phases(profile(p, trial), period))
            upper, alternate = peak, trial
        if lower == upper:
            break
        costs = phases((marginals * z).sum(axis=1), period)
        violated = [k for k, v in enumerate(costs) if v > estimate + 1e-5]
        for phase in violated:
            add_plane(h, cuts, phase, period, active_index, fixed, marginals, len(t))
        if not violated:
            if not branch or not len(x):
                break
            split = int(np.argmin(np.abs(x - 0.5)))
            if split in node or min(x[split], 1 - x[split]) < 1e-7:
                break
            side = int(x[split] >= 0.5)
            pending.append({**node, split: 1 - side})
            node[split] = side
            h.changeColBounds(split, side, side)
            visited += 1
        # All planes are global. A dual bound can prune only the current box.
        while True:
            h.run()
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                # Discard a numerically unstable basis and solve the same model afresh.
                h.clearSolver()
                h.run()
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                # A stalled solve contributes neither a bound nor a pruning decision.
                if not branch:
                    raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
                print(
                    "Phase search stopped at pass",
                    iteration,
                    h.modelStatusToString(h.getModelStatus()),
                    flush=True,
                )
                return lower, upper, alternate, iteration, visited
            sol = h.getSolution()
            x = np.asarray(sol.col_value[:-1])
            estimate = sol.col_value[-1]
            local = bound(sol.row_dual, arcs, cuts, len(t), node)
            if not node:
                lower = max(lower, local)
                assert lower <= upper
            if local < upper:
                break
            if not pending:
                return upper, upper, alternate, iteration, visited
            sibling = pending.pop()
            restore_node(h, node, sibling)
            node = sibling
            visited += 1
    return lower, upper, alternate, iteration, visited


def evaluate(task):
    family, record, rows = task
    key, p, _ = schedules((family, record))
    size = int(sum(p.late - p.early))
    projected = size - sum(int(p.late[j] - p.early[j]) for j in p.sources)
    result = []
    for row in rows:
        assert key == row["key"]
        period = int(row["interval"])
        lower, upper = int(row["lower"]), int(row["selected"])
        s = np.array(json.loads(row["times"]))
        rounds = 0
        if lower < upper:
            lower, upper, s, rounds, _ = improve(p, s, lower, upper, 64, period)
        assert upper == max(phases(profile(p, s), period)) and lower <= upper
        result.append(
            dict(
                family=family,
                key=key,
                interval=period,
                depth=p.depth,
                variables=size,
                projected=projected,
                passes=rounds,
                graph=row["selected"],
                initial=row["lower"],
                lower=lower,
                selected=upper,
                times=s.tolist(),
            )
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    tasks = []
    with (RESULTS / "reuse.csv").open() as f:
        bank = {}
        for row in csv.DictReader(f):
            bank.setdefault((row["family"], row["key"]), []).append(row)
    for family, name in [("patterns", "lifetime"), ("windows", "released")]:
        with (RESULTS / (name + ".csv")).open() as f:
            samples = [rows for (tag, _), rows in bank.items() if tag == family]
            subset = [
                (family, record, rows)
                for record, rows in zip(csv.DictReader(f), samples, strict=True)
            ]
        if args.smoke:
            subset = [
                a for a in subset if any(r["lower"] != r["selected"] for r in a[2])
            ][:4]
        tasks.extend(subset)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = [row for block in pool.map(evaluate, tasks) for row in block]
    for family in ("patterns", "windows"):
        rows = [
            r for r in results if r["family"] == family and r["interval"] == r["depth"]
        ]
        print(
            family,
            len(rows),
            sum(r["passes"] > 0 for r in rows),
            sum(r["lower"] == r["selected"] for r in rows),
            {
                k: sum(int(r[k]) for r in rows)
                for k in ["graph", "initial", "lower", "selected"]
            },
        )
    if not args.smoke:
        with (RESULTS / "phase_bounds.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
