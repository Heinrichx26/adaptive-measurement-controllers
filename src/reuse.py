"""Combine compatible sets of completed measurements at the required throughput."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

from cadence import RESULTS, phases, profile, schedules
from linear import positions


def bits(indices):
    return sum(1 << int(i) for i in indices)


def restricted_rank(p, columns, completed):
    pivots = {}
    for target, row in zip(p.targets, p.rows):
        if (completed >> target) & 1:
            continue
        a = row & columns
        while a:
            pivot = a.bit_length()
            if pivot not in pivots:
                pivots[pivot] = a
                break
            a ^= pivots[pivot]
    return len(pivots)


def graph(p, times):
    # Within any layer, also allow each pairwise union and intersection.
    layers = []
    floors = []
    pred = [bits(group) for group in p.pred]
    prior = [0]
    extra = []
    for delta in (-4, -2, -1, 1, 2, 4):
        extra.append(np.clip(times[-1] + delta, p.early, p.late))
    for a, b in ((p.early, p.late), (p.early, times[-1]), (times[-1], p.late)):
        for k in (1, 2, 3):
            extra.append(((4 - k) * a + k * b) // 4)
    for s in extra:
        p.feasible(s)
    for t in range(p.depth):
        seeds = {bits(np.flatnonzero(s <= t)) for s in times}
        cuts = set(seeds)
        for a, b in combinations(seeds, 2):
            cuts.update([a & b, a | b])
        cuts.update(bits(np.flatnonzero(s <= t)) for s in extra)
        required = bits(np.flatnonzero(p.late <= t))
        possible = bits(np.flatnonzero(p.early <= t))
        floors.append(restricted_rank(p, required, possible))
        layer = {}
        for cut in sorted(cuts):
            deps = 0
            for i in positions(cut):
                deps |= pred[i]
            parents = [a for a in prior if not (a & ~cut or deps & ~a)]
            assert parents and not required & ~cut and not cut & ~possible
            cost = restricted_rank(p, cut, cut)
            assert cost >= floors[-1]
            layer[cut] = cost, parents
        layers.append(layer)
        prior = layer
    return layers, floors


def frontier(labels):
    kept = {}
    for label in sorted(labels, key=sum):
        if not any(all(a <= b for a, b in zip(other, label)) for other in kept):
            kept[label] = labels[label]
    return kept


def solve(layers, interval, upper):
    """Minimize peak load exactly within the layered graph, with label dominance."""
    # A phase with no more arrivals matters only through the largest completed load.
    remaining = [min(cost for cost, _ in g.values()) for g in layers]
    residual = phases(remaining, interval)
    prev = {0: {(0, (0,) * interval): ()}}
    maximum = 0
    for t, layer in enumerate(layers):
        h = t % interval
        residual[h] -= remaining[t]
        current = {}
        for cut, (cost, parents) in layer.items():
            options = {}
            for parent in parents:
                for (peak, loads), path in prev.get(parent, {}).items():
                    v = loads[h] + cost
                    if v + residual[h] > upper:
                        continue
                    end = t + interval >= len(layers)
                    new = loads[:h] + ((0 if end else v),) + loads[h + 1 :]
                    options[(max(peak, v), *new)] = path + (cut,)
            if options:
                kept = frontier(options)
                maximum = max(maximum, len(kept))
                current[cut] = {(v[0], v[1:]): path for v, path in kept.items()}
        assert current
        prev = current
    assert len(prev) == 1
    (best, _), path = min(next(iter(prev.values())).items())
    return best, path, maximum


def lower_profiles(p, times):
    # Each supporting vector bounds the rank of every completed set at once.
    best = np.zeros(p.depth, dtype=int)
    for s in times:
        for opposite in (False, True):
            g = p.gradient(s, opposite)
            changes = np.zeros(p.depth, dtype=int)
            np.add.at(changes, np.where(g < 0, p.early, p.late), g)
            best = np.maximum(best, changes.cumsum())
    return best.tolist()


def evaluate(item):
    family, row = item
    key, p, times = schedules(item)
    if family == "patterns":
        first = json.loads((RESULTS / "certified" / (key + ".json")).read_text())[
            "times"
        ]["joint"]
        times.insert(4, np.array(first))
    layers, floors = graph(p, times)
    widths = [profile(p, s) for s in times]
    assert sum(widths[-1]) == int(row["bits"])
    results = []
    for interval in sorted({min(i, p.depth) for i in (1, 2, 4, p.depth)}):
        values = [max(phases(w, interval)) for w in widths]
        best, path, size = solve(layers, interval, min(values))
        s = np.zeros(p.n, dtype=int)
        prev = 0
        for t, cut in enumerate(path):
            for i in positions(cut ^ prev):
                s[i] = t
            prev = cut
        assert prev == (1 << p.n) - 1
        widths_chosen = profile(p, s)
        assert max(phases(widths_chosen, interval)) == best <= min(values)
        support = lower_profiles(p, times + [s])
        floors_strong = [max(a, b) for a, b in zip(support, floors, strict=True)]
        bound = max(
            (int(row["bits"]) + interval - 1) // interval,
            max(phases(floors_strong, interval)),
        )
        assert bound <= best
        if interval == 1:
            assert best == bound
        results.append(
            dict(
                family=family,
                key=key,
                interval=interval,
                depth=p.depth,
                baseline=min(values[:4]),
                final=values[-1],
                pool=min(values),
                selected=best,
                lower=bound,
                spatial=sum(widths_chosen),
                max_labels=size,
                times=s.tolist(),
            )
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    tasks = []
    for family, file in [("patterns", "lifetime.csv"), ("windows", "released.csv")]:
        with (RESULTS / file).open() as f:
            rows = list(csv.DictReader(f))
        if args.smoke:
            rows = [
                r
                for r in rows
                if r.get("key") in ["qft_n4_push", "pea_n5_push", "hhl_n7_push"]
                or (
                    r.get("seed") == "17"
                    and r.get("family") == "qaoa"
                    and r.get("width") == "7"
                )
            ]
        tasks.extend((family, r) for r in rows)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        data = [r for rows in pool.map(evaluate, tasks) for r in rows]
    for family in ("patterns", "windows"):
        rows = [
            r for r in data if r["interval"] == r["depth"] and r["family"] == family
        ]
        print(
            family,
            len(rows),
            {
                k: sum(r[k] for r in rows)
                for k in ["baseline", "final", "pool", "selected", "lower"]
            },
            max(r["max_labels"] for r in data),
        )
    if not args.smoke:
        with (RESULTS / "reuse.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
