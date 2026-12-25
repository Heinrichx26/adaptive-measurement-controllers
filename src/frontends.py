"""Use upstream measurement schedulers with the compiled correction domains."""

import argparse
import csv
import json

import mbqc_scheduling as ms
import numpy as np

from benchmarks import ROOT, SMOKE, SOURCE
from linear import ranks, read
from patterns import CACHE, build, eligible, extract
from retime import Program


def resource(name, mode):
    f = CACHE / (name + "_" + mode + ".json")
    saved, t = read(f)
    pattern, _, _ = build(SOURCE / (name + ".qasm"), mode)
    check = json.loads(json.dumps(extract(pattern)))
    for k, v in check.items():
        assert v == saved[k], (name, mode, k)
    p = Program(saved, t)
    vertex = [v for _, v in saved["inputs"]] + list(pattern.output_nodes)
    mapping = {v: i for i, v in enumerate(vertex)}
    neighbors = [set() for _ in vertex]
    for cmd in pattern:
        if cmd.kind.name == "E":
            a, b = map(mapping.get, cmd.nodes)
            neighbors[a].add(b)
            neighbors[b].add(a)
    return p, pattern, mapping, neighbors


def run(name, mode):
    p, pattern, mapping, neighbors = resource(name, mode)
    layers = [[] for _ in range(p.depth)]
    for i, k in enumerate(p.early):
        layers[k].append((i, sorted(p.pred[i])))
    graph = ms.SpacialGraph([sorted(group) for group in neighbors])
    order = ms.PartialOrderGraph(layers)
    result = json.loads(ms.run(graph, order, do_search=False).serialize_to_string())[0]

    def times(steps):
        x = np.full(p.n, -1)
        for k, layer in enumerate(steps):
            for i in layer:
                if i < p.n:
                    x[i] = k
        p.feasible(x)
        return x

    ruh = times(result["steps"])
    layers = list(reversed(pattern.partial_order_layers()))
    gx = times([[mapping[node] for node in group] for group in layers])
    chosen = json.loads(
        (ROOT / "results/certified" / (name + "_" + mode + ".json")).read_text()
    )["times"]
    rec = []
    for label, x in [
        ("Graphix", gx),
        ("Ruh", ruh),
        ("late", p.late),
        ("joint", np.array(chosen["joint"])),
    ]:
        # Just-in-time neighborhoods with all quantum outputs at the end.
        active = set()
        done = set()
        peak = 0
        for k in range(p.depth):
            batch = set(np.flatnonzero(x == k).tolist())
            active.update(batch)
            for i in batch:
                active.update(neighbors[i] - done)
            peak = max(peak, len(active))
            active -= batch
            done.update(batch)
        peak = max(peak, len(pattern.output_nodes))
        cost = sum(ranks(p.trace(x)))
        rec.append(
            dict(
                name=name,
                mode=mode,
                policy=label,
                depth=p.depth,
                bits=cost,
                live=peak,
                identical_early=int(np.array_equal(x, p.early)),
                identical_late=int(np.array_equal(x, p.late)),
                batch=int(np.bincount(x).max()),
                delay=int(sum(x - p.early)),
            )
        )
    return rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = ROOT / "results" / ("upstream_trial.csv" if args.smoke else "upstream.csv")
    with output.open("w", newline="") as file:
        writer = None
        for name in SMOKE if args.smoke else eligible():
            for mode in ["push", "remove"]:
                rows = run(name, mode)
                if not writer:
                    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                    writer.writeheader()
                writer.writerows(rows)
                file.flush()
                print(name, mode, [(r["bits"], r["live"]) for r in rows], flush=True)
