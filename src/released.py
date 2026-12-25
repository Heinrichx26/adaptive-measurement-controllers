"""Optimize classical storage inside the release and lifetime windows of a mapping."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks import ROOT
from factor import compile_trace
from linear import Trace, ranks, verify
from proxies import schedule
from references import prefixes
from retime import Program


def program(record):
    times = np.array(record["times"])
    release = np.array(record["release"])
    cap = int(max(times - release))
    n = len(times)
    masks = defaultdict(int)
    active = set()
    for i, j, tag in record["edges"]:
        assert i < j and times[i] < times[j]
        masks[j, tag] |= 1 << i
        active.add(i)
    # Keep sink read times pinned. For every other event honor the physical
    # layer and the longest wait in the upstream schedule.
    latest = release + cap
    earliest = release.copy()
    for i in set(range(n)) - active:
        latest[i] = earliest[i] = times[i]
    keys = sorted(masks)
    info = dict(
        inputs=list(zip(times.tolist(), range(n))),
        ports=[(j, "s" if tag == "x" else "t") for j, tag in keys],
    )
    t = Trace(
        times.tolist(), [int(times[j]) - 1 for j, _ in keys], [masks[k] for k in keys]
    )
    p = Program(info, t, windows=(earliest, latest))
    assert np.array_equal(p.early, times)
    return p, cap


def evaluate(file):
    upstream, family, width, seed = file.stem.split("_")
    rows = []
    for label, record in json.loads(file.read_text()).items():
        p, cap = program(record)
        sol, best, lower, passes = p.optimize(260)
        if lower < best:
            sol, certified, steps = p.polish(sol, 1100)
            assert certified, (file.name, label)
            best = lower = p.cost(sol)
            passes += steps
        bits = []
        raw = schedule(p, "raw")
        partial = schedule(p, "partial")
        for x in (p.early, p.late, raw, partial, sol):
            p.feasible(x)
            assert max(x - record["release"]) <= cap
            tr = p.trace(x)
            widths = ranks(tr)
            assert sum(widths) == p.cost(x)
            bits.append(sum(widths))
        assert min(bits) == best == lower
        verify(tr, compile_trace(tr), widths)
        shared = prefixes(tr)["bits"]
        assert best <= shared
        rows.append(
            dict(
                compiler=upstream,
                family=family,
                width=width,
                seed=seed,
                schedule=label,
                events=p.n,
                ports=len(p.rows),
                depth=p.depth,
                cap=cap,
                moved=int(sum(sol != p.early)),
                native=bits[0],
                latest=bits[1],
                outcomes=bits[2],
                partial=bits[3],
                shared=shared,
                bits=best,
                bound=lower,
                passes=passes,
                times=sol.tolist(),
            )
        )
    print(
        file.stem,
        [(r["native"], r["latest"], r["bits"], r["shared"]) for r in rows],
        flush=True,
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    folder = ROOT / "data" / ("compiled_trial" if args.smoke else "compiled")
    files = sorted(folder.glob("*.json"))
    if args.smoke and not files:
        files = sorted((ROOT / "data/compiled").glob("*_4_17.json"))
    assert len(files) == (8 if args.smoke else 72)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for part in pool.map(evaluate, files) for r in part]
    if not args.smoke:
        with (ROOT / "results/released.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
