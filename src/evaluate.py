"""Compare schedules and realizations on pinned binary controllers."""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks import ROOT, SMOKE
from factor import backward, compile_trace, forward
from linear import metrics, positions, ranks, read
from patterns import CACHE, eligible
from proxies import schedule
from references import pending, prefixes, raw
from retime import Program


def validate(p, times, tr):
    p.feasible(times)
    index = np.argsort(times, kind="stable").tolist()
    deadlines = [*times, p.depth]
    rows = sorted((deadlines[v] - 1, j) for j, v in enumerate(p.targets))
    for r, (deadline, j) in enumerate(rows):
        assert deadline == tr.outputs[r]
        assert sum(1 << index[k] for k in positions(tr.rows[r])) == p.rows[j]
    assert int(times.max() + 1) == tr.rounds == p.depth


def evaluate(task):
    name, mode, limit, out = task
    key = name + "_" + mode
    data = out / (key + ".json")
    if data.exists():
        last = json.loads(data.read_text())["records"][-1]
        if last["bits"] == last["bound"]:
            return key + " cached"
    info, tr = read(CACHE / (key + ".json"))
    p = Program(info, tr)
    times = {
        "early": p.early,
        "late": p.late,
        "raw": schedule(p, "raw"),
        "partial": schedule(p, "partial"),
    }
    solving = {}
    for tag, hold in [("limited", 2), ("joint", None)]:
        start = time.perf_counter()
        sol, upper, lower, it = p.optimize(limit, hold)
        local = 0
        if tag == "joint" and upper > lower:
            sol, proved, local = p.polish(sol, 1100)
            if proved:
                lower = p.cost(sol)
        solving[tag] = dict(
            bound=lower, iterations=it, local=local, seconds=time.perf_counter() - start
        )
        if tag == "joint":
            # Retain an incumbent at least as good as each feasible heuristic.
            sol = min([sol, *times.values()], key=p.cost)
            assert lower <= p.cost(sol)
        times[tag] = sol
    results = []
    memo = {}
    for tag, t in times.items():
        r = dict(
            name=name,
            mode=mode,
            width=info["width"],
            operations=info["gates"],
            signals=p.n,
            ports=len(tr.rows),
            depth=p.depth,
            schedule=tag,
            batch=int(np.bincount(t).max()),
            delay=int((t - p.early).sum()),
            max_delay=int((t - p.early).max()),
        )
        r.update(solving.get(tag, {}))
        sig = tuple(t)
        if sig not in memo:
            a = p.trace(t)
            validate(p, t, a)
            target = ranks(a)
            assert sum(target) == p.cost(t)
            acc = backward(a.inputs, a.outputs, a.rows)
            rev = forward(a)
            direct = metrics(a, raw(a))
            incremental = metrics(a, pending(a))
            shared = prefixes(a)
            cost = metrics(a, compile_trace(a), target)
            cost.update(
                back=metrics(a, acc, target)["gates"],
                fwd=metrics(a, rev, target)["gates"],
            )
            for label, stats in [
                ("raw", direct),
                ("partial", incremental),
                ("shared", shared),
            ]:
                for k in ("peak", "bits", "gates"):
                    cost[label + "_" + k] = stats[k]
            memo[sig] = cost
        r.update(memo[sig])
        results.append(r)
    assert results[2]["raw_bits"] == min(row["raw_bits"] for row in results)
    assert results[3]["partial_bits"] == min(row["partial_bits"] for row in results)
    data.write_text(
        json.dumps(
            dict(records=results, times={tag: t.tolist() for tag, t in times.items()})
        )
    )
    return (
        key,
        [r["bits"] for r in results],
        r["bound"],
        r["iterations"],
        round(r["seconds"], 2),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--jobs", type=int, default=min(5, max(1, (os.cpu_count() or 4) // 4))
    )
    parser.add_argument("--limit", type=int, default=260)
    args = parser.parse_args()
    out = ROOT / "results" / ("trial" if args.smoke else "certified")
    out.mkdir(exist_ok=True, parents=True)
    tasks = [
        (name, mode, args.limit, out)
        for name in (SMOKE if args.smoke else eligible())
        for mode in ("push", "remove")
    ]
    if not tasks:
        raise FileNotFoundError(
            "Run benchmarks.py and patterns.py to prepare the input data"
        )
    with ProcessPoolExecutor(args.jobs) as pool:
        for record in pool.map(evaluate, tasks):
            print(record, flush=True)
    records = [
        record
        for path in sorted(out.glob("*.json"))
        for record in json.loads(path.read_text())["records"]
    ]
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in records for k in row))
        )
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
