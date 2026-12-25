"""Check operation counts and enumerate short sequences of register bases."""

import argparse
import csv
from itertools import product
from math import prod

from benchmarks import ROOT
from basis_path import candidates, minimum_path
from linear import ranks
from route import placement
from rtl import assignments
from stage_basis import emit_bases


def count(entries):
    return sum(len(terms) - 1 for _, terms in entries)


def compare(key):
    trace, bits = placement(key, "lifetime")
    layers = candidates(trace)
    assert [len(options[0]) for options in layers] == ranks(trace)
    indices = range(len(layers[0]))
    fixed = [count(emit_bases(trace, [layer[i] for layer in layers])) for i in indices]
    best, score = minimum_path(trace, layers)
    assert score == count(emit_bases(trace, best)) <= min(fixed)
    for name, value in [
        ("stage", fixed[0]),
        ("plain", min(fixed[1::3])),
        ("sparse", min(fixed[2::3])),
    ]:
        assert count(assignments(trace, name)) == value
    unique = [list(dict.fromkeys(layer)) for layer in layers]
    size = prod(map(len, unique))
    enumerated = 0
    if size <= 4096:
        assert score == min(count(emit_bases(trace, seq)) for seq in product(*unique))
        enumerated = size
    return dict(
        key=key,
        bits=bits,
        stage=fixed[0],
        plain=min(fixed[1::3]),
        sparse=min(fixed[2::3]),
        balanced=count(assignments(trace, "balanced")),
        best_fixed=min(fixed),
        path=score,
        enumerated=enumerated,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "results"
    with (folder / "lifetime.csv").open() as f:
        keys = [row["key"] for row in csv.DictReader(f)]
    if args.smoke:
        keys = ["adder_n10_push", "qft_n4_push", "wstate_n27_remove", "hhl_n7_push"]
    rows = [compare(name) for name in keys]
    for field in rows[0]:
        if field != "key":
            print(field, sum(r[field] for r in rows))
    print(
        "Strict improvement over the best fixed choice",
        sum(r["path"] < r["best_fixed"] for r in rows),
    )
    if not args.smoke:
        target = folder / "basis_costs.csv"
        with target.with_suffix(".tmp").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        target.with_suffix(".tmp").replace(target)
