"""Check the cycle-indexed transfer matrix of the clocked Yosys netlist."""

import argparse
import csv
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from graphlib import TopologicalSorter
from pathlib import Path

from benchmarks import ROOT
from linear import positions
from route import PLANS, placement, run
from rtl import emit


def verify(module, trace, direct=False):
    # Each bit position represents one (data input, number of registers) pair.
    ports = module["ports"]
    n = len(trace.inputs)
    inputs = {wire: 1 << i for i, wire in enumerate(ports["data"]["bits"])}
    edges = {}
    for cell in module["cells"].values():
        c = cell["connections"]
        if cell["type"] == "$dff":
            assert c["CLK"] == ports["clk"]["bits"]
            assert int(cell["parameters"]["CLK_POLARITY"], 2) == 1
            for q, d in zip(c["Q"], c["D"], strict=True):
                edges[q] = (d,)
        elif cell["type"] == "$xor":
            for y, a, b in zip(c["Y"], c["A"], c["B"], strict=True):
                edges[y] = (a, b)
        else:
            raise ValueError(cell["type"])

    response = inputs.copy()
    uses = Counter(wire for args in edges.values() for wire in args)
    uses.update(ports["y"]["bits"])
    for wire in TopologicalSorter(edges).static_order():
        if wire in inputs:
            continue
        args = edges[wire]
        if len(args) == 1:
            response[wire] = response[args[0]] << n
        else:
            response[wire] = response[args[0]] ^ response[args[1]]
        for arg in args:
            uses[arg] -= 1
            if not uses[arg]:
                del response[arg]

    for j, (wire, row) in enumerate(zip(ports["y"]["bits"], trace.rows, strict=True)):
        # Launch and capture. Feedthrough omits the last internal register.
        expected = sum(
            1 << (i + n * (3 - int(direct) + trace.outputs[j] - trace.inputs[i]))
            for i in positions(row)
        )
        assert response[wire] == expected, f"Wrong response at output {j}"
    return len(edges)


def check(item, *, tree=False):
    key, plan, style = item
    tr, _ = placement(key, plan)
    direct = plan.startswith("direct")
    verilog, bits = emit(tr, style, tree=tree, direct=direct)
    with tempfile.TemporaryDirectory(prefix="pipeline_verify_") as scratch:
        work = Path(scratch)
        (work / "controller.v").write_text(verilog)
        script = "read_verilog controller.v; hierarchy -top top; proc; opt; check -assert; write_json cells.json"
        run(["yowasp-yosys", "-q", "-p", script], work)
        module = json.loads((work / "cells.json").read_text())["modules"]["top"]
        wires = verify(module, tr, direct)
    return dict(
        key=key,
        plan=plan,
        style=style,
        storage=bits,
        checked_ports=len(tr.rows),
        wires=wires,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    folder = ROOT / "results"
    keys = set()
    for file in ["mapping.csv", "ice.csv"]:
        with (folder / file).open() as f:
            keys.update(r["key"] for r in csv.DictReader(f))
    if args.smoke:
        keys = {"qft_n4_push"}
    tasks = [(name, p, s) for name in sorted(keys) for p, s in PLANS]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(check, tasks))
    print(
        len(results),
        "designs,",
        sum(r["checked_ports"] for r in results),
        "port functions verified",
    )
    if not args.smoke:
        with (folder / "pipeline.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
