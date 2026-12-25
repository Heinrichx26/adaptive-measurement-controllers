"""Time-multiplex the register banks at a fixed initiation interval."""

import argparse
import csv
import json
import hashlib
from collections import Counter
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

import numpy as np

from cadence import RESULTS, phases
from check_folded import verify
from linear import read, ranks
from patterns import CACHE
from retime import Program
from route import map_verilog, run
from rtl import assignments, xor_tree


def pack(times, period):
    counts = [0] * period
    indices = []
    for t in times:
        h = t % period
        indices.append(counts[h])
        counts[h] += 1
    return indices, max(counts)


def factor_updates(expressions):
    """Share frequent disjoint XOR pairs at each level of the bank logic."""
    wires = []
    while True:
        counts = Counter(
            pair for expr in expressions for pair in combinations(sorted(expr), 2)
        )
        taken = set()
        partners = {}
        for (a, b), frequency in counts.most_common():
            if frequency < 2:
                break
            if a in taken or b in taken:
                continue
            name = f"common{len(wires)}"
            taken.update((a, b))
            wires.append(f"wire {name} = {a} ^ {b};")
            partners[a] = (b, name)
            partners[b] = (a, name)
        if not partners:
            return wires, expressions
        updated = []
        for expr in expressions:
            terms = set(expr)
            assert len(terms) == len(expr)
            reduced = []
            for x in expr:
                if x not in partners or partners[x][0] not in terms:
                    reduced.append(x)
                elif x < partners[x][0]:
                    reduced.append(partners[x][1])
            updated.append(reduced)
        expressions = updated


def emit(tr, period, style, *, factor=False, onehot=False):
    inp, n = pack(tr.inputs, period)
    out, m = pack(tr.outputs, period)
    bank = [[] for _ in range(period)]
    decode = [[] for _ in range(period)]
    names = {f"x[{i}]": f"x[{slot}]" for i, slot in enumerate(inp)}
    for name, terms in assignments(tr, style):
        expr = [names[term] for term in terms]
        if name[0] == "q":
            h = int(name[1:].split("_")[0]) % period
            names[name] = f"q[{len(bank[h])}]"
            bank[h].append(expr)
        else:
            j = int(name[2:-1])
            h = tr.outputs[j] % period
            assert out[j] == len(decode[h])
            decode[h].append(expr)
    wires = []
    if factor:
        wires, updates = factor_updates([expr for group in bank for expr in group])
        source = iter(updates)
        bank = [[next(source) for _ in group] for group in bank]
    width = max(map(len, bank))
    if style == "path":
        assert list(map(len, bank)) == phases(ranks(tr), period)

    def bus(expr, bits):
        padded = [xor_tree(terms) for terms in expr] + ["1'b0"] * (bits - len(expr))
        return "{" + ",".join(reversed(padded)) + "}"

    rtl = [
        f"module top(input clk,input [{n - 1}:0] data,output reg [{m - 1}:0] y);",
        f"reg [{n - 1}:0] x;",
        f"reg [{width - 1}:0] q;",
    ]
    if onehot:
        rtl.append(f"reg [{period - 1}:0] phase = {period}'d{1 << (period - 1)};")
    else:
        rtl.append(f"reg [{(period - 1).bit_length() - 1}:0] phase = {period - 1};")
    rtl.extend([*wires, "always @(posedge clk) begin", "x <= data;"])
    if onehot:
        rtl.append(f"phase <= {{phase[{period - 2}:0],phase[{period - 1}]}};")
        for dst, masks, bits in [
            ("q", bank, width),
            ("y", decode[-1:] + decode[:-1], m),
        ]:
            selected = [
                f"(phase[{h}] ? {bus(group, bits)} : {bits}'b0)"
                for h, group in enumerate(masks)
            ]
            rtl.append(dst + " <= " + " | ".join(selected) + ";")
    else:
        rtl.extend([f"phase <= (phase=={period - 1}) ? 0 : phase+1;", "case (phase)"])
        for h in range(period):
            rtl.extend(
                [
                    f"{h}: begin",
                    f"q <= {bus(bank[h], width)};",
                    f"y <= {bus(decode[h - 1], m)};",
                    "end",
                ]
            )
        rtl.extend(["default: begin q <= 0; y <= 0; end", "endcase"])
    rtl.extend(["end", "endmodule"])
    return "\n".join(rtl), width, inp, out


def netlist(verilog):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "unit.v").write_text(verilog)
        cmds = "read_verilog unit.v; hierarchy -top top; proc; opt_clean; pmuxtree; opt_clean; check -assert; write_json core.json"
        run(["yowasp-yosys", "-q", "-p", cmds], work)
        return json.loads((work / "core.json").read_text())["modules"]["top"]


def evaluate(task):
    row, style, smoke, seed, variant = task
    onehot = variant == "onehot"
    narrow = variant == "narrow"
    key = row["key"]
    p = Program(*read(CACHE / (key + ".json")))
    s = np.array(json.loads(row["times"]))
    p.feasible(s)
    tr = p.trace(s)
    period = int(row["interval"])
    factored = seed is not None
    verilog, width, inp, out = emit(tr, period, style, factor=factored, onehot=onehot)
    if style == "path":
        assert width == int(row["selected"])
    digest = hashlib.sha256(verilog.encode()).hexdigest()
    if factored:
        digest = str(seed) + "_" + digest
    if narrow:
        digest = "narrow_" + digest
    cache = (
        RESULTS
        / "folded"
        / (key + "_" + style + "_" + str(period) + "_" + digest + ".json")
    )
    if not smoke and cache.is_file():
        return json.loads(cache.read_text())
    mod = netlist(verilog)
    count = verify(mod, tr, period, inp, out, onehot=onehot)
    seeds = [seed] if factored else ([17] if smoke else [17, 29, 41])
    records = map_verilog(
        (key, "reuse", style, seeds, False, False),
        tr,
        verilog,
        width,
        100,
        narrow=narrow,
    )
    for result in records:
        result.update(
            period=period,
            depth=p.depth,
            checked=count,
            input_width=max(inp) + 1,
            output_width=max(out) + 1,
        )
    print(
        key,
        period,
        style,
        width,
        records[0]["ff"],
        records[0]["logic"],
        round(min(r["mhz"] for r in records)),
        flush=True,
    )
    if not smoke:
        cache.parent.mkdir(exist_ok=True)
        cache.with_suffix(".tmp").write_text(json.dumps(records))
        cache.with_suffix(".tmp").replace(cache)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--variant",
        choices=["narrow", "onehot", "confirm"],
        help="Remapping or held-out routing seeds for the two serial path designs below 100 MHz.",
    )
    args = parser.parse_args()
    tasks = []
    with (RESULTS / "phase_bounds.csv").open() as f:
        for row in csv.DictReader(f):
            if (
                row["family"] != "patterns"
                or int(row["interval"]) == 1
                or int(row["interval"]) not in {2, int(row["depth"])}
            ):
                continue
            if (
                args.smoke
                and not args.variant
                and row["key"]
                not in ("qft_n4_push", "adder_n10_push", "qaoa_n3_remove")
            ):
                continue
            seeds = [None]
            if row["interval"] == row["depth"]:
                assert int(row["selected"]) >= int(row["lower"])
                # Retry both circuits of the two congested serial pairs using
                # identical XOR-pair sharing, with separate jobs for each seed.
                if row["key"] in ("vqe_uccsd_n6_push", "dnn_n16_push"):
                    seeds = [53, 67, 83] if args.variant == "confirm" else [17, 29, 41]
            if args.variant and seeds == [None]:
                continue
            variant = args.variant
            if variant == "confirm":
                variant = "onehot" if row["key"] == "dnn_n16_push" else "narrow"
            for seed in seeds[:1] if args.smoke else seeds:
                for style in ["path"] if args.variant else ["shared", "path"]:
                    tasks.append((row, style, args.smoke, seed, variant))
    tasks.sort(key=lambda task: (task[3] is None, task[1] != "shared"))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = [r for rows in pool.map(evaluate, tasks) for r in rows]
    if not args.smoke:
        dest = "folded_" + (args.variant or "device") + ".csv"
        with (RESULTS / dest).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
