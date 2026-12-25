"""Map two single-clock implementations of the photonic controller programs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import tempfile
from types import SimpleNamespace

from benchmarks import ROOT
from check_folded import simulate
from folded import netlist
from linear import positions
from photonic import programs, propagate
from route import map_verilog


def selectors(words, n):
    # Prove each nonzero setting equals a component of the same lane's current frame.
    streams = ([1 << (1 + t * n + i) for i in range(n)] for t in range(len(words)))
    choices = []
    for s, b in propagate(words, streams, 1):
        choices.append(
            [[0, b[2 * i], b[2 * i + 1]].index(sign) for i, sign in enumerate(s)]
        )
    return choices


def assign(dst, sequence):
    cases = defaultdict(list)
    for t, value in enumerate(sequence):
        cases[value].append(str(t))
    default = max(cases, key=lambda expr: len(cases[expr]))
    del cases[default]
    if not cases:
        return [f"{dst} <= {default};"]
    lines = ["case (phase)"]
    for expr, phases in cases.items():
        lines.append(f"{','.join(phases)}: {dst} <= {expr};")
    return lines + [f"default: {dst} <= {default};", "endcase"]


def frame_update(i, k, n, word, prev):
    terms = []
    if prev is not None:
        terms.append(f"b[{2 * i + k}]")
        c = prev >> 11
        if c & 16:
            if c & (4 << k):
                terms.append("1'b1")
        elif c & 2 and k == (0 if c & 4 else 1):
            other = i - 1 if c & 8 else i + 1
            assert 0 <= other < n
            terms.append(f"b[{2 * other + k}]")
    for j in positions((word >> (3 * k)) & 7):
        if 0 <= i + 1 - j < n:
            terms.append(f"x[{i + 1 - j}]")
    return " ^ ".join(terms) or "1'b0"


def masked_update(dst, sequence, lookahead=None):
    # Transpose the instruction stream: each data tap uses one periodic enable.
    planes = defaultdict(int)
    for t, expr in enumerate(sequence):
        for wire in expr.split(" ^ "):
            if wire != "1'b0":
                planes[wire] |= 1 << t
    terms = []
    for wire, mask in planes.items():
        if mask == (1 << len(sequence)) - 1:
            terms.append(wire)
        else:
            if lookahead is None:
                gate = f"enabled({len(sequence)}'h{mask:x},phase)"
            else:
                gate = lookahead.setdefault(mask, "control" + str(len(lookahead)))
            terms.append(f"({wire} & {gate})")
    expr = " ^ ".join(terms) or "1'b0"
    return [f"{dst} <= {expr};"]


def emit(words, style, planes=False, feedback=False, advance=False):
    if advance:
        controls = {}

        def choose(dst, seq):
            return masked_update(dst, seq, controls)
    else:
        choose = masked_update if planes else assign
    n = len(words[0]) // 4
    d = len(words)
    codes = selectors(words, n)
    lines = [
        f"module top(input clk, input [{n - 1}:0] data, output reg [{3 * n - 1}:0] y);",
        f"reg [{(d - 1).bit_length() - 1}:0] phase = {d - 1};",
        f"reg [{n - 1}:0] x;",
        f"reg [{2 * n - 1}:0] b;",
    ]
    if planes:
        lines.extend(
            [
                "function enabled;",
                f"input [{d - 1}:0] mask;",
                f"input [{(d - 1).bit_length() - 1}:0] idx;",
                "begin enabled=mask[idx]; end",
                "endfunction",
            ]
        )
    if style == "history":
        lines.extend(
            [
                f"reg [{n - 1}:0] recent, previous, oldest;",
                f"reg [{2 * n - 1}:0] saved;",
            ]
        )
    if feedback:
        lines.extend(
            [
                f"reg [{2 * n - 1}:0] next_frame;",
                f"reg [{2 * n - 1}:0] next_saved;",
                f"reg [{n - 1}:0] setting;",
            ]
        )
    lines.extend(
        [
            "always @(posedge clk) begin",
            f"phase <= (phase=={d - 1}) ? 0 : phase+1;",
            "x <= data;",
        ]
    )
    if feedback:
        lines.extend(["b <= next_frame;", "y <= {setting,next_frame};"])
        if style == "history":
            lines.append("saved <= next_saved;")
    else:
        lines.append(f"y[{2 * n - 1}:0] <= b;")
    if style == "history":
        lines.extend(
            [
                "recent <= x;",
                "previous <= (phase==0) ? 0 : recent;",
                "oldest <= (phase==0) ? 0 : previous;",
            ]
        )
    if feedback:
        lines.extend(["end", "always @* begin"])

    def update(which, seq):
        if feedback:
            return [
                q.replace(" <= ", " = ")
                for q in choose("next_" + which.replace("b[", "frame["), seq)
            ]
        return choose(which, seq)

    for i in range(n):
        lane = [(int(w, 16) >> (16 * i)) & 65535 for w in words]
        prev = [None] + lane[:-1]
        frame_terms = []
        for k in (0, 1):
            updates = [frame_update(i, k, n, w, a) for w, a in zip(lane, prev)]
            frame_terms.append(updates)
            lines.extend(update(f"b[{2 * i + k}]", updates))
            if style == "history":
                copies = [
                    "1'b0"
                    if a is None
                    else f"b[{2 * i + k}]"
                    if a & 2048
                    else f"saved[{2 * i + k}]"
                    for a in prev
                ]
                lines.extend(update(f"saved[{2 * i + k}]", copies))
        if style == "history":
            taps = [f"{name}[{i}]" for name in ("oldest", "previous", "recent")] + [
                f"saved[{2 * i}]",
                f"saved[{2 * i + 1}]",
            ]
            if feedback:
                taps = [
                    f"previous[{i}]",
                    f"recent[{i}]",
                    f"x[{i}]",
                    f"next_saved[{2 * i}]",
                    f"next_saved[{2 * i + 1}]",
                ]
            signs = [
                " ^ ".join(taps[k] for k in positions((w >> 6) & 31)) or "1'b0"
                for w in lane
            ]
        else:
            if style == "expanded":
                assert feedback
                signs = [
                    frame_terms[c[i] - 1][t] if c[i] else "1'b0"
                    for t, c in enumerate(codes)
                ]
                lines.extend(
                    q.replace(" <= ", " = ") for q in choose(f"setting[{i}]", signs)
                )
                continue
            source = ["1'b0", f"b[{2 * i}]", f"b[{2 * i + 1}]"]
            if feedback:
                source = ["1'b0", f"next_frame[{2 * i}]", f"next_frame[{2 * i + 1}]"]
            signs = [source[s[i]] for s in codes]
        if feedback:
            lines.extend(
                q.replace(" <= ", " = ") for q in choose(f"setting[{i}]", signs)
            )
        else:
            lines.extend(choose(f"y[{2 * n + i}]", signs[-1:] + signs[:-1]))
    if advance:
        prefetch = []
        for mask, name in controls.items():
            # Advance the period by one to align the control bit with the input launch.
            shifted = (mask >> 1) | ((mask & 1) << (d - 1))
            prefetch.extend(
                [
                    f"reg {name} = {mask >> (d - 1)};",
                    f"always @(posedge clk) {name} <= enabled({d}'h{shifted:x},phase);",
                ]
            )
        at = lines.index("always @(posedge clk) begin")
        lines[at:at] = prefetch
    return "\n".join(lines + ["end", "endmodule"])


def verify(module, words, n, feedback=False):
    d = len(words)

    def stimulus(t, width):
        assert width == n
        return [1 << (1 + n * t + i) for i in range(n)]

    model = propagate(words, (stimulus(t, n) for t in range(d)), 1)
    latency = 1 if feedback else 2
    for t, (signals, phase) in enumerate(simulate(module, d + latency, stimulus)):
        assert phase == t % d
        if t >= latency:
            signs, frame = next(model)
            assert signals == frame + signs, t


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--planes", action="store_true")
    parser.add_argument("--feedback", action="store_true")
    parser.add_argument("--advance", action="store_true")
    args = parser.parse_args()
    if args.advance:
        args.feedback = True
    seeds = [17] if args.smoke else [17, 29, 41]
    records = []
    with tempfile.TemporaryDirectory() as folder:
        for name, words in programs(Path(folder), args.smoke):
            n = len(words[0]) // 4
            info = SimpleNamespace(inputs=range(n), outputs=range(3 * n))
            styles = (
                ["history", "frame", "expanded"]
                if args.feedback
                else ["history", "frame"]
            )
            for style in styles:
                rtl = emit(
                    words,
                    style,
                    args.planes or args.feedback,
                    args.feedback,
                    args.advance,
                )
                verify(netlist(rtl), words, n, args.feedback)
                bits = (7 if style == "history" else 2) * n
                runs = map_verilog(
                    (name, "serial", style, seeds, False, False), info, rtl, bits, 100
                )
                for row in runs:
                    row["rounds"] = len(words)
                    row["checked"] = 3 * n * len(words)
                print(
                    name,
                    style,
                    runs[0]["ff"],
                    runs[0]["logic"],
                    [round(r["mhz"], 1) for r in runs],
                    flush=True,
                )
                records.extend(runs)
    if not args.smoke:
        target = "frame_planes.csv" if args.planes else "frame_device.csv"
        if args.feedback:
            target = "frame_advance.csv" if args.advance else "frame_feedback.csv"
        with (ROOT / "results" / target).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
