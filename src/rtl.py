"""Emit fully spatial controllers. One common register shell per port."""

from balance import compile_balanced
from factor import backward, compile_trace
from linear import leading, positions, verify
from references import pending, raw


def assignments(t, style):
    if style == "shared":
        previous = {}
        for s, mask in enumerate(t.prefix):
            active = sorted(
                {row & mask for row, end in zip(t.rows, t.outputs) if end >= s} - {0}
            )
            current = {}
            old = t.prefix[s - 1] if s else 0
            for k, row in enumerate(active):
                prev = [previous[row & old]] if row & old else []
                terms = prev + [f"x[{j}]" for j in positions(row & ~old)]
                key = f"q{s}_{k}"
                current[row] = key
                yield key, terms
            for j, end in enumerate(t.outputs):
                if s == end:
                    yield f"y[{j}]", [current[t.rows[j]]]
            previous = current
        return
    factors = {
        "raw": raw,
        "partial": pending,
        "balanced": compile_balanced,
        "sparse": compile_trace,
        "back": lambda tr: backward(tr.inputs, tr.outputs, tr.rows),
    }[style](t)
    verify(t, factors)
    ports = [[] for _ in t.rows]
    for i, (u, v) in enumerate(factors):
        start = t.inputs[leading(u)]
        end = t.outputs[v.bit_length() - 1]
        for s in range(start, end + 1):
            onset = t.prefix[s - 1] if s else 0
            terms = [f"q{s - 1}_{i}"] if s > start else []
            terms.extend(f"x[{k}]" for k in positions(u & t.prefix[s] & ~onset))
            yield f"q{s}_{i}", terms
        for j in positions(v):
            ports[j].append(f"q{t.outputs[j]}_{i}")
    for j, terms in enumerate(ports):
        yield f"y[{j}]", terms


def emit(t, style):
    n = len(t.inputs)
    m = len(t.rows)
    rtl = [
        f"module top(input clk, input [{n - 1}:0] data, output reg [{m - 1}:0] y);",
        f"reg [{n - 1}:0] x;",
        "always @(posedge clk) x <= data;",
    ]
    masks = {}
    count = 0
    for name, terms in assignments(t, style):
        if name.startswith("q"):
            rtl.append(f"reg {name};")
            count += 1
        rtl.append("always @(posedge clk) " + name + " <= " + " ^ ".join(terms) + ";")
        # Independent symbolic propagation through the emitted register list.
        value = 0
        for wire in terms:
            if wire.startswith("x"):
                value ^= 1 << int(wire[2:-1])
            else:
                value ^= masks[wire]
        masks[name] = value
    assert [masks[f"y[{j}]"] for j in range(m)] == t.rows
    return "\n".join(rtl + ["endmodule", ""]), count
