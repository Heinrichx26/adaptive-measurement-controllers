"""Emit fully spatial controllers. One common register shell per port."""

from balance import compile_balanced
from basis_path import minimum_path
from factor import backward, compile_trace
from linear import leading, positions, verify
from references import pending, raw
from stage_basis import emit_bases, stage_bases


def assignments(t, style):
    if style == "stage":
        yield from emit_bases(t, stage_bases(t))
        return
    if style == "path":
        bases, expected = minimum_path(t)
        operations = 0
        for name, terms in emit_bases(t, bases):
            operations += len(terms) - 1
            yield name, terms
        assert operations == expected
        return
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
        "plain": lambda tr: compile_trace(tr, simplify=False),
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


def xor_tree(terms):
    """Bound expression depth for large fan-ins during technology mapping."""
    if len(terms) == 1:
        return terms[0]
    k = len(terms) // 2
    return f"({xor_tree(terms[:k])} ^ {xor_tree(terms[k:])})"


def feedthrough_assignments(trace, style):
    from feedthrough import history

    past, ports, current = history(trace)
    decoded = [[] for _ in trace.rows]
    for name, terms in assignments(past, style):
        if name.startswith("q"):
            yield name, terms
        else:
            decoded[ports[int(name[2:-1])]] = terms
    for j, mask in enumerate(current):
        yield f"y[{j}]", decoded[j] + [f"x[{i}]" for i in positions(mask)]


def tapped_assignments(trace, style):
    """Read accumulator updates before clocking them. Drop the last register."""
    entries = list(assignments(trace, style))
    carried = {
        term
        for name, terms in entries
        if name.startswith("q")
        for term in terms
        if term.startswith("q")
    }
    for name, terms in entries:
        if name.startswith("q"):
            yield "next_" + name, terms
            if name in carried:
                yield name, ["next_" + name]
        else:
            yield name, ["next_" + term for term in terms]


def emit(t, style, *, tree=False, direct=False):
    n = len(t.inputs)
    m = len(t.rows)
    rtl = [
        f"module top(input clk, input [{n - 1}:0] data, output reg [{m - 1}:0] y);",
        f"reg [{n - 1}:0] x;",
        "always @(posedge clk) x <= data;",
    ]
    masks = {}
    count = 0
    generator = feedthrough_assignments if direct else assignments
    if style == "tapped":
        assert direct
        generator, style = tapped_assignments, "sparse"
    for name, terms in generator(t, style):
        if name.startswith("q"):
            rtl.append(f"reg {name};")
            count += 1
        expr = xor_tree(terms) if tree else " ^ ".join(terms)
        if name.startswith("next_"):
            rtl.append(f"wire {name} = {expr};")
        else:
            rtl.append(f"always @(posedge clk) {name} <= {expr};")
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
