"""Interval accumulators for a fixed, ordered measurement schedule."""

from linear import leading, prefix, reverse


def backward(inputs, outputs, rows):
    masks = prefix(inputs, max(inputs + outputs, default=0) + 1)
    factors = []
    pivots = {}
    for j in reversed(range(len(rows))):
        current = rows[j]
        while current:
            k = leading(current)
            if k not in pivots:
                pivots[k] = len(factors)
                factors.append([current, 1 << j])
                break
            i = pivots[k]
            current ^= factors[i][0] & masks[outputs[j]]
            factors[i][1] |= 1 << j
    return factors


def forward(tr):
    raw = backward(*tr.dual())
    return [[reverse(v, len(tr.inputs)), reverse(u, len(tr.outputs))] for u, v in raw]


def incidence(factors):
    return sum(u.bit_count() + v.bit_count() for u, v in factors)


def sweep(tr, factors, passes=8):
    factors = [list(x) for x in factors]
    starts = [tr.inputs[leading(u)] for u, _ in factors]
    ends = [tr.outputs[v.bit_length() - 1] for _, v in factors]
    orders = sorted(range(len(factors)), key=lambda j: starts[j])
    choices = []
    for i in orders:
        for j in orders:
            if starts[j] > ends[i]:
                break
            if i != j and starts[i] <= starts[j] and ends[i] <= ends[j]:
                choices.append((i, j))
    for step in range(passes):
        changed = False
        for i, j in choices if step % 2 == 0 else reversed(choices):
            a, b = factors[i]
            c, d = factors[j]
            alt = a ^ (c & tr.prefix[ends[i]])
            out = d ^ (b & tr.suffix[starts[j]])
            if alt.bit_count() + out.bit_count() < a.bit_count() + d.bit_count():
                factors[i][0] = alt
                factors[j][1] = out
                changed = True
        if not changed:
            break
    return factors


def compile_trace(tr, *, simplify=True):
    options = [backward(tr.inputs, tr.outputs, tr.rows), forward(tr)]
    if simplify:
        options = [sweep(tr, x) for x in options]
    return min(options, key=incidence)
