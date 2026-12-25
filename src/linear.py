"""Binary causal control traces and independent algebraic checks."""

import json
from dataclasses import dataclass
from itertools import accumulate


def positions(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def leading(mask):
    return (mask & -mask).bit_length() - 1


def reverse(mask, n):
    return int(format(mask, "0" + str(n) + "b")[::-1], 2)


def transpose(rows, width):
    cols = [0] * width
    for j, row in enumerate(rows):
        for k in positions(row):
            cols[k] |= 1 << j
    return cols


def prefix(times, rounds):
    counts = [0] * rounds
    for t in times:
        counts[t] += 1
    return [(1 << k) - 1 for k in accumulate(counts)]


@dataclass
class Trace:
    inputs: list
    outputs: list
    rows: list

    def __post_init__(self):
        self.rounds = max(self.inputs + self.outputs, default=0) + 1
        assert (
            sorted(self.inputs) == self.inputs and sorted(self.outputs) == self.outputs
        )
        self.prefix = prefix(self.inputs, self.rounds)
        self.suffix = prefix(self.outputs, self.rounds)
        self.suffix = [
            ((1 << len(self.outputs)) - 1) ^ v for v in [0] + self.suffix[:-1]
        ]
        assert all(
            row and row <= self.prefix[t]
            for row, t in zip(self.rows, self.outputs, strict=True)
        )

    def dual(self):
        cols = transpose(self.rows, len(self.inputs))
        # Unused inputs remain timed zero rows in the reversed map. Drop them
        # only in the factorization, retaining index positions throughout.
        return (
            [self.rounds - 1 - t for t in reversed(self.outputs)],
            [self.rounds - 1 - t for t in reversed(self.inputs)],
            [reverse(c, len(self.outputs)) for c in reversed(cols)],
        )


def read(path):
    info = json.loads(path.read_text(encoding="utf8"))
    tr = Trace(
        [t for t, _ in info["inputs"]],
        [t for t, _ in info["outputs"]],
        [sum(1 << k for k in deps) for _, deps in info["outputs"]],
    )
    return info, tr


def ranks(trace):
    # Independent elimination at each interface, with the opposite pivot rule.
    result = []
    for t, mask in enumerate(trace.prefix):
        pivots = {}
        for j in positions(trace.suffix[t]):
            row = trace.rows[j] & mask
            while row:
                k = row.bit_length()
                if k not in pivots:
                    pivots[k] = row
                    break
                row ^= pivots[k]
        result.append(len(pivots))
    return result


def verify(trace, factors, optimum=None):
    rows = [0] * len(trace.rows)
    counts = [0] * (trace.rounds + 1)
    for u, v in factors:
        assert u and v
        start = trace.inputs[leading(u)]
        end = trace.outputs[v.bit_length() - 1]
        assert (
            start <= end and u <= trace.prefix[end] and not (v & ~trace.suffix[start])
        )
        counts[start] += 1
        counts[end + 1] -= 1
        for j in positions(v):
            rows[j] ^= u & trace.prefix[trace.outputs[j]]
    assert rows == trace.rows, "Causal transfer matrix mismatch"
    width = list(accumulate(counts))[:-1]
    if optimum is not None:
        assert optimum == width
    return width


def metrics(trace, factors, optimum=None):
    widths = verify(trace, factors, optimum)
    cost = sum(u.bit_count() + v.bit_count() - 1 for u, v in factors) - len(
        trace.outputs
    )
    read = [0] * len(trace.rows)
    update = 0
    for u, v in factors:
        for j in positions(v):
            read[j] += 1
        previous = -1
        terms = 0
        for k in positions(u):
            t = trace.inputs[k]
            if t != previous:
                terms = int(previous >= 0)
                previous = t
            terms += 1
            update = max(update, terms)
    return dict(
        peak=max(widths),
        bits=sum(widths),
        gates=cost,
        write=update,
        read=max(read, default=0),
        states=len(factors),
    )
