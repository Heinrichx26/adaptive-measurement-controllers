"""Rebalance high fan-in operations while pricing extra XOR gates."""

from collections import Counter

from factor import backward, forward, sweep
from linear import leading, positions


def loads(t, factors):
    read = Counter()
    write = Counter()
    for k, (u, v) in enumerate(factors):
        read.update(positions(v))
        first = t.inputs[leading(u)]
        for i in positions(u):
            write[k, t.inputs[i]] += 1
        for stage in range(first + 1, t.outputs[v.bit_length() - 1] + 1):
            write[k, stage] += 1
    return read, write


def balance(t, factors):
    result = [list(pair) for pair in factors]
    read, write = loads(t, result)
    starts = [t.inputs[leading(u)] for u, _ in result]
    ends = [t.outputs[v.bit_length() - 1] for _, v in result]
    for _ in range(8):
        improved = False
        for i, (u, v) in enumerate(result):
            for j, (x, y) in enumerate(result):
                if i == j or not starts[i] <= starts[j] <= ends[i] <= ends[j]:
                    continue
                change_x = x & t.prefix[ends[i]]
                change_y = v & t.suffix[starts[j]]
                alt = u ^ change_x
                out = y ^ change_y
                extra = (
                    alt.bit_count() + out.bit_count() - u.bit_count() - y.bit_count()
                )
                impact = Counter()
                for k in positions(change_x):
                    impact[i, t.inputs[k]] += 1 if alt >> k & 1 else -1
                power = sum(
                    (write[k] + a) ** 4 - write[k] ** 4 for k, a in impact.items()
                )
                for k in positions(change_y):
                    shift = 1 if out >> k & 1 else -1
                    power += (read[k] + shift) ** 4 - read[k] ** 4
                if power + 50 * extra < 0:
                    improved = True
                    write.update(impact)
                    for k in positions(change_y):
                        read[k] += 1 if out >> k & 1 else -1
                    result[i][0] = u = alt
                    result[j][1] = out
        if not improved:
            break
    assert loads(t, result) == (read, write)
    return result


def compile_balanced(t):
    def score(pairs):
        r, w = loads(t, pairs)
        return sum(k**4 + 50 * k for k in list(r.values()) + list(w.values()))

    candidates = [backward(t.inputs, t.outputs, t.rows), forward(t)]
    return min((balance(t, sweep(t, p)) for p in candidates), key=score)
