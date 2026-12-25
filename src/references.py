"""Direct domain evaluation, incremental accumulation and prefix sharing."""

from linear import transpose


def raw(tr):
    return [[1 << k, v] for k, v in enumerate(transpose(tr.rows, len(tr.inputs))) if v]


def pending(tr):
    return [[u, 1 << j] for j, u in enumerate(tr.rows)]


def prefixes(tr):
    widths = []
    gates = 0
    largest = 0
    for t, mask in enumerate(tr.prefix):
        partial = {row & mask for row, end in zip(tr.rows, tr.outputs) if end >= t}
        partial.discard(0)
        widths.append(len(partial))
        previous = tr.prefix[t - 1] if t else 0
        for u in partial:
            n = (u & ~previous).bit_count() + bool(u & previous)
            gates += n - 1
            largest = max(largest, n)
    return dict(peak=max(widths), bits=sum(widths), gates=gates, write=largest, read=1)
