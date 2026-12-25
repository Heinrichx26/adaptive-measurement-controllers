"""Minimize XOR count along a sequence of minimum-width register banks."""

from balance import balance
from factor import backward, forward, sweep
from linear import verify
from stage_basis import coordinates, decoder, stage_bases


def candidates(trace):
    layers = [[rows] for rows in stage_bases(trace)]
    sizes = [len(options[0]) for options in layers]
    for initial in (backward(trace.inputs, trace.outputs, trace.rows), forward(trace)):
        sparse = sweep(trace, initial)
        for pairs in (initial, sparse, balance(trace, sparse)):
            verify(trace, pairs, sizes)
            for stage, options in enumerate(layers):
                prefix = trace.prefix[stage]
                suffix = trace.suffix[stage]
                rows = tuple(h & prefix for h, q in pairs if h & prefix and q & suffix)
                assert len(rows) == sizes[stage]
                options.append(rows)
    return layers


def minimum_path(trace, layers=None):
    if layers is None:
        layers = candidates(trace)
    layers = [list(dict.fromkeys(options)) for options in layers]
    reads = [[] for _ in layers]
    for end, row in zip(trace.outputs, trace.rows, strict=True):
        reads[end].append(row)

    # Each stored bit and each output consumes one XOR fewer than its fan-in.
    previous = [({}, 0)]
    backpointers = []
    arrived = 0
    for stage, options in enumerate(layers):
        current, links = [], []
        for rows in options:
            dec = decoder(rows)
            cost = sum(coordinates(row, dec).bit_count() - 1 for row in reads[stage])
            cost += sum((row & ~arrived).bit_count() - 1 for row in rows)
            old = [row & arrived for row in rows if row & arrived]
            marginal, parent = min(
                (total + sum(coordinates(row, basis).bit_count() for row in old), i)
                for i, (basis, total) in enumerate(previous)
            )
            current.append((dec, cost + marginal))
            links.append(parent)
        previous, arrived = current, trace.prefix[stage]
        backpointers.append(links)
    total, index = min((cost, i) for i, (_, cost) in enumerate(previous))
    path = []
    for options, parents in zip(reversed(layers), reversed(backpointers), strict=True):
        path.append(options[index])
        index = parents[index]
    return list(reversed(path)), total
