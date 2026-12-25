"""Select a light independent subset of outstanding parities at each stage."""

from linear import positions


def reduce_row(row, echelon):
    """Return the residual and the combination of stored requests removed."""
    selected = 0
    while row:
        pivot = row.bit_length() - 1
        if pivot not in echelon:
            break
        mask, combination = echelon[pivot]
        row ^= mask
        selected ^= combination
    return row, selected


def coordinates(row, echelon):
    residual, selected = reduce_row(row, echelon)
    assert not residual
    return selected


def stage_bases(trace):
    previous = {}
    arrived = 0
    for stage, prefix in enumerate(trace.prefix):
        requests = {trace.rows[j] & prefix for j in positions(trace.suffix[stage])}

        # Given the previous basis, price a row by the number of inputs to
        # its update. Greedy independence minimizes that sum over row bases.
        def update_size(row):
            selected = coordinates(row & arrived, previous)
            return selected.bit_count() + (row & ~arrived).bit_count(), row

        echelon = {}
        rows = []
        for row in sorted(requests, key=update_size):
            residual, selected = reduce_row(row, echelon)
            if not residual:
                continue
            pivot = residual.bit_length() - 1
            echelon[pivot] = (residual, selected | (1 << len(rows)))
            rows.append(row)
        yield tuple(rows)
        previous, arrived = echelon, prefix


def decoder(rows):
    echelon = {}
    for k, row in enumerate(rows):
        residual, selected = reduce_row(row, echelon)
        assert residual
        echelon[residual.bit_length() - 1] = (residual, selected | (1 << k))
    return echelon


def emit_bases(trace, bases):
    previous = {}
    arrived = 0
    for stage, rows in enumerate(bases):
        for k, row in enumerate(rows):
            selected = coordinates(row & arrived, previous)
            terms = [f"q{stage - 1}_{i}" for i in positions(selected)]
            terms.extend(f"x[{i}]" for i in positions(row & ~arrived))
            yield f"q{stage}_{k}", terms
        previous = decoder(rows)
        arrived = trace.prefix[stage]
        for j, end in enumerate(trace.outputs):
            if end == stage:
                selected = coordinates(trace.rows[j], previous)
                yield f"y[{j}]", [f"q{stage}_{i}" for i in positions(selected)]
