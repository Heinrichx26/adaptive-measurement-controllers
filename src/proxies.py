"""Exact difference-constraint schedules for two controller architectures."""

import highspy
import numpy as np

from linear import positions


def schedule(p, strategy):
    # One auxiliary vertex per live signal (raw) or port (partial).
    # Its time is the last use plus one, or the first update, respectively.
    h = p.model()
    n = p.n
    coeff = np.zeros(n)
    groups = []
    if strategy == "raw":
        for i, col in enumerate(p.columns):
            if not col:
                continue
            coeff[i] -= 1
            users = set(p.targets[j] for j in positions(col))
            if n not in users:
                groups.append(sorted(users))
        sign = 1
    elif strategy == "partial":
        for v, row in zip(p.targets, p.rows):
            if v < n:
                coeff[v] += 1
            groups.append(list(positions(row)))
        sign = -1
    else:
        raise ValueError(strategy)
    h.changeColsCost(n, np.arange(n, dtype=np.int32), coeff)
    h.addVars(len(groups), np.zeros(len(groups)), np.full(len(groups), p.depth))
    h.changeColsCost(
        len(groups),
        np.arange(n, n + len(groups), dtype=np.int32),
        np.full(len(groups), sign),
    )
    edges = [(i, j + n) for j, group in enumerate(groups) for i in group]
    size = len(edges)
    if size:
        h.addRows(
            size,
            np.full(size, -np.inf),
            np.zeros(size),
            size * 2,
            np.arange(0, size * 2, 2, dtype=np.int32),
            np.asarray(edges, dtype=np.int32).ravel(),
            np.tile([sign, -sign], size),
        )
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    x = np.array(h.getSolution().col_value[:n])
    times = np.rint(x).astype(int)
    assert np.max(np.abs(x - times)) < 1e-6
    p.feasible(times)
    return times
