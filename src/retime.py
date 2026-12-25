"""Optimize measurement rounds by separating a submodular epigraph."""

import highspy
import numpy as np

from linear import Trace, positions, transpose


class Program:
    def __init__(self, info, trace, *, windows=None):
        index = {vertex: j for j, (_, vertex) in enumerate(info["inputs"])}
        n = len(index)
        self.n = n
        self.depth = trace.rounds
        self.columns = transpose(trace.rows, n)
        self.rows = trace.rows
        self.targets = [
            index[node] if tag in ("s", "t") else n for node, tag in info["ports"]
        ]
        self.consumed = [[] for _ in range(n)]
        self.pred = [set() for _ in range(n)]
        for j, v in enumerate(self.targets):
            if v == n:
                continue
            self.consumed[v].append(1 << j)
            self.pred[v].update(positions(trace.rows[j]))
        self.early = np.zeros(n, dtype=int)
        self.late = np.full(n, self.depth - 1, dtype=int)
        if windows is not None:
            release, deadline = windows
            self.early = np.maximum(self.early, release)
            self.late = np.minimum(self.late, deadline)
        for v in range(n):
            for u in self.pred[v]:
                assert u < v
                self.early[v] = max(self.early[v], self.early[u] + 1)
        assert self.early.tolist() == trace.inputs
        for v in reversed(range(n)):
            for u in self.pred[v]:
                self.late[u] = min(self.late[u], self.late[v] - 1)
        assert np.all(self.early <= self.late)
        self.edges = sorted(
            (u, v)
            for v in range(n)
            for u in self.pred[v]
            if self.late[u] >= self.early[v]
        )

        self.sources = {
            u: [] for u in range(n) if not self.pred[u] and self.late[u] > self.early[u]
        }
        for u, v in self.edges:
            if u in self.sources:
                self.sources[u].append(v)

    def postpone(self, x, latest):
        times = x.copy()
        active = {}
        for u, neighbors in self.sources.items():
            times[u] = latest[u]
            for v in neighbors:
                if x[v] - 1 <= times[u]:
                    times[u] = x[v] - 1
                    active[u] = v
        return times, active

    def trace(self, times):
        order = np.argsort(times, kind="stable")
        ids = [0] * self.n
        for k, i in enumerate(order.tolist()):
            ids[i] = k
        deadlines = [*map(int, times), self.depth]
        outputs = sorted((deadlines[v] - 1, j) for j, v in enumerate(self.targets))
        rows = []
        for _, j in outputs:
            rows.append(sum(1 << ids[i] for i in positions(self.rows[j])))
        return Trace([int(times[k]) for k in order], [t for t, _ in outputs], rows)

    @staticmethod
    def increments(times, columns, consumed, reverse):
        basis = {}

        def insert(x):
            while x:
                k = x.bit_length()
                if k not in basis:
                    basis[k] = x
                    return 1
                x ^= basis[k]
            return 0

        weights = np.zeros(len(times), dtype=int)
        order = np.argsort(-times if reverse else times, kind="stable")
        if reverse:
            order = order[::-1]
        for i in order.tolist():
            change = insert(columns[i])
            for unit in consumed[i]:
                change += insert(unit) - 1
            weights[i] = change
        return weights

    def gradient(self, times, reverse=False):
        return self.increments(times, self.columns, self.consumed, reverse)

    def support(self, times, reverse):
        return self.gradient(times, reverse), 0

    def cost(self, times):
        weights, offset = self.support(times, False)
        return int(weights @ (self.depth - times)) + offset

    def model(self, lower=None, upper=None):
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        lower = self.early if lower is None else lower
        upper = self.late if upper is None else upper
        h.addVars(self.n, lower.astype(float), upper.astype(float))
        size = len(self.edges)
        if size:
            h.addRows(
                size,
                np.full(size, -np.inf),
                -np.ones(size),
                2 * size,
                np.arange(0, 2 * size, 2, dtype=np.int32),
                np.asarray(self.edges, np.int32).ravel(),
                np.tile([1.0, -1.0], size),
            )
        return h

    def feasible(self, s):
        assert np.all((self.early <= s) & (s <= self.late))
        assert all(s[u] < s[v] for v in range(self.n) for u in self.pred[v])

    def certify(self, duals, cuts, lower, upper):
        # Nonnegative rational multipliers give a lower bound independently
        # of reduced costs and solver tolerances. Use Python integers only.
        den = 10**8
        w = [max(0, round(-a * den)) for a in duals]
        total = sum(w[len(self.edges) :])
        if not total:
            return 0
        bonus = 0
        coeff = [0] * self.n
        for weight, (cut, offset) in zip(w[len(self.edges) :], cuts, strict=True):
            if weight:
                bonus += offset * weight
                for i in np.flatnonzero(cut).tolist():
                    coeff[i] -= weight * int(cut[i])
        constant = bonus - self.depth * sum(coeff)
        for weight, (u, v) in zip(w, self.edges):
            coeff[u] += weight
            coeff[v] -= weight
            constant += weight
        value = constant + sum(
            a * int(b if a > 0 else c) for a, b, c in zip(coeff, lower, upper)
        )
        return -(-value // total)

    def optimize(self, round_limit=400, hold=None, box=None):
        n = self.n
        lower = self.early
        latest = self.late if hold is None else np.minimum(self.late, lower + hold)
        if box is not None:
            lower, latest = box
        h = self.model(lower, latest)
        h.addCol(1.0, -np.inf, np.inf, 0, [], [])
        cuts = []
        best = latest.copy()
        upper = self.cost(best)
        bound = 0

        def separate(times, flip, project=True):
            lifted, active_sources = self.postpone(times, latest)
            weights, offset = self.support(lifted, flip)
            for u in self.sources if project else []:
                a = int(weights[u])
                assert a >= 0
                weights[u] = 0
                if u in active_sources:
                    weights[active_sources[u]] += a
                    offset += a
                else:
                    offset += a * (self.depth - int(latest[u]))
            active = np.flatnonzero(weights)
            h.addRow(
                -np.inf,
                float(-self.depth * weights.sum() - offset),
                len(active) + 1,
                np.r_[active, n].astype(np.int32),
                np.r_[-weights[active], -1.0],
            )
            cuts.append((weights, offset))

        separate(latest, True)
        separate(lower, False)
        for step in range(round_limit):
            h.run()
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                raise RuntimeError(h.getModelStatus())
            sol = h.getSolution()
            x = np.array(sol.col_value[:-1])
            z = sol.col_value[-1]
            if z > upper - 1 or step + 1 == round_limit:
                bound = self.certify(sol.row_dual, cuts, lower, latest)
                if bound >= upper:
                    break
            for rounded in (np.floor(x + 1e-7), np.ceil(x - 1e-7)):
                times, _ = self.postpone(rounded.astype(int), latest)
                value = self.cost(times)
                if value < upper:
                    best, upper = times, value
            if z > upper - 1:
                bound = self.certify(sol.row_dual, cuts, lower, latest)
                if bound >= upper:
                    break
            separate(x, step % 2)
            separate(x, not step % 2, False)
        assert upper >= bound and np.all(best <= latest)
        self.feasible(best)
        return best, upper, bound, step + 1

    def polish(self, x, limit=350):
        # A common-threshold rounding inside a unit box plus convexity
        # promotes a pair of one-sided local proofs to a global certificate.
        steps = 0
        while True:
            direction_ok = []
            for lo, hi in [
                (np.maximum(x - 1, self.early), x),
                (x, np.minimum(x + 1, self.late)),
            ]:
                y, c, b, k = self.optimize(limit, box=(lo, hi))
                steps += k
                if c < self.cost(x):
                    x = y
                    break
                direction_ok.append(self.cost(x) == b)
            else:
                return x, all(direction_ok), steps
