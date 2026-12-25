"""Propagate affine responses through clocked, phase-selected Yosys netlists."""

from graphlib import TopologicalSorter

from linear import positions


def integer(bits):
    assert all(x in (0, 1) for x in bits)
    return sum(b << i for i, b in enumerate(bits))


def constant(value, width):
    return [(value >> i) & 1 for i in range(width)]


def evaluate(op, c, wires):
    if op == "$mux":
        s = wires[c["S"][0]]
        assert s in (0, 1)
        return [wires[x] for x in c["AB"[s]]]
    if op == "$shiftx":
        index = integer([wires[k] for k in c["B"]])
        assert len(c["Y"]) == 1
        return [wires[c["A"][index]]]
    a = [wires[k] for k in c["A"]]
    b = [wires[k] for k in c.get("B", ())]
    if op == "$xor":
        return [x ^ y for x, y in zip(a, b, strict=True)]
    if op == "$and":
        assert len(a) == len(b) == 1
        if a[0] in (0, 1):
            return b if a[0] else [0]
        assert b[0] in (0, 1)
        return a if b[0] else [0]
    if op == "$or":
        # A one-hot selector has at most one nonzero operand per bit.
        assert all(
            x == 0 or y == 0 or x == y or (x <= 1 and y <= 1)
            for x, y in zip(a, b, strict=True)
        )
        return [x | y for x, y in zip(a, b, strict=True)]
    if op == "$reduce_or":
        return [int(integer(a) != 0)]
    if op == "$not":
        return [v ^ 1 for v in a]
    if op == "$eq":
        return [int(integer(a) == integer(b))]
    if op == "$logic_not":
        return [int(integer(a) == 0)]
    if op == "$add":
        return constant(integer(a) + integer(b), len(c["Y"]))
    raise ValueError(op)


def simulate(module, steps, stimulus):
    ports = module["ports"]
    phase = module["netnames"]["phase"]
    dff = {}
    cells = {}
    driver = {}
    for name, cell in module["cells"].items():
        c = cell["connections"]
        if cell["type"] == "$dff":
            assert (
                c["CLK"] == ports["clk"]["bits"]
                and int(cell["parameters"]["CLK_POLARITY"], 2) == 1
            )
            dff.update(zip(c["Q"], c["D"], strict=True))
        else:
            cells[name] = (cell["type"], c)
            driver.update(dict.fromkeys(c["Y"], name))
    dependencies = {
        name: {
            driver[x] for k, bus in c.items() if k != "Y" for x in bus if x in driver
        }
        for name, (_, c) in cells.items()
    }
    order = [cells[n] for n in TopologicalSorter(dependencies).static_order()]
    data = ports["data"]["bits"]
    values = {bit: 1 << (1 + steps * len(data) + i) for i, bit in enumerate(dff)}
    for net in module["netnames"].values():
        init = net["attributes"].get("init")
        if init is not None:
            values.update(zip(net["bits"], map(int, reversed(init)), strict=True))
    for tick in range(steps):
        values.update({"0": 0, "1": 1})
        values.update(zip(data, stimulus(tick, len(data)), strict=True))
        for op, c in order:
            y = c["Y"]
            if op == "$xor" and len(y) == 1:
                values[y[0]] = values[c["A"][0]] ^ values[c["B"][0]]
            else:
                values.update(zip(y, evaluate(op, c, values), strict=True))
        values = {q: values[d] for q, d in dff.items()}
        yield (
            [values[b] for b in ports["y"]["bits"]],
            integer([values[b] for b in phase["bits"]]),
        )


def verify(module, tr, period, inp, out, *, onehot=False):
    def stimulus(tick, width):
        return [1 << (1 + tick * width + k) for k in range(width)]

    n = len(module["ports"]["data"]["bits"])
    count = 0
    for tick, (signals, phase) in enumerate(
        simulate(module, tr.rounds + 2 * period + 2, stimulus)
    ):
        assert phase == (1 << (tick % period) if onehot else tick % period)
        for j, end in enumerate(tr.outputs):
            start = tick - end - 2
            if start < 0 or start % period:
                continue
            expected = 0
            for i in positions(tr.rows[j]):
                expected ^= 1 << (1 + n * (start + tr.inputs[i]) + inp[i])
            assert signals[out[j]] == expected, (j, tick)
            count += 1
    assert count >= 3 * len(tr.outputs)
    return count
