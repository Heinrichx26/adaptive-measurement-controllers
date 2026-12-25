"""Compile circuit bodies to Graphix measurement and correction dependencies."""

import argparse
import json
import re
import time
from math import pi

from benchmarks import ROOT, SMOKE, SOURCE

CACHE = ROOT / "data" / "patterns"


EXCLUDE = {"cc_n12", "inverseqft_n4", "seca_n11", "shor_n5", "square_root_n18"}
DEFER = {"qft_n18", "qaoa_n3", "qf21_n15", "qpe_n9"}


def eligible():
    return sorted(
        f.stem
        for f in SOURCE.glob("*.qasm")
        if f.stat().st_size <= 50000 and f.stem not in EXCLUDE
    )


def circuit(path):
    from qiskit import qasm2

    text = path.read_text(encoding="utf-8-sig")
    # We need the quantum output, before the benchmark's terminal readouts.
    code = re.sub(r"//[^\n]*", "", text)
    if path.stem in DEFER:
        code = re.sub(r"\bmeasure\b[^;]*;", "", code)
    before, *after = re.split(r"\bmeasure\b", code)
    for suffix in after:
        rest = suffix.partition(";")[2]
        if re.sub(r"\bbarrier\b[^;]*;", "", rest).strip():
            raise ValueError("Intermediate measurement: " + path.stem)
    qc = qasm2.loads(before, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    return translate(qc)


def translate(qc):
    from graphix import Circuit
    from qiskit import transpile

    qc = transpile(
        qc,
        basis_gates=["rz", "rx", "h", "cx", "x", "z", "s", "t", "tdg", "sx"],
        optimization_level=1,
        seed_transpiler=14,
        num_processes=1,
    )
    program = Circuit(qc.num_qubits)
    for gate in qc.data:
        label = gate.operation.name
        if label == "barrier":
            continue
        operands = [qc.find_bit(q).index for q in gate.qubits]
        angles = [float(a) / pi for a in gate.operation.params]
        getattr(program, "cnot" if label == "cx" else label)(*operands, *angles)
    return program, qc.num_qubits, qc.size()


def extract(pattern):
    # Earliest feasible round for each measurement, with terminal Pauli ports
    # at the last round. Each domain is one separately named output bit.
    levels = {}
    outputs = []
    corrections = []
    tags = []
    for op in pattern:
        kind = op.kind.name
        if kind == "M":
            deps = op.s_domain | op.t_domain
            level = 1 + max((levels[node] for node in deps), default=-1)
            levels[op.node] = level
            for tag, domain in [("s", op.s_domain), ("t", op.t_domain)]:
                if domain:
                    outputs.append((level - 1, op.node, tag, sorted(domain)))
        elif kind in ("X", "Z") and op.domain:
            corrections.append((op.node, kind, sorted(op.domain)))
    last = max(levels.values(), default=0)
    outputs.extend((last, *op) for op in corrections)
    outputs.sort()
    inputs = sorted((level, node) for node, level in levels.items())
    positions = {node: j for j, (_, node) in enumerate(inputs)}
    rows = []
    for level, node, tag, domain in outputs:
        assert all(levels[d] <= level for d in domain)
        rows.append([level, sorted(positions[v] for v in domain)])
        tags.append([node, tag])
    return dict(inputs=inputs, outputs=rows, ports=tags)


def build(path, mode):
    circuit_body, width, size = circuit(path)
    pattern = circuit_body.transpile().pattern
    pattern.standardize()
    if mode in ("push", "remove"):
        pattern.infer_pauli_measurements()
        if mode == "push":
            pattern.perform_pauli_pushing()
        else:
            pattern.remove_pauli_measurements()
    if mode != "standard":
        pattern.shift_signals()
    pattern.check_runnability()
    return pattern, width, size


def generate(path, mode):
    target = CACHE / (path.stem + "_" + mode + ".json")
    if target.exists():
        return
    start = time.monotonic()
    pattern, width, size = build(path, mode)
    trace = extract(pattern)
    trace.update(name=path.stem, mode=mode, width=width, gates=size)
    target.write_text(json.dumps(trace, separators=(",", ":")), encoding="utf8")
    print(
        path.stem,
        mode,
        size,
        len(trace["inputs"]),
        len(trace["outputs"]),
        round(time.monotonic() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--modes", nargs="+", default=["push", "remove"])
    parser.add_argument("--names", nargs="+")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    names = args.names or (SMOKE if args.smoke else eligible())
    for name in names:
        for mode in args.modes:
            generate(SOURCE / (name + ".qasm"), mode)
