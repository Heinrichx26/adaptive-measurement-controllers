"""Separate, parameterized benchmark of five library adder constructions."""

import argparse
import csv
import json
import time

from qiskit import synthesis as synth
from qiskit.quantum_info import Statevector

from benchmarks import ROOT
from factor import compile_trace
from linear import metrics, ranks, read
from patterns import extract, translate
from references import prefixes
from retime import Program


def benchmark(label, width):
    source = getattr(synth, "adder_" + label)
    if label in ["modular_v17", "ripple_r25"]:
        qc = source(width)
    elif label == "ripple_v95":
        qc = source(width, kind="half")
    else:
        qc = source(width, kind="fixed")
    if width <= 4:
        for word in range(4**width):
            state = Statevector.from_int(word, 2**qc.num_qubits).evolve(qc)
            a = word % (1 << width)
            b = word >> width
            output = a + ((a + b) << width)
            if label not in ("ripple_r25", "ripple_v95"):
                output %= 4**width
            assert abs(state.data[output]) > 0.999999
    body, n, gates = translate(qc)
    pattern = body.transpile().pattern
    pattern.standardize()
    pattern.infer_pauli_measurements()
    pattern.perform_pauli_pushing()
    pattern.shift_signals()
    pattern.check_runnability()
    file = ROOT / "data/arithmetic" / f"{label}_{width}.json"
    file.write_text(json.dumps(extract(pattern)))
    info, tr = read(file)
    p = Program(info, tr)
    start = time.monotonic()
    s, a, b, k = p.optimize(120)
    if a > b:
        s, ok, _ = p.polish(s, 350)
        if ok:
            b = p.cost(s)
    elapsed = time.monotonic() - start
    t = p.trace(s)
    optimal = ranks(t)
    m = metrics(t, compile_trace(t), optimal)
    assert b <= m["bits"] == p.cost(s)
    return dict(
        method=label,
        width=width,
        qubits=n,
        gates=gates,
        depth=p.depth,
        signals=p.n,
        early=p.cost(p.early),
        late=p.cost(p.late),
        bits=m["bits"],
        bound=b,
        shared=prefixes(t)["bits"],
        seconds=round(elapsed, 4),
        times=json.dumps(s.tolist()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    (ROOT / "data/arithmetic").mkdir(exist_ok=True)
    with (ROOT / "results" / ("adder_trial.csv" if args.smoke else "adders.csv")).open(
        "w", newline=""
    ) as file:
        writer = None
        for size in [3] if args.smoke else range(2, 9):
            for label in [
                "ripple_c04",
                "ripple_v95",
                "qft_d00",
                "modular_v17",
                "ripple_r25",
            ]:
                row = benchmark(label, size)
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                print(
                    size,
                    label,
                    row["depth"],
                    row["late"],
                    row["bits"],
                    row["bound"],
                    row["seconds"],
                    flush=True,
                )
