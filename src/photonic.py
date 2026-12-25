"""Replay published photonic control programs against the original qubit entities."""

import argparse
import csv
import hashlib
import random
import subprocess
import tempfile
from pathlib import Path

from benchmarks import ROOT
from factor import backward
from linear import Trace, positions, ranks, verify

REVISION = "fde787d174df325718752c313dfc19722034f912"
SCOTT = ROOT / "data/literature/scott_mbqc"
DESIGN = SCOTT / "design/mbqc.srcs/sources_1"

# Table 4 of Scott and Balram, IEEE TQE 2022. The first lane is least significant.
TABLE = [
    "00020302",
    "00100510",
    "00020342",
    "50103010",
    "00020003",
    "00300010",
    "0022a013",
    "00100002",
    "00020012",
    "00100010",
]
MEASURED = [0, 3, 1, 2, 1, 2, 0, 3, 1, 1]
SETTINGS = [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
FRAMES = [0, 10, 11, 3, 10, 2, 2, 10, 9, 11]


def programs(work, smoke):
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=SCOTT, text=True
        ).strip()
        == REVISION
    )
    assert not subprocess.check_output(
        ["git", "diff", "HEAD", "--", "simulator/src", "design/mbqc.srcs/sources_1"],
        cwd=SCOTT,
    )
    yield "table4", TABLE
    for name in ("mbqc1", "mbqc2"):
        file = (
            DESIGN / f"bd/{name}/ip/{name}_dist_mem_gen_0_0/{name}_dist_mem_gen_0_0.mif"
        )
        yield (
            name,
            [f"{int(w, 2):0{len(w) // 4}x}" for w in file.read_text().splitlines()],
        )
    if not smoke:
        # Build the unmodified program generator in a temporary directory.
        files = ["bits", "measurements", "program", "qubit", "proggen"]
        sources = [SCOTT / f"simulator/src/{f}.cpp" for f in files]
        gen = work / "gen.exe"
        subprocess.run(
            [
                "g++",
                "-std=gnu++20",
                "-include",
                "iomanip",
                "-include",
                "algorithm",
                *sources,
                "-o",
                gen,
            ],
            check=True,
            cwd=work,
        )
        subprocess.run([gen], cwd=work, stdout=subprocess.DEVNULL, check=True)
        words = (work / "prog64.coe").read_text().split("vector=")[1].split()
        assert len(words[0]) == 256 and all(len(w) == 256 for w in words)
        yield "prog64", words


def select(values, mask):
    out = 0
    for index in positions(mask):
        out ^= values[index]
    return out


def propagate(program, streams, unit):
    """Scalar values, packed test vectors and affine forms use the same operations."""
    n = len(program[0]) // 4
    history = [[0] * 3 for _ in range(n)]
    current = [[0, 0] for _ in range(n)]
    stored = [[0, 0] for _ in range(n)]
    for word, batch in zip(program, streams, strict=True):
        lanes = [int(word[4 * i : 4 * i + 4], 16) for i in reversed(range(n))]
        neighbors = [0, *batch, 0]
        signs = []
        for i, w in enumerate(lanes):
            history[i] = [history[i][1], history[i][2], batch[i]]
            signs.append(select(history[i] + stored[i], (w >> 6) & 31))
            for k in (0, 1):
                current[i][k] ^= select(neighbors[i : i + 3][::-1], (w >> (3 * k)) & 7)
        yield signs, [v for pair in current for v in pair]
        # The correction edge samples all neighbors before the next sample edge.
        corrected = [pair.copy() for pair in current]
        for i, w in enumerate(lanes):
            c = w >> 11
            if c & 1:
                stored[i] = current[i].copy()
            if c & 16:
                for k in (0, 1):
                    if c & (4 << k):
                        corrected[i][k] ^= unit
            elif c & 2:
                neighbor = i - 1 if c & 8 else i + 1
                k = 0 if c & 4 else 1
                if 0 <= neighbor < n:
                    corrected[i][k] ^= current[neighbor][k]
        current = corrected


def unpack(row, bit):
    return sum(((v >> bit) & 1) << i for i, v in enumerate(row))


def replay(ghdl, work, name, program):
    n = len(program[0]) // 4
    d = len(program)
    count = n * d
    rng = random.Random(107)
    trials = count + 1 if n <= 4 else 16
    tests = (
        ([0] + [1 << k for k in range(count)])
        if n <= 4
        else [0, (1 << count) - 1] + [rng.getrandbits(count) for _ in range(trials - 2)]
    )
    if name == "table4":
        tests.append(sum(v << (n * t) for t, v in enumerate(MEASURED)))
    packed = [a.to_bytes((count + 7) // 8, "little") for a in tests]
    batch = [
        [
            sum(((a[k // 8] >> (k % 8)) & 1) << i for i, a in enumerate(packed))
            for k in range(t * n, t * n + n)
        ]
        for t in range(d)
    ]
    outputs = list(propagate(program, batch, (1 << len(tests)) - 1))
    with (work / "vectors.txt").open("w") as f:
        for i in range(len(tests)):
            print(1, "0" * (4 * n), "0" * n, "0" * n, "0" * (2 * n), file=f)
            for t, (setting, frame) in enumerate(outputs):
                s, b = unpack(setting, i), unpack(frame, i)
                if name == "table4" and i == trials:
                    assert (s, b) == (SETTINGS[t], FRAMES[t]), (t, s, b)
                print(
                    0,
                    program[t],
                    f"{unpack(batch[t], i):0{n}b}",
                    f"{s:0{n}b}",
                    f"{b:0{2 * n}b}",
                    file=f,
                )
    subprocess.run(
        [ghdl, "-r", "--std=08", "replay", f"-glanes={n}", "--assert-level=error"],
        check=True,
        cwd=work,
    )
    return tests, outputs


def measure(program, tests, expected, monitor):
    n = len(program[0]) // 4
    d = len(program)
    symbolic = ([1 << (1 + n * t + i) for i in range(n)] for t in range(d))
    times = []
    rows = []
    for t, (s, b) in enumerate(propagate(program, symbolic, 1)):
        if t == d - 1:
            terminal = Trace([0] * (n * d), [0] * (2 * n), [expr >> 1 for expr in b])
            assert ranks(terminal) == [2 * n]
        ports = s + b if monitor or t == d - 1 else s
        for k, expr in enumerate(ports):
            mask = expr >> 1
            truth = (expected[t][0] + expected[t][1])[k]
            for i, vector in enumerate(tests):
                assert ((mask & vector).bit_count() ^ expr ^ (truth >> i)) & 1 == 0
            if mask:
                times.append(t)
                rows.append(mask)
    tr = Trace([t for t in range(d) for _ in range(n)], times, rows)
    widths = verify(tr, backward(tr.inputs, tr.outputs, tr.rows))
    assert widths == [n] + [2 * n] * (d - 1)
    if n <= 4:
        assert widths == ranks(tr)
    return dict(
        variable_ports=len(rows),
        spatial=sum(widths),
        serial=max(widths),
        peak_round=widths.index(max(widths)),
        profile=widths,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ghdl", default="ghdl")
    args = parser.parse_args()
    files = ["shift", "adapt", "ops_update", "comm_correct", "byproduct", "qubit"]
    source = [DESIGN / f"new/{f}.vhd" for f in files] + [ROOT / "src/scott_tb.vhd"]
    records = []
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for vhd in source:
            (work / vhd.name).write_bytes(vhd.read_bytes())
        subprocess.run(
            [args.ghdl, "-a", "--std=08", *[p.name for p in source]],
            cwd=work,
            check=True,
        )
        for name, words in programs(work, args.smoke):
            n = len(words[0]) // 4
            tests, out = replay(args.ghdl, work, name, words)
            digest = hashlib.sha256("".join(words).encode()).hexdigest()
            for monitor in (False, True):
                stats = measure(words, tests, out, monitor)
                print(
                    name,
                    n,
                    len(words),
                    len(tests),
                    monitor,
                    stats["spatial"],
                    stats["serial"],
                    flush=True,
                )
                records.append(
                    dict(
                        program=name,
                        lanes=n,
                        rounds=len(words),
                        sequences=len(tests),
                        checked_bits=3 * n * len(words) * len(tests),
                        sha256=digest,
                        corrections="all" if monitor else "terminal",
                        **stats,
                    )
                )
    if not args.smoke:
        with (ROOT / "results/photonic.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
