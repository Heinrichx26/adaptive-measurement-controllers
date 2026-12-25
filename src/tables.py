"""Typeset the supplementary numerical tables from the saved experiments."""

import pandas as pd

from benchmarks import ROOT

RESULTS = ROOT / "results"
TABLES = ROOT / "article" / "tables"


def name(key):
    return r"\texttt{" + key.replace("_", r"\_") + "}"


def bold(value):
    return r"\textbf{" + str(value) + "}"


def save(filename, rows):
    lines = [" & ".join(map(str, row)) + r" \\" for row in rows]
    (TABLES / filename).write_text("\n".join(lines) + "\n", encoding="utf8")


def programs():
    x = pd.read_csv(RESULTS / "certified.csv")
    wait = pd.read_csv(RESULTS / "residence.csv").set_index(["name", "mode"])
    screen = pd.read_csv(RESULTS / "diagnostic.csv").set_index("name")
    assert len(x) == 6 * len(wait) == 444
    for mode in ["push", "remove"]:
        rows = []
        for key, z in x[x["mode"] == mode].groupby("name"):
            s = z.set_index("schedule")
            row = s.loc["joint"]
            w = wait.loc[(key, mode)]
            marginal = screen.loc[key + "_" + mode]
            assert row.bound == row.bits and w.lower == w.optimized
            assert s.loc["limited", "bound"] == s.loc["limited", "bits"]
            rows.append(
                [
                    name(key),
                    row.signals,
                    row.ports,
                    row.depth,
                    s.loc["early", "bits"],
                    s.loc["late", "bits"],
                    s.loc["limited", "bits"],
                    bold(row.bits),
                    row.shared_bits,
                    "Yes" if marginal.certified else "No",
                    w.initial,
                    bold(w.optimized),
                    w.free,
                ]
            )
        save(mode + ".tex", rows)


def arithmetic():
    x = pd.read_csv(RESULTS / "adders.csv")
    assert (x.bits == x.bound).all()
    labels = ["ripple_c04", "ripple_v95", "qft_d00", "modular_v17", "ripple_r25"]
    rows = []
    for width, group in x.groupby("width"):
        items = [width]
        for k in labels:
            r = group[group.method == k].iloc[0]
            items.extend([r.depth, r.late, bold(r.bits)])
        rows.append(items)
    save("arithmetic.tex", rows)


def devices(file):
    raw = pd.read_csv(RESULTS / (file + ".csv"))
    assert (raw.groupby(["key", "plan", "style"]).size() == 3).all()
    x = (
        raw[raw.plan == "joint"]
        .groupby(["key", "style"])[["ff", "logic", "mhz"]]
        .median()
    )
    rows = []
    for key in x.index.unique(level=0):
        circuit, mode = key.rsplit("_", 1)
        parts = [name(circuit), "Keep" if mode == "push" else "Drop"]
        group = x.loc[key].loc[["shared", "sparse", "balanced"]]
        for metric in ["ff", "logic", "mhz"] if file == "mapping" else ["logic", "mhz"]:
            series = group[metric]
            higher = metric == "mhz"
            best = series.max() if higher else series.min()
            for value in series:
                formatted = f"{value:.1f}" if higher else str(int(value))
                parts.append(bold(formatted) if value == best else formatted)
        rows.append(parts)
    save(file + ".tex", rows)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    programs()
    arithmetic()
    devices("mapping")
    devices("ice")
