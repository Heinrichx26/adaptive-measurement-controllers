"""Build publication graphics directly from the archived results."""

import json
from fractions import Fraction
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from summary import devices, registered, released

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results"
OUT = ROOT / "article/figures"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.6,
        "axes.labelsize": 8.2,
        "legend.fontsize": 7.1,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#394652",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.color": "#2d3d4c",
        "ytick.color": "#2d3d4c",
        "axes.labelcolor": "#1c2e39",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "legend.frameon": False,
        "axes.axisbelow": True,
    }
)
navy, teal, orange, grey, purple = "#234e7b", "#00796c", "#c25921", "#738395", "#73508b"


def save(fig, stem):
    for ext in ["pdf", "svg"]:
        fig.savefig(OUT / (stem + "." + ext), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def grid(ax):
    ax.grid(axis="y", lw=0.46, color="#d7dfe4")


def profile():
    from linear import ranks, read
    from retime import Program

    key = "qft_n18_push.json"
    p = Program(*read(ROOT / "data" / "patterns" / key))
    data = json.loads((D / "certified" / key).read_text())
    fig, ax = plt.subplots(figsize=(3.32, 1.84))
    grid(ax)
    for plan, label, color, marker in [
        ("early", "Earliest", grey, "s"),
        ("late", "Latest", orange, "^"),
        ("joint", "Joint", teal, "o"),
    ]:
        widths = ranks(p.trace(np.array(data["times"][plan])))
        assert sum(widths) == next(
            r["bits"] for r in data["records"] if r["schedule"] == plan
        )
        ax.plot(
            range(len(widths)),
            widths,
            marker=marker,
            color=color,
            label=label,
            lw=1.25,
            ms=3.1,
        )
    ax.set_xticks([0, 3, 6, 9, 12, 15, 17])
    ax.set_ylim(-8, 505)
    ax.set_ylabel("Register width (bits)")
    ax.set_xlabel("Measurement round")
    ax.legend(loc="upper right", handletextpad=0.45, handlelength=1.75)
    save(fig, "profile")


def schedules():
    d = pd.read_csv(D / "certified.csv")
    z = d[(d["mode"] == "push")].pivot(index="name", columns="schedule", values="bits")
    z = z.loc[z.joint < z.late].copy()
    z["gain"] = 100 * (1 - z.joint / z.late)
    z = z.sort_values("gain")
    fig, ax = plt.subplots(figsize=(3.28, 2.72))
    idx = np.arange(len(z))
    ax.hlines(idx, 0, z.gain, color="#78aaa5", lw=1.9)
    ax.scatter(z.gain, idx, s=15, color=teal, zorder=4)
    for i, w in enumerate(z.gain):
        ax.text(w + 1.7, i, f"{w:.1f}", va="center", fontsize=6.6, color="#203c42")
    labels = [
        "Adder 10",
        "Trotter 4",
        "Adder 18",
        "Network 16",
        "Network 2",
        "Network 8",
        "Linear system 7",
        "Multiply 15",
        "Phase 5",
        "Factor 15",
        "Fourier 18",
        "Fourier 4",
        "Memory 20",
        "Walk 2",
        "Satisfiability 11",
        "Satisfiability 7",
        "Chemistry 4",
        "Chemistry 6",
    ]
    keys = [
        "adder_n10",
        "basis_trotter_n4",
        "bigadder_n18",
        "dnn_n16",
        "dnn_n2",
        "dnn_n8",
        "hhl_n7",
        "multiplier_n15",
        "pea_n5",
        "qf21_n15",
        "qft_n18",
        "qft_n4",
        "qram_n20",
        "quantumwalks_n2",
        "sat_n11",
        "sat_n7",
        "vqe_uccsd_n4",
        "vqe_uccsd_n6",
    ]
    names = dict(zip(keys, labels, strict=True))
    ax.set_yticks(idx, [names[k] for k in z.index], fontsize=6.7)
    ax.set_xlim(0, 70)
    ax.set_ylim(-0.7, len(z) - 0.25)
    ax.set_xlabel("Storage saved over latest placement (%)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", lw=0.45, color="#d7dfe4")
    ax.set_xticks([0, 15, 30, 45, 60])
    save(fig, "benefit")
    fig, ax = plt.subplots(figsize=(3.28, 1.95))
    grid(ax)
    for mode, mark, col, fill, label in [
        ("push", "o", navy, navy, "Retained"),
        ("remove", "s", orange, "none", "Eliminated"),
    ]:
        r = d[(d["mode"] == mode) & (d.schedule == "joint")]
        ax.scatter(
            r.bits,
            100 * (1 - r.bits / r.shared_bits),
            s=17,
            marker=mark,
            facecolor=fill,
            edgecolor=col,
            linewidth=0.8,
            alpha=0.84,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xlim(1.4, 3100)
    ax.set_ylabel("Storage saved (%)")
    ax.set_xlabel("Minimum stored bits")
    ax.set_ylim(-5, 108)
    ax.legend(
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(-0.04, 1.19),
        handletextpad=0.3,
        columnspacing=1.3,
    )
    save(fig, "sharing")


def arithmetic():
    a = pd.read_csv(D / "adders.csv")
    fig, ax = plt.subplots(figsize=(3.27, 2.02))
    grid(ax)
    for name, style, color, label in [
        ("qft_d00", "o-", navy, "Fourier"),
        ("ripple_r25", "s--", teal, "Sublinear"),
        ("ripple_v95", "^-.", orange, "Vedral"),
        ("ripple_c04", "D-", purple, "Cuccaro"),
        ("modular_v17", "v:", grey, "Modular"),
    ]:
        r = a[a.method == name]
        ax.plot(
            r.width,
            100 * (1 - r.bits / r.late),
            style,
            color=color,
            ms=3,
            lw=1.2,
            label=label,
        )
    ax.set_xticks(range(2, 9))
    ax.set_xlabel("Bits per operand")
    ax.set_ylabel("Storage saved (%)")
    ax.set_ylim(-3, 52)
    ax.legend(
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=1,
        handlelength=1.5,
        handletextpad=0.4,
    )
    save(fig, "adders")


def hardware():
    fig, axes = plt.subplots(1, 2, figsize=(7.02, 2.16))
    fig.subplots_adjust(wspace=0.31)
    for ax, file, device, metric in zip(
        axes,
        ["registered", "ice"],
        ["(a) ECP5", "(b) iCE40"],
        ["Combinational cells saved (%)", "Logic cells saved (%)"],
    ):
        if file == "registered":
            raw = registered()
            added = pd.read_csv(D / "path_device.csv")
        else:
            raw = pd.read_csv(D / "ice.csv")
            added = pd.read_csv(D / "external_device.csv")
        t = pd.concat([raw[raw.plan.isin(["refined", "joint"])], added])
        r = t.groupby(["key", "style"])[["mhz", "logic"]].median().unstack()
        u = 100 * (1 - r.logic.path / r.logic.shared)
        v = 100 * (r.mhz.path / r.mhz.shared - 1)
        ax.axhline(0, c="#8a9aa5", lw=0.75)
        ax.axvline(0, c="#8a9aa5", lw=0.75)
        for mode, mark, col, face, label in [
            ("push", "o", navy, navy, "Retained"),
            ("remove", "s", orange, "none", "Eliminated"),
        ]:
            m = u.index.str.endswith(mode)
            ax.scatter(
                u[m],
                v[m],
                s=21,
                marker=mark,
                edgecolor=col,
                facecolor=face,
                linewidth=0.95,
                label=label,
                alpha=0.88,
            )
        ax.set_ylim((-49, 46) if file == "registered" else (-33, 52))
        ax.set_xlim((-48, 85) if file == "registered" else (-3, 38))
        ax.set_xlabel(metric)
        ax.set_title(device, loc="left", fontsize=8.2, fontweight="bold")
        grid(ax)
    axes[0].set_ylabel("Clock estimate change (%)")
    axes[1].legend(loc="upper right", handletextpad=0.3)
    save(fig, "routing")


def deadlines():
    r = pd.concat([devices(), pd.read_csv(D / "path_device.csv")])
    d = r.groupby(["key", "plan", "style"]).mhz.median().unstack([1, 2])
    fig, ax = plt.subplots(figsize=(3.28, 1.83))
    grid(ax)
    for pair, label, ls, col in [
        (("refined", "shared"), "Prefixes", ":", orange),
        (("direct_fixed", "sparse"), "Refactored", "--", navy),
        (("direct_fixed", "tapped"), "Tapped", "-.", purple),
        (("lifetime", "path"), "Shortest path", "-", teal),
    ]:
        x = np.sort(d[pair])
        ax.step(
            np.r_[100, x, x.max() + 1],
            np.r_[len(x), np.arange(len(x) - 1, -1, -1), 0],
            where="post",
            ls=ls,
            color=col,
            lw=1.38,
            label=label,
        )
    ax.set_xticks([100, 250, 400, 550, 700, 850, 1000])
    ax.set_yticks([0, 20, 40, 60, 74])
    ax.set_xlim(100, 1000)
    ax.set_ylabel("Designs meeting target")
    ax.set_xlabel("Target clock frequency (MHz)")
    ax.legend(loc="upper right", handlelength=1.6)
    save(fig, "timing")


def basis_costs():
    counts = pd.read_csv(D / "basis_costs.csv").set_index("key")
    routes = pd.concat(
        [pd.read_csv(D / f) for f in ("basis_device.csv", "path_device.csv")]
    )
    cells = routes.groupby(["key", "style"]).logic.median().unstack()
    fig, axes = plt.subplots(
        1, 2, figsize=(6.9, 2.08), sharey=True, layout="constrained"
    )
    for ax, baseline, title in zip(
        axes, ("stage", "plain"), ("(a) Greedy row basis", "(b) Plain intervals")
    ):
        x = 100 * (1 - counts.path / counts[baseline])
        y = 100 * (1 - cells.path / cells[baseline])
        ax.axhline(0, color=grey, lw=0.8)
        ax.plot([0, 70], [0, 70], color=grey, ls="--", lw=0.7)
        for mode, color, marker, fill in [
            ("push", navy, "o", navy),
            ("remove", orange, "s", "none"),
        ]:
            mask = x.index[x.index.str.endswith(mode)]
            ax.scatter(
                x[mask],
                y[mask],
                edgecolor=color,
                facecolor=fill,
                s=19,
                lw=0.9,
                marker=marker,
                alpha=0.86,
            )
        ax.set(xlim=(-3, 72), ylim=(-60, 72), xticks=range(0, 71, 10))
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.2)
        ax.set_xlabel("XOR operations saved (%)")
        grid(ax)
    axes[0].set_ylabel("Combinational cells saved (%)")
    save(fig, "bases")


def wait_curve():
    data = pd.read_csv(D / "wait_curve.csv")
    curve = data[data.key == "hhl_n7_remove"].sort_values("limit")
    assert (curve.wait == curve.lower).all()
    assert (curve.limit.diff().dropna() == 1).all()
    fig, axes = plt.subplots(1, 2, figsize=(6.86, 1.95), layout="constrained")
    for ax in axes:
        grid(ax)
    left, right = axes
    left.set_title("(a) Waiting time", loc="left", weight="bold", fontsize=8.3)
    left.plot(curve.limit, curve.wait, color=navy, lw=1.3, marker="o", ms=2.4)
    left.set_ylabel("Minimum qubit-rounds")
    left.set_xlabel("Maximum wait (rounds)")
    left.set_xticks([57, 64, 71, 78, 85, 92, 99])
    left.set_yticks([1100, 1300, 1500, 1700])
    right.set_title(
        "(b) Cost of one less round", loc="left", weight="bold", fontsize=8.3
    )
    right.bar(curve.limit.iloc[:-1], -np.diff(curve.wait), width=0.88, color=teal)
    right.set_ylabel("Extra qubit-rounds")
    right.set_xlabel("New maximum wait (rounds)")
    right.set_xticks([57, 64, 71, 78, 85, 92, 98])
    right.set_yticks([0, 12, 24, 36, 48])
    save(fig, "waiting")


def release_windows():
    data = released()
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.94, 2.12))
    fig.subplots_adjust(wspace=0.32)
    for ax, compiler, title in [
        (left, "oneq", "(a) OneQ"),
        (right, "oneadapt", "(b) OneAdapt"),
    ]:
        for family, color, label, style in [
            ("qft", navy, "Fourier", "-"),
            ("rca", orange, "Adder", "--"),
            ("qaoa", teal, "Alternating", "-."),
            ("vqe", purple, "Variational", ":"),
        ]:
            y = data.loc[(data.compiler == compiler) & (data.family == family), "gain"]
            assert len(y) == 27
            ax.plot(
                np.arange(1, 28),
                sorted(y, reverse=True),
                color=color,
                ls=style,
                lw=1.45,
                label=label,
            )
        ax.set_title(title, loc="left", weight="bold", fontsize=8.5)
        ax.set_xlabel("Configuration rank within family")
        ax.set_xticks([1, 5, 10, 15, 20, 25, 27])
        ax.set_ylim(-1, 30)
        ax.set_xlim(0.6, 27.4)
        grid(ax)
    left.set_ylabel("Storage saved (%)")
    right.legend(loc="upper right")
    save(fig, "windows")


def tradeoffs():
    data = pd.read_csv(D / "tradeoffs.csv")
    instance = data[(data.name == "multiplier_n15") & (data["mode"] == "push")]
    transitions = {}
    groups = data.groupby(["name", "mode"])
    for _, run in groups:
        for bits, saved in zip(run.bits.diff().iloc[1:], -run.wait.diff().iloc[1:]):
            price = Fraction(int(saved), int(bits))
            change = transitions.setdefault(price, np.zeros(2, dtype=int))
            change += [int(bits), int(saved)]
    changes = [transitions[key] for key in sorted(transitions, reverse=True)]
    curve = np.cumsum([[0, 0], *changes], axis=0)
    assert curve[-1, 0] == (groups.last().bits - groups.first().bits).sum()
    assert curve[-1, 1] == (groups.first().wait - groups.last().wait).sum()
    fig, axes = plt.subplots(1, 2, figsize=(6.82, 2.04), layout="constrained")
    left, right = axes
    for axis in axes:
        grid(axis)
        axis.tick_params(length=2.7)
    left.plot(instance.bits, instance.wait, "o-", ms=3.7, color=navy, lw=1.2)
    left.set_xticks([415, 419, 423, 427, 432])
    left.set_yticks([300, 315, 330, 345, 360])
    left.set_title("(a) 15-qubit multiplier", loc="left", fontsize=8.5)
    left.set_xlabel("Internal register bits")
    left.set_ylabel("Waiting time (qubit-rounds)")
    right.plot(*curve.T, "o-", ms=2.85, color=teal, lw=1.2)
    at_one = np.sum(
        [change for price, change in transitions.items() if price > 1], axis=0
    )
    right.scatter(*at_one, color=orange, s=24, zorder=3)
    right.annotate(
        f"{at_one[0]} bits, {at_one[1]} saved",
        at_one,
        xytext=(10, -28),
        textcoords="offset points",
        fontsize=7.4,
        arrowprops=dict(arrowstyle="-", color=orange, lw=0.8),
    )
    right.set_xticks([0, 80, 160, 240, 320])
    right.set_yticks([0, 200, 400, 600, 800])
    right.set_title("(b) All 74 patterns", loc="left", fontsize=8.5)
    right.set_xlabel("Additional register bits")
    right.set_ylabel("Qubit-rounds saved")
    save(fig, "tradeoffs")


def reuse():
    saved = pd.read_csv(D / "cadence.csv")
    example = saved[saved.key == "basis_trotter_n4_push"].sort_values("interval")
    bounds = pd.read_csv(D / "intervals.csv")
    bounds = bounds[bounds.key == "basis_trotter_n4_push"].sort_values("interval")
    assert example.interval.tolist() == bounds.interval.tolist()
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.85, 2.05), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(wspace=0.34)
    grid(left)
    x = example.interval
    y = example.final
    lower = bounds.lower.to_numpy()
    upper = bounds.selected.to_numpy()
    left.plot(x, y, lw=1.1, ls="--", color=navy, label="Fixed schedule")
    left.fill_between(x, lower, upper, alpha=0.26, color=teal)
    left.plot(x, upper, lw=1.1, color=teal, label="Rescheduled")
    left.plot(x, lower, lw=0.85, ls=":", color=teal, label="Lower bound")
    bumps = bounds.forced.to_numpy()
    left.scatter(
        x[bumps], upper[bumps], s=14, color=orange, label="Unavoidable rise", zorder=5
    )
    left.set_xticks([1, 4, 8, 12, 16, 20, 24, 27])
    left.set_ylim(0, 520)
    left.set_xlabel("Clocks between starts")
    left.set_ylabel("Shared capacity (bits)")
    left.annotate(
        "164 to 186",
        xy=(4, 186),
        xytext=(7.2, 268),
        fontsize=7.3,
        color=orange,
        arrowprops=dict(arrowstyle="-", color=orange, lw=0.8),
    )
    left.legend(loc="upper right", handlelength=1.9, borderaxespad=0.18)
    left.set_title("(a) Four-qubit Trotter circuit", loc="left", fontsize=8.5)
    sub = pd.read_csv(D / "reuse.csv")
    sub = sub[(sub.family == "windows") & (sub.interval == sub.depth)].copy()
    final = pd.read_csv(D / "phase_bounds.csv")
    final = final[(final.family == "windows") & (final.interval == final.depth)]
    sub = sub.merge(
        final[["key", "selected"]], on="key", suffixes=("_graph", ""), validate="1:1"
    )
    grid(right)
    for col, label, color in [
        ("final", "Pipeline schedule", navy),
        ("selected_graph", "Layered graph", orange),
        ("selected", "With phase bounds", teal),
    ]:
        gap = (sub[col] - sub.baseline).sort_values().to_numpy()
        right.step(
            np.arange(1, len(gap) + 1),
            gap,
            where="mid",
            color=color,
            lw=1.4,
            label=label,
        )
    right.axhline(0, color=grey, ls="--", lw=0.8, zorder=0)
    right.set_xlabel("Configuration rank within each curve")
    right.set_ylabel("Extra bits over best baseline")
    right.set_xticks([1, 50, 100, 150, 216])
    right.set_title("(b) One bank per photonic controller", loc="left", fontsize=8.5)
    right.legend(loc="lower right", handlelength=1.8)
    save(fig, "reuse")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    profile()
    schedules()
    arithmetic()
    hardware()
    deadlines()
    basis_costs()
    tradeoffs()
    wait_curve()
    release_windows()
    reuse()
