"""Map the final schedule, isolating scheduling and state representation."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor

from benchmarks import ROOT
from route import route
from verify_pipeline import check

RESULTS = ROOT / "results"
PLANS = [("late", "sparse"), ("refined", "sparse"), ("refined", "shared")]


def evaluate(task):
    key, plan, style, smoke = task
    seeds = [17] if smoke else [17, 29, 41]
    audit = check((key, plan, style), tree=True)
    rows = route((key, plan, style, seeds, smoke, False), tree=True)
    assert [x["seed"] for x in rows] == seeds
    for x in rows:
        assert x["bits"] == audit["storage"] and x["outputs"] == audit["checked_ports"]
        x["verified_wires"] = audit["wires"]
    print(
        key,
        plan,
        style,
        rows[0]["ff"],
        rows[0]["logic"],
        round(min(x["mhz"] for x in rows), 1),
        flush=True,
    )
    return rows


def device_tasks(experiment, smoke):
    if experiment == "fixed":
        with (RESULTS / "direct.csv").open() as f:
            times = {r["key"]: json.loads(r["times"]) for r in csv.DictReader(f)}
        with (RESULTS / "lifetime.csv").open() as f:
            changed = sorted(
                r["key"]
                for r in csv.DictReader(f)
                if json.loads(r["both_times"]) != times[r["key"]]
            )
        return [
            (k, "direct_fixed", "sparse") for k in (changed[:2] if smoke else changed)
        ]
    if experiment == "lifetime":
        with (RESULTS / "lifetime.csv").open() as f:
            changed = {
                r["key"]
                for r in csv.DictReader(f)
                if int(r["both_cap"]) < int(r["refined"])
            }
        keys = ["hhl_n7_push", "dnn_n2_push"] if smoke else sorted(changed)
        return [(k, "lifetime", style) for k in keys for style in ("sparse", "shared")]

    plans = {
        "final": PLANS,
        "direct": [
            ("direct_late", "sparse"),
            ("direct", "sparse"),
            ("direct", "shared"),
        ],
        "balanced": [("lifetime", "balanced")],
        "tapped": [("direct_fixed", "tapped")],
    }
    if smoke:
        samples = {
            "final": [
                ("hhl_n7_push", "refined", "sparse"),
                ("vqe_uccsd_n6_push", "refined", "shared"),
                ("qft_n18_push", "late", "sparse"),
                ("wstate_n27_remove", "refined", "sparse"),
            ],
            "direct": [
                ("grover_n2_push", "direct", "sparse"),
                ("multiplier_n15_push", "direct", "shared"),
                ("qft_n4_remove", "direct_late", "sparse"),
                ("hhl_n7_push", "direct", "sparse"),
            ],
            "balanced": [
                (k, "lifetime", "balanced")
                for k in ("wstate_n27_remove", "vqe_uccsd_n6_push")
            ],
            "tapped": [
                (k, "direct_fixed", "tapped")
                for k in (
                    "grover_n2_push",
                    "wstate_n27_remove",
                    "qft_n4_push",
                    "adder_n10_push",
                )
            ],
        }
        return samples[experiment]
    with (RESULTS / "certified.csv").open() as f:
        cases = sorted(
            (int(r["signals"]), r["name"] + "_" + r["mode"])
            for r in csv.DictReader(f)
            if r["schedule"] == "joint"
        )
    return [
        (key, plan, style)
        for _, key in reversed(cases)
        for plan, style in plans[experiment]
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    modes = parser.add_mutually_exclusive_group()
    for name in ("direct", "lifetime", "balanced", "fixed", "tapped"):
        modes.add_argument(
            "--" + name, action="store_const", const=name, dest="experiment"
        )
    parser.set_defaults(experiment="final")
    args = parser.parse_args()
    tasks = device_tasks(args.experiment, args.smoke)
    with ThreadPoolExecutor(args.jobs) as pool:
        records = [
            row
            for group in pool.map(evaluate, [(*task, args.smoke) for task in tasks])
            for row in group
        ]
    if not args.smoke:
        target = RESULTS / (args.experiment + "_device.csv")
        with target.with_suffix(".tmp").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    main()
