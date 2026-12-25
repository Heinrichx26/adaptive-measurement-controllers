"""Synthesize and route registered controllers on ECP5 and iCE40 devices."""

import argparse
import csv
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks import ROOT
from linear import read
from patterns import CACHE
from retime import Program
from rtl import emit

PLANS = [
    ("raw", "raw"),
    ("partial", "partial"),
    ("late", "shared"),
    ("joint", "shared"),
    ("late", "sparse"),
    ("joint", "back"),
    ("joint", "sparse"),
    ("joint", "balanced"),
]


def run(cmd, work):
    proc = subprocess.run(
        cmd, cwd=work, capture_output=True, text=True, errors="replace", timeout=210
    )
    if proc.returncode:
        raise RuntimeError((proc.stdout + proc.stderr)[-1200:])


def route(task):
    key, plan, style, seeds, trial, ice = task
    device = "ice40" if ice else "ecp5"
    dest = (
        ROOT
        / "results"
        / (device + "_trial" if trial else ("ice40" if ice else "synthesis"))
    )
    dest.mkdir(exist_ok=True)
    stem = key + "_" + plan + "_" + style
    record = dest / (stem + ".json")
    if record.exists() and not trial:
        return json.loads(record.read_text())
    info, t = read(CACHE / (key + ".json"))
    path = ROOT / "results" / "certified" / (key + ".json")
    if trial and not path.exists():
        path = ROOT / "results" / "trial" / (key + ".json")
    saved = json.loads(path.read_text())
    tr = Program(info, t).trace(np.array(saved["times"][plan]))
    verilog, bits = emit(tr, style)
    if style in ("sparse", "balanced", "back"):
        assert bits == next(
            r["bits"] for r in saved["records"] if r["schedule"] == plan
        )
    rows = []
    with tempfile.TemporaryDirectory(prefix="pipeline_") as scratch:
        work = Path(scratch)
        (work / "controller.v").write_text(verilog)
        run(
            [
                "yowasp-yosys",
                "-q",
                "-p",
                f"read_verilog controller.v; synth_{device} -top top -json impl.json; check -assert",
            ],
            work,
        )
        for seed in seeds:
            if ice:
                flags = ["--hx8k", "--package", "ct256", "--pcf-allow-unconstrained"]
            else:
                flags = [
                    "--25k",
                    "--speed",
                    "6",
                    "--package",
                    "CABGA381",
                    "--out-of-context",
                ]
            run(
                [
                    "yowasp-nextpnr-" + device,
                    *flags,
                    "--freq",
                    "100",
                    "--timing-allow-fail",
                    "--json",
                    "impl.json",
                    "--seed",
                    str(seed),
                    "--report",
                    "report.json",
                    "--threads",
                    "1",
                ],
                work,
            )
            d = json.loads((work / "report.json").read_text())
            utilization = {
                k: v["used"] for k, v in d["utilization"].items() if v["used"]
            }
            if trial:
                print(utilization, d["fmax"])
            rows.append(
                dict(
                    key=key,
                    plan=plan,
                    style=style,
                    seed=seed,
                    bits=bits,
                    inputs=len(tr.inputs),
                    outputs=len(tr.outputs),
                    ff=utilization.get("TRELLIS_FF"),
                    logic=utilization.get("ICESTORM_LC" if ice else "TRELLIS_COMB", 0),
                    mhz=min(v["achieved"] for v in d["fmax"].values()),
                )
            )
    record.write_text(json.dumps(rows))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--ice", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        keys = ["qft_n4_push"]
        seeds = [17]
    else:
        with (ROOT / "results" / "certified.csv").open() as f:
            keys = []
            for r in csv.DictReader(f):
                if r["schedule"] != "joint" or int(r["depth"]) < 3:
                    continue
                n = int(r["signals"])
                selected = (
                    n + int(r["ports"]) <= 190
                    if args.ice
                    else (int(r["depth"]) <= 30 and 60 <= n <= 650)
                )
                if selected:
                    keys.append(r["name"] + "_" + r["mode"])
        seeds = [17, 29, 41]
    tasks = [
        (key, plan, style, seeds, args.smoke, args.ice)
        for key in keys
        for plan, style in PLANS
    ]
    records = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for rows in pool.map(route, tasks):
            print(
                *[
                    rows[0][k]
                    for k in ("key", "plan", "style", "bits", "ff", "logic", "mhz")
                ],
                flush=True,
            )
            records.extend(rows)
    filename = (
        ("ice" if args.ice else "mapping") + ("_smoke" if args.smoke else "") + ".csv"
    )
    with (ROOT / "results" / filename).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
