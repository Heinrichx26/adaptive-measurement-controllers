"""Measure the cost of choosing a register circuit before or after mapping."""

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import pandas as pd

from route import map_verilog, placement
from rtl import emit
from summary import RESULTS, devices


STYLES = ["stage", "plain", "sparse", "balanced", "path"]


def measure(key):
    trace, width = placement(key, "lifetime")
    order = STYLES.copy()
    random.Random(key).shuffle(order)
    rows = []
    for index, style in enumerate(order):
        task = (key, "lifetime", style, [17], False, False)
        start = perf_counter()
        source, bits = emit(trace, style, tree=True)
        assert bits == width
        ready = perf_counter()
        (mapped,) = map_verilog(task, trace, source, bits, 100)
        finish = perf_counter()
        mapped.update(order=index, generate_s=ready - start, map_s=finish - ready)
        rows.append(mapped)
    print(key, "completed", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    reference = devices()
    records = pd.concat(
        [
            reference[reference.plan == "refined"],
            pd.read_csv(RESULTS / "basis_device.csv"),
            pd.read_csv(RESULTS / "path_device.csv"),
        ]
    )
    reference = records[(records.seed == 17) & records["style"].isin(STYLES)]
    if args.smoke:
        reference = reference[reference.key.isin(["wstate_n27_remove", "qft_n4_push"])]
    sizes = reference.groupby("key").inputs.max().sort_values(ascending=False)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        frame = pd.DataFrame(
            [row for group in pool.map(measure, sizes.index) for row in group]
        )
    fields = ["bits", "inputs", "outputs", "ff", "logic", "mhz"]
    index = ["key", "style"]
    pd.testing.assert_frame_equal(
        reference.set_index(index)[fields].sort_index(),
        frame.set_index(index)[fields].sort_index(),
        check_dtype=False,
    )
    frame["jobs"] = args.jobs
    print(frame.groupby("style")[["logic", "generate_s", "map_s"]].sum())
    if not args.smoke:
        name = RESULTS / "mapping_time.csv"
        frame.to_csv(name.with_suffix(".tmp"), index=False)
        name.with_suffix(".tmp").replace(name)


if __name__ == "__main__":
    main()
