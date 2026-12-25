"""Rebuild paired hardware and compiler comparisons from the archived files."""

import json

import pandas as pd

from benchmarks import ROOT

RESULTS = ROOT / "results"


def registered():
    data = pd.read_csv(RESULTS / "final_device.csv")
    changes = pd.read_csv(RESULTS / "lifetime_device.csv")
    wait = pd.read_csv(RESULTS / "lifetime.csv")
    changed = set(wait.key[wait.refined > wait.both_cap])
    assert set(changes.key) == changed
    # An unchanged longest wait retains exactly the preceding time vector.
    for row in wait.itertuples():
        if row.key not in changed:
            r = json.loads((RESULTS / "residence" / (row.key + ".json")).read_text())
            assert json.loads(row.both_times) == r["times"]
    keep = (data.plan == "late") | ~data.key.isin(changed)
    combined = pd.concat(
        [data[keep], changes.assign(plan="refined")], ignore_index=True
    )
    assert (combined.groupby(["plan", "style", "key"]).size() == 3).all()
    return combined


def fixed_feedthrough():
    direct = pd.read_csv(RESULTS / "direct.csv").set_index("key")
    final = pd.read_csv(RESULTS / "lifetime.csv").set_index("key")
    changed = {
        k
        for k in final.index
        if json.loads(final.at[k, "both_times"]) != json.loads(direct.at[k, "times"])
    }
    routes = pd.read_csv(RESULTS / "direct_device.csv")
    repeated = pd.read_csv(RESULTS / "fixed_device.csv")
    assert set(repeated.key) == changed
    keep = (
        (routes.plan == "direct")
        & (routes["style"] == "sparse")
        & ~routes.key.isin(changed)
    )
    fixed = pd.concat([routes[keep], repeated], ignore_index=True).assign(
        plan="direct_fixed"
    )
    assert (
        set(fixed.key) == set(final.index) and (fixed.groupby("key").size() == 3).all()
    )
    return fixed


def devices():
    fixed = fixed_feedthrough()
    tapped = pd.read_csv(RESULTS / "tapped_device.csv")
    paired = fixed.merge(tapped, on=["key", "seed"], validate="one_to_one")
    assert len(paired) == len(fixed) == len(tapped)
    assert (paired.bits_x == paired.bits_y).all()
    balanced = pd.read_csv(RESULTS / "balanced_device.csv").assign(plan="refined")
    direct = pd.read_csv(RESULTS / "direct_device.csv")
    rows = pd.concat([registered(), balanced, direct, fixed, tapped], ignore_index=True)
    for _, subset in rows.groupby(["plan", "style"]):
        assert set(subset.key) == set(fixed.key)
        assert subset.groupby("key").seed.apply(sorted).tolist() == [
            [17, 29, 41]
        ] * len(set(fixed.key))
    return rows


def timing_comparison(rows):
    """Pair the rerouted designs with the same circuits at the original target."""
    rerouted = pd.read_csv(RESULTS / "timing_device.csv")
    path = pd.read_csv(RESULTS / "path_device.csv")
    original = pd.concat([rows[rows.plan == "refined"], path], ignore_index=True)
    assert (rerouted.target_mhz == 250).all() and (rerouted.plan == "lifetime").all()
    index = ["key", "style", "seed"]
    metrics = ["bits", "ff", "logic", "inputs", "outputs", "verified_wires"]
    previous = original.set_index(index, verify_integrity=True).sort_index()
    current = rerouted.set_index(index, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(
        previous[metrics], current[metrics], check_dtype=False
    )
    print(
        "Clock estimates changed at 250 MHz", int((previous.mhz != current.mhz).sum())
    )
    for name, frame in [("100 MHz", previous), ("250 MHz", current)]:
        paired = frame.groupby(["key", "style"])
        resources = paired[["ff", "logic"]].median().unstack()
        print("Placement target", name)
        for rule, estimate in [
            ("all seeds", paired.mhz.min()),
            ("median", paired.mhz.median()),
        ]:
            meets = estimate.unstack() >= 250
            print(rule, meets.sum().to_dict())
            for method in ("sparse", "path"):
                common = meets["shared"] & meets[method]
                print("Both prefix and", method, int(common.sum()))
                print(
                    resources.loc[common]
                    .sum()
                    .unstack()[["shared", method]]
                    .to_string()
                )


def basis_comparison(rows):
    """Compare five realizations of the same sequence of minimum widths."""
    extra = pd.concat(
        [
            pd.read_csv(RESULTS / name)
            for name in ("basis_device.csv", "path_device.csv")
        ]
    )
    assert set(extra["style"]) == {"plain", "stage", "path"}
    assert (extra.plan == "lifetime").all()
    fixed = rows[(rows.plan == "refined") & (rows["style"] != "shared")]
    all_rows = pd.concat([fixed, extra], ignore_index=True)
    by_design = all_rows.groupby(["key", "style"])
    assert len(by_design) == 74 * 5
    assert all(sorted(seeds) == [17, 29, 41] for seeds in by_design.seed.apply(list))
    assert (
        (all_rows.groupby("key")[["bits", "inputs", "outputs"]].nunique() == 1)
        .all()
        .all()
    )
    medians = by_design[["bits", "ff", "logic", "mhz", "outputs"]].median()
    print(
        medians.groupby("style").agg(
            {"bits": "sum", "ff": "sum", "logic": "sum", "mhz": "median"}
        )
    )
    for name in ("stage", "plain", "sparse"):
        delta = medians.xs(name, level="style") - medians.xs("path", level="style")
        print(name, "versus path, paired changes in logic cells")
        print(
            "Lower, same, higher with path:",
            (delta.logic > 0).sum(),
            (delta.logic == 0).sum(),
            (delta.logic < 0).sum(),
        )
    print(
        "Additional port checks",
        int(extra.groupby(["key", "style"]).outputs.first().sum()),
    )
    costs = pd.read_csv(RESULTS / "basis_costs.csv").set_index("key")
    expected = medians.xs("path", level="style").bits
    assert (costs.bits.sort_index() == expected.sort_index()).all()
    assert (costs.path <= costs.best_fixed).all()
    print(
        costs.sum().to_dict(),
        "strict reductions",
        (costs.path < costs.best_fixed).sum(),
    )


def mapping_cost():
    """Compare one preselected circuit with selecting by mapped area per pattern."""
    rows = pd.read_csv(RESULTS / "mapping_time.csv")
    assert rows.seed.eq(17).all() and rows.groupby("key").order.nunique().eq(5).all()
    cells = rows.pivot(index="key", columns="style", values="logic")
    assert cells.shape == (74, 5) and not cells.isna().any().any()
    best = cells.drop(columns="path").min(axis=1)
    print("Four mapped choices, shortest path:", best.sum(), cells.path.sum())
    diff = best - cells.path
    print(
        "Lower, same, higher with path:",
        (diff > 0).sum(),
        (diff == 0).sum(),
        (diff < 0).sum(),
    )
    print(rows.groupby("style")[["generate_s", "map_s"]].sum())
    baseline = rows[rows["style"] != "path"].groupby("key").map_s.sum()
    path = rows[rows["style"] == "path"].set_index("key")
    total = path.generate_s + path.map_s
    print("Mapping four, generating and mapping one (s):", baseline.sum(), total.sum())
    print("Paired median ratio:", (total / baseline).median())


def external_comparison():
    old = pd.read_csv(RESULTS / "ice.csv")
    new = pd.read_csv(RESULTS / "external_device.csv")
    assert set(old.key) == set(new.key) and len(new) == 21 * 2 * 3
    paired = pd.concat([old[old.plan == "joint"], new]).groupby(["key", "style"])
    assert (paired.size() == 3).all()
    print(
        paired[["logic", "mhz"]]
        .median()
        .groupby("style")
        .agg({"logic": "sum", "mhz": "median"})
    )


def released():
    rows = pd.read_csv(RESULTS / "released.csv")
    rows["best"] = rows[["native", "latest", "outcomes", "partial"]].min(axis=1)
    rows["gain"] = 100 * (1 - rows.bits / rows.best)
    rows["strict"] = rows.bits < rows.best
    seen = set()
    for i, row in rows.iterrows():
        file = f"{row.compiler}_{row.family}_{row.width}_{row.seed}.json"
        record = json.loads((ROOT / "data/compiled" / file).read_text())[row.schedule]
        signature = json.dumps([record[k] for k in ("edges", "release", "times")])
        rows.loc[i, "first"] = signature not in seen
        rows.loc[i, "defaulted"] = len(record.get("last_layer_defaults", [])) > 0
        seen.add(signature)
    return rows


def phase_comparison():
    key = ["family", "key", "depth", "interval"]
    cad = pd.read_csv(RESULTS / "cadence.csv")
    seeds = pd.read_csv(RESULTS / "reuse.csv")
    final = pd.read_csv(RESULTS / "phase_bounds.csv")
    assert not cad.duplicated(key).any()
    assert len(cad) == cad.drop_duplicates(key[:3]).depth.sum()
    data = seeds.merge(final, on=key, suffixes=("_graph", ""), validate="one_to_one")
    assert len(data) == len(seeds) == len(final)
    assert data.selected_graph.equals(data.graph)
    assert (data.lower <= data.selected).all() and (data.selected <= data.graph).all()
    assert (data.graph <= data.pool).all() and (data.pool <= data.baseline).all()
    checks = pd.read_csv(RESULTS / "reuse_checks.csv")
    cases = 0
    schedules = 0
    for row in checks.itertuples():
        minima = json.loads(row.minima)
        assert json.loads(row.bounds) == [[m, m] for m in minima]
        cases += len(minima)
        schedules += len(minima) * row.schedules
    print("Enumerated", len(checks), cases, schedules)
    print(
        "Intervals, certified, improved",
        len(data),
        sum(data.selected == data.lower),
        sum(data.selected < data.graph),
    )
    for family, subset in data.groupby("family"):
        fixed = cad[cad.family == family].sort_values(key)
        rises = fixed[fixed.groupby("key").final.diff() > 0]
        print(
            family,
            "intervals, increases, inputs",
            len(fixed),
            len(rises),
            rises.key.nunique(),
        )
        columns = ["baseline", "final", "pool", "graph", "selected", "lower"]
        for period in (1, 2, 4, None):
            sample = subset[subset.interval == subset.depth.clip(upper=period)]
            assert len(sample) == subset.key.nunique()
            print(
                period or "serial",
                sample[columns].sum().to_dict(),
                "wins, optimal",
                sum(sample.selected < sample.baseline),
                sum(sample.selected == sample.lower),
            )
    serial = data[(data.family == "windows") & (data.depth == data.interval)]
    upstream = released()
    labels = [
        "_".join(map(str, (r.compiler, r.family, r.width, r.seed, r.schedule)))
        for r in upstream.itertuples()
    ]
    unique = serial.set_index("key").loc[
        [label for label, keep in zip(labels, upstream["first"], strict=True) if keep]
    ]
    print(
        "Distinct traces",
        len(unique),
        unique[columns].sum().to_dict(),
        sum(unique.selected < unique.baseline),
    )
    intervals = pd.read_csv(RESULTS / "intervals.csv").sort_values(key)
    assert len(intervals) == len(cad) and not intervals.duplicated(key).any()
    assert (intervals.lower <= intervals.selected).all()
    assert intervals.previous.equals(
        intervals.groupby(["family", "key"]).selected.shift()
    )
    assert (intervals.forced == (intervals.lower > intervals.previous)).all()
    for family, group in intervals.groupby("family"):
        forced = group[group.forced]
        print(
            family,
            "transitions, forced, inputs, exact",
            group.previous.count(),
            len(forced),
            forced.key.nunique(),
            sum(group.lower == group.selected),
        )
    search = pd.read_csv(RESULTS / "phase_search.csv")
    gaps = data[data.lower < data.selected]
    check = gaps.merge(search, on=key, suffixes=("_before", ""), validate="one_to_one")
    assert len(check) == len(gaps) == len(search)
    assert check.prior_lower.equals(check.lower_before) and check.prior.equals(
        check.selected_before
    )
    assert (check.lower >= check.prior_lower).all() and (
        check.selected <= check.prior
    ).all()
    assert (check.lower <= check.selected).all()
    after = data.set_index(key).copy()
    after.update(search.set_index(key)[["lower", "selected"]])
    after = after.reset_index()
    print(
        "Search cases, improved, certified totals, remaining gap",
        len(check),
        sum(check.selected < check.prior),
        sum(after.lower == after.selected),
        sum(after.selected - after.lower),
    )
    for family, group in after.groupby("family"):
        seq = group[group.interval == group.depth]
        print(
            family,
            "serial after search, baseline, selected, lower, wins, certified",
            seq.baseline.sum(),
            seq.selected.sum(),
            seq.lower.sum(),
            sum(seq.selected < seq.baseline),
            sum(seq.lower == seq.selected),
        )
        if family == "windows":
            deduplicated = seq[seq.key.isin(unique.index)]
            print(
                "Distinct traces after search",
                len(deduplicated),
                deduplicated.selected.sum(),
                sum(deduplicated.selected < deduplicated.baseline),
            )


def shared_hardware():
    folded = pd.read_csv(RESULTS / "folded_device.csv")
    group = folded.groupby(["key", "period", "style"], as_index=False)
    assert (group.seed.nunique().seed == 3).all()
    med = group.median(numeric_only=True)
    assert len(folded) == 3 * len(med)
    print("Folded designs and checked outputs", len(med), int(med.checked.sum()))
    for period in (2, None):
        subset = med[med.period == (period or med.depth)].copy()
        subset["meets"] = subset.mhz >= 100
        print(
            period or "serial",
            subset.groupby("style").agg(
                {
                    "bits": "sum",
                    "ff": "sum",
                    "logic": "sum",
                    "mhz": "median",
                    "meets": "sum",
                }
            ),
        )
    for variant in ("narrow", "onehot", "confirm"):
        sample = pd.read_csv(RESULTS / f"folded_{variant}.csv")
        assert len(sample) == 6 and sample.groupby("key").seed.nunique().eq(3).all()
        print(variant, sample.groupby("key").mhz.agg(["min", "median", "max"]))
    replay = pd.read_csv(RESULTS / "photonic.csv")
    assert replay.groupby("program").profile.nunique().eq(1).all()
    assert (replay.serial == 2 * replay.lanes).all()
    print(
        "Original logic bits checked",
        replay.drop_duplicates("program").checked_bits.sum(),
    )
    for variant in ("device", "planes", "feedback", "advance"):
        frame = pd.read_csv(RESULTS / f"frame_{variant}.csv")
        circuits = frame.groupby(["key", "style"]).median(numeric_only=True)
        assert circuits.groupby("style").checked.sum().eq(85980).all()
        print(variant, circuits.loc["prog64", ["ff", "logic", "mhz"]])


if __name__ == "__main__":
    phase_comparison()
    shared_hardware()
    designs = devices()
    medians = designs.groupby(["plan", "style", "key"]).median()
    print(
        medians.groupby(["plan", "style"]).agg(
            {"bits": "sum", "ff": "sum", "logic": "sum", "mhz": "median"}
        )
    )
    print("Verified port functions", int(medians.outputs.sum()))
    timing_comparison(designs)
    basis_comparison(designs)
    mapping_cost()
    external_comparison()
    df = released()
    cols = [
        "native",
        "latest",
        "outcomes",
        "partial",
        "best",
        "shared",
        "bits",
        "strict",
    ]
    print(df.groupby(["compiler", "schedule"])[cols].sum().to_string())
    print(df.groupby("family")[cols].sum().to_string())
    for subset in [df, df[df["first"]], df[~df["defaulted"].astype(bool)]]:
        print(
            len(subset),
            subset[cols].sum().to_dict(),
            "paired median",
            subset.gain.median(),
        )
