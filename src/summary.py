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


if __name__ == "__main__":
    medians = devices().groupby(["plan", "style", "key"]).median()
    print(
        medians.groupby(["plan", "style"]).agg(
            {"bits": "sum", "ff": "sum", "logic": "sum", "mhz": "median"}
        )
    )
    print("Verified port functions", int(medians.outputs.sum()))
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
