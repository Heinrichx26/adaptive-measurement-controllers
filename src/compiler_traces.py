"""Export release layers and typed dependencies from the DC-MBQC artifact."""

import argparse
import hashlib
import io
import json
import random
import sys
import zipfile
from contextlib import redirect_stdout
from pathlib import PurePosixPath
from unittest.mock import patch

import networkx as nx
import numpy as np
import requests

from benchmarks import ROOT

REVISION = "b2f798f6a91711efb661eff594579362e3029a79"
ARCHIVE = "43865564cb1e9174c4d2b3a2c7f8d474bf90a31c447b1adfe514eec70f8163f7"
UPSTREAM = ROOT / "src/vendor/dcmbqc"


def fetch():
    url = "https://codeload.github.com/qfcwj/DC-MBQC/zip/" + REVISION
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != ARCHIVE:
        raise ValueError("Unexpected upstream archive digest")
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        for name in z.namelist():
            rel = PurePosixPath(name).relative_to("DC-MBQC-" + REVISION)
            if ".." in rel.parts or rel.is_absolute():
                raise ValueError(rel)
            if rel.suffix == ".py" or rel.name in (
                "LICENSE",
                "LICENSE_METIS.txt",
                "metis.dll",
            ):
                path = UPSTREAM / rel
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(z.read(name))


def snapshot(graph, release, expected=None):
    assert set(release) == set(graph.nodes)
    order = list(nx.topological_sort(graph))
    times = {}
    for v in order:
        times[v] = max([release[v]] + [times[i] + 1 for i in graph.predecessors(v)])
    if expected is not None:
        assert times == expected
    # Number events by time, then by the original identifiers, starting at zero.
    order.sort(key=lambda v: (times[v], v))
    idx = {v: k for k, v in enumerate(order)}
    first = min(release.values())
    edges = sorted(
        (idx[i], idx[j], data["dependency"]) for i, j, data in graph.edges(data=True)
    )
    assert all(tag in ("x", "z") for _, _, tag in edges)
    return dict(
        vertices=order,
        edges=edges,
        release=[release[i] - first for i in order],
        times=[times[i] - first for i in order],
    )


def distributed(schedule):
    from dqc.required_lifetime_calculation import ScheduleAnalyzer

    problem = schedule.problem
    assert problem.c_measure == 0
    release = {}
    for v, data in problem.dgraph.nodes(data=True):
        layer = data["compile_layer"]
        assert layer >= 0
        net = problem.get_net_from_legacy(data["partition"], layer)
        release[v] = schedule.mapping[net]
    return snapshot(
        problem.dgraph, release, ScheduleAnalyzer(problem, schedule)._dnode_mtimes
    )


def oneadapt(bench, width, seed):
    import experiment_one_adapt as experiment

    # Keep the upstream partitioner, mapper and both schedulers intact. Observe
    # the graph and schedule objects before the experiment reduces them to scalars.
    records = {}
    layers = []
    mapping = experiment.run_oneadapt_mapping
    baseline = experiment.baseline_scheduling
    iterative = experiment.iterative_scheduling

    def observe_mapping(*a, **kw):
        result = mapping(*a, **kw)
        layers.append(result)
        return result

    def observe_list(*a, **kw):
        result = baseline(*a, **kw)
        records["list"] = distributed(result)
        return result

    def observe_iterative(*a, **kw):
        result = iterative(*a, **kw)
        records["iterative"] = distributed(result)
        graph = result.problem.dgraph
        first = layers[0]
        last = len(first.raw_net_lists) - 1
        missing = [
            v for v, data in graph.nodes(data=True) if data["rs"] not in first.layer_map
        ]
        release = {
            v: first.layer_map.get(data["rs"], [last])[0]
            for v, data in graph.nodes(data=True)
        }
        records["single"] = snapshot(graph, release)
        records["single"]["last_layer_defaults"] = missing
        return result

    with patch.multiple(
        experiment,
        run_oneadapt_mapping=observe_mapping,
        baseline_scheduling=observe_list,
        iterative_scheduling=observe_iterative,
    ):
        experiment.run_once(
            experiment.BENCH_MAP[bench], width, [7, 7], 2, rng_state=seed, verbose=True
        )
    assert set(records) == {"single", "list", "iterative"} and len(layers) == 3
    return records


def oneq(bench, width, seed):
    import experiment_one_q as experiment

    random.seed(seed)
    rs = experiment.generate_resource_state(4, draw=0, shape="star")
    gs = experiment.generate_graph_state(experiment.BENCH_MAP[bench], nqubit=width)
    dg = experiment.determine_dependency(gs)
    fg, dg = experiment.fusion_dynamic_general(gs, rs, dg)
    _, _, single = experiment.compile([fg], [dg], dg, rs, [7, 7])
    release = nx.get_node_attributes(single, "compile_layer")
    records = {"single": snapshot(single, release)}
    parts, subgraphs, connectors = experiment.adaptive_partition(fg, dg, 2)
    lists, parts, dg = experiment.compile(parts, subgraphs, dg, rs, [7, 7])
    inputs = (connectors, parts, lists, dg)
    records["list"] = distributed(
        experiment.baseline_scheduling(*inputs, num_bound=3.5)
    )
    records["iterative"] = distributed(
        experiment.iterative_scheduling(*inputs, num_bound=3.5)
    )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    sys.path.insert(0, str(UPSTREAM / "scripts"))
    folder = ROOT / "data" / ("compiled_trial" if args.smoke else "compiled")
    folder.mkdir(exist_ok=True)
    for method in (oneadapt, oneq):
        for bench in ("qft", "qaoa", "vqe", "rca"):
            for width in [4] if args.smoke else [4, 7, 10]:
                for seed in [17] if args.smoke else [17, 29, 41]:
                    key = f"{method.__name__}_{bench}_{width}_{seed}"
                    file = folder / (key + ".json")
                    if file.exists() and not args.smoke:
                        continue
                    log = io.StringIO()
                    np.random.seed(seed)
                    try:
                        with redirect_stdout(log):
                            records = method(bench, width, seed)
                    except Exception:
                        print(key, log.getvalue()[-350:])
                        raise
                    file.write_text(json.dumps(records, separators=(",", ":")))
                    print(
                        key, [len(r["vertices"]) for r in records.values()], flush=True
                    )


if __name__ == "__main__":
    main()
