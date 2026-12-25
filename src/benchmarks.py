"""Pinned public programs for classical measurement control compilation."""

import argparse
import csv
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "qasm"
REVISION = "357b942396d5c2b7cbc1c229c585a6ef5ccaebac"
SMALL = """adder_n4 adder_n10 basis_change_n3 basis_trotter_n4 dnn_n2 dnn_n8
fredkin_n3 grover_n2 hhl_n7 hhl_n10 hs4_n4 inverseqft_n4 ising_n10
linearsolver_n3 pea_n5 qaoa_n3 qaoa_n6 qft_n4 qpe_n9 quantumwalks_n2
sat_n7 shor_n5 toffoli_n3 variational_n4 vqe_n4 vqe_uccsd_n4 vqe_uccsd_n6
vqe_uccsd_n8 wstate_n3""".split()
MEDIUM = """bigadder_n18 bwt_n21 cc_n12 dnn_n16 factor247_n15 ising_n26
knn_n25 multiplier_n15 multiply_n13 qf21_n15 qft_n18 qram_n20 sat_n11
seca_n11 square_root_n18 swap_test_n25 vqe_n24 wstate_n27""".split()
SMOKE = ["qft_n4", "ising_n10", "vqe_uccsd_n4", "adder_n4"]


def fetch(name):
    tier = "small" if name in SMALL else "medium"
    path = SOURCE / (name + ".qasm")
    url = f"https://raw.githubusercontent.com/pnnl/QASMBench/{REVISION}/{tier}/{name}/{name}.qasm"
    if not path.exists():
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=20)
                r.raise_for_status()
                if b"qreg " not in r.content:
                    raise ValueError(url)
                path.write_bytes(r.content)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    return (name, tier, hashlib.sha256(path.read_bytes()).hexdigest(), url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    SOURCE.mkdir(exist_ok=True)
    target = SOURCE / "manifest.csv"
    if target.exists():
        with target.open(encoding="utf8") as f:
            expected = {row["name"]: row["sha256"] for row in csv.DictReader(f)}
    else:
        expected = {}
    with ThreadPoolExecutor(5) as pool:
        manifest = list(pool.map(fetch, SMOKE if args.smoke else SMALL + MEDIUM))
    for name, _, checksum, _ in manifest:
        if expected and expected.get(name) != checksum:
            raise ValueError("Source checksum mismatch for " + name)
    if not args.smoke:
        (SOURCE / "manifest.csv").write_text(
            "name,tier,sha256,url\n"
            + "".join(",".join(row) + "\n" for row in manifest),
            encoding="utf8",
        )
    print(len(manifest), "programs checked")
