# Scheduling Adaptive Quantum Measurements for Minimum Classical Controller Storage

This repository contains the schedule optimizer, interval circuit generator, and numerical results. It targets fully spatial controllers whose outcomes pass through registers before being read. The storage objective counts the sum of internal register widths. A separate optimization minimizes the number of qubits carried between rounds at the minimum classical storage cost. Device measurements in the results are estimates from synthesis, placement, routing and static timing analysis.

## Inspect the recorded experiments

Use Python 3.11 in an activated virtual environment. Run commands at the repository root with Python assertions enabled. Generating the figures and numerical tables uses the stored schedules and output files.

~~~sh
python -m pip install -r requirements.txt
python src/plot.py
python src/tables.py
~~~

The public [QASMBench](https://github.com/pnnl/QASMBench) sources are identified by revision, path and checksum in `data/qasm/manifest.csv`. The downloader checks them against that manifest. Files in `data/patterns` hold the extracted control domains. The two modes `push` and `remove` retain and eliminate Pauli measurements, respectively. The `joint` placement is the first classical optimum. The optional waiting-time refinement has its own schedule.

## Small run

~~~sh
python src/benchmarks.py --smoke
python src/patterns.py --smoke
python src/crosscheck.py --smoke
python src/evaluate.py --smoke --jobs 2
python src/frontends.py --smoke
python src/residence.py --smoke
python src/check_residence.py --smoke
python src/tradeoff.py --smoke
python src/arithmetic.py --smoke
python src/route.py --smoke
python src/route.py --ice --smoke
python src/verify_pipeline.py --smoke
~~~

The first placement run can take extra time to initialize the circuit tools. The scheduling library of Ruh and Devitt is called in its time-optimal path mode. Both reference front ends use the same measurement domains.

## Full experiments

A fresh run can use a separate working copy containing `src`, the manifest and the dependency list. The programs reuse existing pattern files and completed scheduling and routing records. For a full rerun from the published tree, move the cached `data/patterns`, `results/certified` and `results/residence` directories outside the working copy first. Rerunning the hardware flows also reuses any local `results/synthesis` and `results/ice40` directories. Keep a separate copy of the archived results when comparing timings.

~~~sh
python src/benchmarks.py
python src/patterns.py
python src/evaluate.py --jobs 5
python src/crosscheck.py
python src/frontends.py
python src/residence.py
python src/check_residence.py
python src/tradeoff.py
python src/arithmetic.py
python src/route.py --jobs 3
python src/route.py --ice --jobs 3
python src/verify_pipeline.py
python src/plot.py
python src/tables.py
~~~

## Files in results

- `certified.csv` gives six placements per pattern, their internal bits, operation counts, peak demands and lower bounds. The companion directory stores all placement vectors.
- `diagnostic.csv` gives the latest-schedule marginal tests. `exhaustive.csv` records the four-vertex enumeration. `upstream.csv` gives the two upstream schedules and the live-qubit comparison.
- `residence.csv` reports waiting time before and after refinement, its bound and the optimum with unrestricted classical storage. `residence_checks.csv` gives the independent live-set verification and enumerated cases.
- `tradeoffs.csv` gives the schedule at each vertex of the lower convex envelope of storage and waiting time for each pattern. Rows are ordered by increasing register count. The optimizer checks each supporting line with integer bounds and enumerates small instances. The second plot in the supplement figure sums changes at a common price across patterns.
- `adders.csv` records the five library constructions at each width. Comparisons use the same circuit within each row.
- `mapping.csv` and `ice.csv` give the device estimates by design and seed. The iCE40 count combines logic and registers. `pipeline.csv` gives the number of checked functions in each clocked netlist. Each record in the two device files identifies one routing run.
