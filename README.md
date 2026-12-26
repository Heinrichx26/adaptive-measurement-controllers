# Scheduling Adaptive Quantum Measurements for Minimum Classical Controller Storage

This repository contains schedules, circuit generators and experimental results for classical feedback in measurement-based quantum computing. Independent computations start every I clocks, and each takes D rounds. A full pipeline (I = 1) pays the sum of register widths. For shared storage the largest sum of simultaneous widths determines capacity. The compiler optimizes full pipelines exactly and uses phase-specific bounds, threshold rounding and branching for shared banks. A lower bound above the capacity of a faster feasible schedule certifies that reducing the launch rate increases the minimum storage. A shortest path selects the register contents at each stage. Hardware results use logic simulation, synthesis, placement, routing and static timing analysis.

## License and data sources

The [MIT license](LICENSE) covers the original software in `src/`. The [QASMBench inputs](https://github.com/pnnl/QASMBench), the [distributed photonic compiler](https://github.com/qfcwj/DC-MBQC) and the [photonic controller design](https://gitlab.com/johnrscott/mbqc-fpga) retain their respective terms. The input manifest and the commands below identify the revisions used in the study.

## Inspect the recorded experiments

Use Python 3.11 in an activated virtual environment. Run commands at the repository root with Python assertions enabled. Generating the figures and numerical tables uses the stored schedules and output files.

~~~sh
python -m pip install -r requirements.txt
python src/summary.py
python src/plot.py
python src/tables.py
~~~

The public [QASMBench](https://github.com/pnnl/QASMBench) sources are identified by revision, path and checksum in `data/qasm/manifest.csv`. The downloader checks them against that manifest. Files in `data/patterns` hold the extracted control domains. The two modes `push` and `remove` retain and eliminate Pauli measurements, respectively. The `joint` placement is the first classical optimum. The optional waiting-time refinement has its own schedule.

## Small run

Run these checks in the published tree. Some checks use the included full schedules. The benchmark command retrieves the public assembly inputs for regenerating resource graphs. Run the full benchmark download before the waiting-time checks, which use programs outside the small benchmark subset.

~~~sh
python src/benchmarks.py --smoke
python src/patterns.py --smoke
python src/crosscheck.py --smoke
python src/evaluate.py --smoke --jobs 2
python src/benchmarks.py
python src/frontends.py --smoke
python src/residence.py --smoke
python src/check_residence.py --smoke
python src/tradeoff.py --smoke
python src/arithmetic.py --smoke
python src/lifetime.py --smoke --jobs 2
python src/wait_curve.py --smoke --jobs 2
python src/feedthrough.py --smoke --jobs 2
python src/released.py --smoke --jobs 2
python src/route.py --smoke
python src/route.py --ice --smoke
python src/verify_pipeline.py --smoke
python src/full_device.py --smoke --jobs 2
python src/full_device.py --tapped --smoke --jobs 2
python src/full_device.py --timing --smoke --jobs 2
python src/full_device.py --basis --smoke --jobs 2
python src/check_bases.py --smoke
python src/full_device.py --path --smoke --jobs 2
python src/full_device.py --external --smoke --jobs 2
python src/mapping_time.py --smoke --jobs 2
~~~

The first placement run can take extra time to initialize the circuit tools. The scheduling library of Ruh and Devitt is called in its time-optimal path mode. Both reference front ends use the same measurement domains.

## Photonic compiler inputs

The 72 JSON files in data/compiled contain the typed edges, release times and three schedules for each generated input. The optimizer builds one parity per target and incoming dependency type, fixes the sinks and bounds each wait from release by the original maximum. These records suffice to run the comparison on any supported platform.

To regenerate the inputs on Windows, use the authors' [distributed compiler artifact](https://github.com/qfcwj/DC-MBQC/tree/b2f798f6a91711efb661eff594579362e3029a79). The first command checks the archive digest and extracts the Python modules and the included METIS library locally. The artifact supplies the OneQ and OneAdapt implementations. Each uses a single processor and two distributed scheduling policies. The trial writes to data/compiled_trial. Full collection reuses existing data/compiled records, so choose a fresh working copy without these files for regeneration.

~~~sh
python src/compiler_traces.py --fetch --smoke
python src/released.py --smoke
python src/compiler_traces.py
python src/released.py --jobs 3
~~~

## Register reuse and the photonic controller

The following commands use the published schedules and typed compiler traces. Use an activated environment with the dependencies above. The small runs verify direct enumeration, the phase bounds and circuit generation. Full runs regenerate the schedule and device tables. The two largest serial prefix circuits can take several minutes per routing seed. Reduce the job count to limit CPU and memory usage.

~~~sh
python src/check_reuse.py --smoke
python src/cadence.py --smoke --jobs 2
python src/reuse.py --smoke --jobs 2
python src/phase_bound.py --smoke --jobs 2
python src/phase_search.py --smoke --jobs 2
python src/intervals.py --smoke --jobs 2
python src/folded.py --smoke --jobs 2
python src/folded.py --variant onehot --smoke --jobs 2
~~~

The independent hardware check uses the [photonic controller of Scott and Balram](https://doi.org/10.1109/TQE.2022.3175587). In a fresh copy, put Git, GHDL 6.1.0 and the GNU C++ compiler (tested with 13.2, C++20) on the path. Run the following from the repository root. The clone supplies the six qubit logic entities, two memory images and original C++ program generator. The replay also uses the instruction and response sequence in Table 4 of that paper. The hardware testbench drives the measurement and correction edges. The single-clock area and timing comparisons use separate Verilog implementations specialized to each fixed program. The third-party checkout stays under the ignored literature directory.

~~~sh
git clone https://gitlab.com/johnrscott/mbqc-fpga.git data/literature/scott_mbqc
git -C data/literature/scott_mbqc checkout --detach fde787d174df325718752c313dfc19722034f912
python src/photonic.py --smoke
python src/frame_device.py --feedback --smoke
~~~

## Full experiments

A fresh run uses `src`, `data/qasm/manifest.csv`, `data/compiled` and the dependency list. The programs reuse the compiled patterns in `data/patterns` and cached computations in `results/certified`, `results/residence`, `results/lifetime`, `results/synthesis` and `results/ice40`. For a fresh run from the published tree, start with an empty `results` directory and regenerate `data/patterns`. Keep the archived outputs in a separate copy for comparison.

~~~sh
python src/benchmarks.py
python src/patterns.py
python src/evaluate.py --jobs 5
python src/crosscheck.py
python src/frontends.py
python src/residence.py
python src/check_residence.py
python src/lifetime.py --jobs 3
python src/wait_curve.py --jobs 3
python src/feedthrough.py --jobs 3
python src/released.py --jobs 3
python src/tradeoff.py
python src/arithmetic.py
python src/route.py --jobs 3
python src/route.py --ice --jobs 3
python src/verify_pipeline.py
python src/full_device.py --jobs 3
python src/full_device.py --lifetime --jobs 3
python src/full_device.py --balanced --jobs 3
python src/full_device.py --direct --jobs 3
python src/full_device.py --fixed --jobs 3
python src/full_device.py --tapped --jobs 3
python src/full_device.py --timing --jobs 3
python src/full_device.py --basis --jobs 3
python src/check_bases.py
python src/full_device.py --path --jobs 3
python src/full_device.py --external --jobs 3
python src/mapping_time.py --jobs 4
python src/cadence.py --jobs 3
python src/reuse.py --jobs 3
python src/phase_bound.py --jobs 3
python src/phase_search.py --jobs 3
python src/intervals.py --jobs 3
python src/check_reuse.py
python src/folded.py --jobs 3
python src/folded.py --variant narrow --jobs 3
python src/folded.py --variant onehot --jobs 3
python src/folded.py --variant confirm --jobs 3
python src/photonic.py
python src/frame_device.py
python src/frame_device.py --planes
python src/frame_device.py --feedback
python src/frame_device.py --advance
python src/summary.py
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
- lifetime.csv gives the independently shortest maximum wait, the two optima under storage and total-wait constraints, and the time vectors. wait_curve.csv gives the least total wait and a verified bound at every integer cap for the eight patterns with conflicting objectives.
- direct.csv and direct_checks.csv cover the feedthrough optimization and exhaustive four-vertex checks. released.csv reports 216 release-constrained schedules, four baselines and their storage values.
- final_device.csv records the latest and total-wait-optimal schedules. For the 12 changed schedules, lifetime_device.csv supplies the final registered rows. balanced_device.csv contains the basis search with a fan-in penalty.
- direct_device.csv contains the latest and optimized feedthrough placements. fixed_device.csv adds the 14 cases where the final registered times differ from those in direct_device.csv. tapped_device.csv implements direct reads on the original accumulator updates. The summary merges only matching schedules and checks three seeds per design. The nine implementations on all 74 patterns yield 1,998 routes.
- timing_device.csv contains 888 additional routes of the registered prefix, sparse, balanced and shortest-path implementations at a 250 MHz placement target. The summary pairs each design with its original 100 MHz run, verifies the resource counts and reports the resources of controllers meeting the same clock constraint.
- basis_device.csv compares two more minimum-state realizations at the same final measurement times. The stage basis greedily minimizes the sum of update input counts among independent partial requests, given the preceding basis. The plain interval realization takes the better elimination direction by operation count before any changes of basis. These 148 designs add 444 routes at 100 MHz.
- basis_costs.csv gives the operation counts for each implementation, the best of seven fixed constructions and the shortest path through the stage bases. Each edge prices the update from the previous basis and all reads at that stage. The check enumerates all distinct ordered basis sequences when there are at most 4,096 possibilities.
- path_device.csv gives the 222 shortest-path routes on the full ECP5 set at 100 MHz. Together with the nine initial variants and the two basis controls, this gives 12 designs per pattern. external_device.csv adds 126 routes for the greedy and shortest-path circuits on the 21 iCE40 patterns at the first storage optimum.
- mapping_time.csv records a separate run for each of the five minimum-width circuits on every final schedule. Each worker generates and maps the five circuits in a reproducibly shuffled order, bypassing saved mapping results. The target is 100 MHz with routing seed 17. The script checks the counts and frequency against the corresponding original run. The summary compares the aggregate elapsed time of generating and mapping the shortest-path circuit with the mapping time alone for four alternatives. Timings depend on the machine and the number of workers.
- `cadence.csv` records all 6,880 fixed-schedule interval cases. `reuse.csv` records the initial alternatives, layered graph and bound at intervals 1, 2, 4 and D (capped at D, duplicates counted once). `phase_bounds.csv` contains the threshold schedule and lower bound for each of the 1,088 problems. The graph and phase programs use identical inputs. `reuse_checks.csv` lists enumerated optima and phase bounds on the small graphs.
- `phase_search.csv` gives an additional search on every open gap. Each child fixes a completion indicator. The search shares valid inequalities across nodes, converts solver multipliers to integer weights and evaluates each bound over the current box. Every new schedule is independently evaluated. Each case gets up to 256 separation passes, with 4,000 simplex iterations per solve and one retry from a fresh basis. If the retry stalls, the search returns the last verified bounds. Hardware comparisons use the schedules in `phase_bounds.csv`.
- `intervals.csv` tests all adjacent initiation intervals using the original four alternatives, the pipeline schedule and schedules from `phase_bounds.csv`. The zero-based candidate column indexes these schedules in that order. A forced increase means the new lower bound exceeds the preceding feasible capacity.
- `folded_device.csv` compares equal prefixes and the shortest path at identical schedules for I = 2 and I = D. Phase-controlled register banks use time-multiplexed ports. The 39-round and 21-round serial pairs with the largest prefix logic costs use common XOR-pair factoring on both circuits. The `folded_narrow.csv` and `folded_onehot.csv` variants respectively restrict the lookup table size and change the phase encoding on these two path circuits. `folded_confirm.csv` evaluates the selected mappings with three new routing seeds.
- `photonic.csv` reports two observation conventions per program using the same simulation runs. Count checked bits once per program. The four `frame_*.csv` tables compare instruction selection, input masks, single-cycle feedback and control decoded one cycle early. The bits column describes the source architecture before synthesis. The ff and logic columns count mapped resources including the register shell. The affine checks cover the timed outputs of each variant once before the three routes.
