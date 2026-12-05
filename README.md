# Twin-guided edge-cloud offloading of LLM inference requests

LLM requests of two classes, code completion and chat, arrive at an edge GPU. Each request is served on the edge
or sent to a cloud GPU. A digital twin of the edge estimates arrival rates, request lengths, edge speed and
network delay from what the system observes, and solves a constrained Markov decision problem: minimize cloud cost
subject to at least 90% SLO attainment per class, or, where 90% cannot be met, reach the highest attainment first.
ADWIN detectors decide when the twin rebuilds its policy.

LLM requests stay on the edge for seconds after admission. When conditions change, requests already running and
requests admitted before the change is detected keep missing their SLO after the twin is rebuilt. On each alarm
the twin can rescue running requests: it scores each one's chance of missing its TPOT SLO with a remaining-length
model learned from past requests, and moves the best ones per cloud dollar to the cloud by re-prefill, within a
budget. The analysis splits the extra SLO misses after a change into these three cohorts.

The workload is the Azure LLM inference trace 2024. SLOs come from DistServe. Every latency in the simulator is
measured with vLLM on real GPUs. `PARAMETERS.md` lists every number and its source.

## Structure

```
twinoff/
  config.py      parameters and service classes
  trace.py       Azure trace download, cache, thinning
  profile.py     measured latency tables, noise, slowdown, RTT sampler
  system.py      edge and cloud system built from the profiles
  simulator.py   event simulator of the edge (processor-shared decode) and the cloud
  cmdp.py        two-stage linear program of the constrained birth-death model
  twin.py        estimate, model tables, fixed point, policy evaluation and selection
  rescue.py      remaining-length model and rescue selection
  detect.py      ADWIN monitors on probability-integral-transformed streams
  controller.py  static, periodic, ADWIN and oracle twins, greedy rule, edge first, cloud only
  metrics.py     attainment, hourly bins, cost, twin accuracy
  experiment.py  settings, seeds, one run
  stats.py       bootstrap intervals, Wilcoxon, Holm
  bench.py       vLLM server control and streaming client
scripts/
  prepare_trace.py      download and cache the trace
  measure_llm.py        edge and cloud latency profiles with vLLM
  gpu_load.py           co-located GPU job for the slowdown profile
  measure_rtt.py        round-trip time to the cloud region
  validate_simulator.py replay one hour on the real edge server and compare with the simulator
  run_experiments.py    all runs, sharded
  analyze.py            summary, tests, RESULTS.md
  figures.py            paper figures
tests/                  unit and end-to-end tests on synthetic fixtures
config/params.yaml      all parameters with sources
PARAMETERS.md           sources and rules for every parameter
```

## Methods

| Method | What it does |
|---|---|
| static | Twin built once from the first day, never updated |
| periodic | Twin rebuilt at fixed intervals; as many rebuilds as the ADWIN twin made in the same run |
| adwin | Twin rebuilt when any of nine ADWIN monitors detects a change; each estimate uses the data since its last change |
| oracle | Twin rebuilt at the same times as the ADWIN twin, but from the true future data of each interval |
| greedy | Edge if the request can meet its TTFT there and the edge is below its TPOT cap, otherwise cloud |
| edge_first | Edge whenever the KV cache has room |
| cloud_only | Always cloud |
| adwin_rescue_twin@f | ADWIN twin; on each alarm, rescue chosen by expected SLO gain per cloud dollar, counting the capacity freed for the other requests |
| adwin_rescue_all@f | ADWIN twin; on each alarm, rescue running requests from the most at risk down, until the budget is spent |
| adwin_rescue_risk@f | ADWIN twin; on each alarm, rescue only requests whose expected TPOT on the edge is above the SLO |

`f` is the budget per alarm as a fraction of the expected cost of rescuing every running request that can still
meet its SLO.

## Setup

Python 3.10 or newer. The simulation runs on CPU.

```
pip install -r requirements.txt
pip install -e .
pytest
python scripts/prepare_trace.py
```

`prepare_trace.py` downloads the two week-long CSV files (about 1.8 GB) and writes `data/trace/` and
`data/trace_stats.json`. The measurement scripts need only `data/trace_stats.json`, which is part of the
repository.

## Measurements on the GPUs

Install vLLM 0.34.0 on each GPU machine with `pip install -r requirements-measure.txt`.

1. Edge laptop, with the co-located job for the slowdown profile:

   ```
   python scripts/measure_llm.py --role edge --background
   ```

2. Lab GPU (cloud):

   ```
   python scripts/measure_llm.py --role cloud
   ```

3. Round-trip time from the edge site, 24 hours:

   ```
   python scripts/measure_rtt.py
   ```

Copy `profiles/edge/`, `profiles/cloud/` and `profiles/rtt.csv` into the repository. Server flags can be added
with `--server-arg=--gpu-memory-utilization=0.8`, for example when the laptop GPU also drives a display.

4. Simulator check on the edge laptop, after all three profiles exist:

   ```
   python scripts/validate_simulator.py
   ```

## Several edge GPUs

Set `TWINOFF_EDGE` to a short name for each edge laptop. The edge profile then goes to `profiles/edge_<name>/`,
the results to `results/<name>/`, the figures to `figures/<name>/` and the report to `results/<name>/RESULTS.md`.
The cloud profile in `profiles/cloud/` and `profiles/rtt.csv` are shared by all edges.

```
TWINOFF_EDGE=tharun python scripts/measure_llm.py --role edge --background
TWINOFF_EDGE=tharun python scripts/run_experiments.py all
TWINOFF_EDGE=tharun python scripts/analyze.py
TWINOFF_EDGE=tharun python scripts/figures.py
python scripts/compare_edges.py --edge "RTX 5000 Ada=tharun" --edge "GPU 2=shilpa" --edge "GPU 3=teja"
```

`compare_edges.py` writes `results/edges/edges.json` and `results/edges/edges_table.tex`, the table of the paper.

## Experiments

```
python scripts/run_experiments.py all --shard 0/4 & python scripts/run_experiments.py all --shard 1/4 & \
python scripts/run_experiments.py all --shard 2/4 & python scripts/run_experiments.py all --shard 3/4 & wait
python scripts/analyze.py
python scripts/figures.py
```

`all` runs five stages: the main setting with and without the edge slowdown, the load sweep, the SLO scale sweep,
the rescue stage (every load with and without the slowdown, with the rescue methods and budgets) and the ablation
stage (load 1, budget 0.5: random order, newest first, no freed-capacity term, true remaining lengths, and rescue on
the oracle twin). Each uses ten seeds. The slowdown start is drawn per seed, so each seed gives one change at a
different time. Finished runs are cached, so a stopped run continues. Runs made before the slowdown start was drawn
per seed must be deleted. On one CPU core a five-day run takes about two minutes for the rules and about seven
minutes for a twin, roughly 100 core-hours in total. Stages can be run one at a time,
for example `python scripts/run_experiments.py rescue`.

`analyze.py` writes `results/summary/summary.json` and `RESULTS.md`, including the deficit split by cohort, the rescue
bound, the detection delay and paired tests of the twin rescue against every other rescue rule.
`figures.py` writes the trace, timeline, trade-off, sweep, twin accuracy and deficit figures to `figures/`.
