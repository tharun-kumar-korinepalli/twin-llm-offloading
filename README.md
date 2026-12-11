# The Commitment Tail: Do In-Flight LLM Requests Need Rescue When an Edge Digital Twin Goes Stale?

Code, measured profiles and results for the paper by Tharun Kumar Korine Palli (TTZ-KT, THWS) and Shilpa Golla (DIT).

Project page: https://tharun-kumar-korinepalli.github.io/twin-llm-offloading/

LLM requests of two classes, code completion and chat, arrive at an edge GPU. Each request is served on the edge
or sent to a cloud GPU. A digital twin of the edge estimates arrival rates, request lengths, edge speed and
network delay, and solves a constrained Markov decision problem: minimize cloud cost subject to at least 90% SLO
attainment per class. Nine ADWIN detectors decide when the twin is rebuilt.

An admitted request holds the edge GPU for its whole decode. When another job slows the edge, rebuilding the twin
only repairs later decisions. The code splits the extra SLO misses after the slowdown into an in-flight, a
detection-delay and a recovery cohort, each against a paired run without the slowdown. On each alarm the twin can
also rescue running requests: it moves the ones with the highest expected SLO gain per cloud dollar to the cloud by
re-prefill, within a budget.

The workload is the Azure LLM inference trace 2024. The SLOs come from DistServe. Every latency in the simulator was
measured with vLLM 0.34.0 and MiniCPM5-2B on real GPUs. `PARAMETERS.md` lists every number and its source.

## Repository

```
twinoff/                package
  config.py             parameters, paths and service classes
  trace.py              Azure trace download, cache and thinning
  profile.py            measured latency tables, noise, slowdown and RTT sampler
  system.py             edge and cloud system built from the profiles
  simulator.py          event simulator of the edge (processor-shared decode) and the cloud
  cmdp.py               two-stage linear program of the constrained birth-death model
  twin.py               estimates, model tables, fixed point, policy evaluation and selection
  rescue.py             remaining-length model and rescue selection
  detect.py             ADWIN monitors on probability-integral-transformed streams
  controller.py         static, periodic, ADWIN and oracle twins, greedy, edge first, cloud only
  metrics.py            attainment, hourly bins, cost and twin accuracy
  experiment.py         settings, seeds and one run
  stats.py              bootstrap intervals, Wilcoxon test and Holm correction
  bench.py              vLLM server control and streaming client
scripts/
  prepare_trace.py      download and cache the trace
  measure_llm.py        edge and cloud latency profiles with vLLM
  gpu_load.py           co-located GPU job for the slowdown profile
  measure_rtt.py        round-trip time to the cloud region
  validate_simulator.py replay one hour on the real edge and compare with the simulator
  run_pool.py           all runs of one edge in a process pool
  run_final.sh          every run, the analysis and the figures of the paper
  analyze.py            summary, paired tests and RESULTS.md per edge
  figures.py            figures per edge
  compare_edges.py      table of the two edges
  paper/                Fig. 3 and Fig. 4 of the paper
tests/                  unit and end-to-end tests on synthetic data
config/params.yaml      all parameters with their sources
profiles/               measured profiles of both edges, the cloud and the RTT
results/                RESULTS.md and summary.json per edge, and the edge table
figures/                figures per edge and the figures of the paper
assets/fonts_termes/    TeX Gyre Termes (GUST Font License), so figure text matches the paper
docs/                   project page
```

## Edges

| Name | GPU | Runs |
|---|---|---|
| `laptop` | RTX 3000 Ada laptop GPU, 8 GB | main setting, 10 seeds |
| `server` | one MIG 1g.24gb slice of an RTX PRO 6000 Blackwell | all stages, 8 seeds in the main setting and 5 in the sweeps |

The cloud is a whole RTX PRO 6000 Blackwell. Both edges share the cloud profile and the RTT log. The edge name is
set with `TWINOFF_EDGE`. Profiles are read from `profiles/edge_<name>/`, and results and figures are written to
`results/<name>/` and `figures/<name>/`.

## Methods

| Method | What it does |
|---|---|
| static | Twin built once from the first day and never rebuilt |
| periodic | Twin rebuilt at equal intervals, as often as the ADWIN twin in the same run |
| adwin | Twin rebuilt when any of the nine ADWIN monitors raises an alarm |
| oracle | Twin rebuilt at the alarm times of the ADWIN twin from the true data of each interval |
| greedy | Edge if the request can meet its TTFT there and the edge is below its TPOT cap, otherwise cloud |
| edge_first | Edge whenever the KV cache has room |
| cloud_only | Always cloud |
| adwin_rescue_twin@f | ADWIN twin with rescue by expected SLO gain per cloud dollar, counting the capacity freed for others |
| adwin_rescue_all@f | ADWIN twin with rescue of running requests from the most at risk down |
| adwin_rescue_risk@f | ADWIN twin with rescue of requests whose expected TPOT on the edge is above the SLO |

`f` is the rescue budget per alarm, as a fraction of the cost of moving every running request that can still meet
its SLO. The ablations are `adwin_rescue_random`, `adwin_rescue_lifo`, `adwin_rescue_twin_nofree`,
`adwin_rescue_twin_truelen` and `oracle_rescue_twin`.

## Reproduce the results

Python 3.10 or newer. The simulation runs on CPU.

```
pip install -r requirements.txt
pip install -e .
pytest
python scripts/prepare_trace.py
bash scripts/run_final.sh
```

`prepare_trace.py` downloads the two week-long CSV files of the trace (about 1.8 GB). `run_final.sh` runs every
setting on both edges, writes `results/<edge>/RESULTS.md` and `results/<edge>/summary/summary.json`, the figures
of each edge, the edge table in `results/edges/`, and Fig. 3 and Fig. 4 in `figures/paper/`. Set `WORKERS` to the
number of CPU cores to use (default 24) and `PY` to the Python interpreter. Finished runs are cached in
`results/<edge>/runs/`, so a stopped script continues where it stopped. The per-run files are not part of the
repository.

`main` in `run_pool.py` runs the main setting with and without the edge slowdown and all rescue rules and
ablations, the load sweep (0.5 and 2) and the SLO scale sweep (0.5, 2 and 4). `table` runs only the main setting.
The slowdown start is drawn per seed. The cohorts cover the two hours after the slowdown starts: requests in
flight at the start, requests admitted before the first alarm, and the rest of the window.

## Measure new profiles

Install vLLM on each GPU machine with `pip install -r requirements-measure.txt`.

```
TWINOFF_EDGE=<name> python scripts/measure_llm.py --role edge --background
python scripts/measure_llm.py --role cloud
python scripts/measure_rtt.py
TWINOFF_EDGE=<name> python scripts/validate_simulator.py
```

The first line measures the edge with and without the co-located GPU job, which gives the slowdown. The RTT log
runs for 24 hours. vLLM flags can be passed with `--server-arg`, for example
`--server-arg=--gpu-memory-utilization=0.8`.

## Citation

```
@misc{korinepalli2026commitment,
  title        = {The Commitment Tail: Do In-Flight {LLM} Requests Need Rescue When an Edge Digital Twin Goes Stale?},
  author       = {Korine Palli, Tharun Kumar and Golla, Shilpa},
  year         = {2026},
  howpublished = {\url{https://github.com/tharun-kumar-korinepalli/twin-llm-offloading}}
}
```
