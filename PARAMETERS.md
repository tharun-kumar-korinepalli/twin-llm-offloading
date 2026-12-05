# Parameters and their sources

Every number used by the code is listed here. Each one is either taken from a cited source, measured on our
hardware by the scripts in `scripts/`, derived from the trace, a design choice that is swept, or a numerical
tolerance. The values themselves live in `config/params.yaml`, next to a `source` field.

## Cited values

| Parameter | Value | Source |
|---|---|---|
| Workload | Azure LLM inference trace 2024, code and conversation, one week each | Stojkovic et al., DynamoLLM, HPCA 2025; AzurePublicDataset, CC-BY |
| Code completion SLO | TTFT 0.125 s, TPOT 0.2 s | Zhong et al., DistServe, OSDI 2024, Table 1 |
| Chatbot SLO | TTFT 0.25 s, TPOT 0.1 s | DistServe, Table 1, OPT-13B row (smallest model in the table) |
| SLO attainment target | 0.9 | DistServe, Sec. 1 and 6.1 (goodput at 90% attainment) |
| GPU price | 3.03 USD per GPU-hour | Thunder Compute, RTX PRO 6000 Blackwell pricing, median of 9 providers, reviewed 20 Nov 2026 |
| Model | openbmb/MiniCPM5-2B, edge and cloud | Model card: dense full attention, 131,072-token context; vLLM >= 0.21 |
| vLLM release | 0.34.0 | Pinned in `requirements-measure.txt` |
| max_num_seqs | 256 below 70 GiB, 1024 from 70 GiB (not A100) | vLLM 0.34.0, `vllm/engine/arg_utils.py`, OpenAI server defaults |
| GPU memory utilization | vLLM default (not set) | vLLM 0.34.0, `vllm/config/cache.py` |
| KV cache use | Prompt blocks at admission, one more token per decode step | vLLM paged attention; no output length is known in advance |
| Preemption when KV is full | Most recently added running request | vLLM 0.34.0, `vllm/v1/core/sched/scheduler.py` (`self.running[-1]` under FCFS) |
| Migration of a running request | Re-prefill of prompt plus generated tokens on the target | Token-level migration of DiSCo (arXiv 2502.11417) and resume by re-prefill in SLOs-Serve (arXiv 2504.08784) |
| ADWIN | delta 0.002, clock 32, max_buckets 5, min_window_length 5, grace_period 10 | River 0.27.0 defaults (Montiel et al., JMLR 2021); ADWIN2 by Bifet and Gavalda, SDM 2007 |
| Multiple streams | delta divided by the number of monitored streams | Bonferroni correction (Dunn, 1961) |
| Confidence intervals | percentile bootstrap, 10,000 resamples, 95% | Efron and Tibshirani, 1993 |
| Paired tests | Wilcoxon signed-rank with Holm correction | Wilcoxon, 1945; Holm, 1979 |

The DistServe paper states that its SLOs were set empirically. For that reason every result is also reported
over the SLO scale sweep below, the same method DistServe uses in its Fig. 8.

## Measured on our hardware

| Quantity | Script | Used for |
|---|---|---|
| Edge TTFT for each prompt length and number of running requests | `measure_llm.py --role edge` | Edge prefill table |
| Edge TPOT for each number of running requests | `measure_llm.py --role edge` | Edge decode table |
| Edge KV cache size in tokens | vLLM server log | Admission limit |
| Spread of repeated measurements | both runs | Noise distributions in the simulator and the twin |
| Edge slowdown under a co-located GPU job (prefill and decode) | `measure_llm.py --role edge --background` | Size of the injected slowdown |
| Cloud TTFT and TPOT | `measure_llm.py --role cloud` | Cloud latency and cost |
| Round-trip time to the cloud region over 24 hours | `measure_rtt.py` | Cloud TTFT, by time of day |
| Edge GPU power for each number of running requests, and idle | `measure_llm.py --role edge` | Edge energy in kWh |
| Cloud prefill time up to the longest prompt plus output (12,691 tokens) | `measure_llm.py --role cloud` | Stall and cost of a migration, no extrapolation |
| Simulator error against the real edge server | `validate_simulator.py` | Reported in RESULTS.md |
| Twin prediction against the real edge server | `validate_simulator.py` | Reported in RESULTS.md |

## Derived from the trace or the measurements

| Quantity | Rule |
|---|---|
| Evaluation window | Overlap of the two traces, 12 to 16 May 2024 UTC (5 days, `data/trace_stats.json`) |
| Classes | Code trace as code completion, conversation trace as chatbot |
| Profiling prompt lengths | Deciles of the trace prompt length, including minimum and maximum, plus the largest prompt plus output |
| Remaining output length of a running request | Output lengths of the class in the twin's current window, conditioned on being longer than the tokens already generated |
| Deficit cohorts | In flight at the change; admitted between the change and the first alarm; admitted in the first reporting bin after the alarm; each counted as extra misses against the same method, seed and workload without the change |
| Background request in profiling | Median prompt (1,508 tokens) and 99th percentile output (632 tokens) |
| vLLM max_model_len | Largest prompt plus output in the trace (12,691 tokens) |
| Profiling concurrency grid | 0, powers of two, and the largest level the KV cache can hold next to the longest prompt |
| Edge concurrency limit | Largest measured level; no extrapolation beyond the measured grid |
| Edge TPOT cap | Largest level at which at least 90% of measured TPOT samples meet the strictest TPOT SLO (same 90% rule as DistServe goodput) |
| Cloud operating concurrency per class | Largest measured level at which at least 90% of TPOT samples meet that class's TPOT SLO |
| Cloud cost of a request | GPU price times (prefill time alone + output tokens times TPOT divided by concurrency) |
| Edge capacity | Departure rate of the edge at its limit for the trace mix (`twinoff/twin.py`, `edge_capacity`) |
| Thinning | Each request kept with probability load times capacity divided by the trace mean rate |

The optimal policy does not depend on the GPU price, because the price only scales the cost.

## Design choices, all swept or fixed by a stated rule

| Choice | Value | Why |
|---|---|---|
| History before evaluation | First day of the overlap | The remaining four days are evaluation |
| Offered load | 0.5, 1, 2 times edge capacity | Doubling grid around full load |
| Rescue budget per alarm | 0.25, 0.5, 1 times the expected cloud cost of rescuing every running edge request that has met its TTFT (the candidates) | Sweep without a dollar amount |
| Rescue ablations | At budget 0.5: random order, newest first, no freed-capacity term, true remaining lengths, rescue on the oracle twin | Isolate what the twin adds to the rescue |
| SLO scale | 0.5, 1, 2, 4 | DistServe SLO scale method |
| Edge slowdown | Start drawn uniformly per seed in [evaluation start + 1 h, end - 2 h], lasts to the end, size measured | Ten changes at different times of day and load; the margins keep the cohort window inside the run |
| Co-located GPU job | fp16 matrix multiply of size 8192 in a loop | Stand-in for a compute-bound job on the same GPU |
| Repetitions per profiling point | 10 | Spread is kept as the noise distribution |
| Cloud region for RTT | AWS eu-central-1 (Frankfurt), TCP connect to port 443 every second for 24 hours | Nearest AWS region; AWS offers RTX PRO 6000 instances |
| Simulator validation | First hour of the evaluation trace at load 1, requests the simulator places on the edge under the cap rule, replayed on the real edge server | Checks the simulator and the twin prediction for the same rule |
| Seeds | 10 | As in the authors' TCC study |
| Reporting bin | One hour | |
| Prompt token ids | Uniform in [100, 10000), prefix caching off | Trace has no prompt text; Azure README states content does not change performance |

## Numerical tolerances

| Tolerance | Value |
|---|---|
| Twin fixed point | 1e-6 relative change, at most 200 iterations |
| Gap between the two linear programs | 1e-9 |

## Modeling assumptions

These are stated in the paper as limitations.

1. The network delay between devices and the edge server is not modeled.
2. A request preempted for lack of KV cache is moved to the cloud by re-prefill instead of being recomputed on the edge.
3. Decode speed depends on the number of requests on the edge, not on their context length. TPOT is profiled at the median prompt length.
4. Prefill time is fixed when the request is admitted.
5. The cloud is elastic and runs at its operating concurrency without queueing.
6. RTT samples are matched to the trace by UTC time of day.
7. Edge energy cost is not counted.
8. The twin describes the edge as a birth-death process with processor-sharing departure rates. Its accuracy is measured against the simulator and against the real edge server.
9. The rescue score uses the mean RTT and mean latencies, without the measured noise, and assumes the edge stays at the level left after the rescue.
10. The cloud has no queue, so a rescue never waits. Cloud cost is the only limit on rescues, which is why the budget is swept.
