# Continuous Batching Scheduler

A deterministic CPU teaching model of **token-budget scheduling coupled to
lazy paged KV allocation**. Watch requests compete for compute and cache pages,
then inspect exactly which request is preempted and how much context it must
recompute. The model needs Python 3.10+ and the standard library; no API key,
model download, GPU, or third-party dependency is required.

## What this demonstrates

Every iteration first schedules the oldest running requests, then admits
waiting requests with the remaining token budget and sequence slots. Both
prompt processing and generation use the same calculation:

```text
tokens_to_compute = min(target_tokens - computed_tokens, remaining_step_budget)
target_tokens = prompt_length + number_of_already_sampled_outputs
```

A prompt larger than the budget is naturally split into chunks. After the
known context is computed, a tiny causal rolling-digest model samples one new
integer token, moving the target ahead by one. The sampled final token is
returned without computing its KV, just as a generation limit can end a request
without another forward pass.

The scheduler reserves pages **before execution**, only for the positions
scheduled so far. It never reserves `prompt + maximum_output` capacity at
admission. If a running request cannot grow its allocation, the **last request
in the running list** loses its pages, resets its computed count to zero, and
returns to the front of the waiting queue. Already sampled outputs are retained
and their KV is reconstructed during replay. Replayed context is not delivered
to the client a second time. A preemption step admits no waiting requests, so
it cannot immediately reintroduce its own victim.

This focuses on the interaction between scheduling and memory pressure.
Standalone paging demonstrations and batching strategy comparisons do not
show the reset, requeue, and replay behavior that arises when allocation fails
inside the scheduling loop.

The design is inspired by the FCFS recompute path in the upstream
[vLLM V1 scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
and its [KV cache manager](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py).
This is an independent small model, not a port of the serving engine.

## Run

From this directory:

```powershell
python -m token_scheduler compare
python -m token_scheduler trace
python -m token_scheduler trace --kv-blocks 14
python -m token_scheduler compare --token-budget 3 --max-sequences 2
python -m token_scheduler trace --json > trace.json
python -m unittest discover -s tests -v
```

`requirements.txt` records that there are no external dependencies. Optional
environment isolation is sufficient; `pip install -r requirements.txt` installs
nothing. Every CLI scenario checks generated output against independent serial
generation before reporting success. `--max-steps` bounds a run and fails
explicitly if requests have not finished.

The built-in workload has two six-token prompts arriving at tick 0 and one
four-token prompt arriving at tick 2. Their output limits are five, four, and
three tokens. Default comparison:

```text
pool     blocks  steps  preempt  replay  compute  peak KV
ample        14      5        0       0       25       13
tight         6     11        2       6       31        6
```

Both runs produce the same twelve output tokens. The tight pool spends six
extra token computations reconstructing discarded context. These are
**scheduler iterations and token counts, not real LLM/GPU timings or throughput
benchmarks**. Changing the sequence limit to one serializes this workload and
avoids preemption even with only five pages.

## Read the trace

Each assignment records its starting computed count, target, scheduled token
count, owned page IDs, replay work, and any newly emitted output. Preemption
records identify the victim, computed count reset, pages returned, and number
of outputs preserved. JSON additionally exposes page ownership immediately
before execution and the queues after completion.

At default tick 7, `gamma` has computed four prompt tokens and already emitted
one output. Its next allocation cannot fit. Preemption resets `computed` from
four to zero and keeps that output. At tick 9 it computes five known context
tokens: four replayed prompt tokens and the previously sampled output token.
Only then does it emit its second output. The metrics distinguish
`computed_tokens` (all executed work) from `replay_tokens` (positions computed
locally more than once). With no prefix reuse, their difference is the sum of
`prompt_length + output_limit - 1` across completed requests.

## Code map

| File | Responsibility and connections |
| --- | --- |
| `token_scheduler/__init__.py` | Exports `Config`, `RequestSpec`, and `Scheduler` for programmatic experiments. |
| `token_scheduler/model.py` | Validated request/configuration types, mutable request counters, immutable trace/metric records, toy causal model, and independent serial output oracle. |
| `token_scheduler/kv.py` | Atomic lazy page reservations, per-request page tables, isolated KV reads/writes, page release, and ownership/leak invariant checks. |
| `token_scheduler/engine.py` | Arrival and queue management, shared token-budget arithmetic, newest-running preemption, synchronous execution, replay accounting, completion, and step limit. Uses the model types and page pool. |
| `token_scheduler/__main__.py` | Built-in pressure workload, comparison/trace CLI, JSON serialization, and serial-output validation. Calls the scheduler. |
| `tests/test_kv.py` | Checks lazy/atomic allocation, page isolation, reuse clearing, release, and invalid positions. |
| `tests/test_engine.py` | Checks budgets, ownership per step, preemption order, reset/requeue, exact replay accounting, output correctness, arrivals, termination, and impossible requests; includes 80 seeded finite workloads. |
| `tests/test_cli.py` | Exercises readable and JSON CLI paths plus clear failure for an undersized KV pool. |
| `requirements.txt` | Standard-library-only dependency declaration. |
| `.gitignore` | Excludes caches, environment secrets, and generated trace/log artifacts. |

```mermaid
flowchart TD
    A[Request specs and arrival ticks] --> W[Waiting queue]
    W --> S[One iteration scheduler]
    R[Running list in FCFS order] --> S
    S --> B[Target minus computed within shared token budget]
    B --> K[Reserve only newly needed KV pages]
    K -->|Fits| E[Compute synthetic causal states and sample token]
    K -->|Pool exhausted| P[Preempt newest running request]
    P --> F[Release pages and reset computed to zero]
    F -->|Preserve sampled outputs| W
    E -->|Needs another token| R
    E -->|Output limit reached| D[Complete and release pages]
    E --> T[Step trace and replay metrics]
    P --> T
```

## Use your own workload

```python
from token_scheduler import Config, RequestSpec, Scheduler

requests = [
    RequestSpec("first", (10, 20, 30, 40), output_tokens=6),
    RequestSpec("later", (10, 20), output_tokens=3, arrival_tick=2),
]
engine = Scheduler(requests, Config(token_budget=4, max_sequences=2,
                                    block_size=2, kv_blocks=5))
metrics = engine.run()
print(metrics)
print(engine.states["first"].output)
```

Request IDs must be unique, prompts must be nonempty tuples of nonnegative
integers, and output limits must be positive. Arrival ticks are nonnegative.
The model rejects a request whose maximum required context cannot fit even
when it owns the entire pool. This early validation uses the requested output
limit only as a safety bound; it neither reserves that memory nor uses the
future output length to decide per-step work. Finite workloads are FCFS with
running requests prioritized; this is not a fairness guarantee for unbounded
online traffic.

## Deliberate limits

* **Prefix caching is not modeled.** Every page has exactly one owner. Shared
  immutable cached prefixes would require reference counting, eviction, and
  partial-page handling; target-minus-computed alone does not implement them.
* The worker is synchronous and stores rolling digests as synthetic KV values.
  There are no neural-network layers, attention kernels, tensor packing,
  real tokenizers, speculative tokens, KV swapping, distributed execution,
  asynchronous results, or real GPU timing estimates.
* The output limit is a deterministic stopping rule. The scheduler discovers
  completion through each worker result and schedules only the known context.
  Real models also stop on sampled end-of-sequence tokens.
* The trace counts full scheduling ticks from zero, with idle gaps skipped.
  `iterations` counts executed batches; `elapsed_ticks` includes arrival gaps.
  These values have no conversion to seconds.
