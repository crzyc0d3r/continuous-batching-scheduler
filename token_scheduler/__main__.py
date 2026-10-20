"""Console scenarios and machine-readable scheduling traces."""

import argparse
import json
from dataclasses import asdict

from .engine import Scheduler
from .model import Config, RequestSpec, reference_output


def example_workload() -> list[RequestSpec]:
    return [
        RequestSpec("alpha", (11, 22, 33, 44, 55, 66), 5),
        RequestSpec("beta", (71, 72, 73, 74, 75, 76), 4),
        RequestSpec("gamma", (21, 22, 23, 24), 3, arrival_tick=2),
    ]


def result(scheduler: Scheduler) -> dict:
    return {
        "config": asdict(scheduler.config),
        "metrics": asdict(scheduler.metrics()),
        "outputs": {key: state.output for key, state in scheduler.states.items()},
        "trace": [asdict(step) for step in scheduler.trace],
    }


def print_trace(scheduler: Scheduler) -> None:
    for step in scheduler.trace:
        jobs = "; ".join(
            f"{item.request_id}: computed={item.start} target={item.target} "
            f"+{item.tokens} blocks={list(item.blocks)} replay={item.replay_tokens}"
            + (f" emit={item.emitted_token}" if item.emitted_token is not None else "")
            for item in step.assignments
        )
        print(f"tick {step.tick:3}: {jobs}")
        for event in step.preemptions:
            print(
                f"          PREEMPT {event.request_id}: computed {event.computed_reset}->0; "
                f"free {list(event.returned_blocks)}; preserve {event.preserved_output_tokens} outputs"
            )
        print(
            f"          arrived={list(step.arrivals)} done={list(step.completed)} "
            f"running={list(step.running_after)} waiting={list(step.waiting_after)} "
            f"KV used={step.used_blocks_after}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic token-budget and lazy-KV scheduler")
    parser.add_argument("scenario", choices=("compare", "trace"), nargs="?", default="compare")
    parser.add_argument("--token-budget", type=int, default=8)
    parser.add_argument("--max-sequences", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=2)
    parser.add_argument("--kv-blocks", type=int, default=6, help="trace scenario KV pool")
    parser.add_argument("--ample-blocks", type=int, default=14)
    parser.add_argument("--tight-blocks", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=100_000)
    parser.add_argument("--json", action="store_true", help="write structured results to stdout")
    args = parser.parse_args(argv)
    specs = example_workload()
    budgets = {"trace": args.kv_blocks} if args.scenario == "trace" else {
        "ample": args.ample_blocks, "tight": args.tight_blocks,
    }
    schedulers = {}
    try:
        for name, blocks in budgets.items():
            engine = Scheduler(specs, Config(args.token_budget, args.max_sequences, args.block_size, blocks))
            engine.run(args.max_steps)
            for spec in specs:
                if tuple(engine.states[spec.request_id].output) != reference_output(spec):
                    raise RuntimeError(f"output mismatch for {spec.request_id}")
            schedulers[name] = engine
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps({name: result(engine) for name, engine in schedulers.items()}, indent=2))
    elif args.scenario == "trace":
        print_trace(schedulers["trace"])
        print("metrics:", json.dumps(asdict(schedulers["trace"].metrics()), sort_keys=True))
    else:
        print("Synthetic scheduler iterations; these are not GPU timings.")
        print(f"{'pool':<8} {'blocks':>6} {'steps':>6} {'preempt':>8} {'replay':>7} {'compute':>8} {'peak KV':>8}")
        for name, engine in schedulers.items():
            metrics = engine.metrics()
            print(f"{name:<8} {engine.config.kv_blocks:>6} {metrics.iterations:>6} "
                  f"{metrics.preemptions:>8} {metrics.replay_tokens:>7} "
                  f"{metrics.computed_tokens:>8} {metrics.peak_kv_blocks:>8}")
        print("All outputs match independent serial generation; every KV page was released.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
