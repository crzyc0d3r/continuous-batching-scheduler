import random
import unittest

from token_scheduler import Config, RequestSpec, Scheduler
from token_scheduler.__main__ import example_workload
from token_scheduler.model import reference_output


class SchedulerTests(unittest.TestCase):
    def assert_complete_and_correct(self, scheduler):
        self.assertTrue(scheduler.done)
        self.assertEqual(scheduler.kv.used, 0)
        self.assertEqual(scheduler.kv.snapshot(), {})
        scheduler.assert_consistent()
        for state in scheduler.states.values():
            self.assertEqual(tuple(state.output), reference_output(state.spec))
            self.assertEqual(len(state.output), state.spec.output_tokens)

    def test_budget_caps_and_page_ownership_at_every_step(self):
        engine = Scheduler(example_workload(), Config(token_budget=3, max_sequences=2))
        while not engine.done:
            trace = engine.step()
            self.assertLessEqual(sum(item.tokens for item in trace.assignments), 3)
            self.assertLessEqual(len(trace.blocks_before_execution), 2)
            blocks = [block for pages in trace.blocks_before_execution.values() for block in pages]
            self.assertEqual(len(blocks), len(set(blocks)))
            self.assertLessEqual(len(blocks), engine.config.kv_blocks)
            remaining = engine.config.token_budget
            for item in trace.assignments:
                self.assertEqual(item.tokens, min(item.target - item.start, remaining))
                remaining -= item.tokens
                self.assertLessEqual(item.start + item.tokens, len(item.blocks) * 2)
            engine.assert_consistent()
        self.assert_complete_and_correct(engine)

    def test_lazy_pages_and_chunked_prefill(self):
        engine = Scheduler([RequestSpec("long", tuple(range(20)), 3)], Config(2, 1, 2, 11))
        first = engine.step()
        self.assertEqual(first.assignments[0].tokens, 2)
        self.assertEqual(first.assignments[0].blocks, (0,))
        self.assertEqual(engine.kv.used, 1)  # No reservation for the full prompt/output.
        self.assertEqual(engine.states["long"].output, [])
        engine.run()
        self.assertEqual(engine.states["long"].first_token_tick, 9)
        self.assertEqual(engine.metrics().computed_tokens, 22)
        self.assert_complete_and_correct(engine)

    def test_newest_running_request_is_victim_and_goes_to_front(self):
        specs = [RequestSpec(key, (1, 2), 4) for key in ("old", "middle", "new")]
        specs.append(RequestSpec("arriving", (5,), 1, arrival_tick=1))
        engine = Scheduler(specs, Config(6, 3, 2, 4))
        engine.step()  # All three running requests have computed their prompt.
        second = engine.step()
        self.assertEqual(second.preemptions[0].request_id, "new")
        victim = engine.states["new"]
        self.assertEqual(victim.computed, 0)
        self.assertEqual(len(victim.output), 1)
        self.assertEqual(engine.kv.table("new"), ())
        self.assertEqual(second.waiting_after, ("new", "arriving"))
        self.assertNotIn("new", [item.request_id for item in second.assignments])
        self.assertNotIn("arriving", [item.request_id for item in second.assignments])
        engine.run()
        self.assert_complete_and_correct(engine)

    def test_replay_preserves_output_and_counts_work_exactly(self):
        ample = Scheduler(example_workload(), Config(kv_blocks=14))
        tight = Scheduler(example_workload(), Config(kv_blocks=6))
        ample.run()
        tight.run()
        self.assertEqual(ample.metrics().computed_tokens, 25)
        self.assertEqual(ample.metrics().replay_tokens, 0)
        self.assertEqual(ample.metrics().preemptions, 0)
        self.assertEqual(tight.metrics().computed_tokens, 31)
        self.assertEqual(tight.metrics().replay_tokens, 6)
        self.assertEqual(tight.metrics().preemptions, 2)
        self.assertEqual(tight.metrics().generated_tokens, 12)
        self.assertEqual(sum(event.computed_reset for step in tight.trace for event in step.preemptions), 6)
        for key in tight.states:
            self.assertEqual(tight.states[key].output, ample.states[key].output)
        self.assert_complete_and_correct(tight)

    def test_replayed_output_tokens_are_processed_without_redelivery(self):
        engine = Scheduler(example_workload())
        engine.run()
        gamma_preemption = next(
            event for step in engine.trace for event in step.preemptions
            if event.request_id == "gamma"
        )
        self.assertEqual(gamma_preemption.preserved_output_tokens, 1)
        resumed = next(item for step in engine.trace for item in step.assignments
                       if item.request_id == "gamma" and item.replay_tokens)
        self.assertEqual((resumed.start, resumed.target, resumed.tokens), (0, 5, 5))
        emitted = [item.emitted_token for step in engine.trace for item in step.assignments
                   if item.request_id == "gamma" and item.emitted_token is not None]
        self.assertEqual(emitted, engine.states["gamma"].output)
        self.assertEqual(len(emitted), 3)

    def test_arrivals_never_execute_early_and_idle_time_jumps(self):
        engine = Scheduler([RequestSpec("later", (1,), 1, 1_000_000)], Config(1, 1, 1, 1))
        engine.run()
        self.assertEqual(len(engine.trace), 1)
        self.assertEqual(engine.trace[0].tick, 1_000_000)
        self.assertEqual(engine.states["later"].finished_tick, 1_000_001)
        self.assertEqual(engine.metrics().elapsed_ticks, 1_000_001)
        self.assert_complete_and_correct(engine)

    def test_finished_slot_is_reused_at_next_iteration_boundary(self):
        engine = Scheduler([RequestSpec(key, (1,), 1) for key in ("a", "b")], Config(8, 1, 1, 1))
        first = engine.step()
        self.assertEqual(first.completed, ("a",))
        self.assertEqual(first.waiting_after, ("b",))
        self.assertEqual(first.used_blocks_after, 0)
        second = engine.step()
        self.assertEqual(second.completed, ("b",))
        self.assertEqual(second.tick, 1)

    def test_exact_capacity_includes_last_returned_token_without_kv(self):
        engine = Scheduler([RequestSpec("fits", (1, 2), 3)], Config(1, 1, 2, 2))
        engine.run()
        self.assertEqual(engine.metrics().computed_tokens, 4)
        self.assertEqual(engine.metrics().peak_kv_blocks, 2)
        self.assert_complete_and_correct(engine)

    def test_single_sequence_cap_prevents_pressure_preemption(self):
        engine = Scheduler(example_workload(), Config(max_sequences=1, kv_blocks=5))
        engine.run()
        self.assertEqual(engine.metrics().preemptions, 0)
        self.assert_complete_and_correct(engine)

    def test_finite_adversarial_workloads_terminate_with_minimum_capacity(self):
        randomizer = random.Random(27)
        for trial in range(80):
            block_size = randomizer.randint(1, 4)
            specs = [RequestSpec(
                f"r{index}", tuple(randomizer.randrange(50) for _ in range(randomizer.randint(1, 8))),
                randomizer.randint(1, 6), randomizer.randint(0, 5),
            ) for index in range(randomizer.randint(1, 8))]
            blocks = max((spec.maximum_computed_tokens + block_size - 1) // block_size for spec in specs)
            config = Config(randomizer.randint(1, 10), randomizer.randint(1, 5), block_size, blocks)
            with self.subTest(trial=trial, config=config):
                engine = Scheduler(specs, config)
                engine.run(max_steps=5000)
                baseline = sum(spec.maximum_computed_tokens for spec in specs)
                self.assertEqual(engine.metrics().computed_tokens - engine.metrics().replay_tokens, baseline)
                self.assert_complete_and_correct(engine)

    def test_rejects_impossible_request_before_allocating(self):
        with self.assertRaisesRegex(ValueError, "oversized needs up to 5 KV tokens, exceeding capacity 4"):
            Scheduler([RequestSpec("oversized", (1, 2, 3), 3)], Config(kv_blocks=2, block_size=2))

    def test_empty_workload_and_step_after_completion(self):
        engine = Scheduler([])
        metrics = engine.run()
        self.assertEqual(metrics.completed_requests, 0)
        self.assertEqual(metrics.iterations, 0)
        self.assertEqual(metrics.elapsed_ticks, 0)
        self.assertIsNone(engine.step())
        self.assert_complete_and_correct(engine)

    def test_step_limit_reports_incomplete_work(self):
        engine = Scheduler([RequestSpec("a", (1,), 3)], Config(1, 1, 1, 3))
        with self.assertRaisesRegex(RuntimeError, "max_steps=1 exhausted"):
            engine.run(max_steps=1)
        self.assertFalse(engine.done)
        engine.run()
        self.assert_complete_and_correct(engine)

    def test_duplicate_ids_and_invalid_specs_configs_are_rejected(self):
        spec = RequestSpec("a", (1,), 1)
        with self.assertRaisesRegex(ValueError, "unique"):
            Scheduler([spec, spec])
        for field in ("token_budget", "max_sequences", "block_size", "kv_blocks"):
            for invalid in (0, -1, True, 1.5):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    Config(**{field: invalid})
        for kwargs in (
            {"request_id": ""}, {"prompt": ()}, {"prompt": (-1,)},
            {"prompt": [1]}, {"output_tokens": 0}, {"arrival_tick": -1},
        ):
            values = {"request_id": "a", "prompt": (1,), "output_tokens": 1, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RequestSpec(**values)


if __name__ == "__main__":
    unittest.main()
