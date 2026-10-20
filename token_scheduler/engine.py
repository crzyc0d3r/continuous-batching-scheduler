"""FCFS iteration scheduler with synchronous execution and recompute preemption."""

from collections import deque

from .kv import PagedKV
from .model import (
    Assignment, Config, Metrics, Preemption, RequestSpec, RequestState,
    StepTrace, fold_token, positive_integer, sample_token,
)


class Scheduler:
    def __init__(self, specs: list[RequestSpec], config: Config = Config()) -> None:
        self.config = config
        self.states = {spec.request_id: RequestState(spec) for spec in specs}
        if len(self.states) != len(specs):
            raise ValueError("request_id values must be unique")
        capacity = config.kv_blocks * config.block_size
        for spec in specs:
            if spec.maximum_computed_tokens > capacity:
                raise ValueError(
                    f"{spec.request_id} needs up to {spec.maximum_computed_tokens} "
                    f"KV tokens, exceeding capacity {capacity}; increase kv_blocks"
                )
        # Stable sorting preserves input order for simultaneous arrivals.
        self.pending = deque(sorted(self.states, key=lambda key: self.states[key].spec.arrival_tick))
        self.waiting: deque[str] = deque()
        self.running: list[str] = []
        self.kv = PagedKV(config.kv_blocks, config.block_size)
        self.tick = 0
        self.trace: list[StepTrace] = []

    @property
    def done(self) -> bool:
        return not (self.pending or self.waiting or self.running)

    def _preempt_newest(self) -> Preemption:
        key = self.running.pop()
        request = self.states[key]
        event = Preemption(key, request.computed, self.kv.release(key), len(request.output))
        request.computed = 0
        request.preemptions += 1
        self.waiting.appendleft(key)
        return event

    def _execute(self, key: str, count: int) -> Assignment:
        request = self.states[key]
        start, target = request.computed, request.target
        end = start + count
        replay = max(0, min(end, request.high_water) - start)
        digest = self.kv.read(key, start - 1) if start else 0
        for index in range(start, end):
            digest = fold_token(digest, request.context_token(index))
            self.kv.write(key, index, digest)
        request.computed = end
        request.high_water = max(request.high_water, end)
        request.computed_work += count
        request.replay_work += replay
        token = None
        if end == target:
            token = sample_token(digest)
            request.output.append(token)
            if request.first_token_tick is None:
                request.first_token_tick = self.tick
            if len(request.output) == request.spec.output_tokens:
                request.finished_tick = self.tick + 1
        return Assignment(key, start, target, count, self.kv.table(key), replay, token)

    def step(self) -> StepTrace | None:
        if self.done:
            return None
        if not (self.running or self.waiting):
            self.tick = max(self.tick, self.states[self.pending[0]].spec.arrival_tick)
        arrivals = []
        while self.pending and self.states[self.pending[0]].spec.arrival_tick <= self.tick:
            key = self.pending.popleft()
            arrivals.append(key)
            self.waiting.append(key)

        remaining = self.config.token_budget
        plan: list[tuple[str, int]] = []
        preemptions = []
        index = 0
        # Oldest running requests claim compute and KV capacity first.
        while index < len(self.running) and remaining:
            key = self.running[index]
            request = self.states[key]
            count = min(request.target - request.computed, remaining)
            assert count > 0
            while not self.kv.reserve(key, request.computed + count):
                event = self._preempt_newest()
                assert event.request_id not in {item[0] for item in plan}
                preemptions.append(event)
                if event.request_id == key:
                    break
            if key not in self.running:
                break
            plan.append((key, count))
            remaining -= count
            index += 1

        # Do not readmit victims in the step that evicted them: avoid thrashing.
        if not preemptions:
            while self.waiting and remaining and len(self.running) < self.config.max_sequences:
                key = self.waiting[0]
                request = self.states[key]
                count = min(request.target - request.computed, remaining)
                assert count > 0
                if not self.kv.reserve(key, request.computed + count):
                    break
                self.waiting.popleft()
                self.running.append(key)
                plan.append((key, count))
                remaining -= count

        if not plan:
            raise RuntimeError("scheduler made no progress despite pending work")
        reserved = self.kv.snapshot()
        self.kv.assert_consistent()
        assignments = tuple(self._execute(key, count) for key, count in plan)
        completed = tuple(key for key in self.running if self.states[key].finished)
        for key in completed:
            self.running.remove(key)
            self.kv.release(key)
        record = StepTrace(
            self.tick, tuple(arrivals), assignments, tuple(preemptions), completed,
            reserved, tuple(self.running), tuple(self.waiting), self.kv.used,
        )
        self.trace.append(record)
        self.tick += 1
        self.assert_consistent()
        return record

    def run(self, max_steps: int = 100_000) -> Metrics:
        positive_integer(max_steps, "max_steps")
        for _ in range(max_steps):
            if self.done:
                return self.metrics()
            self.step()
        if not self.done:
            raise RuntimeError(f"max_steps={max_steps} exhausted before all requests completed")
        return self.metrics()

    def metrics(self) -> Metrics:
        states = tuple(self.states.values())
        return Metrics(
            len(self.trace), self.tick,
            sum(item.computed_work for item in states),
            sum(item.replay_work for item in states),
            sum(item.preemptions for item in states),
            sum(len(item.output) for item in states),
            sum(item.finished for item in states), self.kv.peak_used,
        )

    def assert_consistent(self) -> None:
        self.kv.assert_consistent()
        assert len(self.running) <= self.config.max_sequences
        queues = list(self.pending) + list(self.waiting) + self.running
        assert len(queues) == len(set(queues)), "request appears in multiple queues"
        assert set(queues) == {key for key, state in self.states.items() if not state.finished}
        assert set(self.kv.snapshot()) == set(self.running), "KV owner is not running"
        for key, request in self.states.items():
            assert 0 <= request.computed <= request.high_water <= request.target
            assert len(request.output) <= request.spec.output_tokens
            if key in self.running:
                assert len(self.kv.table(key)) == (
                    request.computed + self.config.block_size - 1
                ) // self.config.block_size
                if request.computed:
                    self.kv.read(key, request.computed - 1)
            elif not request.finished:
                assert request.computed == 0
