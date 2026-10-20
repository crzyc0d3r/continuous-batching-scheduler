"""Request state, explicit scheduling records, and a tiny deterministic model."""

from dataclasses import dataclass, field


def positive_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class Config:
    token_budget: int = 8
    max_sequences: int = 3
    block_size: int = 2
    kv_blocks: int = 6

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            positive_integer(getattr(self, name), name)


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    prompt: tuple[int, ...]
    output_tokens: int
    arrival_tick: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        if not isinstance(self.prompt, tuple) or not self.prompt:
            raise ValueError("prompt must be a nonempty tuple of token integers")
        if any(type(token) is not int or token < 0 for token in self.prompt):
            raise ValueError("prompt tokens must be nonnegative integers")
        positive_integer(self.output_tokens, "output_tokens")
        if type(self.arrival_tick) is not int or self.arrival_tick < 0:
            raise ValueError("arrival_tick must be a nonnegative integer")

    @property
    def maximum_computed_tokens(self) -> int:
        # The final sampled output is returned without a further forward pass.
        return len(self.prompt) + self.output_tokens - 1


@dataclass
class RequestState:
    spec: RequestSpec
    computed: int = 0
    high_water: int = 0
    output: list[int] = field(default_factory=list)
    computed_work: int = 0
    replay_work: int = 0
    preemptions: int = 0
    first_token_tick: int | None = None
    finished_tick: int | None = None

    @property
    def target(self) -> int:
        return len(self.spec.prompt) + len(self.output)

    @property
    def finished(self) -> bool:
        return self.finished_tick is not None

    def context_token(self, index: int) -> int:
        prompt_size = len(self.spec.prompt)
        return (self.spec.prompt[index] if index < prompt_size
                else self.output[index - prompt_size])


def fold_token(previous: int, token: int) -> int:
    """One synthetic KV state: a rolling digest of the causal token prefix."""
    return (previous * 1_000_003 + token + 17) % 2_147_483_647


def sample_token(context_digest: int) -> int:
    return context_digest % 997 + 1


def reference_output(spec: RequestSpec) -> tuple[int, ...]:
    """Independent serial generation, used as an output-correctness oracle."""
    digest = 0
    for token in spec.prompt:
        digest = fold_token(digest, token)
    output = []
    for _ in range(spec.output_tokens):
        token = sample_token(digest)
        output.append(token)
        digest = fold_token(digest, token)
    return tuple(output)


@dataclass(frozen=True)
class Assignment:
    request_id: str
    start: int
    target: int
    tokens: int
    blocks: tuple[int, ...]
    replay_tokens: int
    emitted_token: int | None


@dataclass(frozen=True)
class Preemption:
    request_id: str
    computed_reset: int
    returned_blocks: tuple[int, ...]
    preserved_output_tokens: int


@dataclass(frozen=True)
class StepTrace:
    tick: int
    arrivals: tuple[str, ...]
    assignments: tuple[Assignment, ...]
    preemptions: tuple[Preemption, ...]
    completed: tuple[str, ...]
    blocks_before_execution: dict[str, tuple[int, ...]]
    running_after: tuple[str, ...]
    waiting_after: tuple[str, ...]
    used_blocks_after: int


@dataclass(frozen=True)
class Metrics:
    iterations: int
    elapsed_ticks: int
    computed_tokens: int
    replay_tokens: int
    preemptions: int
    generated_tokens: int
    completed_requests: int
    peak_kv_blocks: int
