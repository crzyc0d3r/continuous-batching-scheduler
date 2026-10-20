"""Fixed-size pages allocated lazily and owned by exactly one request."""

import heapq

from .model import positive_integer


class PagedKV:
    def __init__(self, blocks: int, block_size: int) -> None:
        positive_integer(blocks, "blocks")
        positive_integer(block_size, "block_size")
        self.capacity = blocks
        self.block_size = block_size
        self._free = list(range(blocks))
        self._tables: dict[str, list[int]] = {}
        self._pages: dict[int, list[int | None]] = {}
        self.peak_used = 0

    @property
    def used(self) -> int:
        return self.capacity - len(self._free)

    def table(self, request_id: str) -> tuple[int, ...]:
        return tuple(self._tables.get(request_id, ()))

    def snapshot(self) -> dict[str, tuple[int, ...]]:
        return {key: tuple(value) for key, value in self._tables.items()}

    def reserve(self, request_id: str, tokens: int) -> bool:
        """Reserve only new pages; failure leaves every table unchanged."""
        positive_integer(tokens, "tokens")
        required = (tokens + self.block_size - 1) // self.block_size
        extra = max(0, required - len(self.table(request_id)))
        if extra > len(self._free):
            return False
        table = self._tables.setdefault(request_id, [])
        for _ in range(extra):
            block = heapq.heappop(self._free)
            table.append(block)
            self._pages[block] = [None] * self.block_size
        self.peak_used = max(self.peak_used, self.used)
        return True

    def _slot(self, request_id: str, index: int) -> tuple[int, int]:
        if type(index) is not int or index < 0:
            raise IndexError("KV position must be a nonnegative integer")
        table = self._tables.get(request_id, ())
        page_index, offset = divmod(index, self.block_size)
        if page_index >= len(table):
            raise IndexError(f"no reserved KV slot for {request_id} at {index}")
        return table[page_index], offset

    def read(self, request_id: str, index: int) -> int:
        block, offset = self._slot(request_id, index)
        value = self._pages[block][offset]
        if value is None:
            raise RuntimeError(f"uncomputed KV slot for {request_id} at {index}")
        return value

    def write(self, request_id: str, index: int, value: int) -> None:
        block, offset = self._slot(request_id, index)
        self._pages[block][offset] = value

    def release(self, request_id: str) -> tuple[int, ...]:
        blocks = self._tables.pop(request_id, [])
        for block in blocks:
            del self._pages[block]
            heapq.heappush(self._free, block)
        return tuple(blocks)

    def assert_consistent(self) -> None:
        """Check ownership, free/used partition, and resident page accounting."""
        allocated = [block for table in self._tables.values() for block in table]
        assert len(allocated) == len(set(allocated)), "a page has multiple owners"
        assert len(self._free) == len(set(self._free)), "duplicate free page"
        assert not set(allocated).intersection(self._free), "allocated page is free"
        assert set(allocated).union(self._free) == set(range(self.capacity))
        assert set(allocated) == set(self._pages), "missing or orphaned page"
        assert all(len(page) == self.block_size for page in self._pages.values())
