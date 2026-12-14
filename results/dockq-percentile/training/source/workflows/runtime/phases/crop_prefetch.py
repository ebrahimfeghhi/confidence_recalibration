"""Prepare a bounded window of training crops and consume them in plan order."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor


class OrderedCropPrefetch:
    def __init__(self, items, prepare, *, workers, depth):
        self._items = iter(items)
        self._prepare = prepare
        self._pending = deque()
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="crop")
        for _ in range(workers * depth):
            self._submit_next()

    def _submit_next(self):
        item = next(self._items, None)
        if item is not None:
            key, payload = item
            self._pending.append((key, self._executor.submit(self._prepare, payload)))

    def take(self, key, timeout=120.0):
        actual, future = self._pending[0]
        if actual != key:
            raise RuntimeError(f"Crop prefetch plan expected {actual}, got {key}")
        self._pending.popleft()
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            if future.done() and not future.cancelled():
                # A worker can raise TimeoutError itself. Surface that exception.
                return future.result()
            future.cancel()
            return None
        finally:
            self._submit_next()

    def close(self):
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._pending.clear()
