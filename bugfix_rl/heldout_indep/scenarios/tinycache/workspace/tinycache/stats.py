from .lru import LRUCache


class CountingCache(LRUCache):
    """LRUCache that counts hits and misses."""

    _MISSING = object()

    def __init__(self, capacity):
        super().__init__(capacity)
        self.hits = 0
        self.misses = 0

    def get(self, key, default=None):
        value = super().get(key, self._MISSING)
        if value is self._MISSING:
            self.misses += 1
            return default
        self.hits += 1
        return value
