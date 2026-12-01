from tinycache import CountingCache, LRUCache


def test_order_after_several_gets():
    cache = LRUCache(3)
    for key in "abc":
        cache.put(key, key.upper())
    cache.get("a")
    cache.get("b")
    assert cache.keys() == ["c", "a", "b"]


def test_refresh_with_larger_capacity():
    cache = LRUCache(3)
    for key in "xyz":
        cache.put(key, 0)
    cache.get("x")
    cache.put("w", 0)
    assert cache.keys() == ["z", "x", "w"]


def test_counting_cache_refreshes_on_hit():
    cache = CountingCache(2)
    cache.put("p", 1)
    cache.put("q", 2)
    cache.get("p")
    cache.put("r", 3)
    assert "p" in cache and "q" not in cache
