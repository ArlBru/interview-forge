# Chapter 11: two medium problems you can solve on a whiteboard
from collections import Counter, OrderedDict
import heapq

def top_k_frequent(items, k):
    """Bucket sort by frequency. Time O(n), space O(n)."""
    counts = Counter(items)                       # O(n)
    buckets = [[] for _ in range(len(items) + 1)]
    for item, c in counts.items():
        buckets[c].append(item)
    out = []
    for c in range(len(buckets) - 1, 0, -1):      # highest frequency first
        for item in buckets[c]:
            out.append(item)
            if len(out) == k:
                return out
    return out

def top_k_heap(items, k):
    """Heap version. Time O(n log k), space O(n). Better when k is tiny."""
    return [x for x, _ in heapq.nlargest(k, Counter(items).items(), key=lambda kv: kv[1])]

class LRUCache:
    """get and put in O(1): a hash map + a doubly linked list (OrderedDict is both)."""
    def __init__(self, capacity):
        self.cap, self.data = capacity, OrderedDict()
    def get(self, key):
        if key not in self.data:
            return -1
        self.data.move_to_end(key)                # mark as most recently used
        return self.data[key]
    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.cap:
            self.data.popitem(last=False)         # evict least recently used

def second_largest(nums):
    """Largest value strictly below the max. One pass: time O(n), space O(1)."""
    first = second = None
    for x in nums:
        if first is None or x > first:
            first, second = x, first            # old max becomes runner-up
        elif x != first and (second is None or x > second):
            second = x
    return second                               # None if fewer than 2 distinct values

causes = ["flood", "fire", "flood", "theft", "flood", "fire", "hail"]
assert top_k_frequent(causes, 2) == ["flood", "fire"]
assert top_k_heap(causes, 2) == ["flood", "fire"]
assert top_k_frequent([], 3) == []
cache = LRUCache(2)
cache.put("a", 1); cache.put("b", 2); cache.get("a"); cache.put("c", 3)
assert cache.get("b") == -1 and cache.get("a") == 1 and cache.get("c") == 3
assert second_largest([4, 9, 2, 9, 7]) == 7          # duplicates of the max
assert second_largest([-3, -1, -2]) == -2 and second_largest([5, 5]) is None
assert second_largest([]) is None
print("all tests pass")
