# A limit order book: price-time priority with two heaps and lazy cancellation
import heapq, itertools
from dataclasses import dataclass

@dataclass
class Order:
    id: int; side: str; price: float; qty: int; live: bool = True

class OrderBook:
    """Best bid = highest buy, best ask = lowest sell. Ties go to the earliest order (FIFO)."""
    def __init__(self):
        self.bids, self.asks, self.orders, self.seq = [], [], {}, itertools.count()

    def add(self, oid, side, price, qty):                       # O(log n) per insert + matches
        o, trades = Order(oid, side, price, qty), []
        book, cross = (self.asks, lambda p: p <= price) if side == "buy" else (self.bids, lambda p: p >= price)
        while o.qty and book:
            key, _, top = book[0]
            if not top.live: heapq.heappop(book); continue      # lazy delete of cancelled orders
            best = key if side == "buy" else -key
            if not cross(best): break
            fill = min(o.qty, top.qty); o.qty -= fill; top.qty -= fill
            trades.append((top.id, oid, best, fill))            # trade at the resting order's price
            if top.qty == 0: top.live = False; heapq.heappop(book)
        if o.qty:                                               # rest the remainder on the book
            heapq.heappush(self.bids if side == "buy" else self.asks,
                           (-price if side == "buy" else price, next(self.seq), o))
            self.orders[oid] = o
        return trades

    def cancel(self, oid):                                      # O(1): mark, clean up later
        if oid in self.orders: self.orders[oid].live = False

    def top(self):
        for book in (self.bids, self.asks):
            while book and not book[0][2].live: heapq.heappop(book)
        bid = -self.bids[0][0] if self.bids else None
        ask = self.asks[0][0] if self.asks else None
        return bid, ask

ob = OrderBook()
ob.add(1, "sell", 101.0, 5); ob.add(2, "sell", 101.0, 5); ob.add(3, "sell", 102.0, 10)
ob.add(4, "buy", 99.0, 7); ob.cancel(4); ob.add(5, "buy", 98.5, 3)
print("trades:", ob.add(6, "buy", 101.5, 8))                   # fills order 1 fully, then 2 partly
bid, ask = ob.top()
print(f"best bid {bid}, best ask {ask}, spread {ask - bid:.2f}, mid {(ask + bid) / 2:.2f}")
assert ob.top() == (98.5, 101.0)
