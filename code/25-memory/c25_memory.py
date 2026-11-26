# Conversational memory: a token budget, a rolling summary, and long-term recall
import math, re, time
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

hv = HashingVectorizer(n_features=2**12, alternate_sign=False, norm="l2")
embed = lambda texts: hv.transform(texts).toarray()         # stand-in for a real embedder
n_tokens = lambda t: int(len(t.split()) * 1.3)                # use the model's tokenizer

class Memory:
    def __init__(self, budget=120, summarise=None):
        self.turns, self.summary, self.facts = [], "", []      # short-term, compressed, long-term
        self.budget = budget
        self.summarise = summarise or (lambda old, turns: (old + " " + " ".join(
            t["text"].split(". ")[0] for t in turns)).strip())  # swap in an LLM summary call

    def add(self, role, text):
        self.turns.append({"role": role, "text": text, "t": time.time()})
        while sum(n_tokens(t["text"]) for t in self.turns) > self.budget and len(self.turns) > 2:
            old = self.turns[:2]                               # oldest exchange leaves the window
            self.summary = self.summarise(self.summary, old)   # ...but is folded into the summary
            self.turns = self.turns[2:]

    def remember(self, fact, importance=0.5):                 # long-term, across sessions
        self.facts.append({"text": fact, "imp": importance, "t": time.time(), "vec": embed([fact])[0]})

    def recall(self, query, k=2, half_life_s=7 * 86_400):
        q = embed([query])[0]
        def score(f):                                          # relevance + recency + importance
            recency = math.exp(-math.log(2) * (time.time() - f["t"]) / half_life_s)
            return float(f["vec"] @ q) + 0.3 * recency + 0.3 * f["imp"]
        return [f["text"] for f in sorted(self.facts, key=score, reverse=True)[:k]]

    def context(self, query):
        return {"summary": self.summary, "facts": self.recall(query),
                "recent": [f'{t["role"]}: {t["text"]}' for t in self.turns]}

def condense(question, recent_turns):
    """Follow-ups like 'and for fire?' are unsearchable alone: rewrite with context."""
    previous = [t[6:] for t in recent_turns if t.startswith("user: ") and t[6:] != question]
    if len(question.split()) < 5 and previous:               # in production: an LLM rewrite
        return f"{previous[-1]} [follow-up: {question}]"
    return question

m = Memory(budget=45)
m.remember("Adjuster Priya prefers answers with clause numbers.", importance=0.9)
m.remember("Priya handles marine cargo claims.", importance=0.6)
m.add("user", "Is gradual seepage covered under the 2026 household wording?")
m.add("assistant", "Only if notified within 14 days of discovery, clause 4.2(b).")
m.add("user", "What is the excess for escape of water claims in that wording?")
m.add("assistant", "The standard excess is 350 pounds, clause 6.1, rising to 1,000 for unoccupied homes.")
m.add("user", "and for fire?")
ctx = m.context("excess for fire claims")
print("summary :", ctx["summary"])
print("recent  :", ctx["recent"])
print("facts   :", ctx["facts"])
print("search  :", condense("and for fire?", ctx["recent"]))
