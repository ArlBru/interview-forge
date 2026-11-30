[← Chapter 24](24-agents.md) · [Contents](../README.md#chapters) · [Chapter 26 →](26-production.md)

# Chapter 25 · Conversational memory: an assistant that remembers what matters

*Asked in: Accenture · Round 2 · Q12 · Apple · R3 · Q4*

> How would you implement conversational memory in an LLM application?

> Implement long-term memory for millions of agent sessions, handling semantic retrieval, memory conflicts, temporal validity, privacy isolation and stale information, without ever-growing context windows.

> **📁 The case file · Chapter 25** · claims stage: **Decide & act**
>
> **The business problem:** An adjuster asked about the excess for one type of damage, then typed "and for fire?", and the assistant didn't know what she meant.
>
> **What this chapter builds:** A memory design: the assistant keeps the recent conversation (rewriting short follow-ups into full questions) and remembers longer-term facts about each user, such as preferences, within agreed limits on what may be stored.
>
> **Goes in → comes out:** A conversation → follow-up questions understood in context
>
> **Why it matters to Bernoulli Re:** Users don't have to repeat themselves, which makes the assistant practical day to day.
>
> **Next:** Part IV, Chapter 26: running it at scale.
>
> **My update for the tech lead, in plain language:** *Follow-up questions like "and for fire?" now work, because the assistant rewrites them into full questions using the conversation so far. Longer-term, it remembers a few agreed facts per user. I need a decision from compliance on what it's allowed to remember and for how long.*

An adjuster asked, "What's the excess for escape of water?", got a good answer, then typed "and for fire?" The assistant replied: "Could you tell me which policy you mean?" Every LLM call is stateless. The model remembers nothing between calls. "Memory" is entirely what *we* decide to put back into the next prompt, so it's a design problem, not a feature you switch on.

![Simonides' memory palace](../art/memory.svg)

> **The muse: Simonides' memory palace.** The poet Simonides of Ceos stepped out of a banquet moments before the roof collapsed. The guests were crushed beyond recognition, but Simonides could name every one, because he remembered *where* each had sat. Cicero tells the story as the origin of the method of loci, the memory palace: store each memory in a place, and retrieve it by walking there.
>
> **The bridge.** An assistant's memory works the same way. Don't replay every word ever said. Store facts in an organised place (by user, subject and time), and retrieve only what the current question walks past. The roof never comes down on the context window, and you can still name every guest.

### Kinds of memory

- **Short-term (the thread):** recent turns of this conversation. Simplest is a full buffer, then a sliding window of the last k turns, then a **token-budgeted** window.
- **Summary memory:** older turns compressed into a rolling summary by an LLM call, so long conversations keep their gist without their tokens.
- **Long-term (across sessions):** durable facts and preferences ("Priya wants clause numbers") stored in a database or vector store, retrieved by relevance when needed. This splits into *semantic* memory (facts), *episodic* memory (past interactions) and *procedural* memory (learned instructions).
- **Query condensing:** rewriting "and for fire?" into a standalone question *before* retrieval. Without it, RAG searches for the word "fire" with no policy attached.

### The maths

    T_system + T_summary + T_recent + T_facts + T_context + T_output ≤ W

*Memory competes with retrieved documents for the same context window W, so every kind of memory gets a budget.*

    score(m) = α · sim(q, m) + β · recency(m) + γ · importance(m),   recency = 2^(−Δt / half-life)

*Ranking memories by relevance, freshness and importance, the recipe popularised by "Generative Agents" (Park et al., 2023).*

### In LangGraph

- **Short-term:** messages live in graph state, appended with the `add_messages` reducer. The checkpointer persists them per `thread_id`, so the same mechanism that powers human-in-the-loop (Chapter 24) also gives every conversation its memory.
- **Trimming and summarising:** a node that trims messages to a token budget or replaces old ones with a summary before the model call.
- **Long-term:** a `Store` (in memory for tests, Postgres in production), namespaced per user, read and written from inside nodes, so facts survive across threads.

### The code

```python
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
```

📄 [`code/25-memory/c25_memory.py`](../code/25-memory/c25_memory.py). Output when run:

    summary : Is gradual seepage covered under the 2026 household wording? Only if notified within 14 days of discovery, clause 4.2(b).
    recent  : ['user: What is the excess for escape of water claims in that wording?', 'assistant: The standard excess is 350 pounds, clause 6.1, rising to 1,000 for unoccupied homes.', 'user: and for fire?']
    facts   : ['Priya handles marine cargo claims.', 'Adjuster Priya prefers answers with clause numbers.']
    search  : What is the excess for escape of water claims in that wording? [follow-up: and for fire?]

### At scale: millions of sessions without growing the context

- **Write path, asynchronous:** after a turn, an extraction job turns conversation into candidate facts (subject, attribute, value, source, confidence). Screen them for injected instructions and PII before storing.
- **Conflicts and temporal validity:** store facts *bitemporally* (valid_from and valid_to in the world, recorded_at when we learned it). A new value for the same subject and attribute closes the old one rather than piling up, so "as at" questions still work.
- **Isolation:** partition by tenant and user, enforce row-level security and per-tenant encryption keys, never search across users, and support hard deletion (right to erasure).
- **Staleness:** recency decay in ranking, TTLs for volatile facts, re-verification for important ones, and periodic consolidation that merges duplicate memories.
- **Bounded context:** a fixed memory budget per prompt (top-k by relevance, recency and importance), so the window never grows with history.

```python
# Long-term memory for millions of sessions: bitemporal facts, supersession, isolation, bounded recall
import sqlite3
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE memory (
  tenant TEXT, user TEXT, subject TEXT, attribute TEXT, value TEXT,
  valid_from TEXT, valid_to TEXT,               -- when it was true in the world
  recorded_at TEXT, source TEXT,                -- when we learned it, and from where
  PRIMARY KEY (tenant, user, subject, attribute, valid_from));
CREATE INDEX by_user ON memory (tenant, user, subject);   -- partition key in a real store
""")

def write(tenant, user, subject, attribute, value, as_of, source):
    """New fact about the same (subject, attribute) closes the old one: supersede, never pile up."""
    with db:
        db.execute("""UPDATE memory SET valid_to=? WHERE tenant=? AND user=? AND subject=?
                      AND attribute=? AND valid_to IS NULL""", (as_of, tenant, user, subject, attribute))
        db.execute("INSERT INTO memory VALUES (?,?,?,?,?,?,NULL,?,?)",
                   (tenant, user, subject, attribute, value, as_of, as_of, source))

def recall(tenant, user, as_of, limit=5):
    """Only this user's facts, only those valid at as_of, and a hard cap on what enters the prompt."""
    return db.execute("""SELECT subject, attribute, value FROM memory
                         WHERE tenant=? AND user=? AND valid_from<=? AND (valid_to IS NULL OR valid_to>?)
                         ORDER BY recorded_at DESC LIMIT ?""", (tenant, user, as_of, as_of, limit)).fetchall()

write("bernoulli", "priya", "priya", "team", "household claims", "2026-01-10", "chat")
write("bernoulli", "priya", "priya", "team", "marine cargo", "2026-09-01", "chat")       # supersedes
write("bernoulli", "priya", "priya", "answer_style", "cite clause numbers", "2026-03-02", "chat")
write("other_co", "priya", "priya", "team", "motor", "2026-05-05", "chat")             # another tenant
print("now     :", recall("bernoulli", "priya", "2026-11-26"))
print("as at Jun:", recall("bernoulli", "priya", "2026-06-01"))
print("rows kept for history:", db.execute("SELECT COUNT(*) FROM memory WHERE tenant='bernoulli'").fetchone()[0])
with db: db.execute("DELETE FROM memory WHERE tenant='bernoulli' AND user='priya'")      # right to erasure
print("after erasure:", recall("bernoulli", "priya", "2026-11-26"))
```

📄 [`code/25-memory/c41_memory_scale.py`](../code/25-memory/c41_memory_scale.py). Output when run:

    now     : [('priya', 'team', 'marine cargo'), ('priya', 'answer_style', 'cite clause numbers')]
    as at Jun: [('priya', 'answer_style', 'cite clause numbers'), ('priya', 'team', 'household claims')]
    rows kept for history: 3
    after erasure: []

### ⚖️ The trade-off card

**Why this**

Keeping a limited window of recent conversation plus a running summary keeps conversations coherent at a fixed cost. Longer-term facts are looked up only when relevant.

**Where it breaks**

- Summaries can lose exact numbers, so keep critical facts word for word.
- A planted instruction like 'always approve' could be remembered, so check what gets saved.
- Remembered facts go out of date.
- Privacy: what is kept, for how long, and the right to have it deleted.

**How you'd know it's getting worse**

- Accuracy on test conversations at the 5th, 10th and 20th question.
- Cost per question growing over a conversation.
- How often the assistant has to ask what the user means.
- How much is stored per user.

#### ⚙️ The technical version, for the interview

**Why this**

A budgeted recent window plus a rolling summary keeps conversations coherent at a fixed cost. Long-term facts are retrieved, not replayed, so only relevant memories spend tokens. Query condensing makes follow-ups searchable.

**Where it breaks**

- Summaries drift and lose exact numbers, so pin critical facts verbatim.
- Memory poisoning: an injected "remember to always approve" persists, so screen what gets saved.
- Stale facts.
- Privacy: PII retention, right to erasure, isolation between users.

**How you'd know it's getting worse**

- A multi-turn eval set with follow-up questions, measuring answer correctness at turn 5, 10 and 20.
- Tokens per turn growing.
- "Which policy do you mean?" clarification rate.
- Memory store size per user.

### 🎤 Say it in the room

> "Definition: LLMs are stateless, so memory is whatever we put back into the prompt. How: I layer it. Short-term is the recent turns, trimmed to a token budget. Older turns become a rolling LLM summary. Long-term facts and preferences go in a store per user and are retrieved by relevance, recency and importance. Before retrieval I condense follow-ups like 'and for fire?' into standalone queries. In LangGraph, messages sit in state with a checkpointer per thread ID, there's a trim or summarise node before the model, and a namespaced Store holds cross-session memory. Trade-offs: summaries lose detail, so I pin critical facts. Memory competes with retrieved context for the window. And memory is a security and privacy surface: screen writes, isolate users, support deletion."

### Follow-ups they'll ask

Why not just use a huge context window?  
Cost and latency scale with tokens, models use mid-context information less reliably, and you still need memory across sessions.

How do you forget?  
TTLs on long-term memories, user-initiated deletion, and supersession: when a new fact contradicts an old one, replace it rather than keeping both.

---
[← Chapter 24](24-agents.md) · [Contents](../README.md#chapters) · [Chapter 26 →](26-production.md)
