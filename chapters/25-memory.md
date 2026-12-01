[← Chapter 24](24-agents.md) · [Contents](../README.md#chapters) · [Chapter 26 →](26-production.md)

# Chapter 25 · Conversational memory: an assistant that remembers what matters

*Asked in: Accenture · Round 2 · Q12 · Apple · R3 · Q4*

> How would you implement [conversational memory](glossary.md#g-memory "AI models forget everything between messages. Memory is what the system deliberately saves and sends back, so follow-up questions make sense.") in an [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") application?

> Implement long-term memory for millions of [agent](glossary.md#g-agent "An AI agent is an AI system that carries out steps on its own, using tools such as search or databases. Human-in-the-loop means a person must approve certain steps before they happen.") sessions, handling semantic retrieval, memory conflicts, [temporal](glossary.md#g-otherframeworks "Alternatives considered for the agent. CrewAI and AutoGen coordinate several AI agents with more autonomy. Temporal is a general tool for long-running, reliable workflows, without AI-specific features.") validity, privacy isolation and stale information, without ever-growing [context windows](glossary.md#g-context "The maximum amount of text a language model can consider at once, including the question, any documents provided and its answer.").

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

New words in this chapter, explained in the glossary:[Conversational memory](glossary.md#g-memory)[Large language model (LLM)](glossary.md#g-llm)[AI agent, tools and human-in-the-loop](glossary.md#g-agent)[CrewAI, AutoGen and Temporal](glossary.md#g-otherframeworks)[Context window](glossary.md#g-context)[Prompt and prompt engineering](glossary.md#g-prompt)[Feature](glossary.md#g-feature)[Query rewriting, multi-query and HyDE](glossary.md#g-hyde)[Threads, processes and the GIL](glossary.md#g-threads)[Heap, hash map, LRU cache, union-find and Big-O](glossary.md#g-dsa)[Token](glossary.md#g-token)[Vector database and index](glossary.md#g-vectordb)[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[Attention heads, layers and parameters](glossary.md#g-multihead)[Checkpoint and durable state](glossary.md#g-checkpoint)[Prompt injection](glossary.md#g-injection)[PII, ACLs, data residency and audit trail](glossary.md#g-pii)[Reranker and top-k](glossary.md#g-rerank)[Accuracy, and why it misleads on rare events](glossary.md#g-accuracy)[Drift](glossary.md#g-drift)[LangChain, LangGraph and LCEL](glossary.md#g-langgraph)[Latency](glossary.md#g-latency)[Throughput](glossary.md#g-throughput)

An adjuster asked, "What's the excess for escape of water?", got a good answer, then typed "and for fire?" The assistant replied: "Could you tell me which policy you mean?" Every LLM call is stateless. The model remembers nothing between calls. "Memory" is entirely what *we* decide to put back into the next [prompt](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples."), so it's a design problem, not a [feature](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.") you switch on.

![Simonides' memory palace](../art/memory.svg)

> **The muse: Simonides' memory palace.** The poet Simonides of Ceos stepped out of a banquet moments before the roof collapsed. The guests were crushed beyond recognition, but Simonides could name every one, because he remembered *where* each had sat. Cicero tells the story as the origin of the method of loci, the memory palace: store each memory in a place, and retrieve it by walking there.
>
> **The bridge.** An assistant's memory works the same way. Don't replay every word ever said. Store facts in an organised place (by user, subject and time), and retrieve only what the current question walks past. The roof never comes down on the context window, and you can still name every guest.

### Kinds of memory

> **💡 In plain words**
>
> The AI itself forgets everything between messages, so "memory" is whatever the system saves and hands back. There are several kinds.
>
> **Short-term:** the recent conversation, either all of it, the last few exchanges, or as much as fits in a budget. **Summary memory:** older parts of the conversation condensed into a running summary. **Long-term:** facts and preferences kept across conversations, looked up when relevant; facts about the world, records of past conversations, and learned instructions are kept separately. **[Query condensing](glossary.md#g-hyde "Techniques that improve a question before searching: rewriting a follow-up into a full question, searching with several phrasings, or (HyDE) having the AI draft a hypothetical answer and searching for passages similar to that."):** turning a short follow-up like "and for fire?" into a full question before searching, so the search knows what it's about.

- **Short-term (the [thread](glossary.md#g-threads "Ways to run work at the same time. Threads share memory inside one program; processes are separate programs. In Python, the GIL (global interpreter lock) means only one thread runs Python code at once, so heavy calculation needs separate processes, while waiting on networks suits threads or async. An event loop is the scheduler behind async.")):** recent turns of this conversation. Simplest is a full buffer, then a [sliding window](glossary.md#g-dsa "Standard data structures. A hash map finds an item by key instantly. A heap keeps the largest (or smallest) item on top. An LRU cache keeps recently used items and drops the oldest. Union-find groups connected items. Big-O describes how running time grows with the size of the input.") of the last k turns, then a **token-budgeted** window.
- **Summary memory:** older turns compressed into a rolling summary by an LLM call, so long conversations keep their gist without their [tokens](glossary.md#g-token "The small pieces of text an AI model reads and writes: whole words, parts of words or punctuation. Cost and limits are counted in tokens.").
- **Long-term (across sessions):** durable facts and preferences ("Priya wants clause numbers") stored in a database or [vector store](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast."), retrieved by relevance when needed. This splits into *semantic* memory (facts), *episodic* memory (past interactions) and *procedural* memory (learned instructions).
- **Query condensing:** rewriting "and for fire?" into a standalone question *before* retrieval. Without it, [RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.") searches for the word "fire" with no policy attached.

### The maths

> **💡 In plain words**
>
> Two formulas, in words.
>
> The first is a budget: the instructions, the summary, the recent conversation, remembered facts, retrieved documents and the answer must all fit within the AI's maximum input size. Memory competes with documents for the same space, so each gets a share.
>
> The second ranks which memories to include: a mix of how relevant a memory is to the current question, how recent it is (its weight halves after a set time, like radioactive decay), and how important it was marked. The [weights](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.") α, β, γ set the balance.

    T_system + T_summary + T_recent + T_facts + T_context + T_output ≤ W

*Memory competes with retrieved documents for the same context window W, so every kind of memory gets a budget.*

    score(m) = α · sim(q, m) + β · recency(m) + γ · importance(m),   recency = 2^(−Δt / half-life)

*Ranking memories by relevance, freshness and importance, the recipe popularised by "Generative Agents" (Park et al., 2023).*

### In LangGraph

> **💡 In plain words**
>
> How memory works in the framework used in this course. **Short-term:** the conversation is part of the workflow's saved state, stored per conversation ID, which is the same saving mechanism that makes approval pauses work. **Keeping it short:** a step trims old messages or replaces them with a summary before each AI call. **Long-term:** a separate store, organised per user, that any step can read from and write to, so facts survive from one conversation to the next.

- **Short-term:** messages live in graph state, appended with the `add_messages` reducer. The [checkpointer](glossary.md#g-checkpoint "Saving the exact state of a task partway through, so it can pause and resume later, even after a restart.") persists them per `thread_id`, so the same mechanism that powers human-in-the-loop (Chapter 24) also gives every conversation its memory.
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

> **💡 In plain words**
>
> Remembering things for millions of users without the AI's input growing forever.
>
> **Writing memories, in the background:** after each conversation, a separate job extracts candidate facts, and screens out [planted instructions](glossary.md#g-injection "An attack where hidden instructions are planted in text the AI will read, to make it do something it shouldn't.") and personal data before saving. **Facts change:** each fact records when it was true and when it was learned, so a new value closes off the old one instead of piling up, and "what did we know in June?" can still be answered. **Keep users apart:** separate storage and [encryption](glossary.md#g-pii "Data protection basics. PII is personally identifiable information. ACLs (access control lists) say who may see what. Data residency rules say which country data must stay in. An audit trail records who did what and when.") per client and user, never search across users, and support deletion on request. **Keep it fresh:** older memories count for less, some expire, important ones are re-checked, and duplicates are merged. **Fixed budget:** each prompt includes only the top few memories, so the input never grows with history.

- **Write path, asynchronous:** after a turn, an extraction job turns conversation into candidate facts (subject, attribute, value, source, confidence). Screen them for injected instructions and PII before storing.
- **Conflicts and temporal validity:** store facts *bitemporally* (valid_from and valid_to in the world, recorded_at when we learned it). A new value for the same subject and attribute closes the old one rather than piling up, so "as at" questions still work.
- **Isolation:** partition by tenant and user, enforce row-level security and per-tenant encryption keys, never search across users, and support hard deletion (right to erasure).
- **Staleness:** recency decay in ranking, TTLs for volatile facts, re-verification for important ones, and periodic consolidation that merges duplicate memories.
- **Bounded context:** a fixed memory budget per prompt ([top-k](glossary.md#g-rerank "Top-k means keeping only the k best search results. A reranker is a second, more careful step that re-orders a shortlist so the best results really are at the top.") by relevance, recency and importance), so the window never grows with history.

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

- [Accuracy](glossary.md#g-accuracy "Accuracy is the share of all predictions that were right. When the event is rare, a model that always says 'no' scores very high accuracy and is useless.") on test conversations at the 5th, 10th and 20th question.
- Cost per question growing over a conversation.
- How often the assistant has to ask what the user means.
- How much is stored per user.

#### ⚙️ The technical version, for the interview

**Why this**

A budgeted recent window plus a rolling summary keeps conversations coherent at a fixed cost. Long-term facts are retrieved, not replayed, so only relevant memories spend tokens. Query condensing makes follow-ups searchable.

**Where it breaks**

- Summaries [drift](glossary.md#g-drift "When the data coming into a live model gradually (or suddenly) differs from the data it was trained on, so its predictions become less reliable.") and lose exact numbers, so pin critical facts verbatim.
- Memory poisoning: an injected "remember to always approve" persists, so screen what gets saved.
- Stale facts.
- Privacy: PII retention, right to erasure, isolation between users.

**How you'd know it's getting worse**

- A multi-turn eval set with follow-up questions, measuring answer correctness at turn 5, 10 and 20.
- Tokens per turn growing.
- "Which policy do you mean?" clarification rate.
- Memory store size per user.

### 🎤 Say it in the room

> "Definition: LLMs are stateless, so memory is whatever we put back into the prompt. How: I layer it. Short-term is the recent turns, trimmed to a token budget. Older turns become a rolling LLM summary. Long-term facts and preferences go in a store per user and are retrieved by relevance, recency and importance. Before retrieval I condense follow-ups like 'and for fire?' into standalone queries. In [LangGraph](glossary.md#g-langgraph "Popular open-source toolkits for building AI applications. LangChain links prompts, models and tools together (LCEL is its shorthand for chaining steps). LangGraph builds agents as explicit flowcharts with saved state, pauses and resumes."), messages sit in state with a checkpointer per thread ID, there's a trim or summarise node before the model, and a namespaced Store holds cross-session memory. Trade-offs: summaries lose detail, so I pin critical facts. Memory competes with retrieved context for the window. And memory is a security and privacy surface: screen writes, isolate users, support deletion."

### Follow-ups they'll ask

Why not just use a huge context window?  
Cost and [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer.") scale with tokens, models use mid-context information less reliably, and you still need memory across sessions.

How do you forget?  
TTLs on long-term memories, user-initiated deletion, and supersession: when a new fact contradicts an old one, replace it rather than keeping both.

---
[← Chapter 24](24-agents.md) · [Contents](../README.md#chapters) · [Chapter 26 →](26-production.md)
