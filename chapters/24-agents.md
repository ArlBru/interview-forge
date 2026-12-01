[← Chapter 23](23-posttraining.md) · [Contents](../README.md#chapters) · [Chapter 25 →](25-memory.md)

# Chapter 24 · An agent that knows when to stop and ask

*Asked in: PwC · Stage 2 · Q1 · PwC · Stage 1 · Q4 · Accenture GenAI · R2 · Q13 · Accenture AI/ML · R1 · Q1 · Apple · R3 · Q1 · from scratch*

> Explain an agentic AI architecture, why you used [LangGraph](glossary.md#g-langgraph "Popular open-source toolkits for building AI applications. LangChain links prompts, models and tools together (LCEL is its shorthand for chaining steps). LangGraph builds agents as explicit flowcharts with saved state, pauses and resumes.") or LangChain, and what alternatives you considered.

> How would you add Human-in-the-Loop to LangGraph, including pausing and resuming agent execution?

> Explain LangChain and its architecture. How would you build an AI agent using LangGraph?

> Design a distributed multi-agent system processing 100K+ [concurrent](glossary.md#g-concurrency "Doing many tasks in overlapping time instead of one after another. Async is a way of doing this when most of the time is spent waiting, for example for a website or provider to reply.") workflows, with [idempotency](glossary.md#g-idempotency "Designing an action so that doing it twice has the same effect as doing it once. Essential when requests may be retried."), state consistency, fault recovery and exactly-once business effects despite [retries](glossary.md#g-retry "Retrying repeats a failed request. Backoff waits longer between each retry. A circuit breaker stops sending requests altogether for a while when a service is clearly down.") and partial failures.

> **📁 The case file · Chapter 24** · claims stage: **Decide & act**
>
> **The business problem:** For claims over £50,000 nothing may happen until an adjuster approves, and that approval may take minutes or days.
>
> **What this chapter builds:** An AI assistant that carries out the routine steps (looking up the policy, scoring the claim, finding similar cases, drafting a recommendation), then stops and waits for a person to approve. The [waiting state is saved](glossary.md#g-checkpoint "Saving the exact state of a task partway through, so it can pause and resume later, even after a restart."), so nothing is lost if a server restarts.
>
> **Goes in → comes out:** A new claim → a reviewed, approved and fully logged decision
>
> **Why it matters to Bernoulli Re:** Automation handles routine work while people keep control of the big decisions.
>
> **Next:** Chapter 25: remembering the conversation.
>
> **My update for the tech lead, in plain language:** *The assistant now does the routine steps on its own and then stops for an adjuster before anything above £50,000 goes ahead. The waiting state is saved, so a restart doesn't lose anything or repeat an action. I chose a tool built for pause-and-resume over a simpler script because approvals can take days.*

New words in this chapter, explained in the glossary:[AI agent, tools and human-in-the-loop](glossary.md#g-agent)[LangChain, LangGraph and LCEL](glossary.md#g-langgraph)[Concurrency, async and parallel processing](glossary.md#g-concurrency)[Idempotency](glossary.md#g-idempotency)[Retry, backoff and circuit breaker](glossary.md#g-retry)[Checkpoint and durable state](glossary.md#g-checkpoint)[Retrieval-augmented generation (RAG)](glossary.md#g-rag)[Guardrails](glossary.md#g-guardrails)[Large language model (LLM)](glossary.md#g-llm)[API, service and rate limit](glossary.md#g-api)[FastAPI, Pydantic, uvicorn, schema and JSON](glossary.md#g-webstack)[ReAct, function calling and structured output](glossary.md#g-react)[Model routing](glossary.md#g-routing)[Threads, processes and the GIL](glossary.md#g-threads)[Observability, tracing, SLO and error budget](glossary.md#g-observability)[CrewAI, AutoGen and Temporal](glossary.md#g-otherframeworks)[Feature](glossary.md#g-feature)[Batching](glossary.md#g-batching)[Prompt and prompt engineering](glossary.md#g-prompt)[Parsing](glossary.md#g-parse)[Embedding](glossary.md#g-embedding)[Vector database and index](glossary.md#g-vectordb)[BERT and GPT (two kinds of language model)](glossary.md#g-bert)[Attention heads, layers and parameters](glossary.md#g-multihead)[Chunking](glossary.md#g-chunk)[Knowledge graph and multi-hop questions](glossary.md#g-kg)[Context engineering and harness](glossary.md#g-contexteng)[MCP and A2A](glossary.md#g-mcp)[Faithfulness and LLM-as-judge](glossary.md#g-faithful)[Calibration](glossary.md#g-calibration)[Training, gradient and backpropagation](glossary.md#g-gradient)[Dead-letter queue, outbox, lease and heartbeat](glossary.md#g-deadletter)[Queue](glossary.md#g-queue)[Latency](glossary.md#g-latency)[CI/CD, tests and regression suites](glossary.md#g-cicd)

The final piece: an assistant that takes a new claim, looks up the policy ([RAG](glossary.md#g-rag "A way of answering questions where the system first retrieves the relevant passages from your own documents, then the AI writes an answer using only those, with references.")), scores it (the triage model), searches similar claims, drafts a recommendation, and, for anything over £50,000, *waits* for an adjuster to approve before anything happens. The waiting is the hard part. A human might answer in four minutes or four days, and the server may restart in between.

![The Sorcerer's Apprentice](../art/agents.svg)

> **The muse: The Sorcerer's Apprentice.** In Goethe's ballad (and, later, the animated film version), a sorcerer's apprentice enchants a broom to fetch water while his master is away. It works, then it won't stop. He splits the broom with an axe and gets two brooms. The flood is ended only when the master returns and speaks the word.
>
> **The bridge.** Every agent framework is an apprentice's spellbook. The essential parts are the step limit and the word that stops the brooms: an `interrupt()` before anything irreversible, with state checkpointed so the master can return days later and decide. Autonomy without a stop condition isn't intelligence. It's a flood.

### Agentic architecture

> **💡 In plain words**
>
> An agent is an AI model running in a loop: look at the situation, choose a tool, see the result, repeat until the job's done. What makes it safe to use in a business is everything around that loop.
>
> **State:** one structured record of the job so far, passed from step to step. **Tools:** the things it may use, each with a defined input format and permissions. **Control flow:** how freely it decides what to do next. The advice is to give it the least freedom that does the job: a fixed workflow with one AI decision is easier to audit than a free-roaming agent. **Memory and persistence:** the state is saved at every step, so a job survives restarts and can be replayed or audited. **[Guardrails](glossary.md#g-guardrails "Checks and limits placed around an AI system: what goes in, what comes out, and what actions it may take.") and people:** approval before anything with consequences, limits on steps and time, and a record of everything.
>
> The diagram shows the flow: assess (search the documents, score the risk) → wait for human approval if the risk is high → act → end.

An agent is an [LLM](glossary.md#g-llm "An AI model trained on enormous amounts of text to predict the next piece of text. That simple skill, at scale, lets it answer questions, summarise and write.") in a control loop: it reasons about state, chooses a tool, observes the result and repeats until done. Around that core sits the engineering that makes it shippable:

- **State:** a typed object passed between steps (claim, retrieved clauses, scores, draft, decision).
- **Tools:** retrieval, the triage model [API](glossary.md#g-api "An API is the agreed way for one system to send requests to another. A rate limit is the maximum number of requests a provider accepts in a period; above it, they refuse (error 429)."), SQL, email, each with a [schema](glossary.md#g-webstack "The building blocks of the model's web service. JSON is a common text format for data. A schema defines exactly which fields and types are allowed. Pydantic checks data against a schema in Python. FastAPI builds the web service and uvicorn runs it. An endpoint is one address the service answers on, such as /predict.") and permissions.
- **Control flow:** a single [ReAct](glossary.md#g-react "Ways an AI uses tools. Function calling: the model outputs a precise request to run a named tool with arguments. ReAct: the model alternates reasoning ('I need the policy') and acting (calling a tool). Structured output: the answer is forced into a fixed format like a form, so code can read it.") loop, a [router](glossary.md#g-routing "Sending each request to the cheapest model that can handle it well, and only the hard ones to the expensive model."), plan-and-execute, or a supervisor with specialist sub-agents. Prefer the *least* autonomy that does the job. A fixed workflow with one LLM decision point beats a free-roaming agent for auditability.
- **Memory and persistence:** checkpointed state per [thread](glossary.md#g-threads "Ways to run work at the same time. Threads share memory inside one program; processes are separate programs. In Python, the GIL (global interpreter lock) means only one thread runs Python code at once, so heavy calculation needs separate processes, while waiting on networks suits threads or async. An event loop is the scheduler behind async."), so runs survive restarts and can be resumed, replayed or audited.
- **Guardrails and humans:** approval gates before side effects (Chapter 20), step limits, timeouts, and [tracing](glossary.md#g-observability "Observability means being able to see what a system is doing inside. Tracing follows one request through every step. An SLO (service level objective) is a target, such as '99% of requests under 100 ms'; the error budget is how much you're allowed to miss it.") (LangSmith, OpenTelemetry).

#### The triage graph

**assess**RAG + model score

**human_review**interrupt() if risk \> 0.7

**act**Pay or refer

**END**

### Why LangGraph, and what else I considered

> **💡 In plain words**
>
> This table is a model answer to "why did you choose that tool?": list the alternatives and say why each did or didn't fit.
>
> The requirements were: a person must approve before anything happens, the wait might be days, and every step must be auditable. **LangGraph** was chosen because it draws the process as an explicit flowchart, saves the state at every step, and can pause and resume natively. **LangChain** is good for simple straight-line steps (used inside one step here). **Plain code** would work, but you'd have to build the pause-and-resume yourself. **LlamaIndex** is strongest at search, not at coordinating approvals. **[CrewAI](glossary.md#g-otherframeworks "Alternatives considered for the agent. CrewAI and AutoGen coordinate several AI agents with more autonomy. Temporal is a general tool for long-running, reliable workflows, without AI-specific features.") and AutoGen** give the AI more freedom than a regulated process should allow. **Temporal** is excellent at long-running reliable workflows, but has no AI-specific [features](glossary.md#g-feature "One piece of information about each case that the model can use, such as an amount, a date or a count. A model's inputs are its features.").

| Option                          | Strength                                                                                                            | Why or why not here                                                                                        |
|---------------------------------|---------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| LangGraph                       | Explicit graph of nodes and edges with cycles, typed state, built-in checkpointing, interrupt and resume, streaming | **Chosen.** Human approval and durable pause/resume were requirements, and an explicit graph is auditable. |
| LangChain (chains, LCEL)        | Integrations and quick linear pipelines                                                                             | Good for the RAG chain inside a node. Weak for long-running, branching, resumable flows.                   |
| Plain Python + function calling | No framework lock-in, simplest to debug                                                                             | A strong option. You'd hand-build checkpointing and resume, which is exactly what LangGraph gives you.     |
| LlamaIndex                      | Retrieval-centric: indexing, query engines                                                                          | Great for the RAG layer, less so for orchestration with humans.                                            |
| CrewAI / AutoGen                | Multi-agent role-play and conversations                                                                             | More autonomy than this regulated process needs; harder to audit.                                          |
| Temporal / Step Functions       | Industrial durable workflows                                                                                        | Excellent durability, but LLM-native features are DIY. Worth it at very high volume.                       |

### Human-in-the-loop in LangGraph: how pause and resume actually work

> **💡 In plain words**
>
> How the "wait for a person" step works, in plain steps.
>
> 1\. The workflow saves its state after every step, to a database in production. 2. When it reaches the approval step, it calls `interrupt()`: it stops, saves everything, and hands a summary to the review screen. 3. Each job has an ID (one per trade idea or claim), so any part of the system can look it up later, even days later. 4. When the person decides, the system resumes that job with their answer. 5. Important subtlety: on resume, the approval step *starts again from its beginning*. So nothing with consequences may happen before the pause, or it would happen twice.
>
> There are also simpler options: "always stop before this step", and letting the person edit the draft before it continues.

- **Compile with a checkpointer.** The graph saves state after every step (in memory for tests, Postgres or Redis in production).
- **Call `interrupt(payload)` inside a node.** Execution stops, the state is persisted, and the payload is returned to the caller under `__interrupt__` for your review UI.
- **Identify the run by `thread_id`** (one per claim). Any process can later inspect it with `get_state`.
- **Resume with `Command(resume=value)`** on the same thread. The interrupted node *re-runs from its start*, and `interrupt()` now returns the human's value. So code before the interrupt must be idempotent: no side effects above it.
- Alternatives: static breakpoints (`interrupt_before=["act"]`) for approve-before-node, and editing state before resuming for "fix the draft and continue".

### The code

```python
# LangGraph: an agent that pauses for a human, survives the wait, then resumes
from typing import TypedDict
from langgraph.checkpoint.memory import InMemorySaver   # Postgres/Redis saver in production
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

class State(TypedDict):
    claim_id: str
    amount: float
    risk: float
    decision: str

def assess(state: State):
    risk = 0.9 if state["amount"] > 50_000 else 0.2          # the model / LLM call goes here
    return {"risk": risk}

def route(state: State):
    return "human_review" if state["risk"] > 0.7 else "act"

def human_review(state: State):
    # Execution stops HERE. State is checkpointed; the payload goes to your review UI.
    verdict = interrupt({"claim_id": state["claim_id"], "risk": state["risk"],
                         "question": "Refer to investigations?"})
    return {"decision": "refer" if verdict["approve"] else "pay"}

def act(state: State):
    return {"decision": state.get("decision") or "pay"}       # side effects AFTER approval

g = StateGraph(State)
g.add_node("assess", assess); g.add_node("human_review", human_review); g.add_node("act", act)
g.add_edge(START, "assess")
g.add_conditional_edges("assess", route, ["human_review", "act"])
g.add_edge("human_review", "act"); g.add_edge("act", END)
app = g.compile(checkpointer=InMemorySaver())

cfg = {"configurable": {"thread_id": "CLM-00042"}}            # one thread per case
paused = app.invoke({"claim_id": "CLM-00042", "amount": 82_000}, cfg)
print("paused for:", paused["__interrupt__"][0].value)
print("next node:", app.get_state(cfg).next)

# ... hours later, from another process, after an adjuster clicks "Refer" ...
done = app.invoke(Command(resume={"approve": True}), cfg)
print("decision:", done["decision"])
print("low-value claim:", app.invoke({"claim_id": "CLM-7", "amount": 900},
                                      {"configurable": {"thread_id": "CLM-7"}})["decision"])
```

📄 [`code/24-agents/c19_langgraph_hitl.py`](../code/24-agents/c19_langgraph_hitl.py). Output when run:

    paused for: {'claim_id': 'CLM-00042', 'risk': 0.9, 'question': 'Refer to investigations?'}
    next node: ('human_review',)
    decision: refer
    low-value claim: pay

### LangChain's architecture

> **💡 In plain words**
>
> LangChain is organised in layers. **The core** defines one standard way to run any step (once, in groups, streaming) and a shorthand for chaining steps together (the \| symbol, called LCEL). **Integrations** wrap hundreds of AI models, databases and document readers behind standard interfaces, so you can swap one provider for another. **Orchestration** (LangGraph) handles long-running workflows with state and pauses. **Observability** records what happened at each step, for debugging and evaluation.

- **langchain-core:** the *Runnable* interface (invoke, [batch](glossary.md#g-batching "Processing several requests together instead of one at a time, which uses the hardware more efficiently."), stream, async) and LCEL, the `|` operator that composes runnables; [prompts](glossary.md#g-prompt "A prompt is the instruction and information given to a language model. Prompt engineering is writing those instructions so the model reliably does what you want, often with examples."), messages, output [parsers](glossary.md#g-parse "Reading a document's structure correctly: which parts are headings, paragraphs, tables and figures, and in what order.").
- **Integrations:** chat models, [embedding](glossary.md#g-embedding "A list of numbers that represents the meaning of a piece of text (or an image), so that similar meanings end up as similar numbers.") models, [vector stores](glossary.md#g-vectordb "A database built to store embeddings and quickly find the ones closest to a query. The index is the structure that makes that search fast."), retrievers, document loaders, text splitters, tools, each behind a standard interface, so providers are swappable.
- **Orchestration:** LangGraph for stateful, cyclic, durable agent graphs (this chapter).
- **Observability and evaluation:** callbacks and tracing, with LangSmith as the hosted option.

```python
# LangChain's core idea: everything is a Runnable, composed with | (LCEL)
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

docs = {"seepage": "Clause 4.2(b): gradual seepage excluded unless notified within 14 days.",
        "excess": "Clause 6.1: standard excess £350."}
retriever = RunnableLambda(lambda q: [v for k, v in docs.items() if k in q.lower()])  # swap: vector store retriever

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context and cite the clause. Context:\n{context}"),
    ("human", "{question}")])
llm = FakeListChatModel(responses=["Excluded unless notified within 14 days [Clause 4.2(b)]."])  # swap: ChatOpenAI, ChatAnthropic...

chain = (RunnableParallel(context=retriever | RunnableLambda("\n".join), question=RunnablePassthrough())
         | prompt | llm | StrOutputParser())

print(chain.invoke("Is seepage covered?"))
print(type(chain).__name__, "->", [type(s).__name__ for s in chain.steps])
# The same chain also supports .batch([...]), .stream(...), and async .ainvoke(...) for free.
```

📄 [`code/24-agents/c29_lcel.py`](../code/24-agents/c29_lcel.py). Output when run:

    Excluded unless notified within 14 days [Clause 4.2(b)].
    RunnableSequence -> ['RunnableParallel', 'ChatPromptTemplate', 'FakeListChatModel', 'StrOutputParser']

### Build one from scratch: a research agent in six steps

> **💡 In plain words**
>
> What a framework does for you, done by hand so you can explain it.
>
> 1\. **Connect to the AI model**, keeping the access key secret. 2. **Define the answer's shape**: a form with fixed fields (topic, summary, sources, tools used), so code can rely on it. 3. **Write the instructions**, including a scratchpad where tool results accumulate. 4. **Give it tools**, ordinary functions whose descriptions tell the AI when to use them; good descriptions are what make it choose correctly. 5. **Run the loop**: ask the AI; if it requests a tool, run it and pass back the result; repeat until it answers, with a maximum number of steps. That loop is all an "agent" really is. 6. **Check the answer** fits the form; if not, ask again with the error.

Tutorials for beginners usually build the same thing: a research agent that calls an LLM (Claude or [GPT](glossary.md#g-bert "BERT-style models read a whole text in both directions and are good at understanding and sorting it. GPT-style models write text one piece at a time and are good at generating answers.")), uses tools, and returns structured output your code can rely on. Here is that build for Bernoulli Re, with every step visible, so you can explain what a framework's one-liner does underneath:

- **Set up the model and the API key.** A virtual environment, a `.env` file kept out of git, and one line to create the chat model.
- **Define the output.** A Pydantic model describes the answer you want (topic, summary, sources, tools used), and a parser adds its format instructions to the prompt.
- **Write the prompt template.** System instructions, the user's query, and an *agent scratchpad* where tool calls and results accumulate.
- **Add tools.** Prebuilt ones (web search, Wikipedia) or your own: a decorated Python function whose docstring and type hints become the schema the model reads. Good descriptions decide whether the model picks the right tool.
- **Run the loop.** Call the model; if it requests tools, execute them and append the results; repeat until it answers, with a step limit. That loop is all an "agent executor" is.
- **Parse the output.** Validate the final text against the Pydantic model, and retry with the error if it fails.

```python
# Build a tool-calling research agent from scratch with LangChain primitives
# Steps: model -> structured output schema -> prompt template -> tools -> agent loop -> parse
import json, pathlib, tempfile
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from pydantic import BaseModel, Field

# 1. Model + API keys: never in code. Locally a git-ignored .env loaded with python-dotenv;
#    in production a secrets manager. The real model is one line, then bind the tools:
#    from langchain_anthropic import ChatAnthropic   (or langchain_openai.ChatOpenAI)
#    llm = ChatAnthropic(model="<model-name>").bind_tools(list(TOOLS.values()))

# 2. Structured output: the shape your code expects back
class ClaimBrief(BaseModel):
    topic: str = Field(description="what was researched")
    summary: str
    sources: list[str]
    tools_used: list[str]
parser = PydanticOutputParser(pydantic_object=ClaimBrief)

# 3. Prompt template: instructions + format instructions + the question + a scratchpad
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a claims research assistant. Use tools when needed, then answer ONLY "
               "in this format:\n{format_instructions}"),
    ("human", "{query}"),
    MessagesPlaceholder("agent_scratchpad"),          # tool calls and results accumulate here
]).partial(format_instructions=parser.get_format_instructions())

# 4. Tools: the docstring and type hints become the schema the model sees
POLICY_KB = {"seepage": "Clause 4.2(b): gradual seepage excluded unless notified within 14 days."}
@tool
def search_policy(query: str) -> str:
    """Search Bernoulli Re policy wordings for a coverage question."""   # a 'prebuilt-style' lookup tool
    return next((v for k, v in POLICY_KB.items() if k in query.lower()), "No matching clause.")

OUT = pathlib.Path(tempfile.gettempdir()) / "research_output.txt"
@tool
def save_to_file(text: str) -> str:
    """Save the final research brief to a text file."""                  # a custom tool with a side effect
    OUT.write_text(text); return f"saved to {OUT.name}"
TOOLS = {t.name: t for t in (search_policy, save_to_file)}

# 5. The agent loop: what AgentExecutor / LangGraph's prebuilt agents do for you
def run_agent(llm, query, max_steps=5):
    messages = prompt.invoke({"query": query, "agent_scratchpad": []}).to_messages()
    for _ in range(max_steps):                                   # bounded: no runaway loops
        ai = llm.invoke(messages); messages.append(ai)
        if not ai.tool_calls:                                     # no tool requested: final answer
            return parser.parse(ai.content)                       # 6. parse into the Pydantic model
        for call in ai.tool_calls:                                # execute each requested tool
            result = TOOLS[call["name"]].invoke(call["args"]) if call["name"] in TOOLS else "unknown tool"
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
    raise RuntimeError("step budget exhausted")

# A scripted stand-in for the tool-bound model, so this runs without an API key
class ScriptedLLM:
    def __init__(self):
        self.turns = iter([
            AIMessage(content="", tool_calls=[{"name": "search_policy", "args": {"query": "gradual seepage"}, "id": "c1"}]),
            AIMessage(content="", tool_calls=[{"name": "save_to_file", "args": {"text": "Seepage: excluded unless notified in 14 days"}, "id": "c2"}]),
            AIMessage(content=json.dumps({"topic": "gradual seepage cover", "summary": "Excluded unless notified within 14 days.",
                                          "sources": ["Policy wording, Clause 4.2(b)"], "tools_used": ["search_policy", "save_to_file"]}))])
    def invoke(self, messages): return next(self.turns)

print("tool schema the model sees:", search_policy.args)
brief = run_agent(ScriptedLLM(), "Is gradual seepage covered? Save a short brief.")
print(type(brief).__name__, "->", brief.summary, "|", brief.sources, "|", brief.tools_used)
print("file written:", OUT.read_text())
```

📄 [`code/24-agents/c47_agent_from_scratch.py`](../code/24-agents/c47_agent_from_scratch.py). Output when run:

    tool schema the model sees: {'query': {'title': 'Query', 'type': 'string'}}
    ClaimBrief -> Excluded unless notified within 14 days. | ['Policy wording, Clause 4.2(b)'] | ['search_policy', 'save_to_file']
    file written: Seepage: excluded unless notified in 14 days

The scripted model stands in for `ChatAnthropic(...).bind_tools(tools)`, so the file runs without an API key. Swap one line for the real thing. From here, the rest of this chapter adds what production needs: checkpoints, human approval, permission gates and idempotent side effects.

### Function calling, and LlamaIndex

> **💡 In plain words**
>
> **Function calling** is the mechanism behind every agent. You describe each tool in a fixed format (name, purpose, inputs). The AI replies not with text but with a request: "run this tool with these inputs". Your code checks the inputs, runs the tool and passes back the result. The AI never runs anything itself, which is exactly why the safety checks sit at that handover.
>
> On top of that sit planning styles: think-act-observe (ReAct), plan everything then execute, or check your own result and retry.
>
> **LlamaIndex** is LangChain's counterpart focused on getting data in and searching it well. Use it when that's the hard part, and LangChain/LangGraph when coordinating steps and approvals is the hard part. Many teams use both, or neither.

**Function calling** is the mechanism under every agent. You describe tools as JSON schemas (name, description, typed [parameters](glossary.md#g-multihead "A model's parameters (or weights) are the millions or billions of numbers it adjusts while learning. They're organised in layers stacked on top of each other; within each attention layer, several 'heads' each look for a different kind of relationship between words.")). The model replies with a structured tool call instead of text. *Your code* validates the arguments, executes the call and returns the result as a tool message. The model continues until it answers. The model never runs anything itself, which is why the gate in Chapter 20 sits exactly there. Planning patterns sit on top: ReAct (think, act, observe), plan-and-execute (plan the steps, then run them), and reflection (check the result, retry).

**LlamaIndex** is the retrieval-first counterpart to LangChain: data connectors and readers, node parsers ([chunking](glossary.md#g-chunk "Cutting long documents into smaller passages so the right piece can be found and handed to the AI.")), indexes (vector, keyword, summary, [knowledge graph](glossary.md#g-kg "A knowledge graph stores facts as links between things ('swap X is governed by agreement Y'). Multi-hop questions need several of these links chained together to answer.")), retrievers, query engines and chat engines (retrieve + synthesise), response synthesisers, and event-driven Workflows for agents. Choose LlamaIndex when the hard part is getting data in and retrieving it well, LangChain and LangGraph when the hard part is orchestration. Many teams use both, or neither, preferring plain Python with the provider SDK.

### Context engineering, protocols and evaluating agents

> **💡 In plain words**
>
> **[Context engineering](glossary.md#g-contexteng "Context engineering is deciding exactly what goes into the AI's input at each step: instructions, retrieved documents, tool results, memory. The harness is all the surrounding code that manages this, plus tools, permissions, retries and logging.")** is choosing exactly what the AI sees at each step: instructions, documents, tool results, memory, in what order and how much. Most agent failures are context failures: something missing, out of date, irrelevant or too much. **[MCP](glossary.md#g-mcp "Two emerging standards. MCP (Model Context Protocol) is a standard way for AI agents to connect to tools and data. A2A (agent-to-agent) is a standard way for separate agents to find each other and hand over tasks.") and A2A** are emerging standards for connecting agents to tools and to other agents. The **harness**, all the code around the AI, is where reliability is increasingly won.
>
> **Evaluating agents** means checking at several levels (the model, each tool, memory, the whole workflow, the business result) and along several dimensions (did it succeed, how many steps and how much cost, quality, correct tool use, safety, impact). Methods: automatic measures, AI judges checked against people, test scenarios of increasing difficulty, and a full record of every step.

**Context engineering** is deciding what enters the model's window at each step: instructions, retrieved data, tool results, memory and history, in what order and how much. Most agent failures are context failures: missing, stale, noisy or overflowing. **MCP** standardises how agents reach tools and data; **A2A** standardises how independent agents delegate to each other. The **harness** (context manager, tool registry, state store, policies, tracing) is increasingly where reliability is won.

**Evaluate agents in layers** (model, tool, memory, agent, orchestration, system, application) and **along dimensions** (task success, efficiency, cost, output quality, tool-use correctness, multi-agent coordination, user experience, human–AI collaboration, safety, business impact). Methods: automated metrics, [LLM judges](glossary.md#g-faithful "Faithfulness measures whether an answer sticks to what its sources say. An LLM judge is a language model used to grade answers automatically, checked against human grading.") [calibrated](glossary.md#g-calibration "Whether a model's probabilities can be taken literally: of all the cases it calls 20% likely, do about 20% happen?") against human annotation, scenario suites with complexity [gradients](glossary.md#g-gradient "Training is the repeated process of making a prediction, measuring the mistake and nudging the model to do better. The gradient says which direction to nudge each setting. Backpropagation is how a neural network works that out for every layer.") and stress tests, and full tracing (OpenTelemetry, LangSmith, Langfuse and similar). The catalogue of 20 agentic patterns is in Chapter 32.

### At scale: 100K workflows, exactly-once effects

> **💡 In plain words**
>
> Running 100,000 workflows at once, where messages can be delayed, repeated or lost, but each real-world effect (a payment, an order) must happen exactly once.
>
> The key insight: you can't guarantee a message arrives exactly once, but you *can* make sure that receiving it twice has no extra effect. The tools: **save state at every step** and give each workflow one owner at a time; **an ID on every action** so the receiver ignores repeats; **an [outbox](glossary.md#g-deadletter "Patterns for reliable background work. An outbox records an action in the same step as the change it belongs to, so it's never lost. A lease or heartbeat lets other workers take over a job if its worker dies. A dead-letter queue holds jobs that keep failing, for a person to inspect.")**, where the state change and the outgoing message are saved together in one step, so you can never do one without the other; **sagas**, which undo earlier steps (a refund) if a later one fails; **heartbeats**, so work from a crashed worker is picked up by another; a **problem-jobs [queue](glossary.md#g-queue "A waiting line of tasks. When work arrives faster than it can be done, the queue grows, and so does the wait.")** for workflows that keep failing; and **saving the AI's decisions**, so a replay doesn't ask the AI again and get a different answer.

Exactly-once *delivery* doesn't exist in distributed systems. What you can build is exactly-once *effects*: at-least-once delivery plus idempotent handling.

- **Durable state:** every step checkpoints to a database (a Postgres checkpointer, or a workflow engine such as Temporal). Partition by workflow ID so one worker owns a workflow at a time. Optimistic concurrency (a version number) rejects stale writes.
- **Idempotency keys:** each side effect is keyed by (workflow, step). The receiver dedupes, so a redelivered "pay" is a no-op.
- **Transactional outbox:** the state change and the intent to call out are written in one database transaction, and a relay delivers the outbox at least once. You can never commit state without the message, or send the message without state.
- **Sagas:** multi-service workflows get compensating actions (refund, release) instead of distributed transactions.
- **Fault recovery:** leases or heartbeats re-queue work from dead workers, replay resumes from the last checkpoint, and poison workflows go to a dead-letter queue after N attempts.
- **LLM-specific:** store model outputs in the checkpoint, so a replay doesn't re-sample a different decision.

```python
# Exactly-once EFFECTS from at-least-once delivery: idempotency keys + a transactional outbox
import random, sqlite3
random.seed(39)
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE steps    (workflow TEXT, step TEXT, result TEXT, PRIMARY KEY (workflow, step));
CREATE TABLE outbox   (key TEXT PRIMARY KEY, payload TEXT, sent INTEGER DEFAULT 0);
CREATE TABLE payments (key TEXT PRIMARY KEY, amount REAL);   -- the external system, dedupes on key
""")

class Crash(Exception): ...

def run_step(wf, step, fn):
    """Checkpointed step: if it already committed, replay the stored result, don't redo it."""
    row = db.execute("SELECT result FROM steps WHERE workflow=? AND step=?", (wf, step)).fetchone()
    if row: return row[0]
    result = fn()
    with db:                                                      # ONE transaction: state + intent
        db.execute("INSERT INTO steps VALUES (?,?,?)", (wf, step, result))
        if step == "decide" and result == "pay":
            db.execute("INSERT OR IGNORE INTO outbox (key, payload) VALUES (?,?)", (f"{wf}:pay", "1200.00"))
    return result

SENDS = [0]
def relay():
    """Separate worker: delivers outbox rows at least once; the receiver dedupes by key."""
    for key, payload in db.execute("SELECT key, payload FROM outbox WHERE sent=0").fetchall():
        if random.random() < 0.3: raise Crash("relay died after sending, before marking")
        SENDS[0] += 1
        db.execute("INSERT OR IGNORE INTO payments VALUES (?,?)", (key, float(payload)))  # idempotent
        if random.random() < 0.3: raise Crash("crash between send and mark")
        with db: db.execute("UPDATE outbox SET sent=1 WHERE key=?", (key,))

def workflow(wf):
    run_step(wf, "assess", lambda: "low_risk")
    if random.random() < 0.3: raise Crash("worker died mid-workflow")
    run_step(wf, "decide", lambda: "pay")

for wf in [f"CLM-{i}" for i in range(200)]:
    for attempt in range(20):                                     # the queue redelivers until done
        try: workflow(wf); break
        except Crash: pass
while db.execute("SELECT COUNT(*) FROM outbox WHERE sent=0").fetchone()[0]:  # relay restarts
    try: relay()
    except Crash: pass
paid = db.execute("SELECT COUNT(*), COUNT(DISTINCT key) FROM payments").fetchone()
print(f"payment messages sent {SENDS[0]} (redeliveries happen) ->", end=" ")
print(f"workflows 200 | payments {paid[0]} | distinct {paid[1]} | duplicates {paid[0] - paid[1]}")
print("outbox undelivered:", db.execute("SELECT COUNT(*) FROM outbox WHERE sent=0").fetchone()[0])
```

📄 [`code/24-agents/c39_exactly_once.py`](../code/24-agents/c39_exactly_once.py). Output when run:

    payment messages sent 278 (redeliveries happen) -> workflows 200 | payments 200 | distinct 200 | duplicates 0
    outbox undelivered: 0

### ⚖️ The trade-off card

**Why this**

The process needs pauses that survive restarts, steps that can be audited, and approval before money moves. The tool I chose provides these directly and keeps the steps under our control rather than the AI's.

**Where it breaks**

- Steps before the pause may run twice when the work resumes, so they must be safe to repeat.
- If the saved state is only held in memory, a restart loses it.
- Open-ended agents can loop, so cap the number of steps.
- If people are asked to approve too often, they approve without reading.

**How you'd know it's getting worse**

- Success rate on a fixed set of test scenarios.
- Steps and cost per task, and how often tasks loop or time out.
- How often people override it: rising means it's getting worse; near zero may mean nobody is really checking.
- How long tasks wait for approval.

#### ⚙️ The technical version, for the interview

**Why this**

The process needed durable pauses, auditable steps and approvals before money moves. LangGraph provides checkpointing and interrupt/resume natively, while keeping the control flow explicit rather than leaving it to the LLM.

**Where it breaks**

- Non-idempotent code before `interrupt()` runs twice on resume.
- An in-memory checkpointer loses paused runs on restart.
- Framework API churn.
- Open-ended agents loop: add step limits.
- Approval fatigue: humans rubber-stamp if asked too often.

**How you'd know it's getting worse**

- Task success rate on a scenario suite.
- Steps and tool calls per task, and loop or timeout rate.
- Human override rate: rising means the agent is worse, near zero may mean rubber-stamping.
- Paused-thread age.
- Cost per task.

### 🎤 Say it in the room

> "My agent is a graph, not a free-roaming loop. Typed state flows through nodes: assess, which calls RAG and the triage model, then a conditional edge to human review when risk is high, then act. I chose LangGraph over plain LangChain chains because I needed cycles, durable checkpointing and native pause and resume. I considered plain function calling, which is simpler but means hand-building persistence, CrewAI and AutoGen, which give more autonomy than a regulated process should have, and Temporal, which is great durability but with LLM features done by hand. For human-in-the-loop: compile with a Postgres checkpointer, call interrupt with a payload inside the review node, return it to the UI, and key each run by thread ID. Later, any process resumes it with Command(resume=...). The node re-runs from the top on resume, so everything before the interrupt must be idempotent, and side effects happen only after approval."

### Follow-ups they'll ask

Single agent or multi-agent?  
Start single, with good tools. Split into a supervisor plus specialists only when the prompts and toolsets genuinely conflict. Each extra agent adds [latency](glossary.md#g-latency "How long one request takes, from asking to getting the answer."), cost and failure modes.

How do you test an agent?  
A scenario suite with expected tool calls and outcomes, run in [CI](glossary.md#g-cicd "CI (continuous integration) automatically runs tests every time code changes; CD (continuous delivery) automatically releases changes that pass. A regression suite checks that things that used to work still do.") with mocked tools. Plus trajectory evaluation (did it take sensible steps?) and tracing in production.

---
[← Chapter 23](23-posttraining.md) · [Contents](../README.md#chapters) · [Chapter 25 →](25-memory.md)
