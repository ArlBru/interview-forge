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
