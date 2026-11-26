# ML coding gym, agentic: the control code around the model is where agents succeed or fail
import json

TOOLS = {
    "search_claims": {"schema": {"query": str, "k": int}, "roles": {"adjuster", "investigator"}, "side_effect": False},
    "refer_claim":   {"schema": {"claim_id": str, "reason": str}, "roles": {"adjuster"}, "side_effect": True},
}

def validate_args(tool, raw_json):
    """Never trust model JSON: parse, check required keys, types, and no extras."""
    try: args = json.loads(raw_json)
    except json.JSONDecodeError as e: return None, f"invalid JSON: {e.msg}"
    schema = TOOLS[tool]["schema"]
    if set(args) != set(schema): return None, f"expected keys {sorted(schema)}"
    bad = [k for k, t in schema.items() if not isinstance(args[k], t)]
    return (args, None) if not bad else (None, f"wrong types: {bad}")

def authorise(tool, role):                       # permission-aware registry
    return tool in TOOLS and role in TOOLS[tool]["roles"]

def run_agent(goal, policy, role, max_steps=5):
    """Bounded loop: plan -> act -> observe, with a step budget, validation, permissions and dedupe."""
    trace, done_effects = [], set()
    for step in range(max_steps):
        action = policy(goal, trace)              # the planner (an LLM in real life)
        if action["type"] == "final": return action["text"], trace
        tool = action["tool"]
        if not authorise(tool, role): trace.append(("denied", tool)); continue
        args, err = validate_args(tool, action["args"])
        if err: trace.append(("invalid", err)); continue          # feed the error back, let it retry
        key = (tool, json.dumps(args, sort_keys=True))
        if TOOLS[tool]["side_effect"] and key in done_effects: trace.append(("duplicate-skipped", tool)); continue
        done_effects.add(key); trace.append(("ok", tool, args))   # the executor (real tool call here)
    return "stopped: step budget exhausted", trace

script = iter([{"type": "tool", "tool": "search_claims", "args": '{"query": "seepage", "k": "5"}'},
               {"type": "tool", "tool": "search_claims", "args": '{"query": "seepage", "k": 5}'},
               {"type": "tool", "tool": "refer_claim", "args": '{"claim_id": "CLM-7", "reason": "pattern"}'},
               {"type": "tool", "tool": "refer_claim", "args": '{"claim_id": "CLM-7", "reason": "pattern"}'},
               {"type": "final", "text": "Referred CLM-7 to investigations."}])
answer, trace = run_agent("triage CLM-7", lambda g, t: next(script), role="adjuster")
for t in trace: print(" ", t)
print("answer:", answer)
loop_forever = lambda g, t: {"type": "tool", "tool": "search_claims", "args": '{"query": "x", "k": 1}'}
print("runaway agent ->", run_agent("x", loop_forever, "investigator")[0])
assert not authorise("refer_claim", "investigator")
