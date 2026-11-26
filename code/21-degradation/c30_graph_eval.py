# A knowledge graph as an answer key for RAG evaluation
from collections import defaultdict

# Triples extracted once from the source documents (by an LLM or rules), reviewed by experts.
KG = [("Policy BRN-2026-H", "has_clause", "Clause 4.2(b)"),
      ("Clause 4.2(b)", "excludes", "gradual seepage"),
      ("Clause 4.2(b)", "unless", "notified within 14 days"),
      ("Policy BRN-2026-H", "underwritten_by", "Bernoulli Re"),
      ("Bernoulli Re", "regulated_by", "the PRA")]
out = defaultdict(list)
for s, p, o in KG:
    out[s].append((p, o))

def check(claims):
    """Fact precision: share of the answer's claimed triples that exist in the graph."""
    ok = [c for c in claims if c in KG]
    return len(ok) / len(claims), [c for c in claims if c not in KG]

def multi_hop_questions(start, hops=2):
    """Walk graph paths to generate golden questions that need 2+ documents to answer."""
    qs = []
    for p1, mid in out[start]:
        for p2, end in out[mid]:
            qs.append((f"What does the {p1.replace('_', ' ')} target of {start} {p2.replace('_', ' ')}?", end))
    return qs

answer_claims = [("Clause 4.2(b)", "excludes", "gradual seepage"),       # extracted from the RAG answer
                 ("Clause 4.2(b)", "unless", "notified within 30 days")]  # the hallucinated number
precision, bad = check(answer_claims)
print(f"fact precision {precision:.0%}; unsupported: {bad}")
for q, a in multi_hop_questions("Policy BRN-2026-H"):
    print("golden multi-hop:", q, "->", a)
