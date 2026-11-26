# Prompting techniques as code: few-shot + structured output, then self-consistency voting
import json, random
from collections import Counter

EXAMPLES = [("Water came through the ceiling from the flat above.", "escape_of_water"),
            ("Burglars forced the back door and took jewellery.", "theft"),
            ("A chip pan caught light and the kitchen was gutted.", "fire")]

def few_shot_prompt(note, cot=False):
    parts = ["SYSTEM: You classify UK household claim notes. Reply as JSON: "
             '{"peril": one of [escape_of_water, theft, fire, storm, other], "reason": short string}']
    for text, label in EXAMPLES:                                   # few-shot: show, don't tell
        parts.append(f"NOTE: {text}\nJSON: {json.dumps({'peril': label, 'reason': '...'})}")
    if cot:                                                        # chain-of-thought instruction
        parts.append("Think step by step about the cause before choosing.")
    parts.append(f"NOTE: {note}\nJSON:")
    return "\n\n".join(parts)

def self_consistency(sample, prompt, n=7):
    """Sample n reasoning paths at temperature > 0, majority-vote the final answers."""
    votes = Counter(json.loads(sample(prompt))["peril"] for _ in range(n))
    answer, count = votes.most_common(1)[0]
    return answer, count / n, dict(votes)                         # agreement doubles as confidence

random.seed(28)
def fake_llm(prompt):                                              # stand-in for a T > 0 model call
    return json.dumps({"peril": random.choices(["storm", "escape_of_water"], [0.7, 0.3])[0], "reason": "..."})

p = few_shot_prompt("High winds lifted roof tiles and rain soaked the loft.", cot=True)
print(p.splitlines()[0][:72] + " ...")
print("prompt has", p.count("NOTE:"), "notes (3 examples + 1 query)")
print("self-consistency:", self_consistency(fake_llm, p))
