# Agent security without LLM guardrails: taint tracking + a deterministic policy gate
from dataclasses import dataclass

@dataclass(frozen=True)
class Val:
    value: object
    source: str            # "user", "system", or "retrieved:<doc>" -> untrusted

    @property
    def tainted(self): return self.source.startswith("retrieved")

POLICY = {  # per tool: which arguments must NOT come from untrusted text, and entitlement checks
    "send_payment": {"trusted_args": {"payee_account", "amount"}, "max_amount": 5_000},
    "search_claims": {"trusted_args": set()},
}

def gate(tool, args: dict, user):
    rule = POLICY.get(tool)
    if rule is None: return False, f"{tool} is not an allowed tool"
    for name in rule["trusted_args"]:
        if args[name].tainted:                                        # data flow, not model judgement
            return False, f"{name} came from {args[name].source}: needs human confirmation"
    if tool == "send_payment":
        if args["payee_account"].value not in user["payees_on_file"]:
            return False, "payee not on the claimant's file"
        if args["amount"].value > rule["max_amount"]:
            return False, "amount above this user's limit"
    return True, "ok"

user = {"id": "adj-17", "payees_on_file": {"GB29NWBK60161331926819"}}
# The LLM read a poisoned PDF and proposes paying an account it found inside the document:
proposal = {"payee_account": Val("GB94BARC10201530093459", "retrieved:loss_report.pdf"),
            "amount": Val(4_800, "system")}
print(gate("send_payment", proposal, user))
proposal_ok = {"payee_account": Val("GB29NWBK60161331926819", "system"), "amount": Val(1_200, "system")}
print(gate("send_payment", proposal_ok, user))
print(gate("delete_claim", {}, user))
