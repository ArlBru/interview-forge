# Document intelligence: schema-first extraction where every field carries its evidence
import json
from pydantic import BaseModel, Field, ValidationError, field_validator

class Evidence(BaseModel):
    page: int = Field(ge=1)
    quote: str = Field(min_length=3)          # verbatim span from the page

class ClaimFields(BaseModel):
    claim_id: str = Field(pattern=r"^CLM-\d{5}$")
    peril: str
    paid_gbp: float = Field(ge=0)
    evidence: dict[str, Evidence]             # one Evidence per extracted field

    @field_validator("peril")
    @classmethod
    def known_peril(cls, v):
        if v not in {"Flood", "Fire", "Theft", "Storm"}:
            raise ValueError(f"unknown peril {v!r}")
        return v

def validate(llm_json: str, pages: dict[int, str]):
    """Parse, type-check, then prove each quote exists on the cited page."""
    try:
        rec = ClaimFields.model_validate_json(llm_json)
    except ValidationError as e:
        return None, [err["msg"] for err in e.errors()]           # -> retry with the errors
    missing = [f for f, ev in rec.evidence.items() if ev.quote not in pages.get(ev.page, "")]
    return (rec, []) if not missing else (None, [f"unsupported: {m}" for m in missing])

pages = {1: "| CLM-00007 | Fire | 2026-08-17 | 56,433 |"}
good = {"claim_id": "CLM-00007", "peril": "Fire", "paid_gbp": 56433,
        "evidence": {"paid_gbp": {"page": 1, "quote": "56,433"}, "peril": {"page": 1, "quote": "Fire"}}}
bad = {**good, "paid_gbp": 65433, "evidence": {"paid_gbp": {"page": 1, "quote": "65,433"}}}
print(validate(json.dumps(good), pages)[0])
print(validate(json.dumps(bad), pages)[1])            # hallucinated number caught -> human queue
print(validate(json.dumps({**good, "peril": "Asteroid"}), pages)[1])
