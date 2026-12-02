"""
Deal diagnosis: stall-cause definitions, deal record, and classifier agent.

Step 1 of the staged build. Nothing here depends on any specific LLM
provider: `classify_deal` takes any function that maps (system_prompt,
user_prompt) -> str, so you can plug in Azure OpenAI / Foundry, Claude, etc.

All sample deals are SYNTHETIC. Keep real employer data out of this repo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Callable, Optional


# --------------------------------------------------------------------------
# 1. Stall causes (11)
# --------------------------------------------------------------------------
class StallCause(str, Enum):
    NO_CHAMPION = "no_champion"
    WRONG_BUYER = "wrong_buyer"
    BUDGET_TIMING = "budget_timing"
    COMPETITOR_LOCK_IN = "competitor_lock_in"
    CONTRACT_NOT_UP = "contract_not_up"
    LOST_PRIORITY = "lost_priority"
    STALE_CONTACT = "stale_contact"
    WEAKENING_BUSINESS_CASE = "weakening_business_case"
    CORPORATE_CHANGE = "corporate_change"
    PRICE_VALUE_GAP = "price_value_gap"
    EXTERNAL_DISRUPTION = "external_disruption"


# One-line definition + the *different next move* each cause implies.
# A category only earns a place if it points to a different next move.
CAUSE_GUIDE: dict[StallCause, dict[str, str]] = {
    StallCause.NO_CHAMPION: {
        "definition": "Nobody inside the customer is actively pushing the deal.",
        "next_move": "Build or find a champion; re-engage with a value story for them.",
    },
    StallCause.WRONG_BUYER: {
        "definition": "Contact cannot approve the spend or is not the decision maker.",
        "next_move": "Get a new introduction to the real decision maker.",
    },
    StallCause.BUDGET_TIMING: {
        "definition": "Need is real, but money or the fiscal calendar is not lined up (includes budget freezes).",
        "next_move": "Confirm the next budget window; stay warm and schedule a dated follow-up.",
    },
    StallCause.COMPETITOR_LOCK_IN: {
        "definition": "An incumbent is entrenched, or you are the comparison quote.",
        "next_move": "Find what the comparison hinges on; differentiate on that or step back.",
    },
    StallCause.CONTRACT_NOT_UP: {
        "definition": "An existing lease or agreement has not expired yet.",
        "next_move": "Get the end date and calendar the re-engagement; do not push before then.",
    },
    StallCause.LOST_PRIORITY: {
        "definition": "Project was deprioritized after a reorg, new executive, or competing initiatives.",
        "next_move": "Reconnect it to a current priority or wait for a trigger; otherwise deprioritize.",
    },
    StallCause.STALE_CONTACT: {
        "definition": "Contact left, went quiet, or never really engaged.",
        "next_move": "Find a new contact (via internal reps or LinkedIn) before spending more effort.",
    },
    StallCause.WEAKENING_BUSINESS_CASE: {
        "definition": "Customer needs less (declining volume, fewer people, fleet consolidation); the reason for the purchase is shrinking.",
        "next_move": "Reframe or right-size (cost-per-page, smaller scope, savings case) or drop.",
    },
    StallCause.CORPORATE_CHANGE: {
        "definition": "Merger, acquisition, or buyout has frozen vendors or changed decision makers.",
        "next_move": "Find who now owns the decision and whether the acquirer has a preferred vendor; check back after integration settles.",
    },
    StallCause.PRICE_VALUE_GAP: {
        "definition": "Customer likes the solution but your number is higher than the alternative, or ROI is unclear.",
        "next_move": "Restructure (lease model, bundle, services) or build an ROI case.",
    },
    StallCause.EXTERNAL_DISRUPTION: {
        "definition": "Outside event (tariffs, supply chain, regulation, industry downturn) is blocking commitment.",
        "next_move": "Re-quote, wait out the uncertainty, or reposition around new conditions.",
    },
}


# --------------------------------------------------------------------------
# 2. Deal record
# --------------------------------------------------------------------------
@dataclass
class Deal:
    deal_id: str
    account_name: str
    industry: str
    amount_usd: int
    stage: str
    days_since_last_touch: int
    notes: str
    # Account-condition signals (design note): context the classifier reads
    # as evidence, not as separate stall causes.
    headcount_trend: Optional[str] = None  # "declining" | "flat" | "growing"
    volume_trend: Optional[str] = None     # "declining" | "flat" | "growing"
    known_competitor: Optional[str] = None
    contract_end_date: Optional[str] = None  # ISO date, if known


@dataclass
class Diagnosis:
    deal_id: str
    primary_cause: StallCause
    secondary_cause: Optional[StallCause]
    confidence: float  # 0.0 - 1.0
    evidence: list[str] = field(default_factory=list)
    missing_info: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["primary_cause"] = self.primary_cause.value
        d["secondary_cause"] = self.secondary_cause.value if self.secondary_cause else None
        return d


# --------------------------------------------------------------------------
# 3. Classifier agent
# --------------------------------------------------------------------------
def build_system_prompt() -> str:
    lines = [
        "You are the Cause Classifier agent in a deal-diagnosis system.",
        "Your only job: decide WHY a stalled sales deal is stuck. Do not recommend",
        "actions and do not score recoverability; other agents do that.",
        "",
        "Choose a primary cause from this list (use the exact id):",
    ]
    for cause, info in CAUSE_GUIDE.items():
        lines.append(f"- {cause.value}: {info['definition']}")
    lines += [
        "",
        "Rules:",
        "1. Cost is usually a surface reason. Look underneath: is the customer needing",
        "   less (weakening_business_case), frozen (budget_timing), or priced above an",
        "   alternative (price_value_gap)?",
        "2. Treat declining headcount, shrinking facilities, and falling print/volume",
        "   as evidence for weakening_business_case, and as a sign the account will be",
        "   slow. They are signals, not causes by themselves.",
        "3. Base every claim on the deal record. If key facts are missing, say so in",
        "   missing_info and lower your confidence. Never invent facts.",
        "4. Pick one primary cause. Add a secondary cause only if it is clearly also",
        "   present.",
        "",
        "Respond with ONLY a JSON object with these keys:",
        '  "primary_cause": string (one id from the list),',
        '  "secondary_cause": string or null,',
        '  "confidence": number between 0 and 1,',
        '  "evidence": list of short strings quoting facts from the record,',
        '  "missing_info": list of short strings.',
    ]
    return "\n".join(lines)


def build_user_prompt(deal: Deal) -> str:
    return "Classify this deal:\n" + json.dumps(asdict(deal), indent=2)


LLMFn = Callable[[str, str], str]  # (system_prompt, user_prompt) -> raw text


class ClassificationError(ValueError):
    pass


def parse_diagnosis(deal_id: str, raw: str) -> Diagnosis:
    """Validate model output strictly. Bad output raises instead of passing through."""
    text = raw.strip()
    if text.startswith("```"):  # tolerate fenced JSON
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ClassificationError(f"Model did not return valid JSON: {e}") from e

    try:
        primary = StallCause(data["primary_cause"])
    except (KeyError, ValueError) as e:
        raise ClassificationError(f"Invalid primary_cause: {data.get('primary_cause')!r}") from e

    secondary = None
    if data.get("secondary_cause"):
        try:
            secondary = StallCause(data["secondary_cause"])
        except ValueError as e:
            raise ClassificationError(f"Invalid secondary_cause: {data['secondary_cause']!r}") from e

    conf = float(data.get("confidence", 0))
    if not 0.0 <= conf <= 1.0:
        raise ClassificationError(f"confidence out of range: {conf}")

    return Diagnosis(
        deal_id=deal_id,
        primary_cause=primary,
        secondary_cause=secondary,
        confidence=conf,
        evidence=[str(x) for x in data.get("evidence", [])],
        missing_info=[str(x) for x in data.get("missing_info", [])],
    )


def classify_deal(deal: Deal, llm: LLMFn) -> Diagnosis:
    raw = llm(build_system_prompt(), build_user_prompt(deal))
    return parse_diagnosis(deal.deal_id, raw)


# --------------------------------------------------------------------------
# 4. Synthetic sample deals (invented; no real customers)
# --------------------------------------------------------------------------
SAMPLE_DEALS = [
    Deal("D-001", "Northwind Labs", "healthcare", 72000, "proposal", 11,
         "Contact says still reviewing. Heard a competitor is also quoting. "
         "Contact seems to be a gatekeeper; never met the approver.",
         known_competitor="unknown"),
    Deal("D-002", "Contoso Diagnostics", "healthcare", 54000, "quote", 40,
         "Company was acquired last month. Procurement says all new vendor "
         "purchases are on hold until integration is done.",
         headcount_trend="declining"),
    Deal("D-003", "Fabrikam Print Services", "commercial print", 38000, "negotiation", 25,
         "Customer is printing 30% fewer pages than last year and wants to "
         "consolidate to fewer devices.",
         headcount_trend="declining", volume_trend="declining"),
    Deal("D-004", "Adatum Packaging", "manufacturing", 96000, "proposal", 18,
         "Existing lease with another vendor runs through next spring.",
         contract_end_date="2027-04-30"),
]


# --------------------------------------------------------------------------
# 5. Offline demo: a rule-based stand-in so you can run this with no API key
# --------------------------------------------------------------------------
def _mock_llm(system_prompt: str, user_prompt: str) -> str:
    """NOT a real model. A keyword stub that returns well-formed JSON so the
    parsing and plumbing can be tested offline. Replace with a real LLM call."""
    t = user_prompt.lower()
    if "acquired" in t or "integration" in t:
        cause, ev = "corporate_change", ["Acquisition; purchases on hold"]
    elif "fewer pages" in t or "consolidate" in t:
        cause, ev = "weakening_business_case", ["Volume down; device consolidation"]
    elif "lease" in t and "another vendor" in t:
        cause, ev = "contract_not_up", ["Competitor lease runs to spring"]
    elif "gatekeeper" in t:
        cause, ev = "wrong_buyer", ["Never met the approver"]
    else:
        cause, ev = "no_champion", ["No clear sponsor identified"]
    return json.dumps({
        "primary_cause": cause,
        "secondary_cause": None,
        "confidence": 0.6,
        "evidence": ev,
        "missing_info": ["Mock classifier: replace with a real LLM"],
    })


if __name__ == "__main__":
    for d in SAMPLE_DEALS:
        result = classify_deal(d, _mock_llm)
        print(json.dumps(result.to_dict(), indent=2))
