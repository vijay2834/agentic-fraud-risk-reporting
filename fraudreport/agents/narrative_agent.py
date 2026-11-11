"""Narrative agent: turns the verified facts pack into an executive summary.

Two backends:
* ``ClaudeNarrator``: Claude (Anthropic SDK) with a JSON-schema structured output.
  It may only use numbers that appear in the facts pack; the audit agent enforces this.
* ``TemplateNarrator``: deterministic, offline. It is used when no API credentials
  are configured, and as a safe fallback if the LLM output fails the audit.
"""
from __future__ import annotations

import json
from typing import Any

from .base import Agent

NARRATIVE_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "summary": {"type": "string"},
        "key_drivers": {"type": "array", "items": {"type": "string"}},
        "recommended_actions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["headline", "summary", "key_drivers", "recommended_actions"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a credit card fraud risk analyst writing the weekly fraud risk report for senior leadership.

You receive a JSON facts pack that has already been computed and validated by upstream agents.
Write a concise, decision-oriented narrative.

Rules:
- Use only numbers that appear in the facts pack, rounded as they appear there. Never compute new figures.
- Lead with what changed this week and whether it needs action.
- Attribute changes to the specific segments in `anomalies`, citing their fraud rate and baseline.
- If any validation check failed, say so in the first sentence of the summary.
- Recommended actions should be concrete (rule changes, step-up authentication, merchant reviews, monitoring).
- Plain business English, no hedging filler. Summary: 3-5 sentences. Key drivers and actions: 2-4 bullets each."""


class ClaudeNarrator:
    """Calls Claude with structured output. Requires ANTHROPIC_API_KEY (or an `ant auth login` profile)."""

    def __init__(self, model: str = "claude-opus-5-5", client: Any = None):
        import anthropic
        self.model = model
        self.client = client or anthropic.Anthropic()

    def write(self, facts: dict) -> dict:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",               # re-run on a fallback model if a safety classifier declines
            thinking={"type": "adaptive"},
            output_config={"effort": "medium",
                           "format": {"type": "json_schema", "schema": NARRATIVE_SCHEMA}},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "Facts pack:\n```json\n" + json.dumps(facts, indent=2) + "\n```"}],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"model declined: {getattr(response.stop_details, 'category', None)}")
        text = next(b.text for b in response.content if b.type == "text")
        return json.loads(text)


class TemplateNarrator:
    """Deterministic narrative built only from facts-pack values."""

    def write(self, facts: dict) -> dict:
        k, a = facts["kpis"], facts["anomalies"]
        failed = [c["name"] for c in facts["validation"] if not c["passed"]]
        direction = "rose" if k["fraud_rate_bps"]["change_vs_baseline_pct"] > 0 else "fell"
        summary = []
        if failed:
            summary.append(f"Data validation flagged {len(failed)} check(s) ({', '.join(failed)}), so treat these figures as provisional.")
        summary.append(
            f"Portfolio fraud rate {direction} to {k['fraud_rate_bps']['current']} bps for the week of {facts['week']}, "
            f"against an {facts['lookback_weeks']}-week baseline of {k['fraud_rate_bps']['baseline']} bps "
            f"({k['fraud_rate_bps']['change_vs_baseline_pct']:+}%).")
        summary.append(
            f"Confirmed fraud totalled ${k['fraud_amount']['current']:,} across {k['fraud_count']['current']:,} transactions; "
            f"the decline strategy captured {k['fraud_capture_pct']['current']}% of fraud at a "
            f"{k['decline_rate_pct']['current']}% decline rate.")
        drivers, actions = [], []
        if a:
            top = a[0]
            summary.append(
                f"The increase is concentrated in {top['segment']} ({top['dimension']}), running at "
                f"{top['fraud_rate_bps']} bps against {top['baseline_bps']} bps baseline (z = {top['z_score']}).")
            for f in a[:4]:
                drivers.append(f"{f['segment']}: {f['fraud_rate_bps']} bps vs {f['baseline_bps']} bps baseline, "
                               f"{f['excess_fraud_count']} excess fraud cases (z = {f['z_score']}).")
            actions += [f"Deploy a temporary step-up authentication rule for {top['segment']} and review its top merchants.",
                        "Monitor the segment daily until the fraud rate returns within 3 standard deviations of baseline.",
                        "Confirm with the fraud strategy team whether the rise is a coordinated attack (BIN or merchant concentration)."]
        else:
            summary.append("No segment breached its statistical control limits this week.")
            actions.append("No action required; continue standard monitoring.")
        return {"headline": f"Fraud rate {direction} to {k['fraud_rate_bps']['current']} bps "
                            f"({k['fraud_rate_bps']['change_vs_baseline_pct']:+}% vs baseline)"
                            + (f" - driven by {a[0]['segment']}" if a else ""),
                "summary": " ".join(summary), "key_drivers": drivers, "recommended_actions": actions}


class NarrativeAgent(Agent):
    name = "narrative_agent"

    def __init__(self, trail, narrator):
        super().__init__(trail)
        self.narrator = narrator

    def run(self, facts: dict) -> dict:
        out = self.narrator.write(facts)
        self.log("narrative", backend=type(self.narrator).__name__, headline=out.get("headline"))
        return out
