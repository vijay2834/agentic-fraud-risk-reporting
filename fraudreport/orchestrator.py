"""Orchestrator: runs the agents in a fixed, auditable workflow.

    data -> validation (gate) -> metrics + anomalies -> facts pack
         -> narrative (Claude or template) -> audit (numbers must reconcile)
         -> report (Markdown/HTML + charts + audit trail)
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import duckdb
import pandas as pd

from .agents.anomaly_agent import AnomalyAgent
from .agents.audit_agent import AuditAgent
from .agents.base import AuditTrail
from .agents.data_agent import DataAgent
from .agents.narrative_agent import ClaudeNarrator, NarrativeAgent, TemplateNarrator
from .agents.validation_agent import ValidationAgent

KPI_METRICS = ["txn_count", "txn_amount", "fraud_count", "fraud_amount", "fraud_rate_bps",
               "fraud_loss_bps", "decline_rate_pct", "fraud_capture_pct", "false_decline_pct"]


@dataclass
class RunResult:
    week: str
    facts: dict
    narrative: dict
    narrative_backend: str
    audit: dict
    trail: AuditTrail
    weekly: pd.DataFrame


def _r(x, nd=2):
    return round(float(x), nd)


def _pct(a, b):
    return None if not b else _r(100 * (a / b - 1), 1)


def build_facts(data: DataAgent, week, lookback: int, checks, findings) -> tuple[dict, pd.DataFrame]:
    weeks = data.weeks()
    i = weeks.index(week)
    hist = weeks[max(0, i - lookback):i]
    weekly = data.query(KPI_METRICS, weeks=weeks[: i + 1]).set_index("week_start")
    cur, prev, base = weekly.loc[week], weekly.loc[weeks[i - 1]], weekly.loc[hist].mean()
    kpis = {}
    for m in KPI_METRICS:
        nd = 0 if m in ("txn_count", "fraud_count", "txn_amount", "fraud_amount") else 2
        kpis[m] = {"current": _r(cur[m], nd), "prior_week": _r(prev[m], nd), "baseline": _r(base[m], nd),
                   "change_vs_prior_pct": _pct(cur[m], prev[m]),
                   "change_vs_baseline_pct": _pct(cur[m], base[m])}
        if nd == 0:
            for key in ("current", "prior_week", "baseline"):
                kpis[m][key] = int(kpis[m][key])
    facts = {"week": str(pd.Timestamp(week).date()), "lookback_weeks": len(hist), "kpis": kpis,
             "validation": [asdict(c) for c in checks],
             "anomalies": [f.as_dict() for f in findings[:6]]}
    return facts, weekly


def run(con: duckdb.DuckDBPyConnection, week=None, lookback: int = 8, use_llm: bool | None = None,
        narrator=None) -> RunResult:
    trail = AuditTrail()
    data = DataAgent(trail, con)
    weeks = data.weeks()
    week = pd.Timestamp(week) if week is not None else weeks[-1]
    trail.log("orchestrator", "start", week=str(week.date()))

    checks = ValidationAgent(trail, data).run(week)
    findings = AnomalyAgent(trail, data, lookback=lookback).run(week)
    facts, weekly = build_facts(data, week, lookback, checks, findings)

    if narrator is None:
        if use_llm is None:
            use_llm = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
        narrator = ClaudeNarrator() if use_llm else TemplateNarrator()

    auditor = AuditAgent(trail)
    try:
        narrative = NarrativeAgent(trail, narrator).run(facts)
        audit = auditor.run(narrative, facts)
    except Exception as e:  # API errors, refusals, malformed output
        trail.log("orchestrator", "narrator_error", error=repr(e))
        audit = None
    backend = type(narrator).__name__
    if audit is None or not audit.passed:
        trail.log("orchestrator", "fallback_to_template", reason="audit failed" if audit else "narrator error")
        narrator = TemplateNarrator()
        narrative = NarrativeAgent(trail, narrator).run(facts)
        audit = auditor.run(narrative, facts)
        backend = "TemplateNarrator (fallback)" if backend != "TemplateNarrator" else backend
    trail.log("orchestrator", "done", backend=backend, audit_passed=audit.passed)
    return RunResult(str(pd.Timestamp(week).date()), facts, narrative, backend, asdict(audit), trail, weekly)
