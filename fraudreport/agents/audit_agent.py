"""Audit agent: guards against hallucinated figures.

Every number in the narrative must match a number in the facts pack, within
rounding tolerance. Numbers that don't match are reported, and the orchestrator
falls back to the deterministic narrator.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .base import Agent

NUM_RE = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
IGNORE = {"0", "1", "2", "3", "4", "5"}  # small counts in prose ("3 standard deviations", "2-4 bullets")


def _numbers_in(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _numbers_in(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _numbers_in(v)]
    if isinstance(obj, str):
        return [float(m.replace("$", "").replace(",", "").replace("%", "").lstrip("+"))
                for m in NUM_RE.findall(obj) if any(c.isdigit() for c in m)]
    return []


@dataclass
class AuditResult:
    passed: bool
    checked: int
    unsupported: list[str]


class AuditAgent(Agent):
    name = "audit_agent"

    def run(self, narrative: dict, facts: dict, rel_tol: float = 0.005) -> AuditResult:
        allowed = _numbers_in(facts)
        text = " ".join([narrative["headline"], narrative["summary"], *narrative["key_drivers"], *narrative["recommended_actions"]])
        unsupported, checked = [], 0
        for raw in NUM_RE.findall(text):
            clean = raw.replace("$", "").replace(",", "").replace("%", "").lstrip("+")
            if not clean or clean in IGNORE:
                continue
            if re.fullmatch(r"20\d\d", clean) or re.search(re.escape(raw) + r"-W?\d", text):
                continue  # years and week labels
            checked += 1
            v = float(clean)
            if not any(abs(v - a) <= max(rel_tol * abs(a), 0.051) for a in allowed):
                unsupported.append(raw)
        res = AuditResult(passed=not unsupported, checked=checked, unsupported=unsupported)
        self.log("audit", passed=res.passed, numbers_checked=checked, unsupported=unsupported)
        return res
