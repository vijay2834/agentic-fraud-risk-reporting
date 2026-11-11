"""Shared plumbing: every agent writes structured events to an audit trail."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AuditTrail:
    events: list[dict[str, Any]] = field(default_factory=list)

    def log(self, agent: str, action: str, **detail: Any) -> None:
        self.events.append({"ts": round(time.time(), 3), "agent": agent, "action": action, **detail})

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(e, default=str) for e in self.events)


class Agent:
    name = "agent"

    def __init__(self, trail: AuditTrail):
        self.trail = trail

    def log(self, action: str, **detail: Any) -> None:
        self.trail.log(self.name, action, **detail)
