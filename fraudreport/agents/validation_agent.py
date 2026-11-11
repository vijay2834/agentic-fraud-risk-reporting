"""Validation agent: data-quality and reconciliation gates before anything is reported."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import Agent


@dataclass
class Check:
    name: str
    passed: bool
    detail: str

    def __post_init__(self):
        self.passed = bool(self.passed)  # numpy bools are not JSON-serialisable


class ValidationAgent(Agent):
    name = "validation_agent"

    def __init__(self, trail, data_agent):
        super().__init__(trail)
        self.data = data_agent

    def run(self, week) -> list[Check]:
        checks: list[Check] = []
        weeks = self.data.weeks()
        checks.append(Check("report_week_present", week in weeks, f"{week.date()} in {len(weeks)} loaded weeks"))
        gaps = np.diff([w.toordinal() for w in weeks])
        checks.append(Check("no_missing_weeks", bool((gaps == 7).all()), f"week gaps (days): {sorted(set(gaps.tolist()))}"))

        nulls = self.data.con.execute(
            "SELECT COUNT(*) FROM transactions WHERE amount IS NULL OR channel IS NULL OR region IS NULL OR mcc IS NULL"
        ).fetchone()[0]
        checks.append(Check("no_null_keys", nulls == 0, f"{nulls} rows with null key fields"))

        neg = self.data.con.execute("SELECT COUNT(*) FROM transactions WHERE amount <= 0").fetchone()[0]
        checks.append(Check("positive_amounts", neg == 0, f"{neg} non-positive amounts"))

        total = self.data.query(["fraud_count", "txn_amount"], weeks=[week])
        for dim in ("channel", "region", "mcc"):
            part = self.data.query(["fraud_count", "txn_amount"], by=[dim], weeks=[week])
            ok = int(part.fraud_count.sum()) == int(total.fraud_count.iloc[0]) and \
                abs(part.txn_amount.sum() - total.txn_amount.iloc[0]) < 0.01
            checks.append(Check(f"reconciles_by_{dim}", ok, f"sum over {dim} equals portfolio total"))

        wk = self.data.query(["txn_count"], weeks=weeks)
        med = wk.txn_count.median()
        this = wk.loc[wk.week_start == week, "txn_count"]
        ratio = float(this.iloc[0] / med) if len(this) else 0.0
        checks.append(Check("volume_within_30pct_of_median", 0.7 <= ratio <= 1.3, f"volume ratio {ratio:.2f}"))

        rate = self.data.query(["fraud_rate_bps"], weeks=[week]).fraud_rate_bps.iloc[0]
        checks.append(Check("fraud_rate_plausible", 0 < rate < 500, f"{rate:.1f} bps"))

        for c in checks:
            self.log("check", check=c.name, passed=c.passed, detail=c.detail)
        return checks
