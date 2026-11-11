"""Anomaly agent: flags segments whose fraud rate breaks from their own history,
then attributes the portfolio change to the segments that drove it."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .base import Agent


@dataclass
class Finding:
    dimension: str
    segment: str
    fraud_rate_bps: float
    baseline_bps: float
    z_score: float
    excess_fraud_count: float
    share_of_portfolio_change_pct: float

    def as_dict(self):
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(self).items()}


class AnomalyAgent(Agent):
    name = "anomaly_agent"

    def __init__(self, trail, data_agent, lookback: int = 8, z_threshold: float = 3.0, min_excess: float = 5):
        super().__init__(trail)
        self.data, self.lookback, self.z, self.min_excess = data_agent, lookback, z_threshold, min_excess

    def run(self, week) -> list[Finding]:
        weeks = self.data.weeks()
        i = weeks.index(week)
        hist_weeks = weeks[max(0, i - self.lookback):i]
        portfolio = self.data.query(["fraud_count", "txn_count"], weeks=hist_weeks + [week]).set_index("week_start")
        port_base = portfolio.loc[hist_weeks].fraud_count.sum() / portfolio.loc[hist_weeks].txn_count.sum()
        port_excess = portfolio.loc[week].fraud_count - port_base * portfolio.loc[week].txn_count

        findings: list[Finding] = []
        segs = [("channel",), ("region",), ("mcc",), ("region", "mcc", "channel")]
        for dims in segs:
            df = self.data.query(["fraud_count", "txn_count"], by=list(dims), weeks=hist_weeks + [week])
            df["seg"] = df[list(dims)].astype(str).agg(" / ".join, axis=1)
            for seg, g in df.groupby("seg"):
                hist = g[g.week_start.isin(hist_weeks)]
                cur = g[g.week_start == week]
                if cur.empty or hist.txn_count.sum() == 0:
                    continue
                p0 = hist.fraud_count.sum() / hist.txn_count.sum()
                n, k = float(cur.txn_count.iloc[0]), float(cur.fraud_count.iloc[0])
                expected = p0 * n
                sd = np.sqrt(max(expected * (1 - p0), 1e-9))     # binomial noise
                z = (k - expected) / sd
                excess = k - expected
                if z >= self.z and excess >= self.min_excess:
                    findings.append(Finding(
                        dimension=" x ".join(dims), segment=seg,
                        fraud_rate_bps=1e4 * k / n, baseline_bps=1e4 * p0, z_score=float(z),
                        excess_fraud_count=float(excess),
                        share_of_portfolio_change_pct=float(100 * excess / port_excess) if port_excess > 0 else float("nan")))
        findings.sort(key=lambda f: (-len(f.dimension), -f.z_score))
        for f in findings:
            self.log("finding", **f.as_dict())
        self.log("summary", n_findings=len(findings), portfolio_excess_fraud=round(float(port_excess), 1))
        return findings
