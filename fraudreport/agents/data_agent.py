"""Data agent: answers metric requests ONLY through a governed SQL metric library.

The LLM never writes SQL against production data. It can request metrics by
name and dimension, and this agent maps them to reviewed SQL templates.
"""
from __future__ import annotations

import duckdb
import pandas as pd

from .base import Agent

METRICS = {
    "txn_count":        "COUNT(*)",
    "txn_amount":       "SUM(amount)",
    "fraud_count":      "SUM(is_fraud::INT)",
    "fraud_amount":     "SUM(CASE WHEN is_fraud THEN amount ELSE 0 END)",
    "fraud_rate_bps":   "1e4 * SUM(is_fraud::INT) / COUNT(*)",
    "fraud_loss_bps":   "1e4 * SUM(CASE WHEN chargeback THEN amount ELSE 0 END) / SUM(amount)",
    "chargeback_amount": "SUM(CASE WHEN chargeback THEN amount ELSE 0 END)",
    "decline_rate_pct": "100.0 * SUM(declined::INT) / COUNT(*)",
    "fraud_capture_pct": "100.0 * SUM((is_fraud AND declined)::INT) / NULLIF(SUM(is_fraud::INT), 0)",
    "false_decline_pct": "100.0 * SUM((declined AND NOT is_fraud)::INT) / NULLIF(SUM(declined::INT), 0)",
}
DIMENSIONS = {"channel", "region", "mcc"}


class DataAgent(Agent):
    name = "data_agent"

    def __init__(self, trail, con: duckdb.DuckDBPyConnection):
        super().__init__(trail)
        self.con = con

    def weeks(self) -> list[pd.Timestamp]:
        return [pd.Timestamp(r[0]) for r in self.con.execute("SELECT DISTINCT week_start FROM transactions ORDER BY 1").fetchall()]

    def query(self, metrics: list[str], by: list[str] | None = None, weeks: list | None = None) -> pd.DataFrame:
        by = by or []
        bad = [m for m in metrics if m not in METRICS] + [d for d in by if d not in DIMENSIONS]
        if bad:
            raise ValueError(f"unknown metric/dimension: {bad}")
        cols = ", ".join(["week_start", *by])
        sel = ", ".join(f"{METRICS[m]} AS {m}" for m in metrics)
        where, params = "", []
        if weeks:
            where = f"WHERE week_start IN ({', '.join('?' for _ in weeks)})"
            params = [pd.Timestamp(w).date() for w in weeks]
        sql = f"SELECT {cols}, {sel} FROM transactions {where} GROUP BY {cols} ORDER BY {cols}"
        df = self.con.execute(sql, params).df()
        df["week_start"] = pd.to_datetime(df["week_start"])
        self.log("query", metrics=metrics, by=by, rows=len(df), sql=sql)
        return df
