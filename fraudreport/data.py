"""Synthetic credit-card authorisation + fraud data, loaded into DuckDB.

Real fraud data is confidential, so the generator reproduces its *shape*:
weekly volumes with seasonality, channel/region/MCC mix, a fraud model score,
confirmed-fraud labels, chargebacks and declines. An anomaly can be injected
(a card-not-present fraud attack on one MCC in one region) so the anomaly
agent has something real to find.
"""
from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

CHANNELS = {"card_present": 0.55, "card_not_present": 0.35, "contactless": 0.10}
REGIONS = {"Northeast": 0.24, "Midwest": 0.19, "South": 0.34, "West": 0.23}
MCCS = {"grocery": 0.22, "fuel": 0.12, "travel": 0.08, "electronics": 0.07,
        "restaurants": 0.18, "online_retail": 0.21, "digital_goods": 0.12}
BASE_FRAUD_BPS = {"card_present": 4.0, "card_not_present": 22.0, "contactless": 2.5}
MCC_RISK = {"grocery": 0.6, "fuel": 1.1, "travel": 1.4, "electronics": 1.8,
            "restaurants": 0.5, "online_retail": 1.3, "digital_goods": 2.2}


@dataclass
class Anomaly:
    week: int = 12               # 0-based week index
    region: str = "West"
    mcc: str = "digital_goods"
    channel: str = "card_not_present"
    fraud_multiplier: float = 4.0


def generate(weeks: int = 13, txns_per_week: int = 60_000, start: str = "2026-07-06",
             anomaly: Anomaly | None = Anomaly(), seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for w in range(weeks):
        n = int(txns_per_week * (1 + 0.04 * np.sin(w / 2) + rng.normal(0, 0.015)))
        week_start = pd.Timestamp(start) + pd.Timedelta(weeks=w)
        df = pd.DataFrame({
            "txn_ts": week_start + pd.to_timedelta(rng.uniform(0, 7 * 86400, n), unit="s"),
            "channel": rng.choice(list(CHANNELS), n, p=list(CHANNELS.values())),
            "region": rng.choice(list(REGIONS), n, p=list(REGIONS.values())),
            "mcc": rng.choice(list(MCCS), n, p=list(MCCS.values())),
        })
        df["amount"] = np.round(rng.lognormal(3.6, 0.9, n) * df["mcc"].map(
            {"travel": 4, "electronics": 3, "online_retail": 1.4}).fillna(1.0), 2)
        p = df["channel"].map(BASE_FRAUD_BPS) * df["mcc"].map(MCC_RISK) / 1e4
        if anomaly and w == anomaly.week:
            hit = (df.region == anomaly.region) & (df.mcc == anomaly.mcc) & (df.channel == anomaly.channel)
            p = p.where(~hit, p * anomaly.fraud_multiplier)
        df["is_fraud"] = rng.random(n) < p
        # fraud model score: fraud skews high, with overlap
        df["model_score"] = np.clip(np.where(df.is_fraud, rng.beta(5, 2.2, n), rng.beta(2, 9, n)), 0, 1).round(4)
        df["declined"] = df["model_score"] > 0.60
        df["chargeback"] = df["is_fraud"] & ~df["declined"] & (rng.random(n) < 0.85)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "txn_id", np.arange(len(out)))
    return out


def load(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> None:
    con.register("_txn_df", df)
    con.execute("""
        CREATE OR REPLACE TABLE transactions AS
        SELECT *, date_trunc('week', txn_ts)::DATE AS week_start FROM _txn_df
    """)
    con.unregister("_txn_df")
