import json
from types import SimpleNamespace

import duckdb
import pytest

from fraudreport import data, orchestrator
from fraudreport.agents.audit_agent import AuditAgent
from fraudreport.agents.base import AuditTrail
from fraudreport.agents.data_agent import DataAgent
from fraudreport.agents.narrative_agent import ClaudeNarrator, TemplateNarrator


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect()
    data.load(c, data.generate(weeks=13, txns_per_week=40_000))
    return c


def test_metric_library_matches_pandas(con):
    df = con.execute("SELECT * FROM transactions").df()
    wk = df.week_start.max()
    d = DataAgent(AuditTrail(), con).query(["fraud_rate_bps", "fraud_amount"], weeks=[wk])
    sub = df[df.week_start == wk]
    assert d.fraud_rate_bps.iloc[0] == pytest.approx(1e4 * sub.is_fraud.mean())
    assert d.fraud_amount.iloc[0] == pytest.approx(sub.loc[sub.is_fraud, "amount"].sum())


def test_data_agent_rejects_unknown_metrics(con):
    with pytest.raises(ValueError):
        DataAgent(AuditTrail(), con).query(["DROP TABLE transactions"])


def test_pipeline_finds_injected_attack(con):
    r = orchestrator.run(con, use_llm=False)
    assert all(c["passed"] for c in r.facts["validation"])
    top = r.facts["anomalies"][0]
    assert top["segment"] == "West / digital_goods / card_not_present"
    assert r.audit["passed"]
    assert "West / digital_goods / card_not_present" in r.narrative["summary"]


def test_no_false_alarms_without_attack():
    c = duckdb.connect()
    data.load(c, data.generate(weeks=13, txns_per_week=40_000, anomaly=None))
    r = orchestrator.run(c, use_llm=False)
    deep = [a for a in r.facts["anomalies"] if a["dimension"].count(" x ") == 2]
    assert len(deep) <= 1  # at most one chance breach at z>=3 across ~84 cells


def test_audit_catches_hallucinated_number(con):
    r = orchestrator.run(con, use_llm=False)
    bad = dict(r.narrative, summary=r.narrative["summary"] + " Losses reached $9,999,999.")
    res = AuditAgent(AuditTrail()).run(bad, r.facts)
    assert not res.passed and "$9,999,999" in res.unsupported


class _FakeClient:
    """Mimics the Anthropic client surface used by ClaudeNarrator."""
    def __init__(self, payload):
        self.payload, self.calls = payload, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(stop_reason="end_turn", stop_details=None,
                               content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=json.dumps(self.payload))])


def test_llm_output_with_fabricated_figure_falls_back(con):
    fake = _FakeClient({"headline": "Fraud up 87.3%", "summary": "Losses hit $12,345,678.",
                        "key_drivers": [], "recommended_actions": []})
    r = orchestrator.run(con, narrator=ClaudeNarrator(client=fake))
    assert r.narrative_backend == "TemplateNarrator (fallback)" and r.audit["passed"]
    call = fake.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["output_config"]["format"]["type"] == "json_schema"


def test_llm_output_with_supported_figures_is_kept(con):
    base = orchestrator.run(con, use_llm=False)
    fake = _FakeClient(TemplateNarrator().write(base.facts))
    r = orchestrator.run(con, narrator=ClaudeNarrator(client=fake))
    assert r.narrative_backend == "ClaudeNarrator" and r.audit["passed"]
