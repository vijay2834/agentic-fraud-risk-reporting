# 🛡️ Agentic Credit Fraud Risk Reporting

**Research prototype (MS Data Science, UW–Madison):** a multi-agent system that automates the **weekly credit-card fraud risk report**, from governed data pulls to an executive narrative. Every number in the narrative is checked against the source metrics before it is published.

> Fraud reporting teams spend hours each week pulling metrics, reconciling them, hunting for what moved and writing commentary. LLMs can draft the commentary, but a single hallucinated figure in a risk report is unacceptable. This project explores an agent architecture where **LLMs write and deterministic agents verify.**

![Sample report](docs/report_screenshot.png)

## 🧠 Architecture

```mermaid
flowchart LR
    DB[(Transactions<br/>DuckDB)] --> DA[Data agent<br/>governed metric library]
    DA --> VA[Validation agent<br/>DQ + reconciliation gates]
    DA --> AA[Anomaly agent<br/>z-score vs baseline,<br/>drill-down attribution]
    VA --> FP{{Facts pack JSON}}
    AA --> FP
    FP --> NA[Narrative agent<br/>Claude · structured output]
    NA --> AU[Audit agent<br/>every number must<br/>reconcile to facts]
    AU -- pass --> R[Report<br/>MD · HTML · charts]
    AU -- fail --> T[Template narrator<br/>deterministic fallback] --> R
    R --> TR[(Audit trail JSONL)]
```

| Agent | Responsibility | Why it matters |
|---|---|---|
| **Data agent** | Serves metrics *only* from a reviewed SQL metric library (fraud rate in bps, fraud loss, capture rate, false-decline share, ...) by week and dimension | The LLM never writes SQL against production data |
| **Validation agent** | Missing weeks, null keys, negative amounts, segment totals that reconcile to the portfolio, volume and fraud-rate plausibility | Reports don't ship on broken data |
| **Anomaly agent** | Binomial z-score of each segment's fraud rate against its own 8-week baseline, at portfolio, channel, region, MCC and region × MCC × channel levels; quantifies excess cases | Points at *where* fraud moved, not just *that* it moved |
| **Narrative agent** | Claude (`claude-opus-5-5`, adaptive thinking, JSON-schema output) writes the headline, summary, drivers and actions from the facts pack | Readable, decision-oriented commentary |
| **Audit agent** | Extracts every figure from the narrative and requires a match in the facts pack (±0.5%) | **Hallucination guard.** On failure the orchestrator falls back to a deterministic narrator |
| **Orchestrator** | Fixed, inspectable workflow; every step logs to a JSONL audit trail | Reproducible and reviewable, which model-risk teams require |

## 🚀 Quick start

```bash
pip install -r requirements.txt

# Offline: synthetic data + deterministic narrator (no API key needed)
python -m fraudreport --no-llm --out reports

# With Claude writing the narrative (uses ANTHROPIC_API_KEY or an `ant auth login` profile)
python -m fraudreport --llm --out reports
```

Outputs: `reports/report.md`, `reports/report.html` (self-contained), `reports/trend.png` and `reports/audit_trail.jsonl`.

To run on your own data, point `--db` at a DuckDB file with a `transactions` table (`txn_ts, channel, region, mcc, amount, is_fraud, declined, chargeback`).

## 🧪 Synthetic data & evaluation

Real fraud data is confidential, so `fraudreport/data.py` generates 13 weeks × ~60k authorisations with realistic structure: channel, region and MCC mix, channel- and MCC-specific fraud rates, a model score, declines and chargebacks. It also **injects a card-not-present attack on `digital_goods` in the `West`** in the final week.

The test suite (`pytest`, 7 tests) checks that:

- the metric library matches an independent pandas computation;
- unknown or injection-style metric requests are rejected;
- the pipeline **finds the injected attack** as the top anomaly and names it in the narrative;
- **no false alarms** appear at the deepest level when no attack is injected;
- the audit agent **catches a fabricated dollar figure**;
- an LLM response with fabricated numbers is **rejected and replaced** by the deterministic narrative, while a fully supported LLM response is kept. A mocked Anthropic client verifies the request shape: model, structured-output schema.

The [sample report](examples/sample_report/report.md) was produced in offline mode (template narrator).

## 🔬 Research directions

- Evaluation set of real-style weekly scenarios (seasonal shifts, data breaks, multi-segment attacks), scoring narrative faithfulness and analyst preference
- Letting the narrative agent *request* extra drill-downs from the data agent through tool use, within the governed metric library
- Root-cause agents that join merchant, BIN and device features
- Comparing LLM-written and analyst-written commentary on time saved and error rate

## 🛠️ Tech stack

Python · DuckDB · pandas · Anthropic Claude API (structured outputs) · matplotlib · pytest · GitHub Actions
