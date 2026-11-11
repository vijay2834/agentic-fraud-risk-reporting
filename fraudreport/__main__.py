"""CLI: python -m fraudreport [--week YYYY-MM-DD] [--llm/--no-llm] [--out reports/]"""
import argparse

import duckdb

from . import data, orchestrator, report


def main():
    ap = argparse.ArgumentParser(description="Agentic weekly credit fraud risk report")
    ap.add_argument("--week", help="week start date (default: latest)")
    ap.add_argument("--db", default=":memory:", help="DuckDB file with a `transactions` table (default: synthetic data)")
    ap.add_argument("--llm", dest="llm", action="store_true", default=None, help="force the Claude narrator")
    ap.add_argument("--no-llm", dest="llm", action="store_false", help="force the offline template narrator")
    ap.add_argument("--no-anomaly", action="store_true", help="generate synthetic data without the injected attack")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()

    con = duckdb.connect(a.db)
    if a.db == ":memory:":
        data.load(con, data.generate(anomaly=None if a.no_anomaly else data.Anomaly()))
    r = orchestrator.run(con, week=a.week, use_llm=a.llm)
    paths = report.write(r, a.out)
    print(f"[{r.narrative_backend}] audit {'passed' if r.audit['passed'] else 'FAILED'} -> {paths['html']}")
    print(r.narrative["headline"])


if __name__ == "__main__":
    main()
