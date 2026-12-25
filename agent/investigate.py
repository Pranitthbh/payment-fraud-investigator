"""Investigate a payment, or continue a stopped case.

uv run --env-file .env python -m agent.investigate payment 1374089
uv run --env-file .env python -m agent.investigate continue 7
"""
import argparse

from agent import harness
from fraud.db import connect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["payment", "continue"])
    parser.add_argument("number", type=int, help="payment number, or case number to continue")
    options = parser.parse_args()
    with connect("fraud_app") as app, connect("fraud_agent", autocommit=True) as agent:
        case = options.number if options.action == "continue" else harness.start(app, agent, options.number)
        print(f"Case {case}: working (Ctrl+C stops it, 'continue {case}' continues it)")
        try:
            print(f"Case {case}: {harness.run(app, agent, case)}")
        except KeyboardInterrupt:
            raise SystemExit(f"\nStopped. Case {case} is saved.")
        draft = app.execute("SELECT saved_state->'draft' FROM investigations WHERE investigation_id = %s", [case]).fetchone()[0]
        if draft:
            print(f"\nRecommendation: {draft['recommendation']}\n{draft['report']}\n\nApprove or reject it in the dashboard.")


if __name__ == "__main__":
    main()
