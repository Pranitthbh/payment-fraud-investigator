"""Test the agent on cases with known answers, and compare it with the model score alone.

uv run --env-file .env python -m agent.evaluate open
uv run --env-file .env python -m agent.evaluate locked    (allowed once)
"""
import argparse
import json
import time

from agent import cases, harness, llm, tools
from fraud.db import connect


def summary(rows: list[dict]) -> dict:
    return {
        "cases": len(rows),
        "agent_correct": sum(r["agent"] == r["answer"] for r in rows),
        "score_alone_correct": sum(r["score_alone"] == r["answer"] for r in rows),
        "agent_unfinished": sum(r["agent"] is None for r in rows),
        "agent_agrees_with_score": sum(r["agent"] == r["score_alone"] for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        "seconds": round(sum(r["seconds"] for r in rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", choices=["open", "locked"])
    name = parser.parse_args().cases
    output = cases.ROOT / "results" / f"agent_{name}.json"
    source, rows = cases.OPEN, []
    if name == "locked":
        source = cases.LOCKED
        if cases.fingerprint() != cases.FINGERPRINT.read_text().strip():
            raise SystemExit("The locked cases were changed. Do not use them.")
        if output.exists():
            rows = json.loads(output.read_text())["rows"]  # a run that was interrupted
            if len(rows) == 8:
                raise SystemExit("The locked cases were already used. They can only be used once.")
        if input("This uses the 8 locked cases for the only time. Type OPEN to go on: ") != "OPEN":
            raise SystemExit("Stopped. The cases are still locked.")

    level, done = tools.alert_level(), {row["payment_id"] for row in rows}
    with connect("fraud_app") as app, connect("fraud_agent", autocommit=True) as agent:
        for case in json.loads(source.read_text()):
            if case["payment_id"] in done:
                continue
            began = time.monotonic()
            number = harness.start(app, agent, case["payment_id"], {"evaluation": name})
            status = harness.run(app, agent, number)
            state = app.execute(
                "SELECT saved_state FROM investigations WHERE investigation_id = %s", [number]
            ).fetchone()[0]
            app.commit()
            rows.append({
                "case": number,
                "payment_id": case["payment_id"],
                "answer": "fraud" if case["is_fraud"] else "not_fraud",
                "score": case["score"],
                "score_alone": "fraud" if case["score"] >= level else "not_fraud",
                "agent": state.get("draft", {}).get("recommendation"),
                "status": status,
                "steps": state["steps"],
                "tokens": state["tokens"],
                "seconds": round(time.monotonic() - began, 1),
            })
            print(rows[-1], flush=True)
            result = {"model": llm.MODEL, "alert_level": level, "summary": summary(rows), "rows": rows}
            output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["summary"])


if __name__ == "__main__":
    main()
