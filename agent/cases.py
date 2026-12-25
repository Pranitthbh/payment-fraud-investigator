"""Choose 20 test cases once, and lock 8 of them away before the agent is built.

Cases come from the test period, from payments the model is unsure about (score 0.1 to 0.9):
clear cases do not need an investigator. 10 are fraud and 10 are not.

Run: uv run --env-file .env python -m agent.cases
"""
import hashlib
import json
import random
from pathlib import Path

from fraud.db import connect

ROOT = Path(__file__).parent.parent
OPEN = ROOT / "data" / "cases_open.json"
LOCKED = ROOT / "data" / "cases_locked.json"
FINGERPRINT = ROOT / "results" / "locked_fingerprint.txt"

CHOOSE = """
SELECT payment_id, is_fraud, score
FROM model_scores
JOIN payments USING (payment_id)
JOIN payment_labels USING (payment_id)
WHERE paid_at >= '2020-07-01' AND score BETWEEN 0.1 AND 0.9 AND is_fraud = %s
"""


def fingerprint() -> str:
    return hashlib.sha256(LOCKED.read_bytes()).hexdigest()


def main() -> None:
    if OPEN.exists() or LOCKED.exists():
        raise SystemExit("The cases are already chosen. Nothing changed.")
    pick = random.SystemRandom()  # no seed, so nobody can work out the locked cases
    cases = []
    with connect("fraud_admin") as conn:
        for is_fraud in (True, False):
            rows = conn.execute(CHOOSE, [is_fraud]).fetchall()
            print(f"{len(rows)} unsure payments with fraud = {is_fraud}")
            cases += [{"payment_id": p, "is_fraud": f, "score": s} for p, f, s in pick.sample(rows, 10)]
    pick.shuffle(cases)
    LOCKED.write_text(json.dumps(cases[:8], indent=2))
    LOCKED.chmod(0o400)
    OPEN.write_text(json.dumps(cases[8:], indent=2))
    FINGERPRINT.write_text(fingerprint() + "\n")
    print("Saved 12 open cases and 8 locked cases. The locked ones were not shown.")


if __name__ == "__main__":
    main()
