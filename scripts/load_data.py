"""Download the Sparkov payments and load them into PostgreSQL.

Run: uv run --env-file .env python scripts/load_data.py
"""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import psycopg

DATA = Path(__file__).parent.parent / "data"
# A fixed revision, so the files can never change without us noticing.
URL = "https://huggingface.co/datasets/pointe77/credit-card-transaction/resolve/abb2ade59172d3940a2dbfb05577fb6f7f17370e/"
FILES = {
    "credit_card_transaction_train.csv": "1a100d7d1e5e77442a5ce632293657c099d70ea0991797e92b55eb987da59f9f",
    "credit_card_transaction_test.csv": "05fbcc2d99d2463d189a916532c3db4179f21dbe8e5aa8810699a45cee60574f",
}

STAGING = """
CREATE TEMP TABLE raw (
    row_number text, paid_at timestamp, card text, merchant text, category text,
    amount numeric, first_name text, last_name text, gender text, street text,
    city text, state text, zip text, lat float8, long float8, city_pop int,
    job text, birth_date date, trans_num text, unix_time bigint,
    merchant_lat float8, merchant_long float8, is_fraud int, merchant_zip text
)
"""

# Every merchant name in the source starts with "fraud_", even for honest payments.
SPLIT = """
INSERT INTO customers
SELECT row_number() OVER (ORDER BY card), first_name, last_name, birth_date, job,
       city, state, city_pop, lat, long
FROM (SELECT DISTINCT card, first_name, last_name, birth_date, job,
             city, state, city_pop, lat, long FROM raw) AS c;

INSERT INTO merchants
SELECT row_number() OVER (ORDER BY name), name
FROM (SELECT DISTINCT regexp_replace(merchant, '^fraud_', '') AS name FROM raw) AS m;

CREATE TEMP TABLE card_ids AS
SELECT card, row_number() OVER (ORDER BY card) AS customer_id
FROM (SELECT DISTINCT card FROM raw) AS c;

CREATE TEMP TABLE numbered AS
SELECT row_number() OVER (ORDER BY paid_at, trans_num) AS payment_id, * FROM raw;

INSERT INTO payments
SELECT n.payment_id, n.paid_at, c.customer_id, m.merchant_id, n.category,
       n.amount, n.merchant_lat, n.merchant_long
FROM numbered AS n
JOIN card_ids AS c USING (card)
JOIN merchants AS m ON m.name = regexp_replace(n.merchant, '^fraud_', '');

INSERT INTO payment_labels SELECT payment_id, is_fraud = 1 FROM numbered;
"""


def download() -> list[Path]:
    DATA.mkdir(exist_ok=True)
    paths = []
    for name, expected in FILES.items():
        path = DATA / name
        if not path.exists():
            print("Downloading", name)
            partial = path.with_suffix(".partial")
            urllib.request.urlretrieve(URL + name, partial)
            partial.rename(path)
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                sys.exit(f"{path} is not the file we checked. Look at it before going on.")
        paths.append(path)
    return paths


def load(connection: psycopg.Connection, paths: list[Path]) -> tuple[int, int]:
    """Load all files in one transaction and return (payments, frauds)."""
    with connection.transaction(), connection.cursor() as cur:
        if cur.execute("SELECT EXISTS (SELECT FROM payments)").fetchone()[0]:
            sys.exit("The database already has payments. Nothing changed.")
        cur.execute(STAGING)
        for path in paths:
            with path.open("rb") as file, cur.copy("COPY raw FROM STDIN (FORMAT csv, HEADER)") as copy:
                while block := file.read(1 << 20):
                    copy.write(block)
        raw = cur.execute("SELECT count(*), sum(is_fraud) FROM raw").fetchone()
        cur.execute(SPLIT)
        saved = cur.execute(
            "SELECT count(*), count(*) FILTER (WHERE is_fraud) FROM payments JOIN payment_labels USING (payment_id)"
        ).fetchone()
        if saved != raw:  # raising undoes the whole load
            raise RuntimeError(f"Read {raw} (payments, frauds) but saved {saved}")
    connection.autocommit = True
    connection.execute("ANALYZE")
    return saved


if __name__ == "__main__":
    # Files given on the command line are used instead of the full dataset (for tests).
    files = [Path(arg) for arg in sys.argv[1:]] or download()
    with psycopg.connect(
        host="127.0.0.1", dbname="fraud", user="fraud_admin", password=os.environ["ADMIN_PASSWORD"]
    ) as conn:
        payments, frauds = load(conn, files)
    print(f"Loaded {payments:,} payments, {frauds:,} of them fraud")
