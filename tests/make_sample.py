"""Write made-up payments in the same format as the real files, for GitHub Actions.

Run: uv run python tests/make_sample.py data/sample.csv
"""
import csv
import random
import sys
from datetime import datetime, timedelta

HEADER = ("row,trans_date_trans_time,cc_num,merchant,category,amt,first,last,gender,street,city,state,zip,lat,long,"
          "city_pop,job,dob,trans_num,unix_time,merch_lat,merch_long,is_fraud,merch_zipcode").split(",")

rng = random.Random(0)
time = datetime(2019, 1, 1)
with open(sys.argv[1], "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(HEADER)
    for row in range(8000):
        time += timedelta(seconds=rng.randint(0, 14000))
        customer = rng.randint(1, 20)
        fraud = rng.random() < 0.05
        writer.writerow([
            row, time, 4000 + customer, f"fraud_Shop {rng.randint(1, 30)}",
            rng.choice(["travel", "home", "grocery_pos"]), round(rng.uniform(1, 1000 if fraud else 100), 2),
            f"First{customer}", f"Last{customer}", "F", "1 Main St", "Town", "NY", "10001", 40.0, -75.0,
            1000, "Tester", "1980-01-01", f"t{row}", 0, 40.0 + rng.random(), -75.0 + rng.random(), int(fraud), "",
        ])
