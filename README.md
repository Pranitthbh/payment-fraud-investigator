# Payment Fraud Investigator: PyTorch Risk Scoring and a Tool-Calling LLM Agent on PostgreSQL

Student project, in progress. **All payments are simulated.** No real people or cards.

Working now: the payment database. The models, agent and dashboard come next.

## Set up

You need Docker and [uv](https://docs.astral.sh/uv/).

```bash
uv run python scripts/make_env.py                        # random database passwords in .env
docker compose up -d --wait                              # start PostgreSQL
uv run --env-file .env python scripts/load_data.py       # download (506 MB) and load the payments
uv run --env-file .env pytest                            # check it
./sql.sh                                                 # open a read-only SQL prompt
```

## Data

[Sparkov simulated card payments](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (CC0), downloaded from
[this copy](https://huggingface.co/datasets/pointe77/credit-card-transaction), which is labelled Apache 2.0.
It has 1,852,394 payments from January 2019 to December 2020, and 9,651 of them are fraud.
