# Payment Fraud Investigator: PyTorch Risk Scoring and a Tool-Calling LLM Agent on PostgreSQL

![Tests](https://github.com/Pranitthbh/payment-fraud-investigator/actions/workflows/tests.yml/badge.svg)

A PyTorch model gives every card payment a risk score. An AI agent then investigates risky payments with four read-only
tools and drafts a report. A person must approve the report before it is saved.

**Student project. All payments, customers and merchants are simulated.** Built with an AI coding assistant (Claude).

![The dashboard](docs/demo.gif)

## Results

Tested on 525,661 payments from July to December 2020, which the models never saw during training. 2,012 of them are fraud.

| Model | Precision | Recall | PR-AUC (95% interval) |
|---|---|---|---|
| Logistic regression | 1,112 of 1,395 flagged (79.7%) | 1,112 of 2,012 frauds (55.3%) | 0.658 (0.624 to 0.691) |
| Gradient boosting | 1,844 of 1,939 flagged (95.1%) | 1,844 of 2,012 frauds (91.7%) | **0.971** (0.963 to 0.978) |
| PyTorch network | 1,774 of 1,816 flagged (97.7%) | 1,774 of 2,012 frauds (88.2%) | 0.964 (0.954 to 0.973) |

**PyTorch did not win.** It clearly beats logistic regression, but gradient boosting is slightly better: the difference in
PR-AUC is 0.007 (95% interval 0.001 to 0.014). The intervals come from resampling whole customers 1,000 times.
The ranking stays the same without the customers who have only fraud payments.

**Drift:** April to November 2020 looks like the training data. In December, customers make far more payments per day
(PSI 0.58, where over 0.25 is a big change).

### Agent compared with the model score alone

20 payments where the model was unsure, 10 fraud and 10 honest. 12 were open while building the agent. 8 were locked away
before any AI model ran on a case, and are used only once.

| Cases | Agent correct | Model score alone correct |
|---|---|---|
| 12 open cases, first version | 7 of 12 | 10 of 12 |
| 12 open cases, final version | 9 of 12 | 10 of 12 |
| **8 locked cases, used once** | **3 of 8** | **2 of 8** |

**The agent is not proven better than the model score alone.** On the locked cases both did badly, and one case more is too
small a difference to mean anything. The agent caught 2 of 3 locked frauds (score alone: 0), but also called 4 of 5 honest
payments fraud (score alone: 3). In three of its five mistakes it called a small payment fraud because of big payments
shortly before, a rule that was added to its instructions while working on the open cases. What the agent does add is a
written report with facts for the person who decides.

![A case report: the facts from the tools, the AI's text and who approved it](docs/dashboard.png)

## How it works

```mermaid
flowchart LR
    P[(PostgreSQL 1.85 million payments)] --> M[Baselines and PyTorch model]
    M -->|risk scores| P
    M --> T[MLflow: runs, model versions, drift]
    P -->|read only| A[Agent harness 5 tools, local LLM]
    A -->|draft report| H{Person approves?}
    H -->|yes| R[(Saved report)]
```

- **Database permissions, not promises.** The agent's database user can only read payments. It cannot see the fraud
  answers or change anything, and a test proves it.
- **Own harness in plain Python**, no agent framework: it checks every tool call, has a limit of 24 steps and 60,000 tokens,
  tries again after connection problems and logs each step.
- **Stop and continue.** Progress is saved after every step, so a stopped case continues where it was.
- **No looking into the future.** Model inputs and agent tools only use payments made before the one they look at.
- **Free and local.** The agent runs on `qwen2.5:7b` through [Ollama](https://ollama.com). Nothing is sent to a paid service.

## Run it

You need Docker, [uv](https://docs.astral.sh/uv/) and about 10 GB of free disk space.

```bash
uv run python scripts/make_env.py                        # once: random database passwords in .env
docker compose up -d --wait                              # starts the database and the dashboard
uv run --env-file .env python scripts/load_data.py       # once: downloads (506 MB) and loads the payments
```

The dashboard is at http://localhost:8501. Its list of risky payments is empty until the models are trained:

```bash
uv run --env-file .env python -m fraud.train             # models and scores
uv run --env-file .env python -m fraud.compare           # confidence intervals
uv run --env-file .env python -m fraud.drift             # drift check
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db # look at the runs
```

Investigate a payment (needs Ollama and `ollama pull qwen2.5:7b`):

```bash
uv run --env-file .env python -m agent.investigate payment 1814017
uv run --env-file .env python -m agent.investigate continue 1    # continue stopped case 1
```

Tests: `uv run --env-file .env pytest`. Ten SQL queries are in [`queries/`](queries): run one with `./sql.sh queries/06_fraud_by_hour.sql`.

## Limits

- The data is simulated and its fraud patterns are simple. Real fraud is harder, so real scores would be lower.
- 20 agent cases are very few. The agent numbers are a rough check, not proof.
- The agent was only tested on payments where the model was unsure (score 0.1 to 0.9), half of them fraud. In real life
  almost all payments are honest.
- The intervals cover different customers, not training again with another random start.
- A small local AI model sometimes explains facts wrongly. That is why a person reads every report.
- The dashboard has no login. It is only for your own computer.

## Data and licence

[Sparkov simulated card payments](https://www.kaggle.com/datasets/kartik2112/fraud-detection) by Kartik Shenoy (CC0),
downloaded from [this copy](https://huggingface.co/datasets/pointe77/credit-card-transaction), which is labelled Apache 2.0.
1,852,394 payments from January 2019 to December 2020, 9,651 of them fraud. The data is not in this repository.
