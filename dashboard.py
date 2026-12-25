"""The dashboard: risky payments, case reports, model results, drift and agent logs.

Run everything with: docker compose up -d --wait, then open http://localhost:8501
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from agent import harness, tools
from fraud.db import connect

RESULTS = Path(__file__).parent / "results"
BLUE, GRAY = "#257de0", "#666666"
NAMES = {
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
    "pytorch": "PyTorch network",
}


def read(query: str, *values) -> pd.DataFrame:
    with connect("fraud_app") as conn, conn.cursor() as cur:
        cur.execute(query, values)
        return pd.DataFrame(cur.fetchall(), columns=[column.name for column in cur.description])


def results(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None



def risky_payments() -> None:
    level = tools.alert_level()
    st.header("Risky payments")
    st.write(f"Payments from July to December 2020 with a risk score of {level:.2f} or more. "
             "That cut-off was chosen on earlier data.")
    table = read("""
        SELECT payment_id, paid_at, amount::float8 AS amount, category, m.name AS merchant,
               c.first_name || ' ' || c.last_name AS customer, score
        FROM model_scores
        JOIN payments USING (payment_id)
        JOIN customers AS c USING (customer_id)
        JOIN merchants AS m USING (merchant_id)
        WHERE paid_at >= '2020-07-01' AND score >= %s
          AND model_version = (SELECT model_version FROM model_scores ORDER BY scored_at DESC LIMIT 1)
        ORDER BY paid_at DESC
    """, level)
    left, right = st.columns(2)
    left.metric("Risky payments", f"{len(table):,}")
    right.metric("Total amount", f"${table.amount.sum():,.0f}")
    st.dataframe(table, hide_index=True, height=560, column_config={
        "payment_id": "Payment",
        "paid_at": st.column_config.DatetimeColumn("Time", format="D MMM YYYY, HH:mm"),
        "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
        "category": "Category", "merchant": st.column_config.TextColumn("Merchant", width=190), "customer": "Customer",
        "score": st.column_config.ProgressColumn("Risk score", width=150, min_value=0, max_value=1, format="%.2f"),
    })
    st.caption("To investigate one: uv run --env-file .env python -m agent.investigate payment NUMBER")


def case_reports() -> None:
    st.header("Case reports")
    cases = read("""
        SELECT i.investigation_id, i.payment_id, i.status, i.saved_state->'draft' AS draft, i.updated_at,
               p.amount, p.category, p.paid_at, r.approved_by, r.approved_at
        FROM investigations AS i
        JOIN payments AS p USING (payment_id)
        LEFT JOIN case_reports AS r USING (investigation_id)
        WHERE NOT i.saved_state ? 'evaluation'
        ORDER BY i.investigation_id DESC
    """)
    if cases.empty:
        st.info("No cases yet. Start one with: uv run --env-file .env python -m agent.investigate payment NUMBER")
        return
    waiting = cases[cases.status == "waiting_for_approval"]
    st.subheader(f"Waiting for you ({len(waiting)})")
    if waiting.empty:
        st.write("Nothing to approve.")
    person = st.text_input("Your name", help="Saved with every report you approve") if len(waiting) else ""
    for row in waiting.itertuples():
        with st.container(border=True):
            show_case(row)
            approve, reject, _ = st.columns([1, 1, 4])
            if approve.button("Approve", key=f"approve{row.investigation_id}", type="primary", disabled=not person.strip()):
                decide(harness.approve, row.investigation_id, person)
            if reject.button("Reject", key=f"reject{row.investigation_id}"):
                decide(harness.reject, row.investigation_id)
    st.subheader("Finished and open cases")
    for row in cases[cases.status != "waiting_for_approval"].itertuples():
        with st.expander(f"Case {row.investigation_id}: payment {row.payment_id}, {row.status}"):
            show_case(row)
            if row.status == "approved":
                st.caption(f"Approved by {row.approved_by} on {row.approved_at:%d %B %Y, %H:%M}")


def show_case(row) -> None:
    st.markdown(f"**Case {row.investigation_id}** · payment {row.payment_id} · ${row.amount} · {row.category} · "
                f"{row.paid_at:%d %B %Y, %H:%M}")
    if row.draft:
        st.markdown("Recommendation: " + (":material/warning: **Fraud**" if row.draft["recommendation"] == "fraud"
                                          else ":material/check_circle: **Not fraud**"))
        st.text(row.draft["report"])  # plain text: the AI wrote it, so it is never run as Markdown or HTML
    else:
        st.write("No report yet.")


def decide(action, *values) -> None:
    try:
        with connect("fraud_app") as conn:
            action(conn, *values)
    except ValueError as error:
        st.error(str(error))
    else:
        st.rerun()


def model_results() -> None:
    st.header("Model results")
    comparison, models = results("comparison"), results("models")
    if not comparison or not models:
        st.info("Train the models first (see the README).")
        return
    everyone = comparison["all_customers"]
    st.write(f"Tested on {everyone['payments']:,} payments from July to December 2020, {everyone['frauds']:,} of them fraud. "
             "The models never saw these months during training.")
    st.dataframe(pd.DataFrame([{
        "Model": NAMES[name],
        "Precision": f"{models[name]['test']['frauds_caught']:,} of {models[name]['test']['flagged']:,} flagged = {values['precision']:.1%}",
        "Recall": f"{models[name]['test']['frauds_caught']:,} of {models[name]['test']['frauds']:,} frauds = {values['recall']:.1%}",
        "PR-AUC (95% interval)": f"{values['pr_auc']:.3f} ({values['pr_auc_95'][0]:.3f} to {values['pr_auc_95'][1]:.3f})",
    } for name, values in everyone["models"].items()]), hide_index=True)

    st.subheader("PR-AUC with its 95% interval")
    data = pd.DataFrame([{"Model": NAMES[n], "PR-AUC": v["pr_auc"], "Low": v["pr_auc_95"][0], "High": v["pr_auc_95"][1]}
                         for n, v in everyone["models"].items()])
    base = alt.Chart(data).encode(y=alt.Y("Model:N", sort=None, title=None),
                                  tooltip=["Model", *(alt.Tooltip(c, format=".3f") for c in ("PR-AUC", "Low", "High"))])
    st.altair_chart((base.mark_rule(strokeWidth=2, color=BLUE).encode(x=alt.X("Low:Q", title="PR-AUC (1 is perfect)", scale=alt.Scale(zero=False)), x2="High:Q")
                     + base.mark_circle(size=120, color=BLUE, opacity=1).encode(x="PR-AUC:Q")).properties(height=170))

    st.subheader("Does PyTorch beat the baselines?")
    for name, gap in everyone["pytorch_minus"].items():
        low, high = gap["pr_auc_95"]
        answer = "Yes" if low > 0 else "No, it is worse" if high < 0 else "Not proven"
        st.markdown(f"- **{NAMES[name]}: {answer}.** Difference in PR-AUC {gap['pr_auc']:+.3f}, 95% interval {low:+.3f} to {high:+.3f}.")
    st.caption("If the interval includes 0, the difference could be luck.")

    agent_results()


def agent_results() -> None:
    st.subheader("Agent compared with the model score alone")
    shown = False
    for name, title in (("locked", "8 locked cases, used once"), ("open", "12 open cases, used while building")):
        if data := results(f"agent_{name}"):
            s, shown = data["summary"], True
            st.markdown(f"- **{title}:** agent {s['agent_correct']} of {s['cases']} correct, "
                        f"score alone {s['score_alone_correct']} of {s['cases']} correct.")
    st.caption("These cases are hard on purpose: the model score was unsure about all of them." if shown else "Not tested yet.")


def drift() -> None:
    st.header("Drift: has later data changed?")
    data = results("drift")
    if not data:
        st.info("Run the drift check first (see the README).")
        return
    st.write("Each month is compared with the training data. PSI under 0.1 means stable, 0.1 to 0.25 some change, over 0.25 a big change.")
    rows = pd.DataFrame([{"Month": m["month"], "Feature": k.replace("_", " "), "PSI": v}
                         for m in data["months"] for k, v in m["psi"].items()])
    wide = rows.pivot(index="Feature", columns="Month", values="PSI")
    worst = rows.loc[rows.PSI.idxmax()]
    st.metric("Biggest change", f"{worst.PSI:.2f}", f"{worst.Feature}, {worst.Month}", delta_color="off", delta_arrow="off")
    heat = alt.Chart(rows).encode(x=alt.X("Month:O", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Feature:N", title=None),
                                  tooltip=["Month", "Feature", alt.Tooltip("PSI", format=".3f")])
    st.altair_chart(heat.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("PSI:Q", scale=alt.Scale(range=["#cce3fd", "#0f4a96"], domain=[0, 0.25], clamp=True)))
        + heat.mark_text().encode(text=alt.Text("PSI:Q", format=".2f"),
                                  color=alt.condition("datum.PSI > 0.14", alt.value("white"), alt.value("#191919"))))
    st.subheader("Fraud rate by month")
    fraud = pd.DataFrame([{"Month": m["month"], "Fraud (%)": m["fraud_percent"]} for m in data["months"]])
    st.altair_chart(alt.Chart(fraud).mark_bar(color=BLUE, size=24, cornerRadiusEnd=4).encode(
        x=alt.X("Month:O", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Fraud (%):Q", title="Fraud, % of payments"),
        tooltip=["Month", alt.Tooltip("Fraud (%)", format=".2f")])
        + alt.Chart(pd.DataFrame({"y": [data["training_fraud_percent"]]})).mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y="y:Q"))
    st.caption(f"Dashed line: {data['training_fraud_percent']:.2f}% in the training data.")
    with st.expander("PSI as a table"):
        st.dataframe(wide.round(3))


def agent_logs() -> None:
    st.header("Agent logs")
    cases = read("""
        SELECT investigation_id, payment_id, status, (saved_state->>'steps')::int AS steps,
               (saved_state->>'tokens')::int AS tokens, coalesce(saved_state->>'evaluation', 'normal') AS kind
        FROM investigations ORDER BY investigation_id DESC
    """)
    if cases.empty:
        st.info("No cases yet.")
        return
    case = st.selectbox("Case", cases.itertuples(index=False), format_func=lambda c: (
        f"Case {c.investigation_id}: payment {c.payment_id}, {c.status}" + ("" if c.kind == "normal" else f" ({c.kind} test case)")))
    left, middle, right = st.columns([2, 1, 1])
    left.metric("Status", case.status.replace("_", " "))
    middle.metric("Steps", case.steps)
    right.metric("Tokens", f"{case.tokens:,}")
    steps = read("SELECT step_number, kind, details, tokens, created_at FROM agent_steps "
                 "WHERE investigation_id = %s ORDER BY step_number", case.investigation_id)
    for step in steps.itertuples():
        calls = [c["function"]["name"] for c in step.details.get("message", {}).get("tool_calls") or []]
        title = {"model": "Model asked for " + (", ".join(calls) or "nothing"),
                 "tool": f"Tool {step.details.get('name')} answered"}.get(step.kind, step.kind.replace("_", " "))
        with st.expander(f"{step.step_number}. {title} ({step.created_at:%H:%M:%S}, {step.tokens:,} tokens)"):
            st.json(step.details)


st.set_page_config("Payment Fraud Investigator", ":material/search:", layout="wide")
st.sidebar.caption("Student project. All payments are simulated.")
st.navigation([
    st.Page(risky_payments, title="Risky payments", icon=":material/warning:"),
    st.Page(case_reports, title="Case reports", icon=":material/description:"),
    st.Page(model_results, title="Model results", icon=":material/analytics:"),
    st.Page(drift, title="Drift", icon=":material/timeline:"),
    st.Page(agent_logs, title="Agent logs", icon=":material/list_alt:"),
]).run()
