"""The dashboard: risky payments, case reports, model results, drift and agent logs.

Run everything with: docker compose up -d --wait, then open http://localhost:8501
"""
import json
import math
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
STATUS = {
    "running": "In progress",
    "waiting_for_approval": "Waiting for you",
    "approved": "Approved",
    "rejected": "Rejected",
    "failed": "Stopped at a limit",
}
RECOMMENDATION = {"fraud": ":red[:material/warning: Fraud]", "not_fraud": ":green[:material/check_circle: Not fraud]"}


def read(query: str, *values) -> pd.DataFrame:
    with connect("fraud_app") as conn, conn.cursor() as cur:
        cur.execute(query, values)
        return pd.DataFrame(cur.fetchall(), columns=[column.name for column in cur.description])


def results(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def money(amount) -> str:
    return f"${amount:,.2f}"


def score_text(score) -> str:
    """Never shows 1.00 or 0.00, because the model is never completely sure."""
    if pd.isna(score):
        return "None"
    return "over 0.99" if score > 0.99 else "under 0.01" if score < 0.01 else f"{score:.2f}"


def plain(text: object) -> str:
    """Text from the database inside Markdown: $ must not start a formula."""
    return str(text).replace("$", "\\$")


FILTERS = ("filter_dates", "filter_categories", "filter_amount", "filter_score")


def risky_payments() -> None:
    level = tools.alert_level()
    st.title("Risky payments")
    payments = read("""
        SELECT payment_id, paid_at, p.amount::float8 AS amount, p.category, m.name AS merchant,
               c.first_name || ' ' || c.last_name AS customer, c.city, c.state, c.job, score
        FROM model_scores
        JOIN payments AS p USING (payment_id)
        JOIN customers AS c USING (customer_id)
        JOIN merchants AS m USING (merchant_id)
        WHERE paid_at >= '2020-07-01' AND score >= %s
          AND model_version = (SELECT model_version FROM model_scores ORDER BY scored_at DESC LIMIT 1)
        ORDER BY paid_at DESC
    """, level)
    if payments.empty:
        st.info("No risk scores yet. Train the models first (see the README).")
        return
    st.write(plain(f"**{len(payments):,} payments** from July to December 2020 have a risk score of {level:.2f} or more, "
                   f"{money(payments.amount.sum())} in total. This alert level was chosen on earlier data."))
    shown = filter_payments(payments, level)
    if shown.empty:
        st.info("No payment matches these filters. Make a range wider, or clear the filters.")
        return
    st.markdown(plain(f"Showing **{len(shown):,} of {len(payments):,}** payments, {money(shown.amount.sum())}. "
                      ":gray[Select a row to see the payment.]"))
    table = shown[["paid_at", "amount", "score", "category", "merchant", "customer", "payment_id"]]
    chosen = st.dataframe(
        table.assign(score=table.score.map(score_text), payment_id=table.payment_id.astype(str)),
        hide_index=True, on_select="rerun", selection_mode="single-row",
        # Other filters give another table, so an old selection never points at the wrong payment.
        key=f"payments{hash(tuple(shown.payment_id))}",
        column_config={
            "paid_at": st.column_config.DatetimeColumn("Time", format="D MMM YYYY, HH:mm"),
            "amount": st.column_config.NumberColumn("Amount", format="dollar"),
            "score": "Risk score", "category": "Category", "merchant": "Merchant", "customer": "Customer", "payment_id": "Payment",
        },
    ).selection.rows
    if chosen:
        show_payment(next(shown.iloc[chosen].itertuples()))


def filter_payments(payments: pd.DataFrame, level: float) -> pd.DataFrame:
    first, last = payments.paid_at.min().date(), payments.paid_at.max().date()
    top = math.ceil(payments.amount.max())
    lowest = round(level, 2)
    dates, categories, amounts, scores = st.columns(4, gap="medium")
    chosen_dates = dates.date_input("Dates", (first, last), first, last, format="DD/MM/YYYY", key=FILTERS[0])
    chosen_categories = categories.multiselect("Category", sorted(payments.category.unique()), placeholder="All", key=FILTERS[1])
    low, high = amounts.slider("Amount", 0, top, (0, top), format="$%d", key=FILTERS[2])
    least, most = scores.slider("Risk score", lowest, 1.0, (lowest, 1.0), 0.01, key=FILTERS[3])
    st.button("Clear filters", on_click=lambda: [st.session_state.pop(key, None) for key in FILTERS])
    keep = payments.amount.between(low, high) & payments.score.round(2).between(least, most)
    if len(chosen_dates) == 2:  # only one date while a person is still choosing
        keep &= payments.paid_at.dt.date.between(*chosen_dates)
    if chosen_categories:
        keep &= payments.category.isin(chosen_categories)
    return payments[keep]


def show_payment(row) -> None:
    with st.container(border=True):
        st.header(f"Payment {row.payment_id}")
        with st.container(horizontal=True, gap="medium"):
            st.metric("Amount", money(row.amount), width="content")
            st.metric("Risk score", score_text(row.score), width="content")
        left, right = st.columns(2, gap="medium")
        left.markdown(plain(f"**Payment**\n- :gray[Time:] {row.paid_at:%A %d %B %Y, %H:%M}\n- :gray[Category:] {row.category}\n"
                            f"- :gray[Merchant:] {row.merchant}"))
        right.markdown(plain(f"**Customer**\n- :gray[Name:] {row.customer}\n- :gray[Job:] {row.job}\n"
                             f"- :gray[Home:] {row.city}, {row.state}"))
        st.subheader("Earlier payments by this customer (last 10)")
        earlier = read("""
            SELECT paid_at, amount::float8 AS amount, category, m.name AS merchant
            FROM payments JOIN merchants AS m USING (merchant_id)
            WHERE customer_id = (SELECT customer_id FROM payments WHERE payment_id = %s) AND payment_id < %s
            ORDER BY payment_id DESC LIMIT 10
        """, row.payment_id, row.payment_id)
        if earlier.empty:
            st.write("This is the customer's first payment.")
        else:
            st.dataframe(earlier, hide_index=True, column_config={
                "paid_at": st.column_config.DatetimeColumn("Time", format="D MMM YYYY, HH:mm"),
                "amount": st.column_config.NumberColumn("Amount", format="dollar"),
                "category": "Category", "merchant": "Merchant",
            })
        st.subheader("Investigation")
        cases = read("SELECT investigation_id, status FROM investigations "
                     "WHERE payment_id = %s AND NOT saved_state ? 'evaluation' ORDER BY investigation_id", row.payment_id)
        if cases.empty:
            st.write("No case yet. Start the agent in a terminal:")
        else:
            st.write("Already investigated: " + ", ".join(
                f"case {c.investigation_id} ({STATUS[c.status].lower()})" for c in cases.itertuples())
                + ". Read it on the Case reports page. To investigate again:")
        st.code(f"uv run --env-file .env python -m agent.investigate payment {row.payment_id}", language="bash", wrap_lines=True)


def case_reports() -> None:
    st.title("Case reports")
    cases = read("""
        SELECT i.investigation_id, i.payment_id, i.status, i.saved_state->'draft' AS draft,
               p.amount::float8 AS amount, p.category, p.paid_at, m.name AS merchant, r.approved_by, r.approved_at,
               (SELECT score FROM model_scores AS s WHERE s.payment_id = i.payment_id
                ORDER BY scored_at DESC LIMIT 1) AS score
        FROM investigations AS i
        JOIN payments AS p USING (payment_id)
        JOIN merchants AS m USING (merchant_id)
        LEFT JOIN case_reports AS r USING (investigation_id)
        WHERE NOT i.saved_state ? 'evaluation'
        ORDER BY i.investigation_id DESC
    """)
    if cases.empty:
        st.info("No cases yet. Start one with: uv run --env-file .env python -m agent.investigate payment NUMBER")
        return
    is_waiting = cases.status == "waiting_for_approval"
    waiting_cases(cases[is_waiting], cases)
    other_cases(cases[~is_waiting], cases)


def waiting_cases(waiting: pd.DataFrame, cases: pd.DataFrame) -> None:
    if waiting.empty:
        st.write("No report is waiting for your decision.")
        return
    st.write("1 report is waiting for your decision." if len(waiting) == 1
             else f"{len(waiting)} reports are waiting for your decision.")
    rows = {row.investigation_id: row for row in waiting.itertuples()}
    number = st.selectbox("Open case", rows, format_func=lambda n: f"Case {n}: {money(rows[n].amount)}, {rows[n].category}") \
        if len(rows) > 1 else next(iter(rows))
    with st.container(border=True):
        show_case(rows[number], cases)
        st.subheader("Your decision")
        person = st.text_input("Your name", max_chars=100)
        if person.strip():
            st.markdown(":gray[Your name will be saved with the report.]")
        else:
            st.markdown(":gray[**Approve is off until you enter your name and press Enter.** "
                        "Every saved report records who approved it.]")
        with st.container(horizontal=True):
            if st.button("Approve report", type="primary", disabled=not person.strip()):
                decide(harness.approve, number, person)
            with st.popover("Reject report"):
                st.write(f"Case {number} will be closed and its report will not be saved. You cannot undo this.")
                if st.button("Yes, reject it"):
                    decide(harness.reject, number)


def other_cases(others: pd.DataFrame, cases: pd.DataFrame) -> None:
    st.header("Other cases")
    if others.empty:
        st.write("No finished cases yet.")
        return
    st.markdown(":gray[Select a row to read the case.]")
    table = pd.DataFrame({
        "Case": others.investigation_id,
        "Amount": others.amount.map(money),
        "Risk score": others.score.map(score_text),
        "Status": others.status.map(STATUS),
        "AI recommends": [(d or {}).get("recommendation", "no report").replace("_", " ").capitalize() for d in others.draft],
        "Payment": others.payment_id.astype(str),
    })
    chosen = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row").selection.rows
    if chosen:
        row = next(others.iloc[chosen].itertuples())
        with st.container(border=True):
            show_case(row, cases)
            if row.status == "approved":
                st.text(f"Approved by {row.approved_by} on {row.approved_at:%d %B %Y, %H:%M}")


def show_case(row, cases: pd.DataFrame) -> None:
    st.header(plain(f"Case {row.investigation_id}: {money(row.amount)} at {row.merchant}"))
    st.markdown(f":gray[Payment {row.payment_id} · {row.category} · {row.paid_at:%d %B %Y, %H:%M} · {STATUS[row.status]}]")
    with st.container(horizontal=True, gap="medium"):
        st.metric("Amount", money(row.amount), width="content")
        st.metric("Risk score", score_text(row.score), width="content",
                  help=f"0 is low risk, 1 is high risk. The alert level is {tools.alert_level():.2f}.")
        st.metric("AI recommends", RECOMMENDATION[row.draft["recommendation"]] if row.draft else "No report yet", width="content")
    same = cases[cases.payment_id == row.payment_id].sort_values("investigation_id")
    if len(same) > 1:
        names = [f"case {c.investigation_id} ({STATUS[c.status].lower()})" for c in same.itertuples()]
        st.markdown(f":orange[:material/content_copy: **This payment has {len(same)} cases:** "
                    f"{', '.join(names[:-1])} and {names[-1]}.]")

    st.subheader("What the tools found")
    found = tool_results(row.investigation_id)
    groups = facts(found, row.category)
    if groups:
        st.markdown(":gray[Numbers from the database, saved while the agent worked. Use them to check the AI's text.]")
        for column, part in zip(st.columns(2, gap="medium"), (groups[:2], groups[2:])):
            for title, lines in part:
                column.markdown(plain(f"**{title}**\n" + "\n".join(f"- :gray[{name}:] {value}" for name, value in lines)))
        earlier = found.get("customer_history", {}).get("last_payments_newest_first")
        if earlier:
            with st.expander("This customer's last payments before this one"):
                st.dataframe(pd.DataFrame({
                    "Time": [p["paid_at"] for p in earlier],
                    "Amount": [money(p["amount"]) for p in earlier],
                    "Category": [p["category"] for p in earlier],
                }), hide_index=True)
    else:
        st.write("The agent has not used a tool yet.")

    st.subheader("Report written by the AI")
    if row.draft:
        st.text(row.draft["report"])  # plain text: the AI wrote it, so it is never run as Markdown or HTML
    else:
        st.write("No report yet.")


def tool_results(case: int) -> dict[str, dict]:
    """The last good answer of each tool, from the saved steps."""
    steps = read("SELECT details->>'name' AS name, details->'result' AS result FROM agent_steps "
                 "WHERE investigation_id = %s AND kind = 'tool' AND NOT details->'result' ? 'error' ORDER BY step_number", case)
    return dict(zip(steps.name, steps.result))


def facts(found: dict[str, dict], category: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Turn the saved tool answers into short lines. A fact that was not saved is left out."""
    groups = []
    if h := found.get("customer_history"):
        lines = [("Payments", f"{h['payments']:,}")]
        if h["payments"]:
            lines += [("Average amount", money(h["average_amount"])), ("Biggest amount", money(h["biggest_amount"])),
                      ("At night, 22:00 to 06:00", f"{h['percent_at_night_22h_to_6h']}%")]
        lines.append(("Last 24 hours", f"{h['payments_last_24_hours']} payments, {money(h['spent_last_24_hours'])}"))
        if (big := h.get("payments_over_3_times_average_in_last_48_hours")) is not None:
            lines.append(("Over 3 times the average, last 48 hours", ", ".join(money(p["amount"]) for p in big) or "none"))
        groups.append((f"Customer, last {h['days']} days", lines))
    if s := found.get("similar_payments"):
        own, everyone = s["this_customer_same_category_before"], s["all_customers_same_category_last_30_days"]
        lines = [("This customer before", f"{own['payments']:,} payments"
                  + (f", {money(own['average_amount'])} on average" if own["payments"] else ""))]
        if own["payments"] and "payments_this_big_or_bigger" in own:
            lines.append(("This big or bigger", f"{own['payments_this_big_or_bigger']:,} of {own['payments']:,}"))
        if everyone["payments"]:
            lines += [("All customers, median, 30 days", money(everyone["median_amount"])),
                      ("Smaller than this payment", f"{everyone['percent_smaller_than_this_payment']}%")]
        groups.append((f"Same category ({category})", lines))
    if m := found.get("merchant_summary"):
        lines = [("Payments", f"{m['payments_last_30_days']:,}")]
        if m["payments_last_30_days"]:
            lines += [("Average amount", money(m["average_amount"])), ("Biggest amount", money(m["biggest_amount"]))]
        before = m["earlier_payments_by_this_customer"]
        lines.append(("This customer paid here before", f"yes, {before:,} payments" if before else "no"))
        groups.append(("Merchant, last 30 days", lines))
    if f := found.get("model_score"):
        lines = [("Risk score", score_text(f["risk_score"])), ("Alert level", f"{f['alert_level']:.2f}"),
                 ("Model says", "fraud" if f["risk_score"] >= f["alert_level"] else "not fraud")]
        if "earlier_months" in f:
            lines.append(("Earlier months", f["earlier_months"]))
        groups.append(("Fraud model", lines))
    return groups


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


page = st.navigation([
    st.Page(risky_payments, title="Risky payments", icon=":material/warning:"),
    st.Page(case_reports, title="Case reports", icon=":material/description:"),
    st.Page(model_results, title="Model results", icon=":material/analytics:"),
    st.Page(drift, title="Drift", icon=":material/timeline:"),
    st.Page(agent_logs, title="Agent logs", icon=":material/list_alt:"),
])
# Case reports are read like a document, so that page is narrower.
st.set_page_config(f"{page.title} | Payment Fraud Investigator", ":material/search:",
                   layout="centered" if page.title == "Case reports" else "wide")
st.sidebar.markdown(":gray[Student project. All payments are simulated.]")
page.run()
