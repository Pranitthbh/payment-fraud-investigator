-- How does each month compare with the month before?
WITH months AS (
    SELECT date_trunc('month', paid_at)::date AS month,
           count(*) AS payments,
           count(*) FILTER (WHERE is_fraud) AS frauds
    FROM payments
    JOIN payment_labels USING (payment_id)
    GROUP BY month
)
SELECT month, payments, frauds,
       payments - lag(payments) OVER (ORDER BY month) AS change_in_payments,
       round(100.0 * frauds / payments, 2) AS fraud_percent
FROM months
ORDER BY month;
