-- When does fraud happen? Fraud rate for each hour of the day.
SELECT extract(hour FROM paid_at)::int AS hour,
       count(*) AS payments,
       count(*) FILTER (WHERE is_fraud) AS frauds,
       round(100.0 * count(*) FILTER (WHERE is_fraud) / count(*), 2) AS fraud_percent
FROM payments
JOIN payment_labels USING (payment_id)
GROUP BY hour
ORDER BY hour;
