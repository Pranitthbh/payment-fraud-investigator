-- Which types of shop have the highest fraud rate?
SELECT category,
       count(*) AS payments,
       count(*) FILTER (WHERE is_fraud) AS frauds,
       round(100.0 * count(*) FILTER (WHERE is_fraud) / count(*), 2) AS fraud_percent
FROM payments
JOIN payment_labels USING (payment_id)
GROUP BY category
ORDER BY fraud_percent DESC;
