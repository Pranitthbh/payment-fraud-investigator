-- Merchants with the most money lost to fraud.
SELECT name, count(*) AS frauds, sum(amount) AS money_lost
FROM payments
JOIN merchants USING (merchant_id)
JOIN payment_labels USING (payment_id)
WHERE is_fraud
GROUP BY merchant_id, name
ORDER BY money_lost DESC
LIMIT 20;
