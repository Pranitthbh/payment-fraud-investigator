-- The 5 biggest payments.
SELECT paid_at, category, amount
FROM payments
ORDER BY amount DESC
LIMIT 5;
