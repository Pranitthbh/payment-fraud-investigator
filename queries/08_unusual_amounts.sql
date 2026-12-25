-- Which payments are far above what this customer usually spent before?
-- The window ends at the previous payment, so it never looks at the future.
WITH history AS (
    SELECT payment_id, customer_id, paid_at, amount,
           avg(amount) OVER earlier AS usual_amount,
           count(*) OVER earlier AS earlier_payments
    FROM payments
    WINDOW earlier AS (
        PARTITION BY customer_id ORDER BY payment_id
        ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
    )
)
SELECT payment_id, customer_id, paid_at, amount,
       round(usual_amount, 2) AS usual_amount,
       round(amount / usual_amount, 1) AS times_usual
FROM history
WHERE earlier_payments = 30
ORDER BY amount / usual_amount DESC
LIMIT 20;
