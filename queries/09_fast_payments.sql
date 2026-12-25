-- Which customers made many payments in one hour? (Most payments in any 60 minutes.)
WITH recent AS (
    SELECT customer_id, paid_at,
           count(*) OVER (
               PARTITION BY customer_id ORDER BY paid_at
               RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND CURRENT ROW
           ) AS payments_last_hour
    FROM payments
)
SELECT customer_id, first_name, last_name, max(payments_last_hour) AS most_in_one_hour
FROM recent
JOIN customers USING (customer_id)
GROUP BY customer_id, first_name, last_name
ORDER BY most_in_one_hour DESC, customer_id
LIMIT 20;
