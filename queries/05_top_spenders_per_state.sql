-- The customer who spent the most in each state.
WITH spending AS (
    SELECT state, customer_id, first_name, last_name, sum(amount) AS spent,
           rank() OVER (PARTITION BY state ORDER BY sum(amount) DESC) AS place
    FROM customers
    JOIN payments USING (customer_id)
    GROUP BY customer_id
)
SELECT state, customer_id, first_name, last_name, spent
FROM spending
WHERE place = 1
ORDER BY spent DESC;
