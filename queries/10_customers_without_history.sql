-- Which customers have only fraud payments? They have no normal history to compare with.
SELECT customer_id, first_name, last_name, count(*) AS payments,
       min(paid_at) AS first_payment, max(paid_at) AS last_payment
FROM customers
JOIN payments USING (customer_id)
JOIN payment_labels USING (payment_id)
GROUP BY customer_id, first_name, last_name
HAVING bool_and(is_fraud)
ORDER BY customer_id;
