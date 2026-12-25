-- Grocery shop payments above 300. Every one of them is fraud in this simulated data.
SELECT paid_at, customer_id, amount, is_fraud
FROM payments
JOIN payment_labels USING (payment_id)
WHERE category = 'grocery_pos' AND amount > 300
ORDER BY amount DESC;
