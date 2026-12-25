-- One row per payment, with what we knew at the moment it was made.
-- Every window ends before the current payment. Fraud answers are never used
-- to build a feature, because a bank learns them days later.
WITH base AS (
    SELECT p.payment_id, p.customer_id, p.merchant_id, p.paid_at, p.category,
           p.amount::float8 AS amount,
           extract(hour FROM p.paid_at)::int AS hour,
           extract(isodow FROM p.paid_at)::int AS weekday,
           extract(year FROM age(p.paid_at, c.birth_date))::int AS customer_age,
           c.city_pop,
           -- distance in km between home and the merchant (haversine)
           2 * 6371 * asin(sqrt(
               sin(radians(p.merchant_lat - c.lat) / 2) ^ 2
               + cos(radians(c.lat)) * cos(radians(p.merchant_lat))
               * sin(radians(p.merchant_long - c.long) / 2) ^ 2
           )) AS distance_km
    FROM payments AS p
    JOIN customers AS c USING (customer_id)
)
SELECT payment_id, customer_id, paid_at, category, amount, hour, weekday,
       customer_age, city_pop, distance_km,
       count(*) OVER earlier AS earlier_payments,
       avg(amount) OVER last_30 AS usual_amount,
       max(amount) OVER last_30 AS usual_maximum,
       count(*) OVER same_shop_type AS earlier_in_category,
       avg(amount) OVER same_shop_type AS usual_in_category,
       count(*) OVER last_hour AS payments_last_hour,
       count(*) OVER last_day AS payments_last_day,
       coalesce(sum(amount) OVER last_day, 0) AS spent_last_day,
       extract(epoch FROM paid_at - lag(paid_at) OVER (PARTITION BY customer_id ORDER BY payment_id))::float8 / 3600
           AS hours_since_last
FROM base
WINDOW earlier AS (PARTITION BY customer_id ORDER BY payment_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
       last_30 AS (PARTITION BY customer_id ORDER BY payment_id ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING),
       same_shop_type AS (PARTITION BY customer_id, category ORDER BY payment_id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
       last_hour AS (PARTITION BY customer_id ORDER BY paid_at RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW),
       last_day AS (PARTITION BY customer_id ORDER BY paid_at RANGE BETWEEN INTERVAL '1 day' PRECEDING AND CURRENT ROW EXCLUDE CURRENT ROW)
ORDER BY payment_id
