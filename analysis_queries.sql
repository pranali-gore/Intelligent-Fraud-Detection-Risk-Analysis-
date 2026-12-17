USE fraud_detection;

SELECT COUNT(*) AS total_transactions FROM transactions;

SELECT class_label, COUNT(*) AS transaction_count
FROM transactions
GROUP BY class_label;

SELECT ROUND(
    100.0 * SUM(CASE WHEN class_label = 1 THEN 1 ELSE 0 END) / COUNT(*), 3
) AS fraud_percentage
FROM transactions;

SELECT class_label, ROUND(AVG(amount), 2) AS average_amount
FROM transactions
GROUP BY class_label;

SELECT MAX(amount) AS highest_transaction_amount FROM transactions;

SELECT transaction_id, time_value, amount, class_label
FROM transactions
ORDER BY amount DESC
LIMIT 10;
