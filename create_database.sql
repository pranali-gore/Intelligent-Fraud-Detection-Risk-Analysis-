CREATE DATABASE IF NOT EXISTS fraud_detection;
USE fraud_detection;

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id BIGINT PRIMARY KEY,
    time_value DOUBLE,
    amount DOUBLE,
    class_label TINYINT NOT NULL
);
