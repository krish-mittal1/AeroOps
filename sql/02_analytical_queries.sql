-- AeroOps Intelligence: Analytical SQL Queries
-- Demonstrates CTEs, Window Functions (LAG, RANK, Rolling Averages), Conditional Aggregation

-- 1. Airline Operational KPIs (OTP, Avg Delay, Cancellation Rate)
WITH airline_stats AS (
    SELECT
        f.AIRLINE AS iata_code,
        COUNT(*) AS total_flights,
        SUM(CASE WHEN f.CANCELLED = 1 THEN 1 ELSE 0 END) AS cancelled_flights,
        SUM(CASE WHEN f.CANCELLED = 0 THEN 1 ELSE 0 END) AS operated_flights,
        AVG(CASE WHEN f.CANCELLED = 0 THEN f.ARRIVAL_DELAY END) AS avg_arr_delay,
        AVG(CASE WHEN f.CANCELLED = 0 THEN f.IS_DELAYED_15 END) * 100.0 AS delay_rate_pct
    FROM flights_all f
    GROUP BY f.AIRLINE
)
SELECT
    a.iata_code,
    al.AIRLINE AS airline_name,
    a.total_flights,
    a.operated_flights,
    ROUND(a.cancelled_flights * 100.0 / a.total_flights, 2) AS cancellation_rate_pct,
    ROUND(100.0 - a.delay_rate_pct, 2) AS otp_pct,
    ROUND(a.avg_arr_delay, 2) AS avg_arr_delay_min,
    RANK() OVER (ORDER BY a.delay_rate_pct ASC) AS otp_rank
FROM airline_stats a
LEFT JOIN airlines al ON a.iata_code = al.IATA_CODE
ORDER BY otp_rank;

-- 2. Top 10 Worst Routes (min 500 flights)
SELECT
    ORIGIN_AIRPORT || ' -> ' || DESTINATION_AIRPORT AS route,
    COUNT(*) AS operated_flights,
    ROUND(AVG(IS_DELAYED_15) * 100.0, 2) AS delay_rate_pct,
    ROUND(AVG(ARRIVAL_DELAY), 2) AS avg_arr_delay_min
FROM flights_clean
GROUP BY ORIGIN_AIRPORT, DESTINATION_AIRPORT
HAVING COUNT(*) >= 500
ORDER BY delay_rate_pct DESC
LIMIT 10;

-- 3. Consecutive-Leg Delay Propagation using LAG()
WITH leg_seq AS (
    SELECT
        TAIL_NUMBER,
        FLIGHT_NUMBER,
        ORIGIN_AIRPORT,
        DESTINATION_AIRPORT,
        SCHEDULED_DEP_DT,
        DEPARTURE_DELAY,
        ARRIVAL_DELAY,
        LAG(ARRIVAL_DELAY) OVER (PARTITION BY TAIL_NUMBER, MONTH, DAY ORDER BY SCHEDULED_DEP_DT) AS prev_arr_delay,
        LAG(DESTINATION_AIRPORT) OVER (PARTITION BY TAIL_NUMBER, MONTH, DAY ORDER BY SCHEDULED_DEP_DT) AS prev_dest
    FROM flights_clean
)
SELECT
    COUNT(*) AS linked_legs,
    ROUND(AVG(CASE WHEN prev_arr_delay >= 15 THEN DEPARTURE_DELAY END), 2) AS avg_dep_delay_after_late_inbound,
    ROUND(AVG(CASE WHEN prev_arr_delay < 15 THEN DEPARTURE_DELAY END), 2) AS avg_dep_delay_after_ontime_inbound
FROM leg_seq
WHERE prev_arr_delay IS NOT NULL AND prev_dest = ORIGIN_AIRPORT;
