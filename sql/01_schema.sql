-- AeroOps Intelligence: PostgreSQL Star Schema DDL
-- Target: PostgreSQL 15+

CREATE TABLE IF NOT EXISTS dim_airlines (
    iata_code VARCHAR(10) PRIMARY KEY,
    airline_name VARCHAR(255) NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_airports (
    iata_code VARCHAR(10) PRIMARY KEY,
    airport_name VARCHAR(255),
    city VARCHAR(100),
    state VARCHAR(50),
    country VARCHAR(50),
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS dim_dates (
    date_key DATE PRIMARY KEY,
    year INT NOT NULL,
    month INT NOT NULL,
    day INT NOT NULL,
    day_of_week INT NOT NULL,
    is_weekend BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS fact_flights (
    flight_id BIGSERIAL PRIMARY KEY,
    date_key DATE NOT NULL REFERENCES dim_dates(date_key),
    airline_code VARCHAR(10) NOT NULL REFERENCES dim_airlines(iata_code),
    tail_number VARCHAR(20),
    flight_number INT NOT NULL,
    origin_airport VARCHAR(10) NOT NULL REFERENCES dim_airports(iata_code),
    destination_airport VARCHAR(10) NOT NULL REFERENCES dim_airports(iata_code),
    scheduled_dep_dt TIMESTAMP NOT NULL,
    dep_hour INT NOT NULL,
    departure_delay DOUBLE PRECISION,
    arrival_delay DOUBLE PRECISION,
    scheduled_time DOUBLE PRECISION,
    distance DOUBLE PRECISION,
    cancelled INT NOT NULL,
    cancellation_code VARCHAR(5),
    is_delayed_15 INT,
    airline_delay DOUBLE PRECISION,
    weather_delay DOUBLE PRECISION,
    air_system_delay DOUBLE PRECISION,
    security_delay DOUBLE PRECISION,
    late_aircraft_delay DOUBLE PRECISION
);

CREATE INDEX IF NOT EXISTS idx_fact_flights_date ON fact_flights(date_key);
CREATE INDEX IF NOT EXISTS idx_fact_flights_airline ON fact_flights(airline_code);
CREATE INDEX IF NOT EXISTS idx_fact_flights_tail ON fact_flights(tail_number, scheduled_dep_dt);
CREATE INDEX IF NOT EXISTS idx_fact_flights_route ON fact_flights(origin_airport, destination_airport);
