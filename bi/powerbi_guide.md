# AeroOps Intelligence — Power BI Implementation Guide

> **Note:** Power BI Desktop `.pbix` files cannot be generated headlessly on this environment. All data exports, Star Schema relationships, and DAX measures (`bi/dax_measures.dax`) are ready for manual import.

## 1. Data Model (Star Schema)
- **Fact Table:** `data/processed/flights_q1_all.parquet` (`fact_flights`, 1.40M rows)
- **Dimension Tables:**
  - `data/raw/airlines.csv` (`dim_airlines`: `IATA_CODE` 1:* `fact_flights[AIRLINE]`)
  - `data/raw/airports.csv` (`dim_airports`: `IATA_CODE` 1:* `fact_flights[ORIGIN_AIRPORT]`)

## 2. Dashboard Pages
1. **Executive Operations Overview:** KPI cards (`Total Flights`, `OTP %`, `Cancellation Rate %`, `Avg Arrival Delay`), Monthly/Hourly trend.
2. **Airline Performance:** Clustered bar chart of `OTP %` and `Cancellation Rate %` by `AIRLINE_NAME`.
3. **Airport & Route Performance:** Top 10 worst origin airports and routes.
4. **Delay Root-Cause Analysis:** Stacked bar of `Late Aircraft Share %`, `Airline`, `Air System`, `Weather`, `Security`.
5. **ML & OR Summary:** Import `reports/ml_v2_metrics.json` and `reports/or_benchmark_100.json`.

## 3. Manual Steps in Power BI Desktop
1. Open Power BI Desktop -> **Get Data -> Parquet** -> select `flights_q1_all.parquet`.
2. **Get Data -> Text/CSV** -> select `airlines.csv` and `airports.csv`.
3. In **Model View**, link `dim_airlines[IATA_CODE]` -> `fact_flights[AIRLINE]` and `dim_airports[IATA_CODE]` -> `fact_flights[ORIGIN_AIRPORT]`.
4. Paste the measures from `bi/dax_measures.dax` into `fact_flights`.
