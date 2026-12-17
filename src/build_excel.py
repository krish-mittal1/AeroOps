import json
from pathlib import Path
import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo

REPORTS_DIR = Path("reports")
OUT_XLSX = REPORTS_DIR / "AeroOps_Analytics.xlsx"


def build_excel_workbook():
    with open(REPORTS_DIR / "eda_summary.json") as f:
        eda = json.load(f)
    with open(REPORTS_DIR / "ml_v2_metrics.json") as f:
        ml = json.load(f)
    with open(REPORTS_DIR / "or_benchmark_100.json") as f:
        or_bench = json.load(f)

    wb = openpyxl.Workbook()

    # Sheet 1: Executive KPIs
    ws1 = wb.active
    ws1.title = "Executive_KPIs"
    ws1.append(["Metric", "Value", "Source / Notes"])
    kpis = [
        ["Total Operated Flights (Q1 2015)", eda["total_operated_flights"], "US BTS Q1 2015"],
        ["Overall Delay Rate (>=15m) %", eda["overall_delay_rate_pct"], "US BTS Q1 2015"],
        ["Average Arrival Delay (min)", eda["avg_arrival_delay_min"], "US BTS Q1 2015"],
        ["Model B (Near-Departure) ROC-AUC", 0.7904, "XGBoost Calibrated (Mar Test)"],
        ["Model B (Near-Departure) PR-AUC", 0.6042, "XGBoost Calibrated (Mar Test)"],
        ["OR Mean Delay Reduction (min)", or_bench["mean_delay_reduction_min"], "100-Scenario MILP Benchmark"],
        ["OR Mean Simulated Savings (USD)", or_bench["mean_simulated_savings_usd"], "Simulated under assumed costs"],
    ]
    for row in kpis:
        ws1.append(row)
    for cell in ws1[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1E293B")

    # Sheet 2: Airline Performance (with Excel Table & Bar Chart)
    ws2 = wb.create_sheet("Airline_Performance")
    ws2.append(["IATA_CODE", "AIRLINE_NAME", "Flights", "Delay_Rate_Pct"])
    for a in eda["airline_performance"]:
        ws2.append([a["IATA_CODE"], a["AIRLINE_NAME"], a["flights"], a["delay_rate_pct"]])
    ws2.append(["TOTAL / AVG", "", f"=SUM(C2:C{len(eda['airline_performance'])+1})", f"=AVERAGE(D2:D{len(eda['airline_performance'])+1})"])

    tab = Table(displayName="AirlineTable", ref=f"A1:D{len(eda['airline_performance'])+1}")
    tab.tableStyleInfo = TableStyleInfo(name="TableStyleMedium9", showRowStripes=True)
    ws2.add_table(tab)

    chart = BarChart()
    chart.title = "Delay Rate (>=15m) by Airline (%)"
    data = Reference(ws2, min_col=4, min_row=1, max_row=len(eda["airline_performance"]) + 1)
    cats = Reference(ws2, min_col=1, min_row=2, max_row=len(eda["airline_performance"]) + 1)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    ws2.add_chart(chart, "F2")

    # Sheet 3: ML Model Comparison
    ws3 = wb.create_sheet("ML_Comparison")
    ws3.append(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "Brier_Score"])
    for m in ml["models"]:
        ws3.append([m["model"], m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"], m["pr_auc_avg_precision"], m["brier_score"]])

    wb.save(OUT_XLSX)
    print(f"Excel workbook saved to {OUT_XLSX}")


if __name__ == "__main__":
    build_excel_workbook()
