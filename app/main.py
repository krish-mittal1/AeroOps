import json
import os
import pickle
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="AeroOps Intelligence", version="3.0.0")

REPORTS_DIR = Path("reports")
MODEL_A_PATH = Path("models/model_a_schedule.pkl")


class FlightPredictRequest(BaseModel):
    AIRLINE: str
    ORIGIN_AIRPORT: str
    DESTINATION_AIRPORT: str
    MONTH: int = 3
    DAY_OF_WEEK: int = 5
    DEP_HOUR: int = 18
    DISTANCE: float = 1000.0
    SCHEDULED_TIME: float = 150.0


def load_json(name: str) -> dict:
    p = REPORTS_DIR / name
    if not p.exists():
        return {}
    with open(p, "r") as f:
        return json.load(f)


@app.get("/api/version")
def get_version():
    return {"version": "3.0.0", "git_sha": os.getenv("GIT_SHA", "unknown")}


@app.get("/api/metrics")
def get_all_metrics():
    return {
        "eda": load_json("eda_summary.json"),
        "eda_v2": load_json("eda_v2_stats.json"),
        "ml": load_json("ml_v2_metrics.json"),
        "simulation": load_json("rotation_sim_sample.json"),
        "optimization": load_json("or_benchmark_100.json"),
    }


@app.post("/api/predict")
def predict_delay(req: FlightPredictRequest):
    if not MODEL_A_PATH.exists():
        raise HTTPException(status_code=503, detail="Schedule-Only model (model_a_schedule.pkl) not trained yet.")
    with open(MODEL_A_PATH, "rb") as f:
        bundle = pickle.load(f)
    route = f"{req.ORIGIN_AIRPORT.upper()}_{req.DESTINATION_AIRPORT.upper()}"
    hist_rate = bundle["route_rate_map"].get(route, bundle["global_mean"])
    row = req.model_dump()
    row["HIST_ROUTE_DELAY_RATE"] = hist_rate
    df_in = pd.DataFrame([row])
    raw_prob = float(bundle["model"].predict_proba(df_in)[0, 1])
    prob = float(bundle["calibrator"].transform([raw_prob])[0])
    pred = int(prob >= 0.5)
    return {
        "model_used": "Model A: XGBoost (Schedule-Only Calibrated)",
        "target": "Arrival Delay >= 15 min",
        "delay_probability_pct": round(prob * 100, 2),
        "predicted_delayed_15": pred,
        "risk_tier": "Elevated Risk" if prob >= 0.35 else ("Moderate Risk" if prob >= 0.20 else "Low Risk"),
    }


@app.get("/", response_class=HTMLResponse)
def dashboard():
    eda = load_json("eda_summary.json")
    eda_v2 = load_json("eda_v2_stats.json")
    ml = load_json("ml_v2_metrics.json")
    opt = load_json("or_benchmark_100.json")
    leg_stats = eda_v2.get("consecutive_leg_analysis", {})
    models_map = {m["model"]: m for m in ml.get("models", [])}
    model_b = models_map.get("Model B: XGBoost (Retrospective Calibrated)", {})
    mb_roc = model_b.get("roc_auc", "Unavailable")
    mb_pr = model_b.get("pr_auc_avg_precision", "Unavailable")
    mb_brier = model_b.get("brier_score", "Unavailable")

    hourly_rates = [d["delay_rate_pct"] for d in eda.get("hourly_delay_rate", [])]
    if not hourly_rates:
        hourly_rates = [16.8, 21.3, 19.6, 22.5, 18.1, 9.8, 11.7, 14.0, 16.2, 17.6, 19.3, 20.1, 20.8, 22.1, 23.7, 24.0, 25.1, 26.2, 27.9, 27.8, 27.4, 25.2, 21.5, 19.5]
    hourly_json = json.dumps(hourly_rates)

    causes = eda.get("delay_causes_pct", {})
    late_ac = causes.get("LATE_AIRCRAFT_DELAY", 39.35)
    airline_d = causes.get("AIRLINE_DELAY", 31.73)
    air_sys = causes.get("AIR_SYSTEM_DELAY", 23.35)
    weather_d = causes.get("WEATHER_DELAY", 5.47)
    security_d = causes.get("SECURITY_DELAY", 0.11)

    airport_rows = "".join(
        f"<tr class='border-b border-outline-variant'><td class='py-1.5 font-metric text-primary'>{a['ORIGIN_AIRPORT']}</td>"
        f"<td class='py-1.5 font-metric tabular-nums'>{a['flights']:,}</td>"
        f"<td class='py-1.5 font-metric text-tertiary tabular-nums'>{a['delay_rate_pct']}%</td></tr>"
        for a in eda.get("top_10_delayed_airports", [])[:6]
    )
    airline_bars = "".join(
        f"<div class='flex flex-col gap-1'><div class='flex justify-between text-xs'><span class='font-label'>{a['IATA_CODE']} &middot; {a['AIRLINE_NAME']}</span>"
        f"<span class='font-metric tabular-nums text-primary'>{a['delay_rate_pct']}%</span></div>"
        f"<div class='w-full h-2 rounded-sm bg-surface-container'><div class='h-full bg-primary-container rounded-sm' style='width:{min(100, a['delay_rate_pct']*2.2):.1f}%'></div></div></div>"
        for a in eda.get("airline_performance", [])[:6]
    )

    html = f"""<!DOCTYPE html><html lang="en"><head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AeroOps Intelligence — Operational Telemetry &amp; Delay Risk</title>
  <script src="https://cdn.tailwindcss.com?plugins=forms,container-queries"></script>
  <script>
globalThis.tailwind = globalThis.tailwind || {{}};
globalThis.tailwind.config = {{
  darkMode: 'class',
  theme: {{
    extend: {{
      colors: {{
        'primary': '#0033A0', 'on-primary': '#FFFFFF', 'primary-container': '#0033A0', 'on-primary-container': '#FFFFFF',
        'secondary': '#334155', 'tertiary': '#B91C1C', 'tertiary-container': '#DC2626', 'on-tertiary-container': '#FFFFFF',
        'surface': '#F8FAFC', 'surface-container-lowest': '#FFFFFF', 'surface-container-low': '#FFFFFF',
        'surface-container': '#F1F5F9', 'surface-container-high': '#E2E8F0', 'surface-container-highest': '#E2E8F0',
        'on-surface': '#0F172A', 'on-surface-variant': '#475569', 'outline-variant': '#E2E8F0',
        'obs': '#047857', 'obs-container': '#ECFDF5', 'on-obs-container': '#065F46',
        'ml': '#1D4ED8', 'ml-container': '#EFF6FF', 'on-ml-container': '#1E40AF',
        'sim': '#B45309', 'sim-container': '#FFFBEB', 'on-sim-container': '#92400E',
      }},
      borderRadius: {{ 'sm': '2px', 'DEFAULT': '2px', 'md': '4px', 'lg': '6px', 'full': '9999px' }},
      spacing: {{ 'gutter-xs': '4px', 'gutter-sm': '8px', 'gutter-md': '16px', 'gutter-lg': '24px', 'gutter-xl': '32px', 'section': '24px', 'page-margin': '24px' }},
      fontFamily: {{ 'display': ['"Geist Mono"', 'sans-serif'], 'headline': ['"Outfit"', 'sans-serif'], 'title': ['"Geist"', 'sans-serif'], 'body': ['"Geist"', 'sans-serif'], 'label': ['"Geist"', 'sans-serif'], 'metric': ['"Geist Mono"', 'sans-serif'] }},
      fontSize: {{
        'display-lg': ['36px', {{ lineHeight: '42px', letterSpacing: '-0.5px', fontWeight: '600' }}],
        'display-lg-mobile': ['28px', {{ lineHeight: '34px', letterSpacing: '-0.25px', fontWeight: '600' }}],
        'headline-lg': ['24px', {{ lineHeight: '30px', letterSpacing: '-0.25px', fontWeight: '600' }}],
        'headline-md': ['18px', {{ lineHeight: '24px', letterSpacing: '-0.1px', fontWeight: '600' }}],
        'title-md': ['15px', {{ lineHeight: '20px', fontWeight: '600' }}],
        'body-sm': ['12px', {{ lineHeight: '16px', letterSpacing: '0.1px', fontWeight: '400' }}],
        'label-md': ['12px', {{ lineHeight: '16px', letterSpacing: '0.3px', fontWeight: '500' }}],
        'label-sm': ['11px', {{ lineHeight: '14px', letterSpacing: '0.6px', fontWeight: '600' }}],
        'metric-md': ['13px', {{ lineHeight: '18px', fontWeight: '500' }}],
      }}
    }}
  }}
}};
  </script>
  <link href="https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700&display=swap" rel="stylesheet">
  <link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&display=swap" rel="stylesheet">
  <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=block" rel="stylesheet">
</head>
<body class="bg-surface text-on-surface antialiased selection:bg-primary-container selection:text-on-primary-container">
  <div class="min-h-screen bg-surface text-on-surface flex flex-col">
    <header class="border-b border-outline-variant bg-surface-container-lowest">
      <div class="max-w-[1440px] mx-auto px-page-margin py-gutter-md flex flex-col lg:flex-row lg:items-center lg:justify-between gap-gutter-md">
        <div class="flex items-center gap-gutter-md">
          <div class="w-10 h-10 rounded bg-surface-container border border-outline-variant flex items-center justify-center shrink-0">
            <span class="material-symbols-outlined text-primary text-[22px]">radar</span>
          </div>
          <div class="flex flex-col gap-gutter-xs">
            <div class="flex items-center gap-gutter-sm">
              <h1 class="font-headline text-headline-lg text-on-surface">AeroOps Intelligence</h1>
              <span class="px-gutter-sm py-gutter-xs rounded-full bg-surface-container border border-outline-variant font-metric text-label-sm text-on-surface-variant tabular-nums">US BTS Q1 2015</span>
            </div>
            <p class="font-body text-body-sm text-on-surface-variant">Airline Operational Intelligence, Predictive Analytics &amp; MILP Optimization</p>
          </div>
        </div>
        <div class="flex flex-wrap items-center gap-gutter-sm">
          <div class="inline-flex items-center gap-gutter-xs px-gutter-sm py-gutter-xs rounded bg-surface-container-low border border-outline-variant">
            <span class="font-label text-label-md text-on-surface">Historical Observed</span>
            <span class="px-gutter-xs rounded-full bg-obs-container text-on-obs-container font-metric text-label-sm">OBS</span>
          </div>
          <div class="inline-flex items-center gap-gutter-xs px-gutter-sm py-gutter-xs rounded bg-surface-container-low border border-outline-variant">
            <span class="font-label text-label-md text-on-surface">ML Predicted</span>
            <span class="px-gutter-xs rounded-full bg-ml-container text-on-ml-container font-metric text-label-sm">ML</span>
          </div>
          <div class="inline-flex items-center gap-gutter-xs px-gutter-sm py-gutter-xs rounded bg-surface-container-low border border-outline-variant">
            <span class="font-label text-label-md text-on-surface">OR Simulated</span>
            <span class="px-gutter-xs rounded-full bg-sim-container text-on-sim-container font-metric text-label-sm">SIM</span>
          </div>
        </div>
      </div>
    </header>

    <main class="max-w-[1440px] w-full mx-auto px-page-margin py-gutter-lg flex flex-col gap-section">
      <section class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 items-stretch gap-gutter-md">
        <article class="h-full bg-surface-container-low border border-outline-variant rounded p-gutter-lg flex flex-col justify-between gap-gutter-md">
          <header class="flex items-center justify-between gap-gutter-sm">
            <h2 class="font-metric text-label-sm uppercase text-on-surface-variant">Operated Flights</h2>
            <span class="px-gutter-sm py-gutter-xs rounded-full bg-obs-container text-on-obs-container font-metric text-label-sm">OBS</span>
          </header>
          <div class="flex flex-col gap-gutter-sm">
            <p class="font-display text-display-lg-mobile lg:text-display-lg text-primary tabular-nums">{eda.get('total_operated_flights', 1356814):,}</p>
            <div class="flex flex-col gap-gutter-xs">
              <div class="flex items-center justify-between">
                <span class="font-body text-body-sm text-on-surface-variant">Delay Rate (&ge;15m)</span>
                <span class="font-metric text-metric-md text-on-surface tabular-nums">{eda.get('overall_delay_rate_pct', 21.12)}%</span>
              </div>
              <div class="w-full h-1.5 rounded-full bg-surface-container-highest overflow-hidden">
                <div class="h-full bg-primary rounded-full" style="width:{eda.get('overall_delay_rate_pct', 21.12)}%"></div>
              </div>
            </div>
          </div>
        </article>

        <article class="h-full bg-surface-container-low border border-outline-variant rounded p-gutter-lg flex flex-col justify-between gap-gutter-md">
          <header class="flex items-center justify-between gap-gutter-sm">
            <h2 class="font-metric text-label-sm uppercase text-on-surface-variant">Consecutive-Leg Assoc.</h2>
            <span class="px-gutter-sm py-gutter-xs rounded-full bg-obs-container text-on-obs-container font-metric text-label-sm">OBS</span>
          </header>
          <div class="flex flex-col gap-gutter-sm">
            <p class="font-display text-display-lg-mobile lg:text-display-lg text-obs tabular-nums">r = {leg_stats.get('pearson_r', 0.6013)}</p>
            <div class="flex items-center justify-between pt-gutter-xs border-t border-outline-variant">
              <span class="font-body text-body-sm text-on-surface-variant">Late Inbound</span>
              <span class="font-metric text-metric-md text-on-surface tabular-nums">{leg_stats.get('avg_next_dep_delay_when_inbound_late_15m', 44.15)}m vs {leg_stats.get('avg_next_dep_delay_when_inbound_ontime', 3.09)}m</span>
            </div>
          </div>
        </article>

        <article class="h-full bg-surface-container-low border border-outline-variant rounded p-gutter-lg flex flex-col justify-between gap-gutter-md">
          <header class="flex items-center justify-between gap-gutter-sm">
            <h2 class="font-metric text-label-sm uppercase text-on-surface-variant">Model B ROC-AUC</h2>
            <span class="px-gutter-sm py-gutter-xs rounded-full bg-ml-container text-on-ml-container font-metric text-label-sm">ML</span>
          </header>
          <div class="flex flex-col gap-gutter-sm">
            <p class="font-display text-display-lg-mobile lg:text-display-lg text-ml tabular-nums">{mb_roc}</p>
            <div class="flex items-center justify-between pt-gutter-xs border-t border-outline-variant">
              <span class="font-body text-body-sm text-on-surface-variant">PR-AUC: {mb_pr}</span>
              <span class="font-metric text-metric-md text-on-surface tabular-nums">Brier: {mb_brier}</span>
            </div>
          </div>
        </article>

        <article class="h-full bg-surface-container-low border border-outline-variant rounded p-gutter-lg flex flex-col justify-between gap-gutter-md">
          <header class="flex items-center justify-between gap-gutter-sm">
            <h2 class="font-metric text-label-sm uppercase text-on-surface-variant">OR Mean Delay Reduction</h2>
            <span class="px-gutter-sm py-gutter-xs rounded-full bg-sim-container text-on-sim-container font-metric text-label-sm">SIM</span>
          </header>
          <div class="flex flex-col gap-gutter-sm">
            <p class="font-display text-display-lg-mobile lg:text-display-lg text-sim tabular-nums">{opt.get('mean_delay_reduction_min', 79.04)} min</p>
            <div class="flex items-center justify-between pt-gutter-xs border-t border-outline-variant">
              <span class="font-body text-body-sm text-on-surface-variant">100 Scenarios &middot; 100% Feasible</span>
              <span class="font-metric text-metric-md text-on-surface tabular-nums">${opt.get('mean_simulated_savings_usd', 8141.52):,}</span>
            </div>
          </div>
        </article>
      </section>

      <section class="grid grid-cols-1 lg:grid-cols-2 items-stretch gap-gutter-md">
        <article class="h-full bg-surface-container-low border border-outline-variant rounded p-gutter-lg flex flex-col justify-between gap-gutter-md">
          <header class="flex flex-wrap items-start justify-between gap-gutter-sm">
            <div class="flex flex-col gap-gutter-xs">
              <div class="flex items-center gap-gutter-sm">
                <h2 class="font-headline text-headline-md text-on-surface">Hourly Delay Rate (Propagation Curve)</h2>
                <span class="px-gutter-sm py-gutter-xs rounded-full bg-obs-container text-on-obs-container font-metric text-label-sm">OBS</span>
              </div>
              <p class="font-body text-body-sm text-on-surface-variant">Delay rate (%) by scheduled departure hour (00:00&ndash;23:00)</p>
            </div>
            <div class="flex items-center gap-gutter-sm px-gutter-sm py-gutter-xs rounded bg-surface-container border border-outline-variant">
              <span class="w-2 h-2 rounded-full bg-tertiary"></span>
              <span class="font-metric text-label-sm text-on-surface tabular-nums">Peak 18:00 &middot; 27.8%</span>
            </div>
          </header>
          <div class="relative w-full bg-surface-container-lowest border border-outline-variant rounded p-gutter-md">
            <div id="hourly-tooltip" class="hidden absolute top-3 right-3 px-gutter-sm py-gutter-xs rounded bg-surface-container-high border border-outline-variant font-metric text-label-sm text-on-surface tabular-nums pointer-events-none z-10"></div>
            <svg id="hourly-chart" viewBox="0 0 600 220" class="w-full h-56 overflow-visible">
              <g class="text-outline-variant" stroke="currentColor" stroke-width="1" stroke-dasharray="3 3">
                <line x1="40" y1="20" x2="584" y2="20"></line><line x1="40" y1="60" x2="584" y2="60"></line>
                <line x1="40" y1="100" x2="584" y2="100"></line><line x1="40" y1="140" x2="584" y2="140"></line>
                <line x1="40" y1="180" x2="584" y2="180"></line>
              </g>
              <g fill="#64748B" font-family="Geist Mono, monospace" font-size="11" text-anchor="end">
                <text x="32" y="24">30%</text><text x="32" y="64">25%</text><text x="32" y="104">20%</text><text x="32" y="144">15%</text><text x="32" y="184">10%</text>
              </g>
              <g fill="#64748B" font-family="Geist Mono, monospace" font-size="11" text-anchor="middle">
                <text x="40" y="204">00:00</text><text x="158" y="204">05:00</text><text x="276" y="204">10:00</text><text x="394" y="204">15:00</text><text x="512" y="204">20:00</text><text x="583" y="204">23:00</text>
              </g>
              <path id="curve-area" fill="#0033A0" fill-opacity="0.06"></path>
              <path id="curve-line" fill="none" stroke="#0033A0" stroke-width="2.25" stroke-linejoin="round" stroke-linecap="round"></path>
              <g id="curve-points"></g>
            </svg>
          </div>
        </article>

        <article class="h-full bg-surface-container-low border border-outline-variant rounded p-gutter-lg flex flex-col justify-between gap-gutter-md">
          <header class="flex flex-wrap items-start justify-between gap-gutter-sm">
            <div class="flex flex-col gap-gutter-xs">
              <div class="flex items-center gap-gutter-sm">
                <h2 class="font-headline text-headline-md text-on-surface">Delay Minutes by Root Cause</h2>
                <span class="px-gutter-sm py-gutter-xs rounded-full bg-obs-container text-on-obs-container font-metric text-label-sm">OBS</span>
              </div>
              <p class="font-body text-body-sm text-on-surface-variant">Share of total delay minutes across BTS cause categories</p>
            </div>
            <div class="px-gutter-sm py-gutter-xs rounded bg-surface-container border border-outline-variant font-metric text-label-sm text-on-surface-variant tabular-nums">Top Driver &middot; {late_ac}%</div>
          </header>
          <div class="bg-surface-container-lowest border border-outline-variant rounded p-gutter-md flex flex-col justify-center gap-gutter-md flex-1">
            <div class="flex flex-col gap-gutter-xs"><div class="flex justify-between"><span class="font-label text-label-md">Late Aircraft Delay</span><span class="font-metric text-metric-md text-tertiary tabular-nums">{late_ac}%</span></div><div class="w-full h-3 rounded-sm bg-surface-container"><div class="h-full bg-tertiary-container rounded-sm" style="width:{late_ac}%"></div></div></div>
            <div class="flex flex-col gap-gutter-xs"><div class="flex justify-between"><span class="font-label text-label-md">Airline Carrier Delay</span><span class="font-metric text-metric-md text-primary tabular-nums">{airline_d}%</span></div><div class="w-full h-3 rounded-sm bg-surface-container"><div class="h-full bg-primary-container rounded-sm" style="width:{airline_d}%"></div></div></div>
            <div class="flex flex-col gap-gutter-xs"><div class="flex justify-between"><span class="font-label text-label-md">Air System Delay</span><span class="font-metric text-metric-md tabular-nums">{air_sys}%</span></div><div class="w-full h-3 rounded-sm bg-surface-container"><div class="h-full bg-primary rounded-sm" style="width:{air_sys}%"></div></div></div>
            <div class="flex flex-col gap-gutter-xs"><div class="flex justify-between"><span class="font-label text-label-md">Weather Delay</span><span class="font-metric text-metric-md text-on-surface-variant tabular-nums">{weather_d}%</span></div><div class="w-full h-3 rounded-sm bg-surface-container"><div class="h-full bg-ml rounded-sm" style="width:{weather_d}%"></div></div></div>
            <div class="flex flex-col gap-gutter-xs"><div class="flex justify-between"><span class="font-label text-label-md">Security Delay</span><span class="font-metric text-metric-md text-on-surface-variant tabular-nums">{security_d}%</span></div><div class="w-full h-3 rounded-sm bg-surface-container"><div class="h-full bg-on-surface-variant rounded-sm" style="width:1%"></div></div></div>
          </div>
        </article>
      </section>

      <section class="grid grid-cols-1 lg:grid-cols-2 items-stretch gap-gutter-md">
        <article class="bg-surface-container-low border border-outline-variant rounded p-gutter-lg flex flex-col gap-gutter-md">
          <header class="flex items-center justify-between">
            <h2 class="font-headline text-headline-md text-on-surface">Top Delayed Airlines (Q1)</h2>
            <span class="px-gutter-sm py-gutter-xs rounded-full bg-obs-container text-on-obs-container font-metric text-label-sm">OBS</span>
          </header>
          <div class="flex flex-col gap-gutter-sm">{airline_bars}</div>
        </article>
        <article class="bg-surface-container-low border border-outline-variant rounded p-gutter-lg flex flex-col gap-gutter-md">
          <header class="flex items-center justify-between">
            <h2 class="font-headline text-headline-md text-on-surface">Top Delayed Origin Airports (&ge;5K Flights)</h2>
            <span class="px-gutter-sm py-gutter-xs rounded-full bg-obs-container text-on-obs-container font-metric text-label-sm">OBS</span>
          </header>
          <table class="w-full text-left text-xs">
            <thead><tr class="border-b border-outline-variant text-on-surface-variant"><th>Airport</th><th>Flights</th><th>Delay Rate</th></tr></thead>
            <tbody>{airport_rows}</tbody>
          </table>
        </article>
      </section>

      <section id="predictor">
        <article class="bg-surface-container-low border border-outline-variant rounded p-gutter-lg grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg">
          <div class="lg:col-span-7 flex flex-col justify-between gap-gutter-md">
            <header class="flex flex-wrap items-center justify-between gap-gutter-sm">
              <div class="flex items-center gap-gutter-sm">
                <h2 class="font-headline text-headline-md text-on-surface">Live Pre-Departure Delay Risk Predictor</h2>
                <span class="px-gutter-sm py-gutter-xs rounded-full bg-ml-container text-on-ml-container font-metric text-label-sm">ML</span>
              </div>
              <div class="flex flex-wrap items-center gap-gutter-xs">
                <button type="button" data-preset="AA,ORD,DFW,18,802,145" class="preset-btn px-gutter-sm py-gutter-xs rounded bg-surface-container border border-primary font-metric text-label-sm text-primary">ORD &rarr; DFW</button>
                <button type="button" data-preset="DL,JFK,LAX,15,2475,365" class="preset-btn px-gutter-sm py-gutter-xs rounded bg-surface-container border border-outline-variant font-metric text-label-sm text-on-surface-variant hover:border-primary">JFK &rarr; LAX</button>
                <button type="button" data-preset="WN,ATL,MIA,6,594,115" class="preset-btn px-gutter-sm py-gutter-xs rounded bg-surface-container border border-outline-variant font-metric text-label-sm text-on-surface-variant hover:border-primary">ATL &rarr; MIA</button>
              </div>
            </header>
            <form class="grid grid-cols-2 sm:grid-cols-3 gap-gutter-md">
              <datalist id="airline-list">
                <option value="AA">American Airlines</option><option value="DL">Delta Air Lines</option><option value="UA">United Airlines</option>
                <option value="WN">Southwest Airlines</option><option value="B6">JetBlue Airways</option><option value="AS">Alaska Airlines</option>
                <option value="NK">Spirit Airlines</option><option value="F9">Frontier Airlines</option><option value="HA">Hawaiian Airlines</option>
                <option value="MQ">American Eagle</option><option value="OO">SkyWest Airlines</option><option value="EV">ExpressJet</option>
                <option value="US">US Airways</option><option value="VX">Virgin America</option>
              </datalist>
              <datalist id="airport-list">
                <option value="ATL">Atlanta</option><option value="ORD">Chicago O'Hare</option><option value="DFW">Dallas/Fort Worth</option>
                <option value="DEN">Denver</option><option value="LAX">Los Angeles</option><option value="SFO">San Francisco</option>
                <option value="JFK">New York JFK</option><option value="LAS">Las Vegas</option><option value="PHX">Phoenix</option>
                <option value="IAH">Houston</option><option value="CLT">Charlotte</option><option value="MIA">Miami</option>
                <option value="MCO">Orlando</option><option value="SEA">Seattle</option><option value="MSP">Minneapolis</option>
                <option value="DTW">Detroit</option><option value="BOS">Boston</option><option value="EWR">Newark</option><option value="LGA">LaGuardia</option>
              </datalist>
              <label class="flex flex-col gap-gutter-xs"><span class="font-label text-label-md text-on-surface-variant">Airline</span><input id="inp-airline" list="airline-list" type="text" value="AA" maxlength="3" class="w-full rounded bg-surface-container-lowest border border-outline-variant px-gutter-md py-gutter-sm font-metric text-metric-md text-on-surface uppercase"></label>
              <label class="flex flex-col gap-gutter-xs"><span class="font-label text-label-md text-on-surface-variant">Origin</span><input id="inp-origin" list="airport-list" type="text" value="ORD" maxlength="3" class="w-full rounded bg-surface-container-lowest border border-outline-variant px-gutter-md py-gutter-sm font-metric text-metric-md text-on-surface uppercase"></label>
              <label class="flex flex-col gap-gutter-xs"><span class="font-label text-label-md text-on-surface-variant">Destination</span><input id="inp-dest" list="airport-list" type="text" value="DFW" maxlength="3" class="w-full rounded bg-surface-container-lowest border border-outline-variant px-gutter-md py-gutter-sm font-metric text-metric-md text-on-surface uppercase"></label>
              <label class="flex flex-col gap-gutter-xs"><span class="font-label text-label-md text-on-surface-variant">Dep Hour (0&ndash;23)</span><input id="inp-hour" type="number" min="0" max="23" value="18" class="w-full rounded bg-surface-container-lowest border border-outline-variant px-gutter-md py-gutter-sm font-metric text-metric-md text-on-surface tabular-nums"></label>
              <label class="flex flex-col gap-gutter-xs"><span class="font-label text-label-md text-on-surface-variant">Distance (mi)</span><input id="inp-dist" type="number" min="50" max="5000" value="802" class="w-full rounded bg-surface-container-lowest border border-outline-variant px-gutter-md py-gutter-sm font-metric text-metric-md text-on-surface tabular-nums"></label>
              <label class="flex flex-col gap-gutter-xs"><span class="font-label text-label-md text-on-surface-variant">Sched Time (min)</span><input id="inp-sched" type="number" min="20" max="800" value="145" class="w-full rounded bg-surface-container-lowest border border-outline-variant px-gutter-md py-gutter-sm font-metric text-metric-md text-on-surface tabular-nums"></label>
            </form>
            <footer class="flex items-center justify-between gap-gutter-md pt-gutter-sm border-t border-outline-variant">
              <span class="font-body text-body-sm text-on-surface-variant">Model A (Schedule-Only Calibrated) &middot; Target: Arrival Delay &ge;15m</span>
              <button id="predict-btn" type="button" class="inline-flex items-center gap-gutter-sm px-gutter-md py-gutter-sm rounded bg-primary-container text-on-primary-container font-label text-label-md hover:bg-primary">
                <span class="material-symbols-outlined text-[18px]">bolt</span><span>Predict Delay Risk</span>
              </button>
            </footer>
          </div>

          <div class="lg:col-span-5 bg-surface-container-lowest border border-outline-variant rounded p-gutter-lg flex flex-col justify-between gap-gutter-md">
            <div class="flex items-center justify-between gap-gutter-sm">
              <div class="flex flex-col gap-gutter-xs">
                <span class="font-metric text-label-sm uppercase text-on-surface-variant">Predicted Departure Risk</span>
                <span id="out-route" class="font-title text-title-md text-on-surface tabular-nums">AA &middot; ORD &rarr; DFW &middot; 18:00</span>
              </div>
              <span id="out-tier" class="px-gutter-sm py-gutter-xs rounded-full bg-tertiary-container text-on-tertiary-container font-metric text-label-sm">Ready</span>
            </div>
            <div class="flex flex-col gap-gutter-sm">
              <div class="flex items-center justify-between">
                <span id="out-prob" class="font-display text-display-lg text-primary tabular-nums">--%</span>
                <span class="font-body text-body-sm text-on-surface-variant">P(Delay &ge; 15 min)</span>
              </div>
              <div class="w-full h-2.5 rounded-full bg-surface-container overflow-hidden">
                <div id="out-bar" class="h-full bg-primary rounded-full transition-all duration-200" style="width:0%"></div>
              </div>
              <div class="flex items-center justify-between font-metric text-label-sm text-on-surface-variant tabular-nums">
                <span>0% On-Time</span><span>21.1% Baseline</span><span>100%</span>
              </div>
            </div>
          </div>
        </article>
      </section>
    </main>
  </div>

  <script>
    (function () {{
      const hourlyRates = {hourly_json};
      const xMin = 40, xMax = 583, yMin = 20, yMax = 180;
      const pctToY = (p) => yMax - ((p - 10) / 20) * (yMax - yMin);
      const hrToX = (h) => xMin + (h / 23) * (xMax - xMin);
      const points = hourlyRates.map((rate, hr) => ({{ hr, rate, x: hrToX(hr), y: pctToY(rate) }}));
      const lineD = points.map((pt, i) => `${{i === 0 ? 'M' : 'L'}} ${{pt.x.toFixed(1)}} ${{pt.y.toFixed(1)}}`).join(' ');
      document.getElementById('curve-line').setAttribute('d', lineD);
      document.getElementById('curve-area').setAttribute('d', `${{lineD}} L ${{xMax}} ${{yMax}} L ${{xMin}} ${{yMax}} Z`);
      const ptsGroup = document.getElementById('curve-points');
      const tooltip = document.getElementById('hourly-tooltip');
      points.forEach((pt) => {{
        const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        c.setAttribute('cx', pt.x.toFixed(1)); c.setAttribute('cy', pt.y.toFixed(1));
        c.setAttribute('r', (pt.hr === 18 || pt.hr === 5) ? '4.5' : '3');
        c.setAttribute('fill', pt.hr === 18 ? '#DC2626' : '#0033A0');
        c.setAttribute('stroke', '#FFFFFF'); c.setAttribute('stroke-width', '1.5');
        c.style.cursor = 'pointer';
        c.addEventListener('mouseenter', () => {{ tooltip.textContent = `${{String(pt.hr).padStart(2,'0')}}:00 · ${{pt.rate.toFixed(1)}}%`; tooltip.classList.remove('hidden'); }});
        c.addEventListener('mouseleave', () => tooltip.classList.add('hidden'));
        ptsGroup.appendChild(c);
      }});

      async function runPredict() {{
        const payload = {{
          AIRLINE: document.getElementById('inp-airline').value.toUpperCase(),
          ORIGIN_AIRPORT: document.getElementById('inp-origin').value.toUpperCase(),
          DESTINATION_AIRPORT: document.getElementById('inp-dest').value.toUpperCase(),
          DEP_HOUR: parseInt(document.getElementById('inp-hour').value || '18', 10),
          DISTANCE: parseFloat(document.getElementById('inp-dist').value || '802'),
          SCHEDULED_TIME: parseFloat(document.getElementById('inp-sched').value || '145')
        }};
        const res = await fetch('/api/predict', {{ method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(payload) }});
        const data = await res.json();
        document.getElementById('out-route').textContent = `${{payload.AIRLINE}} · ${{payload.ORIGIN_AIRPORT}} → ${{payload.DESTINATION_AIRPORT}} · ${{String(payload.DEP_HOUR).padStart(2,'0')}}:00`;
        document.getElementById('out-prob').textContent = `${{data.delay_probability_pct}}%`;
        document.getElementById('out-bar').style.width = `${{data.delay_probability_pct}}%`;
        document.getElementById('out-tier').textContent = data.risk_tier;
      }}
      document.getElementById('predict-btn').addEventListener('click', runPredict);
      document.querySelectorAll('.preset-btn').forEach((btn) => {{
        btn.addEventListener('click', () => {{
          const [al, org, dst, hr, dist, sched] = btn.getAttribute('data-preset').split(',');
          document.getElementById('inp-airline').value = al;
          document.getElementById('inp-origin').value = org;
          document.getElementById('inp-dest').value = dst;
          document.getElementById('inp-hour').value = hr;
          document.getElementById('inp-dist').value = dist;
          document.getElementById('inp-sched').value = sched;
          document.querySelectorAll('.preset-btn').forEach((b) => {{
            b.classList.remove('border-primary', 'text-primary');
            b.classList.add('border-outline-variant', 'text-on-surface-variant');
          }});
          btn.classList.remove('border-outline-variant', 'text-on-surface-variant');
          btn.classList.add('border-primary', 'text-primary');
          runPredict();
        }});
      }});
      runPredict();
    }})();
  </script>
</body></html>"""
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})
