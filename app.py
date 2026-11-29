"""Elektros energijos vartojimo anomalijų detektorius – web sąsaja (Flask).

Paleidimas:   python app.py      ->  http://127.0.0.1:5000
Maršrutai:
  /                 skydelis (laikotarpio pasirinkimas, KPI, grafikas, AI pranešimai)
  /upload  (POST)   savo CSV analizė (stulpeliai: timestamp, kwh, temp_c [, is_holiday])
  /chart.png        grafikas
  /api/detect (POST) JSON API: {"readings": [{"timestamp":..., "kwh":..., "temp_c":...}, ...]}
  /api/health       būsena
"""
from __future__ import annotations

import io
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

import config as C
from service import analyze, events_to_json, load_models

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
_sessions: dict[str, pd.DataFrame] = {}      # įkelti vartotojo duomenys (tik atmintyje, ne diske)


def demo_data() -> pd.DataFrame:
    df = pd.read_csv(C.DATA_DIR / "consumption.csv", parse_dates=["timestamp"])
    df = df[df["timestamp"].dt.year == C.TEST_YEAR]
    return df[["timestamp", "kwh", "temp_c", "is_holiday"]]   # žymių (is_anomaly) sąsaja nemato


def get_source(sid: str | None) -> pd.DataFrame:
    return _sessions.get(sid) if sid in _sessions else demo_data()


def window(sid, start, days):
    src = get_source(sid)
    ts = pd.to_datetime(src["timestamp"])
    start = pd.Timestamp(start) if start else ts.min()
    lo = start - pd.Timedelta(hours=72)                   # 72 val. istorija langams
    hi = start + pd.Timedelta(days=days)
    sub = src[(ts >= lo) & (ts < hi)]
    hourly, events = analyze(sub)
    hourly = hourly[hourly.index >= start]
    events = [e for e in events if e["end"] >= start]
    return hourly, events, start


@app.route("/")
def index():
    sid = request.args.get("sid")
    src = get_source(sid)
    ts = pd.to_datetime(src["timestamp"])
    start = request.args.get("start") or "2025-04-14"
    if pd.Timestamp(start) < ts.min() or pd.Timestamp(start) > ts.max():
        start = ts.min().strftime("%Y-%m-%d")
    days = max(1, min(int(request.args.get("days", 14)), 92))
    hourly, events, start_ts = window(sid, start, days)
    kpi = {
        "kwh": hourly["kwh"].sum(), "expected": hourly["expected"].sum(),
        "n_events": len(events), "cost": sum(e["cost_eur"] for e in events),
        "high": sum(1 for e in events if e["severity"] == "aukštas"),
    }
    return render_template("index.html", events=events, kpi=kpi, start=start_ts.strftime("%Y-%m-%d"),
                           days=days, sid=sid or "", is_demo=sid not in _sessions,
                           min_date=ts.min().strftime("%Y-%m-%d"), max_date=ts.max().strftime("%Y-%m-%d"),
                           types=C.ANOMALY_TYPES)


@app.route("/chart.png")
def chart():
    sid = request.args.get("sid")
    hourly, events, _ = window(sid, request.args.get("start"), int(request.args.get("days", 14)))
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=110)
    for e in events:
        ax.axvspan(e["start"], e["end"] + pd.Timedelta(hours=1), color="#d03b3b", alpha=0.10, lw=0)
    ax.plot(hourly.index, hourly["expected"], color="#eb6834", lw=1.2, label="Tikėtinas (AI modelis)")
    ax.plot(hourly.index, hourly["kwh"], color="#2a78d6", lw=1.3, label="Faktinis vartojimas")
    f = hourly[hourly.flag == 1]
    ax.scatter(f.index, f["kwh"], s=12, color="#d03b3b", zorder=3, label="Anomalija")
    ax.set_ylabel("kWh / val.")
    ax.grid(color="#e1e0d9", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.legend(ncol=3, frameon=False, loc="upper left")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return "Nepasirinktas failas", 400
    try:
        df = pd.read_csv(f)
        if not {"timestamp", "kwh", "temp_c"} <= set(df.columns):
            return "CSV turi turėti stulpelius: timestamp, kwh, temp_c", 400
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    except Exception as exc:
        return f"Nepavyko perskaityti CSV: {exc}", 400
    sid = uuid.uuid4().hex[:10]
    _sessions[sid] = df
    start = df["timestamp"].min().strftime("%Y-%m-%d")
    days = min(92, max(1, (df["timestamp"].max() - df["timestamp"].min()).days + 1))
    return app.redirect(f"/?sid={sid}&start={start}&days={days}")


@app.route("/api/detect", methods=["POST"])
def api_detect():
    payload = request.get_json(force=True, silent=True) or {}
    rows = payload.get("readings", [])
    if len(rows) < 24:
        return jsonify({"error": "Reikia bent 24 valandinių įrašų (rekomenduojama >= 96)."}), 400
    try:
        hourly, events = analyze(pd.DataFrame(rows))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    last = hourly.iloc[-1]
    return jsonify({
        "last_hour": {"timestamp": hourly.index[-1].isoformat(), "kwh": float(last.kwh),
                      "expected": round(float(last.expected), 2), "score": round(float(last.score), 3),
                      "is_anomaly": bool(last.flag)},
        "threshold": round(load_models()[0].threshold, 3),
        "events": events_to_json(events),
    })


@app.route("/api/health")
def health():
    det, _ = load_models()
    return jsonify({"status": "ok", "model": det.name, "threshold": det.threshold})


if __name__ == "__main__":
    load_models()
    app.run(host="0.0.0.0", port=5000, debug=False)
