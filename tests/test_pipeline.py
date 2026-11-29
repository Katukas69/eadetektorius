"""Pagrindiniai testai: python -m pytest -q tests"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402
from detectors import BaselineDetector, filter_events, to_events  # noqa: E402
from generate_data import generate  # noqa: E402

MODELS_READY = (C.MODEL_DIR / "ai_detector.joblib").exists()


def test_generator_is_reproducible():
    a, ea = generate(seed=1)
    b, eb = generate(seed=1)
    assert np.allclose(a["kwh"].values, b["kwh"].values)
    assert len(ea) == len(eb) and set(ea["type"]) == set(C.ANOMALY_TYPES)
    assert (a["kwh"] >= 0).all()


def test_to_events_and_filter():
    flags = np.array([0, 1, 1, 0, 0, 0, 0, 1, 0, 0])
    assert to_events(flags, gap=0) == [(1, 3), (7, 8)]
    score = np.array([0, 2, 2, 0, 0, 0, 0, 1.2, 0, 0])
    out = filter_events(flags, score, threshold=1.0)     # vienos valandos silpnas įvykis išmetamas
    assert out.tolist() == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]


def test_baseline_runs():
    df, _ = generate(seed=2)
    s = BaselineDetector().score(df.iloc[:2000])
    assert s.shape == (2000,) and np.isfinite(s).all()


@pytest.mark.skipif(not MODELS_READY, reason="pirmiausia paleiskite src/train_evaluate.py")
def test_ai_detector_finds_injected_spike_and_meets_targets():
    from service import analyze
    df = pd.read_csv(C.DATA_DIR / "consumption.csv", parse_dates=["timestamp"])
    sub = df[(df.timestamp >= "2025-06-01") & (df.timestamp < "2025-06-15")][["timestamp", "kwh", "temp_c"]].copy()
    sub = sub.reset_index(drop=True)
    i = 24 * 9 + 11                       # darbo dienos 11 val.
    sub.loc[i, "kwh"] *= 3.0              # dirbtinis šuolis
    hourly, events = analyze(sub)
    assert hourly["flag"].iloc[i] == 1
    assert any(e["start"] <= hourly.index[i] <= e["end"] for e in events)
    assert all(isinstance(e["message"], str) and "Rekomendacija" in e["message"] for e in events)
    R = json.load(open(C.RESULTS_DIR / "metrics.json", encoding="utf-8"))
    assert R["proposed"]["f1"] >= 0.70
    assert R["proposed"]["f1"] > R["baseline"]["f1"]
    assert R["latency_ms"]["p95"] < 200


@pytest.mark.skipif(not MODELS_READY, reason="pirmiausia paleiskite src/train_evaluate.py")
def test_api():
    sys.path.insert(0, str(ROOT))
    from app import app
    df = pd.read_csv(C.DATA_DIR / "Test file_1.csv").head(120)
    client = app.test_client()
    r = client.post("/api/detect", json={"readings": df.to_dict("records")})
    assert r.status_code == 200
    body = r.get_json()
    assert "last_hour" in body and "events" in body
    assert client.post("/api/detect", json={"readings": []}).status_code == 400
    assert client.get("/?start=2025-03-01&days=7").status_code == 200


# ---------------------------------------------------------------------------
# Your own CSV file test.
# The file is chosen in the notebook, NOT here:
#     os.environ["TEST_CSV"] = r"C:\path\to\file.csv"   (or just "file.csv" if it is in data/)
#     !python -m pytest -q tests -s
# CSV columns: timestamp, kwh, temp_c. If TEST_CSV is not set, the test is skipped.
# ---------------------------------------------------------------------------
ANOMALY_NAMES_EN = {
    "spike": "Trumpalaikis suolis",
    "night_load": "Padidejusi naktine apkrova",
    "weekend_hvac": "Darbo rezimas savaitgali",
    "drop": "Staigus kritimas",
    "flatline": "Uzstriges skaitiklis",
    "drift": "Letas augimas (prietaisu nusidevejimas)",
}


def _test_csv_path():
    value = os.environ.get("TEST_CSV", "").strip().strip('"')
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else C.DATA_DIR / p      # a bare file name is looked up in data/


def test_my_csv():
    my_csv = _test_csv_path()
    if my_csv is None:
        pytest.skip('TEST_CSV is not set (set it in the notebook: os.environ["TEST_CSV"] = ...)')
    assert my_csv.exists(), f"File not found: {my_csv}"
    if not MODELS_READY:
        pytest.skip("run src/train_evaluate.py first")
    from service import analyze
    try:                                  # Windows console (cp1252) cannot print some characters
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    df = pd.read_csv(my_csv)
    assert {"timestamp", "kwh", "temp_c"} <= set(df.columns), "CSV must have columns: timestamp, kwh, temp_c"
    hourly, events = analyze(df)
    assert len(hourly) >= 24, "at least 24 hourly rows are needed"
    assert np.isfinite(hourly["expected"]).all() and np.isfinite(hourly["score"]).all()
    print(f"\n{my_csv.name}: {len(hourly)} hours, anomalies found: {len(events)}")
    for e in events:
        name = ANOMALY_NAMES_EN.get(e["type"], e["type"])
        print(f"  {e['start']:%Y-%m-%d %H:%M}  {e['duration_h']:3d} h  {name:38s} "
              f"actual {e['actual_kwh']:7.0f} kWh, expected {e['expected_kwh']:7.0f} kWh")

    # GitHub Actions: results table on the run's main Summary page
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        lines = [f"## Anomaly test: `{my_csv.name}`", "",
                 f"**{len(hourly)} hours** checked, **{len(events)} anomalies** found.", ""]
        if events:
            lines += ["| Start | Hours | Type | Actual kWh | Expected kWh |",
                      "|---|---:|---|---:|---:|"]
            for e in events:
                name = ANOMALY_NAMES_EN.get(e["type"], e["type"])
                lines.append(f"| {e['start']:%Y-%m-%d %H:%M} | {e['duration_h']} | {name} | "
                             f"{e['actual_kwh']:.0f} | {e['expected_kwh']:.0f} |")
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
