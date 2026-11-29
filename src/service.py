"""Bendra analizės funkcija, kurią naudoja web sąsaja, API ir srauto stebėsena."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

import config as C
from detectors import filter_events, to_events
from explainer import build_event_report

_cache = {}


def load_models():
    if not _cache:
        _cache["det"] = joblib.load(C.MODEL_DIR / "ai_detector.joblib")
        _cache["clf"] = joblib.load(C.MODEL_DIR / "type_classifier.joblib")
    return _cache["det"], _cache["clf"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Patikrina ir sutvarko įvesties lentelę: timestamp, kwh, temp_c [, is_holiday]."""
    df = df.copy()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
    missing = {"kwh", "temp_c"} - set(df.columns)
    if missing:
        raise ValueError(f"Trūksta stulpelių: {', '.join(sorted(missing))}")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.asfreq("h")                                   # trūkstamos valandos -> NaN
    df["temp_c"] = df["temp_c"].interpolate(limit_direction="both")
    df["kwh"] = df["kwh"].interpolate(limit=3, limit_direction="both")   # iki 3 val. spragos užpildomos
    df = df.dropna(subset=["kwh"])
    if "is_holiday" not in df.columns:
        from generate_data import LT_HOLIDAYS
        df["is_holiday"] = df.index.normalize().isin(LT_HOLIDAYS).astype(int)
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    df["is_workday"] = ((df.index.dayofweek < 5) & (df["is_holiday"] == 0)).astype(int)
    return df[["kwh", "temp_c", "is_holiday", "is_workday"]]


def analyze(df: pd.DataFrame, explain: bool = True):
    """Grąžina (valandinė lentelė su balais, aptiktų įvykių sąrašas)."""
    det, clf = load_models()
    df = prepare(df)
    F = det.features(df)
    score = det.score_from_features(F)
    flags = filter_events((score > det.threshold).astype(int), score, det.threshold)
    F["score"] = score
    out = df.copy()
    out["expected"] = F["expected"].values
    out["score"] = score
    out["flag"] = flags
    events = []
    if explain:
        for a, b in to_events(flags):
            events.append(build_event_report(det, clf, df, F, a, b))
    return out, events


def events_to_json(events):
    res = []
    for e in events:
        d = {}
        for k, v in e.items():
            if isinstance(v, pd.Timestamp):
                v = v.isoformat()
            elif isinstance(v, (float, np.floating)):
                v = round(float(v), 2)
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, np.bool_):
                v = bool(v)
            d[k] = v
        res.append(d)
    return res
