"""Požymių inžinerija.

Svarbu: lūkesčių (tikėtino vartojimo) modelis naudoja TIK egzogeninius
požymius (kalendorius, oras), o ne ankstesnį vartojimą. Taip anomalija
negali „persiduoti“ į prognozę ir modelis nemoko pats savęs klaidų.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EXPECTED_FEATURES = [
    "hour", "dow", "is_workday", "is_holiday", "hour_sin", "hour_cos",
    "temp_c", "temp_24h", "heat_deg", "cool_deg", "is_saturday",
]


def add_calendar_weather(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = out.index
    out["hour"] = idx.hour
    out["dow"] = idx.dayofweek
    if "is_holiday" not in out:
        out["is_holiday"] = 0
    if "is_workday" not in out:
        out["is_workday"] = ((out["dow"] < 5) & (out["is_holiday"] == 0)).astype(int)
    out["is_saturday"] = ((out["dow"] == 5) & (out["is_holiday"] == 0)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["temp_24h"] = out["temp_c"].rolling(24, min_periods=1).mean()   # pastato šiluminė inercija
    out["heat_deg"] = np.clip(15 - out["temp_c"], 0, None)
    out["cool_deg"] = np.clip(out["temp_c"] - 22, 0, None)
    return out


def residual_features(y: np.ndarray, y_hat: np.ndarray, scale, index, clip: float = 6.0) -> pd.DataFrame:
    """Daugiamasteliai liekanų požymiai. Visi langai – *atgaliniai* (tinka realiam laikui).
    `scale` – skaičius arba masyvas (atskira sklaida kiekvienai valandai / dienos tipui).
    Languose naudojamas apkirptas z (±clip), kad vienas didelis šuolis neiškreiptų paros vidurkio."""
    rel = (y - y_hat) / np.maximum(y_hat, 10.0)
    z = rel / scale
    s = pd.Series(np.clip(z, -clip, clip), index=index)
    f = pd.DataFrame(index=index)
    f["z"] = z
    f["z_6h"] = s.rolling(6, min_periods=1).mean() * np.sqrt(6) / 2.0
    f["z_24h"] = s.rolling(24, min_periods=1).mean() * np.sqrt(24) / 3.0
    f["z_72h"] = s.rolling(72, min_periods=1).mean() * np.sqrt(72) / 4.5
    ys = pd.Series(y, index=index)
    flat = ys.diff().abs().rolling(4, min_periods=4).max()
    f["flat"] = (flat < 1e-6).astype(float).fillna(0.0).values
    f["rel_resid"] = rel
    return f
