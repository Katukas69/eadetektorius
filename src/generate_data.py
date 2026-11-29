"""Sintetinių pastato elektros vartojimo duomenų generatorius.

Sukuria valandinę 2024–2025 m. biuro pastato elektros vartojimo eilutę (kWh/val.)
su lauko temperatūra, darbo dienų / švenčių kalendoriumi ir *pažymėtomis*
anomalijomis (6 tipai). Žymės naudojamos tik slenksčiams parinkti ir
vertinimui – detektorius mokomas be jų (neprižiūrimas mokymas).

Paleidimas:  python src/generate_data.py
Rezultatas:  data/consumption.csv, data/anomaly_events.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C

# Lietuvos valstybinės šventės (nedarbo dienos) 2024–2025
LT_HOLIDAYS = pd.to_datetime([
    "2024-01-01", "2024-02-16", "2024-03-11", "2024-03-31", "2024-04-01",
    "2024-05-01", "2024-06-24", "2024-07-06", "2024-08-15", "2024-11-01",
    "2024-11-02", "2024-12-24", "2024-12-25", "2024-12-26",
    "2025-01-01", "2025-02-16", "2025-03-11", "2025-04-20", "2025-04-21",
    "2025-05-01", "2025-06-24", "2025-07-06", "2025-08-15", "2025-11-01",
    "2025-11-02", "2025-12-24", "2025-12-25", "2025-12-26",
])


def make_calendar(start=C.START, end=C.END) -> pd.DataFrame:
    idx = pd.date_range(start, end, freq="h")
    df = pd.DataFrame(index=idx)
    df.index.name = "timestamp"
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["is_holiday"] = idx.normalize().isin(LT_HOLIDAYS).astype(int)
    df["is_workday"] = ((df["dow"] < 5) & (df["is_holiday"] == 0)).astype(int)
    return df


def make_temperature(idx: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Vilniaus klimatą primenanti temperatūra: metinis + paros ciklas + AR(1) triukšmas."""
    doy = idx.dayofyear.values
    hour = idx.hour.values
    seasonal = 7.0 - 12.0 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    daily = 3.5 * np.sin(2 * np.pi * (hour - 9) / 24)
    noise = np.zeros(len(idx))
    eps = rng.normal(0, 0.55, len(idx))
    for i in range(1, len(idx)):           # sinoptiniai svyravimai (kelios dienos)
        noise[i] = 0.985 * noise[i - 1] + eps[i]
    return np.round(seasonal + daily + noise, 1)


def occupancy_profile(hour: np.ndarray, is_workday: np.ndarray, dow: np.ndarray) -> np.ndarray:
    """0..1 užimtumo profilis: darbo dienomis 7–19 val. su rampa, šeštadienį – nedaug."""
    h = hour.astype(float)
    work = np.clip((h - 6.5) / 1.5, 0, 1) * np.clip((19.5 - h) / 1.5, 0, 1)
    lunch_dip = 1 - 0.12 * np.exp(-((h - 12.5) ** 2) / 0.8)
    prof = work * lunch_dip * is_workday
    saturday = (dow == 5) & (is_workday == 0)
    prof = np.where(saturday, 0.12 * np.clip((h - 9) / 1, 0, 1) * np.clip((15 - h) / 1, 0, 1), prof)
    return prof


def expected_load(df: pd.DataFrame) -> np.ndarray:
    occ = occupancy_profile(df["hour"].values, df["is_workday"].values, df["dow"].values)
    T = df["temp_c"].values
    hvac_on = np.where(occ > 0.05, 1.0, 0.45)       # naktį ŠVOK veikia sumažintu režimu
    heating = C.HEAT_COEF_KW_PER_C * np.clip(15 - T, 0, None) * hvac_on
    cooling = C.COOL_COEF_KW_PER_C * np.clip(T - 22, 0, None) * np.where(occ > 0.05, 1.0, 0.15)
    return C.BASE_LOAD_KW + C.OCCUPANCY_LOAD_KW * occ + heating + cooling


def inject_anomalies(df: pd.DataFrame, rng: np.random.Generator):
    """Įterpia 6 tipų anomalijas; grąžina pakeistą vartojimą, žymes ir įvykių sąrašą."""
    y = df["kwh"].values.copy()
    label = np.zeros(len(df), dtype=int)
    atype = np.array([""] * len(df), dtype=object)
    events = []
    n = len(df)
    hours = df["hour"].values
    dows = df["dow"].values
    workday = df["is_workday"].values

    def free(a, b):
        return label[max(a - 24, 0):min(b + 24, n)].sum() == 0

    def add(a, b, t):
        label[a:b] = 1
        atype[a:b] = t
        events.append({"start": df.index[a], "end": df.index[b - 1], "type": t, "hours": b - a})

    for year in (C.TRAIN_YEAR, C.TEST_YEAR):
        ys = np.where(df.index.year == year)[0]
        lo, hi = ys[0] + 24 * 7, ys[-1] - 24 * 7

        # 1) Lėtas augimas (pvz., užsiteršę filtrai, gendantis kompresorius): 10–14 d. rampa iki +22–30 %
        for _ in range(2):
            for _try in range(200):
                L = int(rng.integers(10, 15)) * 24
                a = int(rng.integers(lo, hi - L))
                if free(a, a + L):
                    ramp = np.linspace(0.04, rng.uniform(0.22, 0.30), L)
                    y[a:a + L] *= 1 + ramp
                    add(a, a + L, "drift")
                    break

        # 2) Darbo režimas savaitgalį (ŠVOK grafikas neperjungtas): visa para
        for _ in range(6):
            for _try in range(200):
                a = int(rng.integers(lo, hi))
                a = a - hours[a]                       # paros pradžia
                if dows[a] in (5, 6) and free(a, a + 24):
                    occ = occupancy_profile(hours[a:a + 24], np.ones(24), np.zeros(24))
                    y[a:a + 24] += C.OCCUPANCY_LOAD_KW * rng.uniform(0.55, 0.85) * occ + 12
                    add(a, a + 24, "weekend_hvac")
                    break

        # 3) Padidėjusi naktinė apkrova (paliktas apšvietimas / įranga): 22–06 val.
        for _ in range(12):
            for _try in range(200):
                a = int(rng.integers(lo, hi))
                a = a - hours[a] + 22
                if a + 8 < n and free(a, a + 8):
                    y[a:a + 8] += rng.uniform(28, 55)
                    add(a, a + 8, "night_load")
                    break

        # 4) Trumpalaikis šuolis (įrangos gedimas, trumpas jungimas): 1–3 val.
        for _ in range(24):
            for _try in range(200):
                L = int(rng.integers(1, 4))
                a = int(rng.integers(lo, hi))
                if free(a, a + L):
                    y[a:a + L] *= rng.uniform(1.6, 2.4)
                    add(a, a + L, "spike")
                    break

        # 5) Staigus kritimas (dalinis nutrūkimas / ryšio praradimas): 2–6 val.
        for _ in range(7):
            for _try in range(200):
                L = int(rng.integers(2, 7))
                a = int(rng.integers(lo, hi))
                if free(a, a + L):
                    y[a:a + L] *= rng.uniform(0.0, 0.3)
                    add(a, a + L, "drop")
                    break

        # 6) Užstrigęs skaitiklis: kartojama ta pati reikšmė 8–30 val.
        for _ in range(5):
            for _try in range(200):
                L = int(rng.integers(8, 31))
                a = int(rng.integers(lo, hi))
                if free(a, a + L):
                    y[a:a + L] = y[a - 1]
                    add(a, a + L, "flatline")
                    break

    ev = pd.DataFrame(events).sort_values("start").reset_index(drop=True)
    return y, label, atype, ev


def generate(seed: int = C.SEED):
    rng = np.random.default_rng(seed)
    df = make_calendar()
    df["temp_c"] = make_temperature(df.index, rng)
    clean = expected_load(df)
    df["kwh"] = clean * (1 + rng.normal(0, C.NOISE_REL, len(df)))
    y, label, atype, events = inject_anomalies(df, rng)
    df["kwh"] = np.round(np.clip(y, 0, None), 2)
    df["is_anomaly"] = label
    df["anomaly_type"] = atype
    return df, events


if __name__ == "__main__":
    df, ev = generate()
    df.to_csv(C.DATA_DIR / "consumption.csv")
    ev.to_csv(C.DATA_DIR / "anomaly_events.csv", index=False)
    # Demonstracinis failas įkėlimui į skydelį (be žymių, kaip iš tikro skaitiklio)
    demo = df.loc["2025-03-01":"2025-03-31", ["kwh", "temp_c"]].reset_index()
    demo.to_csv(C.DATA_DIR / "demo_upload.csv", index=False)
    print(f"Įrašų: {len(df)}, anomalinių valandų: {df.is_anomaly.sum()} "
          f"({df.is_anomaly.mean():.1%}), įvykių: {len(ev)}")
    print(ev.groupby([ev.start.dt.year, "type"]).size().unstack(0))
