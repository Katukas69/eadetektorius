"""AI informavimo sluoksnis: anomalijos tipo klasifikavimas ir paaiškinimas žmogui.

1) AnomalyTypeClassifier (RandomForest) – pagal aptikto įvykio požymius nustato
   tikėtiną anomalijos tipą (6 klasės) ir pateikia tikimybę.
2) explain_event() – suskaičiuoja perteklinę energiją, kainą, oro įtaką
   tikėtinam vartojimui (lokalus „kas būtų, jeigu“ paaiškinimas) ir sugeneruoja
   lietuvišką pranešimą su rekomendacija.
3) Pasirinktinai – vietinis atviro kodo LLM per Ollama (be jokių uždarų API);
   jei jo nėra, naudojamas šabloninis (offline) tekstų generatorius.

Sistema yra INFORMACINĖ: ji pataria, bet nieko neišjungia ir nevaldo.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import config as C
from features import EXPECTED_FEATURES, add_calendar_weather

EVENT_FEATURES = ["duration_h", "mean_z", "max_abs_z", "mean_rel", "min_rel", "max_rel",
                  "night_share", "offday_share", "flat_share", "slope_per_day", "pos_share"]

RECOMMENDATIONS = {
    "spike": "Patikrinkite, ar tuo metu nebuvo įjungta galinga įranga (kompresorius, šildytuvai, "
             "elektromobilių įkrovimas) ir ar nesuveikė apsaugos. Pasikartojant – elektriko apžiūra.",
    "night_load": "Patikrinkite apšvietimo ir ŠVOK nakties grafikus, ar nepalikta įjungta įranga. "
                  "Rekomenduojama apžiūra ryte, prieš darbo pradžią.",
    "weekend_hvac": "Tikėtina, kad pastato valdymo sistemoje (BMS) nepersijungė savaitgalio / "
                    "šventės režimas. Patikrinkite kalendorių ir ŠVOK tvarkaraštį.",
    "drop": "Vartojimas netikėtai sumažėjo – patikrinkite maitinimą, automatinius jungiklius ir "
            "skaitiklio ryšį. Gali būti, kad dalis įrangos neveikia.",
    "flatline": "Skaitiklis kelias valandas rodo tą pačią reikšmę – tikėtinas duomenų perdavimo ar "
                "skaitiklio gedimas. Duomenys šiam laikotarpiui nepatikimi.",
    "drift": "Vartojimas palaipsniui auga be oro ar užimtumo priežasties – galima įrangos degradacija "
             "(užsiteršę filtrai, šilumos siurblio ar kompresoriaus gedimas). Suplanuokite techninę apžiūrą.",
}


def event_features(F: pd.DataFrame, cal: pd.DataFrame, a: int, b: int) -> dict:
    seg = F.iloc[a:b]
    c = cal.iloc[a:b]
    z = seg["z"].values
    rel = seg["rel_resid"].values
    h = c.index.hour
    slope = 0.0
    if b - a >= 3:
        slope = float(np.polyfit(np.arange(b - a) / 24.0, rel, 1)[0])
    return {
        "duration_h": b - a,
        "mean_z": float(np.mean(z)),
        "max_abs_z": float(np.max(np.abs(z))),
        "mean_rel": float(np.mean(rel)),
        "min_rel": float(np.min(rel)),
        "max_rel": float(np.max(rel)),
        "night_share": float(np.mean((h >= 22) | (h < 6))),
        "offday_share": float(np.mean(c["is_workday"].values == 0)),
        "flat_share": float(np.mean(seg["flat"].values)),
        "slope_per_day": slope,
        "pos_share": float(np.mean(z > 0)),
    }


class AnomalyTypeClassifier:
    def __init__(self, seed=C.SEED):
        self.model = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=2,
                                            class_weight="balanced", random_state=seed)

    def fit(self, X: pd.DataFrame, y):
        self.model.fit(X[EVENT_FEATURES], y)
        return self

    def predict(self, X: pd.DataFrame):
        proba = self.model.predict_proba(X[EVENT_FEATURES])
        cls = self.model.classes_[proba.argmax(1)]
        return cls, proba.max(1)


def weather_effect(detector, df_window: pd.DataFrame) -> float:
    """Lokalus paaiškinimas: kiek kWh tikėtiname vartojime lemia oras.
    Palyginama modelio prognozė su faktine temperatūra ir su neutralia (+15 °C)."""
    neutral = df_window.copy()
    neutral["temp_c"] = 15.0
    return float(detector.expected(df_window).sum() - detector.expected(neutral).sum())


MEASUREMENT_FAULTS = {"flatline"}      # duomenų (ne vartojimo) gedimai – kaina neskaičiuojama


def _lt(x: float, d: int = 0) -> str:
    """Skaičius lietuvišku formatu (kablelis dešimtainėms)."""
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def explain_event(ev: dict) -> str:
    """Šabloninis (offline) lietuviškas paaiškinimas."""
    name = C.ANOMALY_TYPES.get(ev["type"], ev["type"])
    if ev["type"] in MEASUREMENT_FAULTS:
        return (f"{ev['start']:%Y-%m-%d %H:%M} – {ev['end']:%Y-%m-%d %H:%M} ({ev['duration_h']} val.) "
                f"aptikta anomalija „{name}“ (tikimybė {ev['type_proba']:.0%}). Skaitiklis kartoja tą pačią "
                f"reikšmę, todėl šio laikotarpio vartojimo duomenys nepatikimi ir perteklinė energija "
                f"nevertinama. Rekomendacija: " + RECOMMENDATIONS[ev["type"]] +
                " Sprendimą priima pastato administratorius.")
    sign = "daugiau" if ev["excess_kwh"] >= 0 else "mažiau"
    txt = (f"{ev['start']:%Y-%m-%d %H:%M} – {ev['end']:%Y-%m-%d %H:%M} ({ev['duration_h']} val.) "
           f"aptikta anomalija „{name}“ (tikimybė {ev['type_proba']:.0%}, rimtumas: {ev['severity']}). "
           f"Suvartota {_lt(ev['actual_kwh'])} kWh, tikėtasi {_lt(ev['expected_kwh'])} kWh – "
           f"{_lt(abs(ev['excess_kwh']))} kWh ({abs(ev['excess_pct']):.0f} %) {sign}")
    if ev["cost_eur"] > 0:
        txt += f", papildoma kaina ≈ {_lt(ev['cost_eur'], 2)} €."
    else:
        txt += "."
    if abs(ev.get("weather_kwh", 0)) > 1:
        txt += (f" Oro sąlygos (vid. {_lt(ev['mean_temp'], 1)} °C) jau įskaičiuotos į lūkestį: "
                f"jos lemia {'+' if ev['weather_kwh'] > 0 else '−'}{_lt(abs(ev['weather_kwh']))} kWh, "
                f"todėl nukrypimas jomis nepaaiškinamas.")
    if ev["offday"]:
        txt += " Laikotarpis patenka į nedarbo laiką."
    txt += " Rekomendacija: " + RECOMMENDATIONS.get(ev["type"], "Patikrinkite įrangą.")
    txt += " Sprendimą priima pastato administratorius."
    return txt


def llm_rewrite(text: str, model: str | None = None, timeout: float = 20.0) -> str:
    """Pasirinktinai perrašo pranešimą vietiniu LLM (Ollama, pvz. llama3.2 / gemma2).
    Įjungiama nustačius aplinkos kintamąjį OLLAMA_URL (pvz., http://localhost:11434).
    Bet kokios klaidos atveju grąžinamas originalus šabloninis tekstas."""
    url = os.environ.get("OLLAMA_URL")
    if not url:
        return text
    try:
        import requests
        prompt = ("Tu esi pastato energetikos asistentas. Perrašyk šį pranešimą lietuviškai, "
                  "aiškiai ir trumpai (iki 4 sakinių), neišgalvok naujų faktų ir skaičių:\n\n" + text)
        r = requests.post(f"{url.rstrip('/')}/api/generate",
                          json={"model": model or os.environ.get("OLLAMA_MODEL", "llama3.2"),
                                "prompt": prompt, "stream": False}, timeout=timeout)
        r.raise_for_status()
        out = r.json().get("response", "").strip()
        return out or text
    except Exception:
        return text


def build_event_report(detector, clf, df: pd.DataFrame, F: pd.DataFrame, a: int, b: int) -> dict:
    cal = add_calendar_weather(df)
    feats = event_features(F, cal, a, b)
    cls, p = clf.predict(pd.DataFrame([feats]))
    seg = df.iloc[a:b]
    actual = float(seg["kwh"].sum())
    expected = float(F["expected"].iloc[a:b].sum())
    excess = actual - expected
    zmax = feats["max_abs_z"]
    severity = "aukštas" if (zmax > 10 or abs(excess) > 300) else ("vidutinis" if zmax > 5 else "žemas")
    ev = {
        "start": seg.index[0], "end": seg.index[-1], "duration_h": b - a,
        "type": str(cls[0]), "type_name": C.ANOMALY_TYPES.get(str(cls[0]), str(cls[0])),
        "type_proba": float(p[0]), "actual_kwh": actual, "expected_kwh": expected,
        "excess_kwh": excess, "excess_pct": 100 * excess / max(expected, 1e-6),
        "cost_eur": 0.0 if str(cls[0]) in MEASUREMENT_FAULTS else max(excess, 0) * C.PRICE_EUR_PER_KWH,
        "severity": "duomenų gedimas" if str(cls[0]) in MEASUREMENT_FAULTS else severity,
        "mean_temp": float(seg["temp_c"].mean()),
        "weather_kwh": weather_effect(detector, seg),
        "offday": bool(cal["is_workday"].iloc[a:b].mean() < 0.5 or feats["night_share"] > 0.5),
        "max_score": float(F["score"].iloc[a:b].max()) if "score" in F else None,
    }
    ev["message"] = llm_rewrite(explain_event(ev))
    return ev
