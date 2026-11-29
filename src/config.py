"""Bendri projekto nustatymai (keliai, parametrai, atsitiktinumo sėkla)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
for _d in (DATA_DIR, MODEL_DIR, FIG_DIR, RESULTS_DIR):
    _d.mkdir(exist_ok=True)

SEED = 42

# Duomenų laikotarpis: 2024 m. – mokymas, 2025 m. – testavimas
START = "2024-01-01 00:00"
END = "2025-12-31 23:00"
TRAIN_YEAR = 2024
TEST_YEAR = 2025

# Pastato (biuro, ~4500 m2) parametrai sintetiniams duomenims
BASE_LOAD_KW = 38.0          # nuolatinė apkrova (serveriai, šaldytuvai, avarinis apšvietimas)
OCCUPANCY_LOAD_KW = 95.0     # darbo valandų apkrova (apšvietimas, kompiuteriai, liftai)
HEAT_COEF_KW_PER_C = 4.2     # šildymas (šilumos siurblys) kai T < 15 °C
COOL_COEF_KW_PER_C = 6.0     # vėsinimas kai T > 22 °C
NOISE_REL = 0.04             # santykinis triukšmas

# Ekonominis vertinimas
PRICE_EUR_PER_KWH = 0.21

# Anomalijų tipai (žmogui suprantami pavadinimai)
ANOMALY_TYPES = {
    "spike": "Trumpalaikis šuolis",
    "night_load": "Padidėjusi naktinė apkrova",
    "weekend_hvac": "Darbo režimas savaitgalį",
    "drop": "Staigus kritimas / nutrūkimas",
    "flatline": "Užstrigęs skaitiklis",
    "drift": "Lėtas augimas (įrangos degradacija)",
}
