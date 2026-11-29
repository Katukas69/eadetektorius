# Elektros energijos vartojimo anomalijų detektorius

AI sistema, kuri stebi pastato valandinį elektros vartojimą, prognozuoja **tikėtiną** vartojimą
pagal kalendorių ir orą, aptinka nukrypimus (anomalijas), nustato jų tipą ir pateikia
žmogui suprantamą paaiškinimą lietuvių kalba: kiek kWh ir eurų prarasta, kodėl tai neįprasta ir ką patikrinti.

Sistema yra **informacinė**: ji praneša ir rekomenduoja, bet jokios įrangos nevaldo ir neišjungia.

## Rezultatai (testas – 2025 m., 8 760 valandų)

| Metodas | Precision | Recall | F1 | ROC AUC | Įvykių atkūrimas | Klaid. aliarmai / sav. |
|---|---|---|---|---|---|---|
| Bazinis: savaitės profilio z-balas | 0,586 | 0,283 | 0,382 | 0,754 | 80 % | 0,71 |
| **Patobulintas: GBM + daugiamasteliai balai** | **0,976** | **0,724** | **0,831** | **0,941** | **100 %** | **0,08** |

Anomalijos tipo klasifikatorius (RandomForest): 98 % tikslumas su 2025 m. įvykiais.
Vieno įrašo vertinimo trukmė realiu laiku: ~12 ms (95 % < 17 ms).

## Greita pradžia

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash run_all.sh            # duomenys -> mokymas/eksperimentai -> grafikai -> testai (~1 min.)
python app.py              # skydelis: http://127.0.0.1:5000
```

Arba per Docker:

```bash
docker build -t ea-detektorius . && docker run -p 5000:5000 ea-detektorius
```

Pavieniai žingsniai:

| Komanda | Ką daro |
|---|---|
| `python src/generate_data.py` | Sukuria sintetinius 2024–2025 m. duomenis su 112 pažymėtų anomalijų |
| `python src/train_evaluate.py` | Moko modelius, atlieka eksperimentus ir abliaciją, išsaugo `results/`, `models/` |
| `python src/make_figures.py` | Sugeneruoja ataskaitos grafikus į `figures/` |
| `python src/stream_monitor.py --start 2025-02-20 --hours 336` | Realaus laiko srauto simuliacija |
| `python -m pytest -q tests` | Testai |

## Savo duomenų analizė

Skydelyje įkelkite CSV su stulpeliais `timestamp, kwh, temp_c` (nebūtinas `is_holiday`).
Pavyzdys: `data/demo_upload.csv`. Arba per API:

```bash
curl -X POST http://127.0.0.1:5000/api/detect -H "Content-Type: application/json" \
     -d '{"readings": [{"timestamp": "2025-03-01 00:00", "kwh": 78.2, "temp_c": -1.5}, ...]}'
```

Atsakymas – paskutinės valandos balas, tikėtina reikšmė ir aptiktų įvykių sąrašas su paaiškinimais.
Rekomenduojama siųsti bent 96 val. istoriją (ilgųjų langų požymiams).

> Pastaba: modelis apmokytas konkretaus (sintetinio) pastato duomenimis. Kitam pastatui reikia
> pakeisti `data/consumption.csv` to pastato istorija (≥ 1 metai) ir paleisti `train_evaluate.py` iš naujo.

## Vietinis LLM (nebūtinas)

Paaiškinimai pagal nutylėjimą generuojami šabloniškai (offline, be interneto). Jei turite
[Ollama](https://ollama.com) su atviro kodo modeliu, tekstus galima perrašyti sklandžiau:

```bash
ollama pull llama3.2
export OLLAMA_URL=http://localhost:11434   # OLLAMA_MODEL=llama3.2 (numatytas)
python app.py
```

Uždarų komercinių API sistema nenaudoja; LLM klaidos atveju grąžinamas šabloninis tekstas.

## Struktūra

```
app.py                 Flask skydelis ir JSON API
templates/index.html   Skydelio šablonas
src/config.py          Parametrai, keliai, anomalijų tipai
src/generate_data.py   Sintetinių duomenų generatorius (pastato fizikinis modelis + anomalijos)
src/features.py        Požymių inžinerija
src/detectors.py       Bazinis ir AI detektoriai, įvykių sujungimas / filtras
src/explainer.py       Tipo klasifikatorius, paaiškinimai, (nebūtinas) vietinis LLM
src/service.py         Bendra analizės funkcija (UI, API, srautas)
src/train_evaluate.py  Mokymas, eksperimentai, abliacija, metrikos
src/make_figures.py    Grafikai
src/stream_monitor.py  Realaus laiko simuliacija
tests/                 pytest testai
data/ models/ results/ figures/   sugeneruojami failai
```

## Ribotumai

Duomenys yra sintetiniai (realių pastato duomenų nebuvo galima gauti); lėto augimo (degradacijos)
pradžia aptinkama vėluojant ~4,5 paros; modelis jautrus pastato naudojimo pokyčiams (reikalingas
periodinis permokymas). Plačiau – ataskaitos VIII skyriuje.
