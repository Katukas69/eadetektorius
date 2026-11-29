#!/usr/bin/env bash
# Visa grandinė nuo nulio: duomenys -> mokymas ir eksperimentai -> grafikai -> testai
set -e
cd "$(dirname "$0")"
python src/generate_data.py
python src/train_evaluate.py
python src/make_figures.py
python -m pytest -q tests
echo "Paleiskite sąsają: python app.py  ->  http://127.0.0.1:5000"
