"""Realaus laiko stebėsenos simuliacija.

Imituoja skaitiklį, kuris kas valandą siunčia naują įrašą: detektorius vertina tik
naujausią valandą (96 val. buferis), matuoja vėlinimą ir paskelbia įspėjimą, kai
anomalija patvirtinama (2 val. iš eilės arba vienas labai aukštas balas – ta pati
logika kaip ir paketinėje analizėje).

Paleidimas: python src/stream_monitor.py --start 2025-04-18 --hours 240
"""
from __future__ import annotations

import argparse
from collections import deque

import numpy as np
import pandas as pd

import config as C
from service import load_models, prepare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-02-20")
    ap.add_argument("--hours", type=int, default=24 * 14)
    args = ap.parse_args()

    det, _ = load_models()
    raw = pd.read_csv(C.DATA_DIR / "consumption.csv", parse_dates=["timestamp"])
    df = prepare(raw[["timestamp", "kwh", "temp_c", "is_holiday"]])
    start = pd.Timestamp(args.start)
    pos = df.index.get_loc(start)
    buf = deque(maxlen=96)
    for i in range(pos - 96, pos):
        buf.append(i)

    lat, run, alerts = [], 0, 0
    for i in range(pos, pos + args.hours):
        buf.append(i)
        win = df.iloc[list(buf)]
        score, expected, ms = det.score_latest(win)
        lat.append(ms)
        row = df.iloc[i]
        run = run + 1 if score > det.threshold else 0
        if (run == 2) or (run == 1 and score >= 2 * det.threshold):
            alerts += 1
            print(f"⚠  {df.index[i]:%Y-%m-%d %H:%M}  faktas {row.kwh:6.1f} kWh, tikėtasi {expected:6.1f} kWh, "
                  f"balas {score:5.2f} (slenkstis {det.threshold:.2f}) – reikia patikrinti")
    print(f"\nApdorota {args.hours} val., įspėjimų: {alerts}. Vėlinimas: vid. {np.mean(lat):.1f} ms, "
          f"95 % {np.percentile(lat, 95):.1f} ms, max {np.max(lat):.1f} ms (reikalavimas < 200 ms).")


if __name__ == "__main__":
    main()
