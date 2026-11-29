"""Anomalijų detektoriai.

* BaselineDetector  – statistinis savaitės profilio z-balas (be AI).
* AIDetector        – patobulintas metodas:
    1) Gradientinio stiprinimo (HistGradientBoosting) modelis prognozuoja
       TIKĖTINĄ vartojimą pagal kalendorių ir orą;
    2) iš liekanų skaičiuojami daugiamasteliai požymiai (1, 6, 24, 72 val.)
       ir užstrigusio signalo požymis;
    3) Isolation Forest įvertina šių požymių kombinacijos neįprastumą;
    4) galutinis balas = max(liekanų balas, IF balas).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest

import config as C
from features import EXPECTED_FEATURES, add_calendar_weather, residual_features


def robust_scale(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) or 1e-3


def to_events(flags: np.ndarray, gap: int = 2) -> list[tuple[int, int]]:
    """Sujungia pažymėtas valandas į įvykius [pradžia, pabaiga) (tarpai <= gap val. sujungiami)."""
    pos = np.where(np.asarray(flags) > 0)[0]
    if len(pos) == 0:
        return []
    events, a, b = [], pos[0], pos[0]
    for p in pos[1:]:
        if p - b <= gap + 1:
            b = p
        else:
            events.append((a, b + 1))
            a = b = p
    events.append((a, b + 1))
    return events


def filter_events(flags: np.ndarray, score: np.ndarray, threshold: float,
                  min_len: int = 2, strong: float = 2.0) -> np.ndarray:
    """Pašalina trumpus (< min_len val.) įvykius, nebent jų balas >= strong x slenkstis.
    Taip sumažinama pavienių triukšmo valandų sukeliamų klaidingų aliarmų."""
    out = np.zeros_like(flags)
    for a, b in to_events(flags, gap=0):
        if b - a >= min_len or score[a:b].max() >= strong * threshold:
            out[a:b] = 1
    return out


class BaselineDetector:
    """Lygina valandą su ta pačia savaitės valanda per paskutines 4 savaites."""

    name = "Bazinis: savaitės profilio z-balas"

    def __init__(self, weeks: int = 4, threshold: float = 3.0):
        self.weeks = weeks
        self.threshold = threshold

    def score(self, df: pd.DataFrame) -> np.ndarray:
        y = df["kwh"].values.astype(float)
        lags = np.column_stack([np.roll(y, 168 * k) for k in range(1, self.weeks + 1)])
        lags[: 168 * self.weeks] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(lags, axis=1)
            sd = np.maximum(np.nanstd(lags, axis=1), 0.05 * np.maximum(mu, 10))
        z = np.abs(y - mu) / sd
        return np.nan_to_num(z, nan=0.0)

    def fit(self, df):        # neparametrinis – mokymo nereikia
        return self

    def predict(self, df, postprocess: bool = True):
        s = self.score(df)
        f = (s > self.threshold).astype(int)
        return filter_events(f, s, self.threshold) if postprocess else f


class AIDetector:
    @property
    def name(self):
        n = "Patobulintas: GBM lūkesčių modelis + daugiamasteliai liekanų balai"
        return n + " + Isolation Forest" if self.use_iforest else n

    def __init__(self, loss="absolute_error", clean_passes: int = 1, use_iforest: bool = True,
                 multiscale: bool = True, hourly_scale: bool = True, threshold: float = 1.0,
                 gate_z: float = 1.0, seed: int = C.SEED):
        self.loss = loss
        self.clean_passes = clean_passes
        self.use_iforest = use_iforest
        self.multiscale = multiscale
        self.hourly_scale = hourly_scale
        self.threshold = threshold
        self.gate_z = gate_z
        self.seed = seed

    # ---------- 1. Tikėtino vartojimo modelis ----------
    def _new_regressor(self):
        return HistGradientBoostingRegressor(
            loss=self.loss, learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=30, random_state=self.seed)

    def fit_expected(self, df: pd.DataFrame):
        X = add_calendar_weather(df)[EXPECTED_FEATURES]
        y = df["kwh"].values
        mask = np.ones(len(y), dtype=bool)
        reg = self._new_regressor().fit(X, y)
        for _ in range(self.clean_passes):   # robustiškas „valymas“: išmetamos ryškios išskirtys ir pertreniruojama
            p = reg.predict(X)
            rel = (y - p) / np.maximum(p, 10)
            s = robust_scale(rel)
            mask = np.abs(rel - np.median(rel)) < 4 * s
            reg = self._new_regressor().fit(X[mask], y[mask])
        self.reg_ = reg
        self.train_mask_ = mask
        return self

    def expected(self, df: pd.DataFrame) -> np.ndarray:
        X = add_calendar_weather(df)[EXPECTED_FEATURES]
        return self.reg_.predict(X)

    # ---------- 2–4. Balai ----------
    def fit(self, df: pd.DataFrame, y_hat_oof: np.ndarray | None = None):
        self.fit_expected(df)
        y_hat = y_hat_oof if y_hat_oof is not None else self.expected(df)
        rel = (df["kwh"].values - y_hat) / np.maximum(y_hat, 10)
        self.scale_ = robust_scale(rel)
        # Heteroskedastiškumas: kiekvienai (valanda, darbo diena) grupei – sava robustinė sklaida
        cal = add_calendar_weather(df)
        self.scale_table_ = np.full((24, 2), self.scale_)
        if self.hourly_scale:
            for h in range(24):
                for w in (0, 1):
                    m = (cal["hour"].values == h) & (cal["is_workday"].values == w)
                    if m.sum() >= 30:
                        self.scale_table_[h, w] = max(robust_scale(rel[m]), 0.5 * self.scale_)
        F = residual_features(df["kwh"].values, y_hat, self._row_scale(df), df.index)
        self.feat_cols_ = ["z", "z_6h", "z_24h", "z_72h", "flat"]
        if self.use_iforest:
            self.iforest_ = IsolationForest(n_estimators=300, contamination="auto",
                                            random_state=self.seed).fit(F[self.feat_cols_])
            raw = -self.iforest_.score_samples(F[self.feat_cols_])
            self.if_mu_, self.if_sd_ = float(np.median(raw)), robust_scale(raw)
            # IF balas kalibruojamas: 99-asis mokymo procentilis atitinka 0.9
            q = np.quantile((raw - self.if_mu_) / self.if_sd_, 0.99)
            self.if_k_ = 0.9 / max(q, 1e-6)
        return self

    def _row_scale(self, df: pd.DataFrame) -> np.ndarray:
        cal = add_calendar_weather(df)
        return self.scale_table_[cal["hour"].values, cal["is_workday"].values]

    def features(self, df: pd.DataFrame, y_hat: np.ndarray | None = None) -> pd.DataFrame:
        if y_hat is None:
            y_hat = self.expected(df)
        F = residual_features(df["kwh"].values, y_hat, self._row_scale(df), df.index)
        F["expected"] = y_hat
        return F

    def score_from_features(self, F: pd.DataFrame) -> np.ndarray:
        z = F["z"].values
        # (a) taškinis balas: 1.0 atitinka 4 robustines sigmas
        res = np.abs(z) / 4.0
        # (b) ilgesnių langų balai – tik jei ir dabartinė valanda nukrypsta ta pačia kryptimi
        #     (kitaip po trumpo šuolio langas „tęptų“ pavojaus signalą dar kelias paras)
        if self.multiscale:
            for col in ("z_6h", "z_24h", "z_72h"):
                zw = F[col].values
                gate = (np.sign(zw) == np.sign(z)) & (np.abs(z) > self.gate_z)
                res = np.maximum(res, np.where(gate, np.abs(zw) / 4.0, 0.0))
            res = np.maximum(res, F["flat"].values * 1.2)
        if not self.use_iforest:
            return res
        raw = -self.iforest_.score_samples(F[self.feat_cols_])
        ifs = (raw - self.if_mu_) / self.if_sd_ * self.if_k_
        ifs = np.where((np.abs(z) > self.gate_z) | (F["flat"].values > 0), ifs, 0.0)
        return np.maximum(res, ifs)

    def score(self, df: pd.DataFrame, y_hat=None) -> np.ndarray:
        return self.score_from_features(self.features(df, y_hat))

    def predict(self, df: pd.DataFrame, y_hat=None, postprocess: bool = True) -> np.ndarray:
        s = self.score(df, y_hat)
        f = (s > self.threshold).astype(int)
        return filter_events(f, s, self.threshold) if postprocess else f

    # ---------- Realaus laiko vertinimas vienam naujam įrašui ----------
    def score_latest(self, window: pd.DataFrame) -> tuple[float, float, float]:
        """Įvertina paskutinį lango įrašą (langas >= 72 val.). Grąžina (balas, tikėtina kWh, laikas ms)."""
        t0 = time.perf_counter()
        F = self.features(window)
        s = float(self.score_from_features(F.iloc[[-1]])[0])
        return s, float(F["expected"].iloc[-1]), (time.perf_counter() - t0) * 1000


def out_of_fold_expected(df: pd.DataFrame, n_blocks: int = 4, **kw) -> np.ndarray:
    """Mokymo metų liekanos be „žvilgtelėjimo“: blokinė kryžminė patikra (ketvirčiais)."""
    y_hat = np.zeros(len(df))
    for b in np.array_split(np.arange(len(df)), n_blocks):
        tr = np.setdiff1d(np.arange(len(df)), b)
        det = AIDetector(**kw).fit_expected(df.iloc[tr])
        y_hat[b] = det.expected(df.iloc[b])
    return y_hat
