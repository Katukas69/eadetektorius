"""Mokymas ir eksperimentai: Bazinis vs. Patobulintas (AI) detektorius.

Schema:
  2024 m. (mokymas)  – lūkesčių modelis mokomas be žymių; slenksčiai parenkami
                        pagal blokinės kryžminės patikros (out-of-fold) balus;
  2025 m. (testas)   – visi rodikliai skaičiuojami tik čia.

Paleidimas:  python src/train_evaluate.py
Rezultatai:  results/metrics.json, results/test_scores.csv, results/events_2025.csv,
             models/ai_detector.joblib, models/type_classifier.joblib
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error, precision_recall_curve,
                             precision_recall_fscore_support, r2_score, roc_auc_score)

import config as C
from detectors import AIDetector, BaselineDetector, filter_events, out_of_fold_expected, to_events
from explainer import EVENT_FEATURES, AnomalyTypeClassifier, build_event_report, event_features
from features import EXPECTED_FEATURES, add_calendar_weather


def load():
    df = pd.read_csv(C.DATA_DIR / "consumption.csv", parse_dates=["timestamp"], index_col="timestamp")
    df["anomaly_type"] = df["anomaly_type"].fillna("")
    return df


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    i = int(np.nanargmax(f[:-1]))
    return float(t[i]), float(f[i])


def point_metrics(y, flags, s):
    p, r, f, _ = precision_recall_fscore_support(y, flags, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    return {"precision": p, "recall": r, "f1": f, "accuracy": (tp + tn) / len(y),
            "roc_auc": roc_auc_score(y, s), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def event_metrics(true_events: list, flags: np.ndarray, n_weeks: float):
    det = to_events(flags)
    hit, delays = 0, []
    for a, b in true_events:
        pos = np.where(flags[a:b])[0]
        if len(pos):
            hit += 1
            delays.append(int(pos[0]))
    matched_det = sum(1 for a, b in det if any(a < tb and ta < b for ta, tb in true_events))
    return {"event_recall": hit / max(len(true_events), 1),
            "event_precision": matched_det / max(len(det), 1),
            "n_detected_events": len(det), "n_true_events": len(true_events),
            "false_alarms_per_week": (len(det) - matched_det) / n_weeks,
            "median_delay_h": float(np.median(delays)) if delays else None}


def true_events_of(sub: pd.DataFrame):
    return to_events(sub["is_anomaly"].values, gap=0)


def per_type_recall(sub, flags):
    out = {}
    for t in C.ANOMALY_TYPES:
        m = (sub["anomaly_type"] == t).values
        out[t] = float(flags[m].mean()) if m.any() else None
    # įvykių lygmeniu
    ev = {}
    for t in C.ANOMALY_TYPES:
        evs = [(a, b) for a, b in to_events((sub["anomaly_type"] == t).values, gap=0)]
        ev[t] = float(np.mean([flags[a:b].any() for a, b in evs])) if evs else None
    return out, ev


def majority_true_type(sub, a, b):
    t = sub["anomaly_type"].iloc[a:b]
    t = t[t != ""]
    return t.value_counts().idxmax() if len(t) else None


def main():
    t_start = time.time()
    df = load()
    tr = df[df.index.year == C.TRAIN_YEAR]
    te = df[df.index.year == C.TEST_YEAR]
    ytr, yte = tr["is_anomaly"].values, te["is_anomaly"].values
    n_weeks = len(te) / 168
    R = {"data": {"n_total": len(df), "n_train": len(tr), "n_test": len(te),
                  "anomaly_share_train": float(ytr.mean()), "anomaly_share_test": float(yte.mean()),
                  "n_events_train": len(true_events_of(tr)), "n_events_test": len(true_events_of(te))}}

    # ---------------- Bazinis ----------------
    base = BaselineDetector()
    s_all = base.score(df)
    s_b_tr, s_b_te = s_all[: len(tr)], s_all[len(tr):]
    warm = np.arange(len(tr)) >= 168 * 4               # pirmos 4 savaitės – nėra istorijos
    base.threshold, _ = best_threshold(ytr[warm], s_b_tr[warm])
    flags_b_raw = (s_b_te > base.threshold).astype(int)
    flags_b = filter_events(flags_b_raw, s_b_te, base.threshold)
    R["baseline_no_filter"] = {**point_metrics(yte, flags_b_raw, s_b_te),
                               **event_metrics(true_events_of(te), flags_b_raw, n_weeks)}
    R["baseline"] = {"threshold": base.threshold, **point_metrics(yte, flags_b, s_b_te),
                     **event_metrics(true_events_of(te), flags_b, n_weeks)}
    R["baseline"]["type_recall_points"], R["baseline"]["type_recall_events"] = per_type_recall(te, flags_b)

    # ---------------- Patobulintas + abliacija ----------------
    variants = {
        "A: GBM (MSE), taškinis balas": dict(loss="squared_error", clean_passes=0, hourly_scale=False, multiscale=False, use_iforest=False),
        "B: GBM (MAE), taškinis balas": dict(loss="absolute_error", clean_passes=0, hourly_scale=False, multiscale=False, use_iforest=False),
        "C: B + mokymo duomenų valymas": dict(loss="absolute_error", clean_passes=1, hourly_scale=False, multiscale=False, use_iforest=False),
        "D: C + valandinė sklaida": dict(loss="absolute_error", clean_passes=1, hourly_scale=True, multiscale=False, use_iforest=False),
        "E: D + daugiamasteliai langai (galutinis)": dict(loss="absolute_error", clean_passes=1, hourly_scale=True, multiscale=True, use_iforest=False),
        "F: E + Isolation Forest": dict(loss="absolute_error", clean_passes=1, hourly_scale=True, multiscale=True, use_iforest=True),
    }
    oof_cache, R["ablation"] = {}, {}
    final_key = "E: D + daugiamasteliai langai (galutinis)"
    for name, kw in variants.items():
        key = (kw["loss"], kw["clean_passes"])
        if key not in oof_cache:
            oof_cache[key] = out_of_fold_expected(tr, loss=kw["loss"], clean_passes=kw["clean_passes"])
        det = AIDetector(**kw).fit(tr, oof_cache[key])
        s_tr = det.score(tr, oof_cache[key])
        det.threshold, f_tr = best_threshold(ytr, s_tr)
        s_te = det.score(te)
        fl_raw = (s_te > det.threshold).astype(int)
        fl = filter_events(fl_raw, s_te, det.threshold)
        R["ablation"][name] = {"no_filter": {**point_metrics(yte, fl_raw, s_te),
                                             **event_metrics(true_events_of(te), fl_raw, n_weeks)},"threshold": det.threshold, "train_oof_f1": f_tr,
                               **point_metrics(yte, fl, s_te), **event_metrics(true_events_of(te), fl, n_weeks)}
        m = R["ablation"][name]
        print(f"{name:48s} F1={m['f1']:.3f} (be filtro {m['no_filter']['f1']:.3f}) "
              f"įv.P={m['event_precision']:.2f} (be filtro {m['no_filter']['event_precision']:.2f}) FA/sav={m['false_alarms_per_week']:.2f}")
        if name == final_key:
            ai, s_ai_tr, s_ai_te, flags_ai = det, s_tr, s_te, fl
            oof_final = oof_cache[key]

    R["proposed"] = {"name": final_key, **R["ablation"][final_key]}
    R["proposed"]["type_recall_points"], R["proposed"]["type_recall_events"] = per_type_recall(te, flags_ai)

    # ---------------- Lūkesčių (regresijos) modelio kokybė normaliose valandose ----------------
    exp_te = ai.expected(te)
    normal = yte == 0
    lags = np.column_stack([np.roll(df["kwh"].values, 168 * k) for k in range(1, 5)])[len(tr):]
    prof = lags.mean(1)
    R["expected_model"] = {
        "gbm_mae": mean_absolute_error(te["kwh"][normal], exp_te[normal]),
        "gbm_mape": float(np.mean(np.abs(te["kwh"][normal] - exp_te[normal]) / te["kwh"][normal])),
        "gbm_r2": r2_score(te["kwh"][normal], exp_te[normal]),
        "profile_mae": mean_absolute_error(te["kwh"][normal], prof[normal]),
        "profile_mape": float(np.mean(np.abs(te["kwh"][normal] - prof[normal]) / te["kwh"][normal])),
        "profile_r2": r2_score(te["kwh"][normal], prof[normal]),
        "n_iter": int(ai.reg_.n_iter_), "residual_scale": ai.scale_,
        "train_removed_share": float(1 - ai.train_mask_.mean()),
        "train_curve": (-ai.reg_.train_score_).tolist(), "val_curve": (-ai.reg_.validation_score_).tolist(),
    }

    # Paaiškinamumas: permutacinė požymių svarba ir temperatūros dalinė priklausomybė
    Xte = add_calendar_weather(te)[EXPECTED_FEATURES]
    pi = permutation_importance(ai.reg_, Xte[normal], te["kwh"][normal], n_repeats=5,
                                random_state=C.SEED, scoring="neg_mean_absolute_error")
    R["xai"] = {"perm_importance": dict(zip(EXPECTED_FEATURES, pi.importances_mean.tolist()))}
    # „Kas būtų, jeigu“ kreivė: visi temperatūros požymiai keičiami kartu (temp, 24 h vidurkis, laipsniai)
    grid = np.arange(-15, 31, 1.0)
    for flag, nm in ((1, "workday"), (0, "offday")):
        Xs = Xte[(Xte["is_workday"] == flag) & (Xte["hour"].between(10, 15) if flag else Xte["hour"].between(1, 4))].copy()
        avg = []
        for T in grid:
            Xs["temp_c"] = T; Xs["temp_24h"] = T
            Xs["heat_deg"] = max(15 - T, 0); Xs["cool_deg"] = max(T - 22, 0)
            avg.append(float(ai.reg_.predict(Xs).mean()))
        R["xai"][f"pdp_temp_{nm}"] = {"grid": grid.tolist(), "avg": avg}

    # ---------------- Anomalijos tipo klasifikatorius ----------------
    def detected_event_table(sub, F, flags):
        cal = add_calendar_weather(sub)
        rows = []
        for a, b in to_events(flags):
            t = majority_true_type(sub, a, b)
            rows.append({**event_features(F, cal, a, b), "a": a, "b": b, "true_type": t})
        return pd.DataFrame(rows)

    F_tr = ai.features(tr, oof_final)
    F_te = ai.features(te)
    F_te["score"] = s_ai_te
    flags_tr = filter_events((s_ai_tr > ai.threshold).astype(int), s_ai_tr, ai.threshold)
    E_tr = detected_event_table(tr, F_tr, flags_tr)
    E_te = detected_event_table(te, F_te, flags_ai)
    E_tr_l = E_tr.dropna(subset=["true_type"])
    clf = AnomalyTypeClassifier().fit(E_tr_l, E_tr_l["true_type"])
    E_te_l = E_te.dropna(subset=["true_type"]).copy()
    E_te_l["pred"], E_te_l["proba"] = clf.predict(E_te_l)
    labels = list(C.ANOMALY_TYPES)
    cm = confusion_matrix(E_te_l["true_type"], E_te_l["pred"], labels=labels)
    R["type_classifier"] = {
        "n_train_events": len(E_tr_l), "n_test_events": len(E_te_l),
        "accuracy": float((E_te_l["true_type"] == E_te_l["pred"]).mean()),
        "macro_f1": float(f1_score(E_te_l["true_type"], E_te_l["pred"], labels=labels, average="macro", zero_division=0)),
        "labels": labels, "confusion": cm.tolist(),
        "feature_importance": dict(zip(EVENT_FEATURES, clf.model.feature_importances_.tolist())),
    }

    # ---------------- Pranešimai (AI paaiškinimai) 2025 m. įvykiams ----------------
    reports = []
    for a, b in to_events(flags_ai):
        ev = build_event_report(ai, clf, te, F_te, a, b)
        ev["true_type"] = majority_true_type(te, a, b) or "(klaidingas aliarmas)"
        reports.append(ev)
    ev_df = pd.DataFrame(reports)
    ev_df.to_csv(C.RESULTS_DIR / "events_2025.csv", index=False)
    R["events_summary"] = {
        "n_events": len(ev_df),
        "excess_kwh_total": float(ev_df.loc[ev_df.cost_eur > 0, "excess_kwh"].sum()),
        "by_type": ev_df.groupby("type").agg(n=("type", "size"), kwh=("excess_kwh", "sum"),
                                             eur=("cost_eur", "sum")).round(1).to_dict("index"),
        "cost_eur_total": float(ev_df["cost_eur"].sum()),
    }

    # ---------------- Realaus laiko delsa ----------------
    lat = []
    for i in range(500):
        end = 2000 + i
        _, _, ms = ai.score_latest(te.iloc[end - 96:end])
        lat.append(ms)
    R["latency_ms"] = {"mean": float(np.mean(lat)), "p95": float(np.percentile(lat, 95)), "max": float(np.max(lat))}

    # ---------------- PR kreivės ----------------
    pb, rb, _ = precision_recall_curve(yte, s_b_te)
    pa, ra, _ = precision_recall_curve(yte, s_ai_te)
    step = lambda x: x[:: max(1, len(x) // 400)].tolist()
    R["pr_curves"] = {"baseline": {"p": step(pb), "r": step(rb)}, "proposed": {"p": step(pa), "r": step(ra)}}

    # ---------------- Išsaugojimas ----------------
    out = te[["kwh", "temp_c", "is_anomaly", "anomaly_type", "is_workday"]].copy()
    out["expected"] = exp_te
    out["score_ai"] = s_ai_te
    out["flag_ai"] = flags_ai
    out["score_baseline"] = s_b_te
    out["flag_baseline"] = flags_b
    out.to_csv(C.RESULTS_DIR / "test_scores.csv")
    joblib.dump(ai, C.MODEL_DIR / "ai_detector.joblib")
    joblib.dump(clf, C.MODEL_DIR / "type_classifier.joblib")
    R["runtime_s"] = time.time() - t_start
    with open(C.RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2, default=float)

    print("\n=== Testas (2025 m.) ===")
    for k in ("baseline", "proposed"):
        m = R[k]
        print(f"{k:9s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} AUC={m['roc_auc']:.3f} "
              f"įvykių R={m['event_recall']:.2f} P={m['event_precision']:.2f} FA/sav={m['false_alarms_per_week']:.2f}")
    print("Tipo klasifikatorius: tikslumas", round(R["type_classifier"]["accuracy"], 3),
          "macro-F1", round(R["type_classifier"]["macro_f1"], 3))
    print("Delsa ms:", {k: round(v, 1) for k, v in R["latency_ms"].items()})
    print(f"Trukmė: {R['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
