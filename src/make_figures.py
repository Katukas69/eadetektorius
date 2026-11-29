"""Ataskaitos grafikai (figures/*.png). Paleidimas: python src/make_figures.py"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import config as C
from features import EXPECTED_FEATURES, add_calendar_weather

# Paletė (validuota kategorinė seka + statuso spalvos)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                      "#e87ba4", "#008300", "#6250d6")
CRIT = "#d03b3b"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
TYPE_COLORS = dict(zip(C.ANOMALY_TYPES, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET]))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "lines.linewidth": 1.4,
})


def save(fig, name):
    fig.savefig(C.FIG_DIR / name, facecolor="white")
    plt.close(fig)


def shade(ax, idx, mask, color, alpha=0.18, label=None):
    m = np.asarray(mask).astype(bool)
    first = True
    i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            ax.axvspan(idx[i], idx[min(j, len(m) - 1)], color=color, alpha=alpha, lw=0,
                       label=label if first else None)
            first = False
            i = j
        i += 1


def main():
    df = pd.read_csv(C.DATA_DIR / "consumption.csv", parse_dates=["timestamp"], index_col="timestamp")
    df["anomaly_type"] = df["anomaly_type"].fillna("")
    te = pd.read_csv(C.RESULTS_DIR / "test_scores.csv", parse_dates=["timestamp"], index_col="timestamp")
    te["anomaly_type"] = te["anomaly_type"].fillna("")
    R = json.load(open(C.RESULTS_DIR / "metrics.json", encoding="utf-8"))

    # ---- 1. Duomenų apžvalga ----
    daily = df.resample("D").agg({"kwh": "sum", "temp_c": "mean", "is_anomaly": "max"})
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(daily.index, daily["kwh"] / 1000, color=BLUE, lw=1)
    an = daily[daily.is_anomaly > 0]
    ax[0].scatter(an.index, an["kwh"] / 1000, s=9, color=CRIT, zorder=3, label="Diena su anomalija")
    ax[0].set_ylabel("MWh per parą")
    ax[0].set_title("Paros elektros suvartojimas 2024–2025 m.")
    ax[0].legend(loc="lower left", fontsize=8)
    ax[0].axvline(pd.Timestamp("2025-01-01"), color=INK2, lw=1, ls="--")
    ax[0].text(pd.Timestamp("2024-06-20"), ax[0].get_ylim()[1] * 0.97, "Mokymas (2024)", color=INK2, ha="center", va="top")
    ax[0].text(pd.Timestamp("2025-06-20"), ax[0].get_ylim()[1] * 0.97, "Testas (2025)", color=INK2, ha="center", va="top")
    ax[1].plot(daily.index, daily["temp_c"], color=ORANGE, lw=1)
    ax[1].set_ylabel("°C")
    ax[1].set_title("Vidutinė paros lauko temperatūra", fontsize=9)
    save(fig, "fig1_duomenys.png")

    # ---- 2. Histograma + priklausomybė nuo temperatūros ----
    norm = df[df.is_anomaly == 0]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    bins = np.linspace(0, 330, 56)
    ax[0].hist(norm[norm.is_workday == 1]["kwh"], bins=bins, color=BLUE, alpha=0.85, label="Darbo dienos",
               edgecolor="white", linewidth=0.4)
    ax[0].hist(norm[norm.is_workday == 0]["kwh"], bins=bins, color=ORANGE, alpha=0.75, label="Nedarbo dienos",
               edgecolor="white", linewidth=0.4)
    ax[0].set_xlabel("kWh per valandą"); ax[0].set_ylabel("Valandų skaičius")
    ax[0].set_title("Valandinio vartojimo pasiskirstymas"); ax[0].legend(fontsize=8)
    dn = df.resample("D").agg({"kwh": "sum", "temp_c": "mean", "is_workday": "max", "is_anomaly": "max"})
    dn = dn[dn.is_anomaly == 0]
    for w, c, l in ((1, BLUE, "Darbo d."), (0, ORANGE, "Nedarbo d.")):
        s = dn[dn.is_workday == w]
        ax[1].scatter(s["temp_c"], s["kwh"] / 1000, s=9, color=c, alpha=0.7, label=l, edgecolor="white", linewidth=0.3)
    ax[1].set_xlabel("Vid. paros temperatūra, °C"); ax[1].set_ylabel("MWh per parą")
    ax[1].set_title("Vartojimo priklausomybė nuo oro"); ax[1].legend(fontsize=8)
    save(fig, "fig2_pasiskirstymas.png")

    # ---- 3. Koreliacijų matrica ----
    X = add_calendar_weather(norm)[["kwh", "temp_c", "temp_24h", "heat_deg", "cool_deg", "hour_sin",
                                    "hour_cos", "is_workday", "is_holiday"]]
    corr = X.corr().values
    labels = ["kWh", "temp.", "temp. 24h", "šild. laipsn.", "vės. laipsn.", "val. sin", "val. cos", "darbo d.", "šventė"]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#f3f2ee", BLUE])
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right"); ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color=INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Požymių koreliacijos (normalios valandos)")
    save(fig, "fig3_koreliacijos.png")

    # ---- 4. Architektūros schema ----
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
    boxes = [
        (1, 24, 15, 12, "Skaitiklis /\nCSV / API\n(kWh, °C)", "#cde2fb"),
        (20, 24, 15, 12, "Požymiai\n(kalendorius,\noras, šventės)", "#cde2fb"),
        (39, 24, 17, 12, "GBM lūkesčių\nmodelis\n(tikėtina kWh)", "#9ec5f4"),
        (60, 24, 17, 12, "Liekanos →\ndaugiamasteliai\nbalai + slenkstis", "#9ec5f4"),
        (81, 24, 17, 12, "Įvykių\nsujungimas\nir filtras", "#cde2fb"),
        (60, 3, 17, 12, "RF tipo\nklasifikatorius\n(6 tipai)", "#9ec5f4"),
        (39, 3, 17, 12, "AI paaiškinimas\n(šablonas / vietinis\nLLM, kWh, €)", "#9ec5f4"),
        (14, 3, 21, 12, "Flask skydelis +\nJSON API → žmogus\n(tik informuoja)", "#fde3cf"),
    ]
    for x, y, w, h, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=c, ec=BLUE, lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.6, color=INK)
    arr = dict(arrowstyle="-|>", color=INK2, lw=1.1)
    for (x1, y1), (x2, y2) in [((16.5, 30), (19.5, 30)), ((35.5, 30), (38.5, 30)), ((56.5, 30), (59.5, 30)),
                               ((77.5, 30), (80.5, 30)), ((89.5, 23.5), (75, 15.5)), ((59.5, 9), (56.5, 9)),
                               ((38.5, 9), (35.5, 9))]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=arr)
    ax.text(50, 40.5, "Sistemos duomenų srautas", ha="center", fontsize=10, fontweight="bold", color=INK)
    save(fig, "fig4_architektura.png")

    # ---- 5. Mokymo kreivė + temperatūros dalinė priklausomybė ----
    em = R["expected_model"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot(em["train_curve"], color=BLUE, label="Mokymo imtis")
    ax[0].plot(em["val_curve"], color=ORANGE, label="Validavimo imtis")
    ax[0].set_xlabel("Iteracija (medžių skaičius)"); ax[0].set_ylabel("MAE nuostolis, kWh")
    ax[0].set_title("GBM mokymo kreivė"); ax[0].legend(fontsize=8); ax[0].set_yscale("log")
    for k, c, l in (("pdp_temp_workday", BLUE, "Darbo d. 10–15 val."), ("pdp_temp_offday", ORANGE, "Nedarbo d. 1–4 val.")):
        p = R["xai"][k]
        ax[1].plot(p["grid"], p["avg"], color=c, label=l, lw=2)
    ax[1].set_xlabel("Lauko temperatūra, °C"); ax[1].set_ylabel("Tikėtina kWh/val.")
    ax[1].set_title("XAI: tikėtina apkrova vs temperatūra"); ax[1].legend(fontsize=8)
    save(fig, "fig5_mokymas_xai.png")

    # ---- 6. Testo pavyzdys: dvi savaitės ----
    for name, start in (("fig6_pavyzdys.png", "2025-04-14"), ("fig6b_pavyzdys.png", "2025-02-20")):
        w = te.loc[start: pd.Timestamp(start) + pd.Timedelta(days=13, hours=23)]
        fig, ax = plt.subplots(figsize=(7.2, 2.9))
        shade(ax, w.index, w["is_anomaly"] == 1, CRIT, 0.12, "Tikroji anomalija (žymė)")
        ax.plot(w.index, w["expected"], color=ORANGE, lw=1.2, label="Tikėtinas (AI modelis)")
        ax.plot(w.index, w["kwh"], color=BLUE, lw=1.2, label="Faktinis vartojimas")
        f = w[w.flag_ai == 1]
        ax.scatter(f.index, f["kwh"], s=10, color=CRIT, zorder=3, label="AI aptikta")
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.set_ylabel("kWh/val."); ax.legend(ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        ax.set_title(f"Testo laikotarpis {w.index[0]:%Y-%m-%d} – {w.index[-1]:%Y-%m-%d}")
        save(fig, name)

    # ---- 7. PR kreivės + abliacija ----
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    for k, c, l in (("baseline", ORANGE, "Bazinis"), ("proposed", BLUE, "Patobulintas (AI)")):
        pr = R["pr_curves"][k]
        ax[0].plot(pr["r"], pr["p"], color=c, label=f"{l} (F1={R[k]['f1']:.2f})", lw=2)
        ax[0].scatter([R[k]["recall"]], [R[k]["precision"]], color=c, s=30, zorder=3, edgecolor="white")
    ax[0].set_xlabel("Atkūrimas (recall)"); ax[0].set_ylabel("Preciziškumas (precision)")
    ax[0].set_title("Preciziškumo–atkūrimo kreivės"); ax[0].legend(fontsize=7.5, loc="lower left")
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1.02)
    names = ["Bazinis"] + [k.split(":")[0] for k in R["ablation"]]
    vals = [R["baseline"]["f1"]] + [v["f1"] for v in R["ablation"].values()]
    cols = [ORANGE] + [BLUE] * len(R["ablation"])
    bars = ax[1].bar(names, vals, color=cols, width=0.6)
    for b, v in zip(bars, vals):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
    ax[1].axhline(0.70, color=INK2, ls="--", lw=1); ax[1].text(-0.45, 0.665, "reikalavimas 0,70", fontsize=7, color=INK2, va="top")
    ax[1].set_ylim(0, 1); ax[1].set_ylabel("F1 (taškinis, 2025 m.)"); ax[1].set_title("Abliacija: F1 pagal variantą")
    save(fig, "fig7_pr_abliacija.png")

    # ---- 8. Konfuzijos matricos ----
    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("seq", ["#f3f6fb", "#9ec5f4", "#2a78d6", "#104281"])
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.5], "wspace": 0.45})
    for a, k, t in ((ax[0], "baseline", "Bazinis"), (ax[1], "proposed", "Patobulintas")):
        m = R[k]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        a.imshow(cm / cm.sum(1, keepdims=True), cmap=seq, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                v = cm[i, j] / cm[i].sum()
                a.text(j, i, f"{cm[i, j]}\n({v:.0%})", ha="center", va="center", fontsize=7.5,
                       color="white" if v > 0.6 else INK)
        a.set_xticks([0, 1], ["Norma", "Anom."]); a.set_yticks([0, 1], ["Norma", "Anom."] if k == "baseline" else ["", ""])
        a.set_xlabel("Prognozė"); a.set_ylabel("Tikra" if k == "baseline" else ""); a.grid(False)
        a.set_title(f"{t} (valandos)", fontsize=9)
    tc = R["type_classifier"]
    cm = np.array(tc["confusion"])
    short = ["šuolis", "naktis", "savaitg.", "kritimas", "užstrigęs", "augimas"]
    ax[2].imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap=seq, vmin=0, vmax=1)
    for i in range(len(short)):
        for j in range(len(short)):
            if cm[i, j]:
                v = cm[i, j] / cm[i].sum()
                ax[2].text(j, i, cm[i, j], ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 else INK)
    ax[2].set_xticks(range(6), short, rotation=40, ha="right", fontsize=7); ax[2].set_yticks(range(6), short, fontsize=7)
    ax[2].grid(False); ax[2].set_xlabel("Prognozuotas tipas")
    ax[2].set_title(f"Anomalijos tipas (tikslumas {tc['accuracy']:.0%})", fontsize=9)
    save(fig, "fig8_konfuzijos.png")

    # ---- 9. Atkūrimas pagal tipą + požymių svarba ----
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.45})
    types = list(C.ANOMALY_TYPES)
    xs = np.arange(len(types))
    rb = [R["baseline"]["type_recall_points"][t] for t in types]
    rp = [R["proposed"]["type_recall_points"][t] for t in types]
    ax[0].bar(xs - 0.19, rb, 0.36, color=ORANGE, label="Bazinis")
    ax[0].bar(xs + 0.19, rp, 0.36, color=BLUE, label="Patobulintas")
    ax[0].set_xticks(xs, short, rotation=30, ha="right"); ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("Atkūrimas (valandos)"); ax[0].set_title("Atkūrimas pagal anomalijos tipą")
    ax[0].set_ylim(0, 1.25); ax[0].set_yticks([0, .2, .4, .6, .8, 1.0])
    ax[0].legend(fontsize=7.5, loc="upper center", ncol=2)
    pi = R["xai"]["perm_importance"]
    nice = {"hour": "valanda", "dow": "savaitės d.", "is_workday": "darbo diena", "is_holiday": "šventė",
            "hour_sin": "val. sin", "hour_cos": "val. cos", "temp_c": "temperatūra", "temp_24h": "temp. 24 h",
            "heat_deg": "šild. laipsn.", "cool_deg": "vės. laipsn.", "is_saturday": "šeštadienis"}
    items = sorted(pi.items(), key=lambda kv: kv[1])
    ax[1].barh([nice[k] for k, _ in items], [v for _, v in items], color=BLUE, height=0.6)
    ax[1].set_xlabel("MAE padidėjimas, kWh"); ax[1].set_title("XAI: permutacinė požymių svarba")
    save(fig, "fig9_tipai_svarba.png")
    print("Grafikai išsaugoti:", sorted(p.name for p in C.FIG_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
