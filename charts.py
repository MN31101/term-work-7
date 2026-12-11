"""Графіки результатів для пояснювальної записки (академічний стиль, відтінки сірого).

Дані беруться з out/results.json (базова модель) і out_r/results.json
(реалістична модель), які створюють experiments.py і experiments_r.py.

Запуск:  python charts.py [--base out] [--real out_r] [--out figures]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from realistic import alert_trace
from style import CM, SERIES, comma, plt, save

HERE = Path(__file__).parent


def fig_verif(B, out):
    """Рис. 5.1: мережа Петрі і подієва модель ММО при зміні N."""
    c = B["curve_N"]
    Ns = c["N"]
    fig, ax = plt.subplots(1, 2, figsize=(16 * CM, 6.2 * CM))
    for impl, lab, (sa, sc) in (("petri", "мережа Петрі", (SERIES[0], SERIES[2])),
                                ("events", "подієва модель ММО", (SERIES[1], SERIES[1]))):
        if impl == "events":
            sa = dict(color="black", marker="s", ls="--", mfc="white")
            sc = dict(color="0.4", marker="D", ls="--", mfc="white", ms=3.5)
        ax[0].plot(Ns, [v["util"]["A"][0] for v in c[impl]], label=f"$K_A$, {lab}", **sa)
        ax[0].plot(Ns, [v["util"]["C"][0] for v in c[impl]], label=f"$K_C$, {lab}", **sc)
        ax[1].plot(Ns, [v["p_total"][0] for v in c[impl]], label=lab, **sa)
    ax[0].set(xlabel="Кількість вантажівок N, шт.", ylabel="Коефіцієнт завантаження поста")
    ax[1].set(xlabel="Кількість вантажівок N, шт.", ylabel="Імовірність пропуску навантаження P")
    for a in ax:
        a.set_xticks(range(0, 21, 4)); comma(a, "y")
    ax[0].legend(loc="lower right"); ax[1].legend(loc="lower right")
    fig.tight_layout(w_pad=1.5)
    save(fig, out / "fig_verif.png")


def fig_alerts(out):
    """Рис. 2.2: тривалість тривог і година початку (реальні дані)."""
    iv, _ = alert_trace()
    dur = iv[:, 1] - iv[:, 0]
    hrs = (pd.Timestamp("2025-11-28", tz="UTC") + pd.to_timedelta(iv[:, 0], unit="m")).tz_convert("Europe/Kyiv").hour
    fig, ax = plt.subplots(1, 2, figsize=(16 * CM, 5.6 * CM))
    ax[0].hist(np.clip(dur, 0, 300), bins=30, color="0.75", edgecolor="black", lw=0.5)
    ax[0].set(xlabel="Тривалість тривоги, хв (значення > 300 віднесено до 300)", ylabel="Кількість тривог")
    cnt = np.bincount(hrs, minlength=24)
    work = (np.arange(24) >= 8) & (np.arange(24) < 20)
    ax[1].bar(np.arange(24)[~work], cnt[~work], width=0.8, color="white", edgecolor="black", lw=0.5,
              label="неробочі години")
    ax[1].bar(np.arange(24)[work], cnt[work], width=0.8, color="0.6", edgecolor="black", lw=0.5,
              label="робочі години філій (08–20)")
    ax[1].set(xlabel="Година початку (київський час), год", ylabel="Кількість тривог", xticks=range(0, 24, 3))
    ax[1].legend(loc="upper left")
    fig.tight_layout(w_pad=1.5)
    save(fig, out / "fig_alerts.png")


def fig_warmup(R, out):
    """Рис. 6.1: перехідний період."""
    w = R["warm"]
    warm = R["meta"]["WARM"]
    avg = np.array(w["daily_mean"])
    d = np.arange(1, len(avg) + 1)
    steady = w["steady"]
    fig, ax = plt.subplots(1, 2, figsize=(16 * CM, 6.2 * CM))
    for k, s in enumerate(w["series"]):
        s = np.array(s, float)
        ax[0].plot(d, np.cumsum(s) / d, color="0.25" if k % 2 == 0 else "0.55", lw=0.8,
                   ls=["-", "--", "-.", ":"][k % 4])
    ax[0].set(xlabel="Доба моделювання", ylabel="Накопичене середнє Q, вантажів/добу")
    ax[1].axhspan(steady * .95, steady * 1.05, color="0.9", lw=0, label="±5 % від сталого рівня")
    ax[1].plot(d, avg, **SERIES[0], label=f"середнє за {w['n']} прогонами")
    ax[1].axhline(steady, color="black", ls=":", lw=0.8, label=f"сталий рівень ≈ {steady:.1f}".replace(".", ","))
    ax[1].axvline(warm + .5, color="black", ls="--", lw=0.8, label=f"кінець розігріву ({warm:.0f} доби)")
    ax[1].set(xlabel="Доба моделювання", ylabel="Q за добу, вантажів")
    ax[1].legend(loc="lower right")
    for a in ax:
        a.set_xticks(range(0, len(avg) + 1, 5))
    fig.tight_layout(w_pad=1.5)
    save(fig, out / "fig_warmup.png")


def fig_hist(R, out):
    """Рис. 6.2: розподіл продуктивності в пілотній серії."""
    v = np.array(R["runs"]["values"])
    fig, ax = plt.subplots(figsize=(11 * CM, 6.2 * CM))
    ax.hist(v, bins=8, density=True, color="0.8", edgecolor="black", lw=0.6, label=f"пілотна серія, {len(v)} прогонів")
    xs = np.linspace(v.min() - 2, v.max() + 2, 200)
    ax.plot(xs, stats.norm.pdf(xs, v.mean(), v.std(ddof=1)), color="black", lw=1.2, label="нормальний закон")
    ax.set(xlabel=f"Q, вантажів/добу (один прогін {R['meta']['DAYS']:.0f} діб)", ylabel="Щільність імовірності")
    comma(ax, "y", 2)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, out / "fig_hist.png")


FLAB = {"N": "$x_1$: N, шт.", "T_w": "$x_2$: $T_{wait}$, хв", "c_AB": "$x_3$: постів у A і B, шт.",
        "k_alert": r"$x_4$: кратність тривог $k_{\mathrm{т}}$"}


def fig_effects(R, out):
    """Рис. 6.3 і 6.4: головні ефекти і взаємодія у ПФЕ 2^4."""
    Y = np.array(R["Yq"]).mean(1)
    X = np.array(R["plan"]["X"])
    F = R["plan"]["factors"]
    fig, ax = plt.subplots(1, 4, figsize=(16.5 * CM, 5.4 * CM), sharey=True)
    for j, f in enumerate(F):
        lo, hi = Y[X[:, j + 1] < 0].mean(), Y[X[:, j + 1] > 0].mean()
        ax[j].plot([f[3], f[4]], [lo, hi], **SERIES[0])
        ax[j].set(xlabel=FLAB.get(f[0], f[0]), xticks=[f[3], f[4]])
        ax[j].set_xlim(f[3] - (f[4] - f[3]) * .2, f[4] + (f[4] - f[3]) * .2)
    ax[0].set_ylabel("Середнє Q, вантажів/добу")
    fig.tight_layout(w_pad=0.6)
    save(fig, out / "fig_effects.png")

    fig, ax = plt.subplots(figsize=(10 * CM, 6.8 * CM))
    for c, st in ((-1, SERIES[0]), (1, SERIES[1])):
        m = [Y[(X[:, 2] == tw) & (X[:, 3] == c)].mean() for tw in (-1, 1)]
        ax.plot([0, 30], m, **st, label=f"постів у A і B: {1 if c < 0 else 2}")
    ax.set(xlabel="Максимальний час очікування $T_{wait}$, хв", ylabel="Середнє Q, вантажів/добу", xticks=[0, 30],
           xlim=(-6, 36))
    ax.legend(loc="center right")
    save(fig, out / "fig_interaction.png")


def fig_twait(R, out):
    """Рис. 7.1: вплив T_wait."""
    c = R["tw_curve"]
    xs = [t if t is not None else 120 for t in c["tw"]]
    fig, ax = plt.subplots(1, 3, figsize=(16.5 * CM, 5.8 * CM))
    for lab, st in (("1/1/2", SERIES[0]), ("2/2/2", SERIES[1])):
        v = c[lab]
        ax[0].errorbar(xs, [s["q_day"][0] for s in v], yerr=[s["q_day"][1] for s in v], capsize=2, elinewidth=0.6,
                       label=f"пости A/B/C = {lab}", **st)
        ax[1].plot(xs, [s["empty_share"][0] * 100 for s in v], **st)
        ax[2].plot(xs, [s["wait_mean"][0] for s in v], **st)
    for a, yl in zip(ax, ("Q, вантажів/добу", "Частка порожніх рейсів, %", "Середнє очікування, хв")):
        a.set(xlabel="$T_{wait}$, хв (120 — без обмеження)", ylabel=yl, xticks=[0, 30, 60, 90, 120])
    ax[0].legend(loc="center right", fontsize=7.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, out / "fig_twait.png")


def fig_ncurve(R, out):
    """Рис. 7.2: продуктивність від кількості вантажівок."""
    c = R["n_curve"]
    Ns = c["N"]
    labs = [k for k in c if k != "N"]
    fig, ax = plt.subplots(1, 2, figsize=(16 * CM, 6.2 * CM))
    for lab, st in zip(labs, SERIES):
        q = [s["q_day"][0] for s in c[lab]]
        nice = lab.replace("T_wait", "$T_{wait}$")
        ax[0].plot(Ns, q, label=nice, **st)
        ax[1].plot(Ns, [a / n for a, n in zip(q, Ns)], label=nice, **st)
    ax[0].set(xlabel="Кількість вантажівок N, шт.", ylabel="Q, вантажів/добу")
    ax[1].set(xlabel="Кількість вантажівок N, шт.", ylabel="Вантажів/добу на 1 вантажівку")
    comma(ax[1], "y")
    ax[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout(w_pad=1.5)
    save(fig, out / "fig_ncurve.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Графіки результатів")
    ap.add_argument("--base", default=str(HERE / "out"))
    ap.add_argument("--real", default=str(HERE / "out_r"))
    ap.add_argument("--out", default=str(HERE / "figures"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    B = json.loads((Path(a.base) / "results.json").read_text(encoding="utf-8"))
    R = json.loads((Path(a.real) / "results.json").read_text(encoding="utf-8"))
    fig_verif(B, out)
    fig_alerts(out)
    fig_warmup(R, out)
    fig_hist(R, out)
    fig_effects(R, out)
    fig_twait(R, out)
    fig_ncurve(R, out)
    print("графіки збережено в", out)
