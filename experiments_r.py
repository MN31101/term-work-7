"""Експерименти з реалістичною моделлю: верифікація, тактичне планування,
ПФЕ 2^4 з регресійним аналізом, дисперсійний аналіз, сценарії.
Результати -> out_r/results.json (графіки будує charts.py).

Запуск:  python experiments_r.py           # повний розрахунок (~5 хв на 14 ядрах)
         python experiments_r.py --quick   # швидка перевірка працездатності
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

from realistic import BR, DAY, RParams, Sim, alert_trace, daily_deliveries, run
from transport import BASE as QBASE, run_events, run_petri

ap = argparse.ArgumentParser(description="Експерименти з реалістичною моделлю")
ap.add_argument("--quick", action="store_true", help="швидкий режим: мало прогонів, короткі прогони")
ap.add_argument("--out", default=str(Path(__file__).parent / "out_r"), help="каталог для results.json")
ap.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 1), help="кількість процесів")
ARGS = ap.parse_args()
QUICK = ARGS.quick
OUT = Path(ARGS.out)
OUT.mkdir(parents=True, exist_ok=True)
R: dict = {}
DAYS, WARM = (10.0 if QUICK else 60.0), 3.0
t0 = time.time()
import multiprocessing as _mp
# кожен прогін має власне зерно, тому результат не залежить від кількості процесів
POOL = ProcessPoolExecutor(ARGS.workers, mp_context=_mp.get_context("fork"))


def K(n: int) -> int:
    """Кількість прогонів: повна або зменшена (режим --quick)."""
    return max(3, n // 6) if QUICK else n
REAL = RParams()                       # реалістичний варіант з поточним правилом (T_wait = 0)


def _run(args):
    p, days, warm, seed = args
    return run(p, days, warm, seed)


def many(p, n, seed0, days=DAYS, warm=WARM):
    return list(POOL.map(_run, [(p, days, warm, seed0 + i) for i in range(n)]))


def ci(a, beta=.95):
    a = np.asarray(a, float)
    h = stats.t.ppf((1 + beta) / 2, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else 0
    return [float(a.mean()), float(h)]


def summ(rs):
    keys = ["q_day", "empty_share", "p_skip", "wait_mean", "wait_p90", "fleet_avail", "alert_share_open",
            "truck_failures_day", "lost_cargo_day", "post_failures_day", "jams_day", "on_road"]
    out = {k: ci([r[k] for r in rs]) for k in keys}
    for k in ("util", "post_avail", "queue"):
        out[k] = {x: ci([r[k][x] for r in rs]) for x in BR}
    return out


def log(msg):
    print(f"[{time.time() - t0:6.0f} c] {msg}", flush=True)


# ======================================================================
# 5. ВЕРИФІКАЦІЯ
# ======================================================================
# 5.1 базовий режим реалістичної моделі = модель лекції (дві інші реалізації)
T_B = 3_000.0 if QUICK else 10_000.0
T_b, W_b = T_B / DAY, 1_000 / DAY
rb = many(RParams.base(), K(30), 100, T_b, W_b)
rp = [run_petri(QBASE, T=T_B, seed=300 + s) for s in range(K(30))]
re_ = [run_events(QBASE, T=T_B, seed=500 + s) for s in range(K(30))]
R["v_base"] = {
    "realistic": {"q": ci([r["q_day"] / 3 for r in rb]), "p": ci([r["p_skip"] for r in rb]),
                  "uA": ci([r["util"]["A"] for r in rb]), "uC": ci([r["util"]["C"] for r in rb])},
    "petri": {"q": ci([r.q_shift for r in rp]), "p": ci([r.p_skip_total for r in rp]),
              "uA": ci([r.util["A"] for r in rp]), "uC": ci([r.util["C"] for r in rp])},
    "events": {"q": ci([r.q_shift for r in re_]), "p": ci([r.p_skip_total for r in re_]),
               "uA": ci([r.util["A"] for r in re_]), "uC": ci([r.util["C"] for r in re_])},
    "t_p": float(stats.ttest_ind([r["q_day"] / 3 for r in rb], [r.q_shift for r in rp]).pvalue),
}
# детермінований тест з однією вантажівкою (цикл 132 хв)
det = RParams.base().with_(n_trucks=1, load_half={"A": 0, "B": 0, "C": 0})
d = run(det, 13_200 / DAY, 0, 1)
R["v_det"] = {"q_day": d["q_day"], "expected_q_day": 3 * DAY / 132, "uA": d["util"]["A"], "exp_uA": 20 / 132,
              "uC": d["util"]["C"], "exp_uC": 13 / 132 / 2, "road": d["on_road"], "exp_road": 70 / 132}
# 5.2 перевірка відтворення тривог: частка робочого часу під тривогою vs реальні дані
R["v_alert"] = {"model": ci([r["alert_share_open"] for r in many(REAL, K(20), 700)]), "data": 0.035}
# 5.3 логічні перевірки напрямку змін
log("verification base")
base_m = summ(many(REAL, K(12), 900))
checks = [
    ("Вимкнено тривоги", REAL.with_(alerts="none"), "q_day", "↑"),
    ("Тривоги вдвічі частіші", REAL.with_(alert_scale=2.0), "q_day", "↓"),
    ("Вимкнено відмови вантажівок", REAL.with_(truck_failures=False), "fleet_avail", "↑"),
    ("Напрацювання на відмову ×0,5", REAL.with_(truck_mtbf=3000.0), "truck_failures_day", "↑"),
    ("Вимкнено відмови постів", REAL.with_(post_failures=False), "q_day", "↑"),
    ("Без заторів (p = 0)", REAL.with_(jam_prob=0.0), "q_day", "↑"),
    ("T_wait: 0 → 20 хв", REAL.with_(t_wait=20.0), "empty_share", "↓"),
    ("T_wait: 0 → 20 хв", REAL.with_(t_wait=20.0), "wait_mean", "↑"),
    ("N: 10 → 14", REAL.with_(n_trucks=14), "p_skip", "↑"),
    ("Другий пост у філії A", REAL.with_(posts={"A": 2}), "util", "↓A"),
]
R["v_dir"] = []
for i, (name, p, key, exp) in enumerate(checks):
    s = summ(many(p, K(12), 900))       # спільні випадкові числа з базовим варіантом
    if key == "util":
        b, n = base_m["util"]["A"][0], s["util"]["A"][0]
    else:
        b, n = base_m[key][0], s[key][0]
    got = ("↑" if n > b else "↓") + ("A" if key == "util" else "")
    R["v_dir"].append({"change": name, "var": key, "base": b, "new": n, "exp": exp, "got": got})
log("verification done")

# ======================================================================
# 6.1 ПЕРЕХІДНИЙ ПЕРІОД, ТРИВАЛІСТЬ ПРОГОНУ, КІЛЬКІСТЬ ПРОГОНІВ
# ======================================================================
DAILY_D = 8 if QUICK else 20


ser = np.array(list(POOL.map(daily_deliveries, [(REAL.with_(t_wait=20.0), DAILY_D, s) for s in range(2000, 2000 + K(40))])))
avg = ser.mean(0)
steady = avg[5:].mean()
R["warm"] = {"daily_mean": avg.tolist(), "steady": float(steady), "day1": float(avg[0]),
             "within": [float(abs(v - steady) / steady) for v in avg],
             "series": ser[:6].tolist(), "n": int(len(ser))}

R["run_len"] = []
for D_ in ((7, 15) if QUICK else (7, 15, 30, 60, 120)):
    a = [r["q_day"] for r in many(REAL.with_(t_wait=20.0), K(20), 3000, D_)]
    R["run_len"].append({"days": D_, "mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1))})

pilot = [r["q_day"] for r in many(REAL.with_(t_wait=20.0), K(30), 4000)]
sigma = float(np.std(pilot, ddof=1))
eps, beta = 1.0, 0.95
tphi = float(stats.norm.ppf((1 + beta) / 2))
p_clt = math.ceil(tphi ** 2 * sigma ** 2 / eps ** 2)
p_cheb = math.ceil(sigma ** 2 / (eps ** 2 * (1 - beta)))
P = 3 if QUICK else max(p_clt, 10)
R["runs"] = {"pilot": len(pilot), "values": [float(v) for v in pilot], "mean": float(np.mean(pilot)), "sigma": sigma, "eps": eps, "beta": beta, "t_phi": tphi,
             "p_clt": p_clt, "p_cheb": p_cheb, "p": P, "shapiro": float(stats.shapiro(pilot).pvalue)}
log(f"tactical done, p = {P}")

# ======================================================================
# 6.2-6.3 ПФЕ 2^4 і регресійний аналіз
# ======================================================================
FACT = [("N", "кількість вантажівок", "шт.", 8, 12),
        ("T_w", "максимальний час очікування на пост", "хв", 0, 30),
        ("c_AB", "кількість постів у філіях A і B", "шт.", 1, 2),
        ("k_alert", "інтенсивність тривог (кратність реальній)", "разів", 1, 2)]
k = len(FACT)
plan = [tuple(-1 if (i >> j) % 2 == 0 else 1 for j in range(k)) for i in range(2 ** k)]
cols, X = [], []
names = ["x0"] + [f"x{j + 1}" for j in range(k)]
combos = [()] + [c for r_ in range(1, k + 1) for c in itertools.combinations(range(k), r_)]
cols = ["x0" if not c else "x" + "x".join(str(j + 1) for j in c) for c in combos]
X = np.array([[1 if not c else np.prod([row[j] for j in c]) for c in combos] for row in plan], float)


def nat(row):
    return [f[3] + (f[4] - f[3]) * (v + 1) / 2 for f, v in zip(FACT, row)]


def p_for(row):
    n, tw, c, ka = nat(row)
    return REAL.with_(n_trucks=int(n), t_wait=tw, posts={"A": int(c), "B": int(c)}, alert_scale=ka)


Yq, Ye = [], []
for i, row in enumerate(plan):
    rs = many(p_for(row), P, 10_000 + 100 * i)
    Yq.append([r["q_day"] for r in rs]); Ye.append([r["empty_share"] for r in rs])
Yq, Ye = np.array(Yq), np.array(Ye)
log("factorial done")


def regression(Y):
    N, p = Y.shape
    ybar, s2 = Y.mean(1), Y.var(1, ddof=1)
    b = X.T @ ybar / N
    G = s2.max() / s2.sum()
    f1 = p - 1
    Fq = stats.f.ppf(1 - 0.05 / N, f1, (N - 1) * f1)
    G_cr = Fq / (Fq + N - 1)
    S2 = s2.mean()
    sb = math.sqrt(S2 / (N * p))
    t = np.abs(b) / sb
    t_cr = stats.t.ppf(0.975, N * (p - 1))
    sig = t > t_cr
    yhat = X[:, sig] @ b[sig]
    d_ = int(sig.sum())
    out = {"ybar": ybar.tolist(), "s2": s2.tolist(), "b": b.tolist(), "G": G, "G_cr": G_cr, "S2": S2, "sb": sb,
           "t": t.tolist(), "t_cr": t_cr, "sig": sig.tolist(), "yhat": yhat.tolist(), "d": d_, "N": N, "p": p}
    if d_ < N:
        S2ad = p / (N - d_) * ((ybar - yhat) ** 2).sum()
        out.update({"S2ad": S2ad, "F": S2ad / S2, "F_cr": stats.f.ppf(.95, N - d_, N * (p - 1))})
    # частка поясненої дисперсії середніх
    out["R2"] = float(1 - ((ybar - yhat) ** 2).sum() / ((ybar - ybar.mean()) ** 2).sum())
    return out


R["plan"] = {"factors": FACT, "plan": plan, "cols": cols, "X": X.tolist(), "natural": [nat(r) for r in plan]}
R["regQ"], R["regE"] = regression(Yq), regression(Ye)
R["Yq"], R["Ye"] = Yq.tolist(), Ye.tolist()

# ======================================================================
# 6.3 ДИСПЕРСІЙНИЙ АНАЛІЗ: відмови вантажівок × тривоги
# ======================================================================
cells = {}
for fo, al in itertools.product((False, True), ("none", "kyiv")):
    p = REAL.with_(t_wait=20.0, truck_failures=fo, alerts=al)
    cells[(fo, al)] = [r["q_day"] for r in many(p, P, 20_000)]   # спільні випадкові числа
y = np.array([[cells[(fo, al)] for al in ("none", "kyiv")] for fo in (False, True)])
a_, b_, n_ = y.shape
gm = y.mean()
mA, mB, mAB = y.mean((1, 2)), y.mean((0, 2)), y.mean(2)
SS = {"A": b_ * n_ * ((mA - gm) ** 2).sum(), "B": a_ * n_ * ((mB - gm) ** 2).sum(),
      "AB": n_ * ((mAB - mA[:, None] - mB[None, :] + gm) ** 2).sum(), "E": ((y - mAB[:, :, None]) ** 2).sum()}
dfE = a_ * b_ * (n_ - 1)
MSE = SS["E"] / dfE
R["anova"] = {"cells": {f"{int(fo)}{al}": ci(v) for (fo, al), v in cells.items()}, "n": n_, "rows": []}
for key, nm in (("A", "Відмови вантажівок"), ("B", "Повітряні тривоги"), ("AB", "Взаємодія")):
    F = SS[key] / MSE
    R["anova"]["rows"].append({"src": nm, "SS": SS[key], "df": 1, "MS": SS[key], "F": F,
                               "F_cr": float(stats.f.ppf(.95, 1, dfE)), "p": float(stats.f.sf(F, 1, dfE))})
R["anova"]["rows"].append({"src": "Залишкова", "SS": SS["E"], "df": dfE, "MS": MSE})
log("anova done")

# ======================================================================
# 7. СЦЕНАРІЇ
# ======================================================================
TW = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 90, math.inf]
curve = {lab: [summ(many(REAL.with_(t_wait=t, **ex), K(12), 50_000)) for t in TW]
         for lab, ex in (("1/1/2", {}), ("2/2/2", {"posts": {"A": 2, "B": 2}}))}
R["tw_curve"] = {"tw": [t if math.isfinite(t) else None for t in TW], **curve}
log("t_wait curve done")

TW_BEST = TW[int(np.argmax([s["q_day"][0] for s in curve["1/1/2"]]))]
scen = [("Поточне правило (T_wait = 0)", REAL),
        (f"Очікування до {TW_BEST:.0f} хв", REAL.with_(t_wait=TW_BEST)),
        (f"Очікування до {TW_BEST:.0f} хв + другі пости в A і B", REAL.with_(t_wait=TW_BEST, posts={"A": 2, "B": 2})),
        (f"Очікування до {TW_BEST:.0f} хв + друга ремонтна бригада", REAL.with_(t_wait=TW_BEST, workshops=2)),
        (f"Очікування до {TW_BEST:.0f} хв + N = 12", REAL.with_(t_wait=TW_BEST, n_trucks=12)),
        (f"Очікування до {TW_BEST:.0f} хв, тривоги вдвічі частіші", REAL.with_(t_wait=TW_BEST, alert_scale=2.0)),
        (f"Очікування до {TW_BEST:.0f} хв, робота філій 07:00–21:00", REAL.with_(t_wait=TW_BEST, hours=(7.0, 21.0)))]
R["scen"] = [{"name": n, **summ(many(p, P, 60_000))} for n, p in scen]

# ціна кожного ризику: вимикаємо по одному поганому випадку
best = REAL.with_(t_wait=TW_BEST)
risks = [("Усі ризики (реалістична модель)", best),
         ("Без тривог", best.with_(alerts="none")),
         ("Без відмов вантажівок", best.with_(truck_failures=False)),
         ("Без відмов постів", best.with_(post_failures=False)),
         ("Без заторів і розкиду часу в дорозі", best.with_(jam_prob=0.0, travel_noise=False)),
         ("Без жодного ризику (ідеальні умови, графік 08–20)", best.with_(alerts="none", truck_failures=False,
                                                                          post_failures=False, jam_prob=0.0,
                                                                          travel_noise=False, unload=(3., 3., 3.)))]
R["risks"] = [{"name": n, **summ(many(p, P, 70_000))} for n, p in risks]

Ns = list(range(4, 21, 2))
ncurve = {lab: [summ(many(REAL.with_(n_trucks=n, **ex), K(8), 80_000)) for n in Ns]
          for lab, ex in (("T_wait = 0", {}), (f"T_wait = {TW_BEST:.0f}", {"t_wait": TW_BEST}),
                          (f"T_wait = {TW_BEST:.0f}, пости 2/2/2", {"t_wait": TW_BEST, "posts": {"A": 2, "B": 2}}))}
R["n_curve"] = {"N": Ns, **ncurve}

# тривоги з даних: тривалості і година початку (для рис. 2.2)
iv, span = alert_trace()
dur = iv[:, 1] - iv[:, 0]
import pandas as pd
hrs = (pd.Timestamp("2025-11-28", tz="UTC") + pd.to_timedelta(iv[:, 0], unit="m")).tz_convert("Europe/Kyiv").hour
R["alerts_hist"] = {"dur": dur.tolist(), "hour_counts": np.bincount(hrs, minlength=24).tolist()}
R["alerts_data"] = {"n": int(len(dur)), "per_day": float(len(dur) / 365), "mean": float(dur.mean()),
                    "median": float(np.median(dur)), "q10": float(np.quantile(dur, .1)),
                    "q90": float(np.quantile(dur, .9)), "max": float(dur.max())}

R["meta"] = {"DAYS": DAYS, "WARM": WARM, "P": P, "TW_BEST": TW_BEST, "quick": QUICK, "elapsed": time.time() - t0}
(OUT / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
log("all done")
