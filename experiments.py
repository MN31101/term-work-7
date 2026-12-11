"""Усі експерименти курсової роботи: верифікація, тактичне і стратегічне
планування, факторний експеримент, регресійний і дисперсійний аналіз,
сценарні розрахунки. Результати -> out/results.json (графіки будує charts.py).

Запуск:  python experiments.py            # повний розрахунок (~3 хв)
         python experiments.py --quick    # швидка перевірка працездатності (~10 с)
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import stats

import transport
from transport import BASE, BRANCHES, NEXT, build_petri, petri_result

ap = argparse.ArgumentParser(description="Експерименти з базовою моделлю (мережа Петрі)")
ap.add_argument("--quick", action="store_true", help="швидкий режим: мало прогонів, короткі прогони")
ap.add_argument("--out", default=str(Path(__file__).parent / "out"), help="каталог для results.json")
ARGS = ap.parse_args()
QUICK = ARGS.quick
OUT = Path(ARGS.out)
OUT.mkdir(parents=True, exist_ok=True)
R: dict = {}
T_RUN, T_WARM = (3_000.0 if QUICK else 10_000.0), 1_000.0
run_petri = functools.partial(transport.run_petri, T=T_RUN, warmup=T_WARM)
run_events = functools.partial(transport.run_events, T=T_RUN, warmup=T_WARM)
t0 = time.time()


def K(n: int) -> int:
    """Кількість прогонів: повна або зменшена (режим --quick)."""
    return max(3, n // 8) if QUICK else n


def ci(a, beta=.95):
    a = np.asarray(a, float)
    h = stats.t.ppf((1 + beta) / 2, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a))
    return float(a.mean()), float(h)


def summary(rs):
    return {
        "util": {x: ci([r.util[x] for r in rs]) for x in BRANCHES},
        "p_skip": {x: ci([r.p_skip[x] for r in rs]) for x in BRANCHES},
        "p_total": ci([r.p_skip_total for r in rs]),
        "q": ci([r.q_shift for r in rs]),
        "on_road": ci([r.on_road for r in rs]),
        "unloading": ci([r.unloading for r in rs]),
    }


# =========================================================================
# 5. ВЕРИФІКАЦІЯ
# =========================================================================
det = BASE.with_(n_trucks=1, load_half={"A": 0, "B": 0, "C": 0})
cycle = sum(det.load_mean.values()) + sum(det.travel.values()) + 3 * det.unload
T_det = 100 * cycle
rp, re = run_petri(det, T=T_det, warmup=0, seed=1), run_events(det, T=T_det, warmup=0, seed=1)
R["det"] = {
    "cycle": cycle,
    "expected": {"uA": 20 / cycle, "uB": 20 / cycle, "uC": 13 / cycle / 2, "road": 70 / cycle,
                 "unl": 9 / cycle, "q": 3 * 480 / cycle, "p": 0.0},
    "petri": {"uA": rp.util["A"], "uB": rp.util["B"], "uC": rp.util["C"], "road": rp.on_road,
              "unl": rp.unloading, "q": rp.q_shift, "p": rp.p_skip_total},
    "events": {"uA": re.util["A"], "uB": re.util["B"], "uC": re.util["C"], "road": re.on_road,
               "unl": re.unloading, "q": re.q_shift, "p": re.p_skip_total},
}

# порівняння двох реалізацій: спільні випадкові числа і незалежні потоки
same = [(run_petri(seed=s), run_events(seed=s)) for s in range(K(10))]
R["same_seed_max_diff"] = max(abs(a.p_skip_total - b.p_skip_total) + abs(a.q_shift - b.q_shift) for a, b in same)
pa = [run_petri(seed=1000 + s) for s in range(K(30))]
ev = [run_events(seed=5000 + s) for s in range(K(30))]
R["impl"] = {"petri": summary(pa), "events": summary(ev),
             "t_p": float(stats.ttest_ind([r.p_skip_total for r in pa], [r.p_skip_total for r in ev]).pvalue),
             "t_q": float(stats.ttest_ind([r.q_shift for r in pa], [r.q_shift for r in ev]).pvalue)}

# закон збереження: у кожен момент N = у дорозі + на розвантаженні + на навантаженні
r0 = pa[0]
busy = sum(r0.util[x] * BASE.channels[x] for x in BRANCHES)
R["conservation"] = {"road": r0.on_road, "unl": r0.unloading, "busy": busy,
                     "sum": r0.on_road + r0.unloading + busy, "N": BASE.n_trucks}
# формула Літтла для ділянок дороги
rate = {x: (r0.loads[x] + r0.skips[x]) / r0.T for x in BRANCHES}
R["little"] = {"lambda": rate, "road_formula": sum(rate[x] * BASE.travel[x] for x in BRANCHES),
               "road_model": r0.on_road}

# перевірка напрямку змін вихідних змінних
def mean_of(p, k=10):
    k = K(k)
    rs = [run_petri(p, seed=200 + s) for s in range(k)]
    return {"uA": np.mean([r.util["A"] for r in rs]), "uB": np.mean([r.util["B"] for r in rs]),
            "uC": np.mean([r.util["C"] for r in rs]), "p": np.mean([r.p_skip_total for r in rs]),
            "pA": np.mean([r.p_skip["A"] for r in rs]), "pC": np.mean([r.p_skip["C"] for r in rs]),
            "q": np.mean([r.q_shift for r in rs])}

base_m = mean_of(BASE)
checks = [
    ("N: 10 → 14", BASE.with_(n_trucks=14), "uA", "↑", "завантаження поста A зростає"),
    ("N: 10 → 14", BASE.with_(n_trucks=14), "p", "↑", "ймовірність пропуску навантаження зростає"),
    ("μA: 20 → 25 хв", BASE.with_(load_mean={"A": 25}), "uA", "↑", "завантаження поста A зростає"),
    ("μA: 20 → 25 хв", BASE.with_(load_mean={"A": 25}), "pA", "↑", "частка пропусків у філії A зростає"),
    ("постів у C: 2 → 1", BASE.with_(channels={"C": 1}), "pC", "↑", "частка пропусків у філії C зростає"),
    ("постів у C: 2 → 1", BASE.with_(channels={"C": 1}), "q", "↓", "продуктивність зменшується"),
    ("μBC: 30 → 40 хв", BASE.with_(travel={"B": 40}), "q", "↓", "продуктивність зменшується"),
]
R["direction"] = []
for name, p, key, exp, text in checks:
    new = mean_of(p)
    got = "↑" if new[key] > base_m[key] else "↓"
    R["direction"].append({"change": name, "var": key, "base": float(base_m[key]), "new": float(new[key]),
                           "expected": exp, "got": got, "text": text})
print("verification done", round(time.time() - t0, 1))

# графік верифікації: завантаження і P від N для двох реалізацій
Ns = list(range(1, 21))
ver = {"petri": [], "events": []}
for n in Ns:
    p = BASE.with_(n_trucks=n)
    ver["petri"].append(summary([run_petri(p, seed=300 + s) for s in range(K(5))]))
    ver["events"].append(summary([run_events(p, seed=700 + s) for s in range(K(5))]))
R["curve_N"] = {"N": Ns, "petri": ver["petri"], "events": ver["events"]}   # рис. 5.1

# =========================================================================
# 6.1 ПЕРЕХІДНИЙ ПЕРІОД (метод Велча) І КІЛЬКІСТЬ ПРОГОНІВ
# =========================================================================
STEP, HORIZON, REPS = 60.0, 4_000.0, K(50)
n_int = int(HORIZON / STEP)
win = np.zeros((REPS, n_int))
cum_runs = []
for s in range(REPS):
    net = build_petri(BASE, seed=900 + s)
    snaps = []

    def probe(n):
        snaps.append((sum(n.tr[f"Load{x}"].n_in for x in BRANCHES), sum(n.tr[f"Skip{x}"].n_in for x in BRANCHES)))
    net.run(HORIZON, 0.0, probe=probe, probe_step=STEP)
    snaps = np.array(snaps[:n_int], float)
    d = np.diff(np.vstack([[0, 0], snaps]), axis=0)
    win[s] = d[:, 1] / np.maximum(1, d.sum(1))
    cum_runs.append(snaps[:, 1] / np.maximum(1, snaps.sum(1)))
avg = win.mean(0)
w = 5
mov = np.array([avg[max(0, i - w):i + w + 1].mean() for i in range(n_int)])
steady = avg[n_int // 2:].mean()
tol = 0.03 * steady
idx = next((i for i in range(n_int) if np.all(np.abs(mov[i:] - steady) <= tol)), n_int - 1)
t_warm_est = (idx + 1) * STEP
R["warmup"] = {"step": STEP, "reps": REPS, "steady": float(steady), "tol": float(tol),
               "t_est": float(t_warm_est), "t_used": T_WARM, "first": [float(v) for v in avg[:5]],
               "avg": avg.tolist(), "mov": mov.tolist(), "cum": [c.tolist() for c in cum_runs[:6]]}
print("warmup", t_warm_est, round(time.time() - t0, 1))

# тривалість прогону: як змінюється розкид відгуку від T
R["run_length"] = []
for T in (2_000, 5_000, 10_000, 20_000):
    a = [run_petri(T=T, warmup=T_WARM, seed=1500 + s).p_skip_total for s in range(K(20))]
    R["run_length"].append({"T": T, "mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1))})

pilot = [run_petri(seed=2000 + s) for s in range(K(30))]
yp = np.array([r.p_skip_total for r in pilot])
sigma = float(yp.std(ddof=1))
eps, beta = 0.0025, 0.95
t_phi = float(stats.norm.ppf((1 + beta) / 2))
p_clt = math.ceil(t_phi ** 2 * sigma ** 2 / eps ** 2)
p_cheb = math.ceil(sigma ** 2 / (eps ** 2 * (1 - beta)))
R["runs"] = {"pilot": len(yp), "values": yp.tolist(), "mean": float(yp.mean()), "sigma": sigma, "eps": eps, "beta": beta, "t_phi": t_phi,
             "p_clt": p_clt, "p_cheb": p_cheb, "shapiro_p": float(stats.shapiro(yp).pvalue)}
P_RUNS = 3 if QUICK else max(p_clt, 10)
R["runs"]["p_used"] = P_RUNS
print("runs", R["runs"], round(time.time() - t0, 1))

# =========================================================================
# 6.2-6.3 ПОВНИЙ ФАКТОРНИЙ ЕКСПЕРИМЕНТ 2^3, РЕГРЕСІЙНИЙ АНАЛІЗ
# =========================================================================
FACT = [("N", "кількість вантажівок", "шт.", 8, 12),
        ("μA", "середній час навантаження у філії A", "хв", 15, 25),
        ("μBC", "тривалість переїзду B→C", "хв", 25, 35)]


def params_for(x):
    nat = [f[3] + (f[4] - f[3]) * (xi + 1) / 2 for f, xi in zip(FACT, x)]
    return BASE.with_(n_trucks=int(round(nat[0])), load_mean={"A": nat[1]}, travel={"B": nat[2]}), nat


Ncomb = 8
plan = []
for i in range(Ncomb):  # x1 чергується щоразу, x2 - через 2, x3 - через 4
    x1 = -1 if i % 2 == 0 else 1
    x2 = -1 if (i // 2) % 2 == 0 else 1
    x3 = -1 if (i // 4) % 2 == 0 else 1
    plan.append((x1, x2, x3))
cols = ["x0", "x1", "x2", "x3", "x1x2", "x1x3", "x2x3", "x1x2x3"]
X = np.array([[1, a, b, c, a * b, a * c, b * c, a * b * c] for a, b, c in plan], float)
Y, Q = [], []
for i, x in enumerate(plan):
    p, nat = params_for(x)
    rs = [run_petri(p, T=T_RUN, warmup=T_WARM, seed=10_000 + 100 * i + s) for s in range(P_RUNS)]
    Y.append([r.p_skip_total for r in rs])
    Q.append([r.q_shift for r in rs])
Y, Q = np.array(Y), np.array(Q)
print("factorial done", round(time.time() - t0, 1))


def regression(Y, name):
    N, p = Y.shape
    ybar = Y.mean(1)
    s2 = Y.var(1, ddof=1)
    b = X.T @ ybar / N
    # критерій Кохрена
    G = s2.max() / s2.sum()
    f1, f2 = p - 1, N
    Fq = stats.f.ppf(1 - 0.05 / f2, f1, (f2 - 1) * f1)
    G_cr = Fq / (Fq + f2 - 1)
    S2 = s2.mean()
    sb = math.sqrt(S2 / (N * p))
    tk = np.abs(b) / sb
    t_cr = stats.t.ppf(0.975, N * (p - 1))
    sig = tk > t_cr
    yhat = X[:, sig] @ b[sig]
    d = int(sig.sum())
    out = {"name": name, "N": N, "p": p, "ybar": ybar.tolist(), "s2": s2.tolist(), "b": b.tolist(),
           "G": G, "G_cr": G_cr, "S2": S2, "sb": sb, "t": tk.tolist(), "t_cr": t_cr, "sig": sig.tolist(),
           "yhat": yhat.tolist(), "d": d}
    if d < N:
        S2ad = p / (N - d) * ((ybar - yhat) ** 2).sum()
        F = S2ad / S2
        F_cr = stats.f.ppf(0.95, N - d, N * (p - 1))
        out.update({"S2ad": S2ad, "F": F, "F_cr": F_cr})
    # рівняння в натуральних змінних (лише лінійні члени та значущі взаємодії)
    return out


R["plan"] = {"factors": FACT, "plan": plan, "X": X.tolist(), "cols": cols,
             "natural": [params_for(x)[1] for x in plan]}
R["regP"] = regression(Y, "P")
R["regQ"] = regression(Q, "Q")
R["Y"], R["Q"] = Y.tolist(), Q.tolist()

# =========================================================================
# 6.3 ДИСПЕРСІЙНИЙ АНАЛІЗ: кількість постів у філіях A і B (якісні фактори)
# =========================================================================
P_AN = P_RUNS
cells = {}
for ca, cb in itertools.product((1, 2), (1, 2)):
    p = BASE.with_(channels={"A": ca, "B": cb})
    cells[(ca, cb)] = [run_petri(p, seed=20_000 + 10 * ca + 100 * cb + s).q_shift for s in range(P_AN)]
y = np.array([[cells[(a, b)] for b in (1, 2)] for a in (1, 2)])  # [A][B][rep]
a_, b_, n_ = y.shape
gm = y.mean()
mA, mB, mAB = y.mean((1, 2)), y.mean((0, 2)), y.mean(2)
SSA = b_ * n_ * ((mA - gm) ** 2).sum()
SSB = a_ * n_ * ((mB - gm) ** 2).sum()
SSAB = n_ * ((mAB - mA[:, None] - mB[None, :] + gm) ** 2).sum()
SSE = ((y - mAB[:, :, None]) ** 2).sum()
dfA, dfB, dfAB, dfE = a_ - 1, b_ - 1, (a_ - 1) * (b_ - 1), a_ * b_ * (n_ - 1)
MSE = SSE / dfE
anova = []
for nm, ss, df in (("Кількість постів у філії A", SSA, dfA), ("Кількість постів у філії B", SSB, dfB),
                   ("Взаємодія A×B", SSAB, dfAB)):
    F = (ss / df) / MSE
    anova.append({"src": nm, "SS": ss, "df": df, "MS": ss / df, "F": F, "F_cr": stats.f.ppf(.95, df, dfE),
                  "p": float(stats.f.sf(F, df, dfE))})
anova.append({"src": "Залишкова (випадкові причини)", "SS": SSE, "df": dfE, "MS": MSE})
R["anova"] = {"cells": {f"{a}{b}": ci(v) for (a, b), v in cells.items()}, "table": anova, "n": n_}
# однофакторний дисперсійний аналіз (лекція 11): кількість постів у філії C, q = 2 рівні
oneC = {c: [run_petri(BASE.with_(channels={"C": c}), seed=30_000 + 50 * c + s).q_shift for s in range(P_AN)]
        for c in (1, 2)}
g = np.array([oneC[1], oneC[2]])
gm1 = g.mean()
SSf = n_ * ((g.mean(1) - gm1) ** 2).sum()
SSr = ((g - g.mean(1)[:, None]) ** 2).sum()
k1, k2 = 1, 2 * (n_ - 1)
F1 = (SSf / k1) / (SSr / k2)
R["anova1"] = {"means": [float(v) for v in g.mean(1)], "SSf": SSf, "SSr": SSr, "k1": k1, "k2": k2,
               "Sf": SSf / k1, "Sr": SSr / k2, "F": F1, "F_cr": float(stats.f.ppf(.95, k1, k2))}
print("anova done", round(time.time() - t0, 1))

# =========================================================================
# 7. СЦЕНАРІЇ ДЛЯ ІНТЕРПРЕТАЦІЇ
# =========================================================================
scen = [("Базовий варіант (N = 10; пости 1/1/2)", BASE),
        ("Другий пост у філії A", BASE.with_(channels={"A": 2})),
        ("Другий пост у філії B", BASE.with_(channels={"B": 2})),
        ("Другі пости у філіях A і B", BASE.with_(channels={"A": 2, "B": 2})),
        ("Третій пост у філії C", BASE.with_(channels={"C": 3})),
        ("Прискорене навантаження в A і B (μ = 15 хв)", BASE.with_(load_mean={"A": 15, "B": 15})),
        ("N = 8", BASE.with_(n_trucks=8)),
        ("N = 12", BASE.with_(n_trucks=12)),
        ("N = 12, другі пости в A і B", BASE.with_(n_trucks=12, channels={"A": 2, "B": 2}))]
R["scen"] = []
for name, p in scen:
    s = summary([run_petri(p, seed=40_000 + k) for k in range(P_RUNS)])
    R["scen"].append({"name": name, "N": p.n_trucks, **s})

# криві N для базової конфігурації та з другими постами в A і B
Ns2 = list(range(2, 25, 2))
curves = {}
for lab, extra in (("1/1/2", {}), ("2/2/2", {"channels": {"A": 2, "B": 2}})):
    curves[lab] = [summary([run_petri(BASE.with_(n_trucks=n, **extra), seed=50_000 + s) for s in range(K(8))])
                   for n in Ns2]
R["curves"] = {"N": Ns2, **curves}

# ймовірності станів постів навантаження (аналог станів E0...E8 з лекції)
net = build_petri(BASE, seed=60_000)
net.run(T_WARM + (5 if QUICK else 50) * T_RUN, T_WARM,
        state_fn=lambda n: (1 - n.places["FA"].tokens, 1 - n.places["FB"].tokens, 2 - n.places["FC"].tokens))
tot = sum(net.state_time.values())
R["states"] = sorted(([list(k), v / tot] for k, v in net.state_time.items()), key=lambda z: z[0])

R["meta"] = {"T_RUN": T_RUN, "T_WARM": T_WARM, "quick": QUICK, "elapsed": time.time() - t0}
(OUT / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("all done", round(time.time() - t0, 1))
