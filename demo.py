"""Коротка демонстрація моделі (для захисту): структура мережі Петрі,
верифікація трьома способами і прогін реалістичної моделі з параметрами
з командного рядка.

Приклади:
  python demo.py                       # поточне правило (T_wait = 0)
  python demo.py --t-wait 25           # водій чекає на пост до 25 хв
  python demo.py --t-wait 25 --posts-ab 2 --trucks 12 --runs 10
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from realistic import RParams, run
from transport import BASE, build_petri, run_events, run_petri


def ci(a):
    a = np.asarray(a, float)
    from scipy import stats
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else 0.0
    return f"{a.mean():7.2f} ± {h:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--t-wait", type=float, default=0.0, help="макс. очікування на пост, хв (inf — без обмеження)")
    ap.add_argument("--trucks", type=int, default=10, help="кількість вантажівок N")
    ap.add_argument("--posts-ab", type=int, default=1, help="кількість постів у філіях A і B")
    ap.add_argument("--days", type=float, default=60.0, help="тривалість прогону, діб")
    ap.add_argument("--runs", type=int, default=5, help="кількість прогонів")
    a = ap.parse_args()
    t0 = time.time()

    print("=" * 72)
    print("1. Мережа Петрі базової постановки (transport.build_petri)")
    net = build_petri(BASE, seed=0)
    marked = {k: p.tokens for k, p in net.places.items() if p.tokens}
    print(f"   позицій: {len(net.places)}, переходів: {len(net.transitions)}, початкове маркування: {marked}")

    print("\n2. Детермінований тест: 1 вантажівка, без розкиду (цикл 20+20+13 + 20+30+20 + 3·3 = 132 хв)")
    det = BASE.with_(n_trucks=1, load_half={"A": 0, "B": 0, "C": 0})
    rp, re_ = run_petri(det, T=13_200, warmup=0, seed=1), run_events(det, T=13_200, warmup=0, seed=1)
    print(f"   вантажів за зміну: очікується {3 * 480 / 132:.4f}; мережа Петрі {rp.q_shift:.4f}; "
          f"подієва модель {re_.q_shift:.4f}")
    print(f"   завантаження поста A: очікується {20 / 132:.4f}; мережа Петрі {rp.util['A']:.4f}; "
          f"подієва модель {re_.util['A']:.4f}")

    print("\n3. Дві незалежні реалізації базової моделі зі спільними випадковими числами (5 прогонів)")
    diff = max(abs(run_petri(seed=s).q_shift - run_events(seed=s).q_shift) for s in range(5))
    r0 = run_petri(seed=0)
    print(f"   Q = {r0.q_shift:.2f} вантажів/зміну, P(пропуск) = {r0.p_skip_total:.3f}; "
          f"макс. різниця Петрі vs ММО: {diff:.2e}")

    tw = a.t_wait
    p = RParams().with_(t_wait=tw, n_trucks=a.trucks, posts={"A": a.posts_ab, "B": a.posts_ab})
    print(f"\n4. Реалістична модель (realistic.py): T_wait = {tw:g} хв, N = {a.trucks}, "
          f"пости A/B/C = {a.posts_ab}/{a.posts_ab}/2, {a.runs} прогонів по {a.days:g} діб")
    rs = [run(p, a.days, 3.0, seed=4000 + s) for s in range(a.runs)]
    print(f"   Q, вантажів/добу       {ci([r['q_day'] for r in rs])}")
    print(f"   частка порожніх рейсів {ci([100 * r['empty_share'] for r in rs])} %")
    print(f"   середнє очікування     {ci([r['wait_mean'] for r in rs])} хв")
    print(f"   відмов вантажівок      {ci([r['truck_failures_day'] for r in rs])} за добу")
    print(f"   тривога в роб. час     {ci([100 * r['alert_share_open'] for r in rs])} %")
    print(f"\nЧас виконання: {time.time() - t0:.1f} с")
    print("=" * 72)


if __name__ == "__main__":
    main()
