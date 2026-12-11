"""Модель транспортного цеху, який обслуговує три філії (варіант 28).

Дві незалежні реалізації однієї концептуальної моделі:
  * build_petri()/run_petri() - мережа Петрі з часовими затримками (основна);
  * run_events() - подієва модель замкненої мережі масового обслуговування
    (використовується для верифікації основної моделі).

Одиниця модельного часу - хвилина.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field, replace

import numpy as np

from petri import PetriNet, Place, Transition, const, uniform

BRANCHES = ("A", "B", "C")
NEXT = {"A": "B", "B": "C", "C": "A"}


@dataclass(frozen=True)
class Params:
    n_trucks: int = 10                                  # N - кількість вантажівок
    channels: dict = field(default_factory=lambda: {"A": 1, "B": 1, "C": 2})
    load_mean: dict = field(default_factory=lambda: {"A": 20.0, "B": 20.0, "C": 13.0})
    load_half: dict = field(default_factory=lambda: {"A": 3.0, "B": 5.0, "C": 3.0})
    travel: dict = field(default_factory=lambda: {"A": 20.0, "B": 30.0, "C": 20.0})  # X -> NEXT[X]
    unload: float = 3.0

    def with_(self, **kw) -> "Params":
        """Копія з частково зміненими словниками/значеннями."""
        d = {}
        for k, v in kw.items():
            cur = getattr(self, k)
            d[k] = {**cur, **v} if isinstance(cur, dict) else v
        return replace(self, **d)


BASE = Params()


@dataclass
class Result:
    T: float                      # тривалість спостереження, хв
    util: dict                    # коефіцієнт завантаження постів навантаження
    loads: dict                   # кількість навантажень у філіях
    skips: dict                   # кількість пропусків навантаження
    on_road: float                # середня кількість вантажівок у дорозі
    unloading: float              # середня кількість вантажівок на розвантаженні
    deliveries: int               # кількість доставлених вантажів (завершених розвантажень)

    @property
    def p_skip(self) -> dict:
        return {x: self.skips[x] / max(1, self.skips[x] + self.loads[x]) for x in BRANCHES}

    @property
    def p_skip_total(self) -> float:
        s, l = sum(self.skips.values()), sum(self.loads.values())
        return s / max(1, s + l)

    @property
    def q_shift(self) -> float:
        """Продуктивність: кількість доставлених вантажів за 8-годинну зміну."""
        return self.deliveries / self.T * 480.0

    @property
    def empty_share(self) -> float:
        """Частка порожніх перегонів (=частка пропусків навантаження)."""
        return self.p_skip_total


# ---------------------------------------------------------------------------
# Мережа Петрі
# ---------------------------------------------------------------------------
def build_petri(p: Params = BASE, seed: int | None = None, start: str = "A") -> PetriNet:
    places, trs = [], []
    for x in BRANCHES:
        y = NEXT[x]
        places += [
            Place(f"R{x}", p.n_trucks if x == start else 0, f"порожні вантажівки у філії {x} очікують рішення"),
            Place(f"F{x}", p.channels[x], f"вільні пости навантаження філії {x}"),
            Place(f"L{x}", 0, f"навантажена вантажівка виїжджає з філії {x}"),
            Place(f"E{x}", 0, f"порожня вантажівка виїжджає з філії {x}"),
            Place(f"U{y}", 0, f"навантажена вантажівка прибула у філію {y}"),
        ]
        trs += [
            Transition(f"Load{x}", {f"R{x}": 1, f"F{x}": 1}, {f"L{x}": 1, f"F{x}": 1},
                       uniform(p.load_mean[x], p.load_half[x]), priority=1,
                       title=f"навантаження у філії {x}"),
            Transition(f"Skip{x}", {f"R{x}": 1}, {f"E{x}": 1}, const(0.0), priority=0,
                       title=f"пропуск навантаження у філії {x}"),
            Transition(f"TL{x}{y}", {f"L{x}": 1}, {f"U{y}": 1}, const(p.travel[x]),
                       title=f"переїзд {x}→{y} з вантажем"),
            Transition(f"TE{x}{y}", {f"E{x}": 1}, {f"R{y}": 1}, const(p.travel[x]),
                       title=f"переїзд {x}→{y} без вантажу"),
            Transition(f"Unl{y}", {f"U{y}": 1}, {f"R{y}": 1}, const(p.unload),
                       title=f"розвантаження у філії {y}"),
        ]
    return PetriNet(places, trs, seed)


def petri_result(net: PetriNet, p: Params) -> Result:
    t = net.t
    T = t - net.places["FA"]._t_start
    util = {x: 1 - net.places[f"F{x}"].mean(t) / p.channels[x] for x in BRANCHES}
    on_road = sum(net.tr[f"T{k}{x}{NEXT[x]}"].mean_inside(t) for x in BRANCHES for k in "LE")
    unl = sum(net.tr[f"Unl{x}"].mean_inside(t) for x in BRANCHES)
    return Result(T=T, util=util,
                  loads={x: net.tr[f"Load{x}"].n_in for x in BRANCHES},
                  skips={x: net.tr[f"Skip{x}"].n_in for x in BRANCHES},
                  on_road=on_road, unloading=unl,
                  deliveries=sum(net.tr[f"Unl{x}"].n_out for x in BRANCHES))


def run_petri(p: Params = BASE, T: float = 10_000.0, warmup: float = 1_000.0, seed: int | None = None) -> Result:
    net = build_petri(p, seed)
    net.run(warmup + T, warmup)
    return petri_result(net, p)


# ---------------------------------------------------------------------------
# Подієва модель замкненої ММО (незалежна реалізація для верифікації)
# ---------------------------------------------------------------------------
ARRIVE, UNLOAD_END, LOAD_END = 0, 1, 2


def run_events(p: Params = BASE, T: float = 10_000.0, warmup: float = 1_000.0,
               seed: int | None = None, start: str = "A") -> Result:
    rng = np.random.default_rng(seed)
    fel: list = []           # список майбутніх подій (час, номер, тип, філія, навантажена?)
    seq = 0

    def schedule(time, kind, x, loaded=False):
        nonlocal seq
        heapq.heappush(fel, (time, seq, kind, x, loaded))
        seq += 1

    busy = {x: 0 for x in BRANCHES}
    area_busy = {x: 0.0 for x in BRANCHES}
    on_road = unloading = 0
    area_road = area_unl = 0.0
    loads = {x: 0 for x in BRANCHES}
    skips = {x: 0 for x in BRANCHES}
    deliveries = 0
    t_last = 0.0
    t_end = warmup + T
    counting = warmup <= 0

    def advance(t_new):
        nonlocal t_last, area_road, area_unl
        if counting:
            dt = t_new - t_last
            for x in BRANCHES:
                area_busy[x] += busy[x] * dt
            area_road += on_road * dt
            area_unl += unloading * dt
        t_last = t_new

    def decide(t, x):
        """Порожня вантажівка у філії x: навантажитись або проїхати далі."""
        nonlocal on_road
        if busy[x] < p.channels[x]:
            busy[x] += 1
            if counting:
                loads[x] += 1
            h = p.load_half[x]
            schedule(t + (rng.uniform(p.load_mean[x] - h, p.load_mean[x] + h) if h else p.load_mean[x]),
                     LOAD_END, x)
        else:
            if counting:
                skips[x] += 1
            on_road += 1
            schedule(t + p.travel[x], ARRIVE, NEXT[x], False)

    for _ in range(p.n_trucks):
        schedule(0.0, ARRIVE, start, False)

    while fel:
        t, _, kind, x, loaded = fel[0]
        if not counting and t >= warmup:
            advance(warmup)
            counting = True
            area_busy = {k: 0.0 for k in BRANCHES}
            area_road = area_unl = 0.0
        if t > t_end:
            break
        heapq.heappop(fel)
        advance(t)
        if kind == ARRIVE:
            if t > 0:
                on_road -= 1
            if loaded:
                unloading += 1
                schedule(t + p.unload, UNLOAD_END, x)
            else:
                decide(t, x)
        elif kind == UNLOAD_END:
            unloading -= 1
            if counting:
                deliveries += 1
            decide(t, x)
        else:  # LOAD_END
            busy[x] -= 1
            on_road += 1
            schedule(t + p.travel[x], ARRIVE, NEXT[x], True)
    advance(t_end)
    return Result(T=T, util={x: area_busy[x] / T / p.channels[x] for x in BRANCHES},
                  loads=loads, skips=skips, on_road=area_road / T, unloading=area_unl / T,
                  deliveries=deliveries)
