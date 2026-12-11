"""Імітаційна модель мережі Петрі з часовими затримками.

Підтримує:
  * багатоканальні переходи (у переході одночасно може бути кілька маркерів);
  * конфліктні переходи: розв'язання за пріоритетом, а серед переходів
    з однаковим пріоритетом - за заданими ймовірностями або рівноймовірно;
  * збирання статистики: середнє (зважене за часом) маркування позицій,
    середня кількість маркерів у переходах, кількість запусків переходів.

Модельний час просувається за принципом найближчої події: з усіх моментів
виходу маркерів з переходів вибирається найменший.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

Delay = Callable[[np.random.Generator], float]


def const(value: float) -> Delay:
    """Детермінована затримка."""
    return lambda rng: value


def uniform(mean: float, half: float) -> Delay:
    """Затримка mean ± half, рівномірно розподілена на [mean-half; mean+half]."""
    if half == 0:
        return const(mean)
    return lambda rng: rng.uniform(mean - half, mean + half)


def expon(mean: float) -> Delay:
    """Експоненційно розподілена затримка із заданим середнім."""
    return lambda rng: rng.exponential(mean)


@dataclass
class Place:
    name: str
    tokens: int = 0
    title: str = ""
    # статистика
    _area: float = 0.0
    _t_last: float = 0.0
    _t_start: float = 0.0
    max_tokens: int = 0

    def update(self, t: float) -> None:
        self._area += self.tokens * (t - self._t_last)
        self._t_last = t

    def reset_stats(self, t: float) -> None:
        self._area, self._t_last, self._t_start = 0.0, t, t
        self.max_tokens = self.tokens

    def mean(self, t: float) -> float:
        span = t - self._t_start
        return (self._area + self.tokens * (t - self._t_last)) / span if span > 0 else float(self.tokens)


@dataclass
class Transition:
    name: str
    inputs: dict[str, int]
    outputs: dict[str, int]
    delay: Delay = field(default_factory=lambda: const(0.0))
    priority: int = 0
    prob: float | None = None
    channels: int | None = None  # None - необмежена кількість каналів
    title: str = ""
    out_times: list[float] = field(default_factory=list)  # купа моментів виходу
    n_in: int = 0
    n_out: int = 0
    _area: float = 0.0
    _t_last: float = 0.0
    _t_start: float = 0.0

    def update(self, t: float) -> None:
        self._area += len(self.out_times) * (t - self._t_last)
        self._t_last = t

    def reset_stats(self, t: float) -> None:
        self._area, self._t_last, self._t_start = 0.0, t, t
        self.n_in = self.n_out = 0

    def mean_inside(self, t: float) -> float:
        span = t - self._t_start
        return (self._area + len(self.out_times) * (t - self._t_last)) / span if span > 0 else 0.0

    @property
    def t_out(self) -> float:
        return self.out_times[0] if self.out_times else math.inf


class PetriNet:
    def __init__(self, places: list[Place], transitions: list[Transition], seed: int | None = None):
        self.places = {p.name: p for p in places}
        self.transitions = list(transitions)
        self.tr = {t.name: t for t in transitions}
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        for tr in self.transitions:
            for p in list(tr.inputs) + list(tr.outputs):
                if p not in self.places:
                    raise KeyError(f"{tr.name}: невідома позиція {p}")
        self.observers: list[Callable[["PetriNet"], None]] = []

    # --- умова запуску ---------------------------------------------------
    def is_enabled(self, tr: Transition) -> bool:
        if tr.channels is not None and len(tr.out_times) >= tr.channels:
            return False
        return all(self.places[p].tokens >= k for p, k in tr.inputs.items())

    def _choose(self, enabled: list[Transition]) -> Transition:
        """Розв'язання конфлікту: спершу пріоритет, далі ймовірність."""
        top = max(t.priority for t in enabled)
        group = [t for t in enabled if t.priority == top]
        if len(group) == 1:
            return group[0]
        if all(t.prob is not None for t in group):
            w = np.array([t.prob for t in group], dtype=float)
            return group[self.rng.choice(len(group), p=w / w.sum())]
        return group[self.rng.integers(len(group))]

    # --- вхід і вихід маркерів ---------------------------------------------
    def _enter(self, tr: Transition) -> None:
        for p, k in tr.inputs.items():
            self.places[p].update(self.t)
            self.places[p].tokens -= k
        tr.update(self.t)
        heapq.heappush(tr.out_times, self.t + max(0.0, tr.delay(self.rng)))
        tr.n_in += 1

    def _exit(self, tr: Transition) -> None:
        tr.update(self.t)
        heapq.heappop(tr.out_times)
        for p, k in tr.outputs.items():
            pl = self.places[p]
            pl.update(self.t)
            pl.tokens += k
            pl.max_tokens = max(pl.max_tokens, pl.tokens)
        tr.n_out += 1

    def _fire_all_enabled(self) -> None:
        """Запуск переходів доти, доки виконується умова запуску хоча б одного."""
        while True:
            enabled = [t for t in self.transitions if self.is_enabled(t)]
            if not enabled:
                return
            self._enter(self._choose(enabled))

    # --- основний цикл ------------------------------------------------------
    def reset_stats(self) -> None:
        for p in self.places.values():
            p.reset_stats(self.t)
        for tr in self.transitions:
            tr.reset_stats(self.t)

    def run(self, t_end: float, t_warmup: float = 0.0,
            probe: Callable[["PetriNet"], None] | None = None, probe_step: float | None = None,
            state_fn: Callable[["PetriNet"], object] | None = None) -> None:
        """Імітація до моменту t_end; статистика збирається після t_warmup.

        state_fn - функція стану мережі; якщо задана, у self.state_time
        накопичується час перебування мережі в кожному стані (після розігріву).
        """
        self.reset_stats()
        self.state_time: dict = {}
        warm_done = t_warmup <= 0
        next_probe = probe_step if probe_step else math.inf
        self._fire_all_enabled()
        while True:
            t_min, j_min = math.inf, None
            for tr in self.transitions:
                if tr.t_out < t_min:
                    t_min, j_min = tr.t_out, tr
            if j_min is None:
                break
            # точки спостереження і завершення розігріву до наступної події
            while next_probe <= min(t_min, t_end):
                self.t = next_probe
                probe(self)
                next_probe += probe_step
            if not warm_done and t_min >= t_warmup:
                self.t = max(self.t, t_warmup)
                self.reset_stats()
                warm_done = True
            t_next = min(t_min, t_end)
            if state_fn is not None and warm_done and t_next > self.t:
                key = state_fn(self)
                self.state_time[key] = self.state_time.get(key, 0.0) + t_next - self.t
            if t_min > t_end:
                break
            self.t = t_min
            self._exit(j_min)
            self._fire_all_enabled()
        self.t = t_end
