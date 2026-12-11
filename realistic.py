"""Реалістична імітаційна модель транспортного цеху, що обслуговує три філії.

Подієва модель замкненої мережі масового обслуговування (об'єктний підхід):
модельний час просувається за принципом найближчої події, список майбутніх
подій - купа (heapq). Одиниця часу - хвилина, t = 0 - понеділок 00:00.

Порівняно з базовою постановкою (лекція 10) враховано «погані» випадки:
  1. обмежене очікування на зайнятий пост: водій чекає не довше T_wait хв
     робочого часу, після чого їде далі порожнім (T_wait = 0 - базова постановка);
  2. відмови вантажівок під час руху і ремонт в одній ремонтній майстерні з чергою;
  3. відмови обладнання постів навантаження з відновленням;
  4. випадковий час переїзду і затори;
  5. повітряні тривоги (відтворення реальної послідовності тривог у Києві):
     під час тривоги навантаження/розвантаження не починаються, а ті, що йдуть,
     призупиняються і продовжуються після відбою; рух вантажівок триває;
  6. робочий графік філій 08:00-20:00: уночі вантаж не обробляється
     і вантажівки не вирушають у рейс.
Кожен випадок можна вимкнути, тоді модель зводиться до базової.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

BR = ("A", "B", "C")
NEXT = {"A": "B", "B": "C", "C": "A"}
DAY = 1440.0
ALERTS_CSV = Path(__file__).parent / "data" / "alerts_kyiv_2025-11-28_2026-11-27.csv"


@dataclass(frozen=True)
class RParams:
    n_trucks: int = 10
    posts: dict = field(default_factory=lambda: {"A": 1, "B": 1, "C": 2})
    load_mean: dict = field(default_factory=lambda: {"A": 20.0, "B": 20.0, "C": 13.0})
    load_half: dict = field(default_factory=lambda: {"A": 3.0, "B": 5.0, "C": 3.0})
    travel: dict = field(default_factory=lambda: {"A": 20.0, "B": 30.0, "C": 20.0})
    unload: tuple = (2.0, 3.0, 6.0)          # трикутний розподіл (min, mode, max)
    t_wait: float = 0.0                      # макс. очікування на пост, хв (math.inf - без обмеження)
    # 2. відмови вантажівок
    truck_failures: bool = True
    truck_mtbf: float = 6000.0               # середнє напрацювання на відмову, хв руху (~100 год)
    repair: tuple = (120.0, 240.0, 600.0)    # евакуація + ремонт, трикутний, хв
    workshops: int = 1
    # 3. відмови постів
    post_failures: bool = True
    post_mtbf: float = 7200.0                # середній час між відмовами поста, хв
    post_repair: tuple = (30.0, 120.0)       # рівномірний, хв
    # 4. дорога
    travel_noise: bool = True                # трикутний (0.85μ, μ, 1.4μ)
    jam_prob: float = 0.05
    jam_delay: tuple = (30.0, 90.0)
    # 5. тривоги
    alerts: str = "kyiv"                     # "kyiv" - реальна послідовність; "none"
    alert_scale: float = 1.0                 # >1 - частіші тривоги (стискання інтервалів між ними)
    # 6. графік
    hours: tuple | None = (8.0, 20.0)        # None - цілодобово

    def with_(self, **kw) -> "RParams":
        d = {}
        for k, v in kw.items():
            cur = getattr(self, k)
            d[k] = {**cur, **v} if isinstance(cur, dict) else v
        return replace(self, **d)

    @classmethod
    def base(cls) -> "RParams":
        """Базова постановка (лекція 10): усі погані випадки вимкнено."""
        return cls(unload=(3.0, 3.0, 3.0), truck_failures=False, post_failures=False, travel_noise=False,
                   jam_prob=0.0, alerts="none", hours=None)


_ALERTS = None


def alert_trace():
    """Реальні тривоги в Києві за 12 міс.: масив (start, end) у хв київського часу
    від 2025-11-28 00:00 (зберігається прив'язка до часу доби)."""
    global _ALERTS
    if _ALERTS is None:
        import pandas as pd
        a = pd.read_csv(ALERTS_CSV, parse_dates=["s", "f"])
        loc = lambda c: a[c].dt.tz_convert("Europe/Kyiv").dt.tz_localize(None)
        t0 = pd.Timestamp("2025-11-28")
        s = ((loc("s") - t0).dt.total_seconds() / 60).to_numpy()
        f = ((loc("f") - t0).dt.total_seconds() / 60).to_numpy()
        _ALERTS = (np.c_[s, f], 365 * DAY)
    return _ALERTS


class Activity:
    """Тривала дія, яку можна призупинити (тривога, ніч, поломка поста) і продовжити."""
    __slots__ = ("remaining", "end", "token", "kind", "obj", "paused_by")

    def __init__(self, duration, kind, obj):
        self.remaining, self.end, self.token, self.kind, self.obj = duration, None, None, kind, obj
        self.paused_by = set()


@dataclass
class Truck:
    id: int
    loaded: bool = False
    to_fail: float = math.inf        # залишок напрацювання до відмови, хв руху
    state: str = "parked"
    wait_since: float = 0.0
    renege: Activity | None = None
    where: str = "A"


@dataclass
class Post:
    up: bool = True
    truck: Truck | None = None
    act: Activity | None = None


class Branch:
    def __init__(self, name, n_posts):
        self.name = name
        self.posts = [Post() for _ in range(n_posts)]
        self.queue: deque[Truck] = deque()        # очікують навантаження
        self.unloading: list[Activity] = []
        self.unload_wait: deque[Truck] = deque()  # чекають можливості розвантажитись (ніч/тривога)
        self.depart_wait: deque[Truck] = deque()  # чекають відкриття, щоб вирушити


class Sim:
    def __init__(self, p: RParams, seed: int | None = None):
        self.p, self.rng = p, np.random.default_rng(seed)
        self.t, self.fel, self.seq = 0.0, [], 0
        self.b = {x: Branch(x, p.posts[x]) for x in BR}
        self.open = p.hours is None
        self.alert = False
        self.trucks = [Truck(i, where="A") for i in range(p.n_trucks)]
        self.shop_busy, self.shop_queue = 0, deque()
        # статистика
        self.counting = False
        self.st = dict(loads={x: 0 for x in BR}, skips={x: 0 for x in BR}, deliveries=0, departures=0,
                       empty_departures=0, waits=[], waits_loaded=[], truck_failures=0, post_failures=0,
                       lost_cargo=0, jams=0)
        self.area = dict(busy={x: 0.0 for x in BR}, up={x: 0.0 for x in BR}, queue={x: 0.0 for x in BR},
                         repair=0.0, road=0.0, open_time=0.0, alert_time=0.0, work_time=0.0)
        self.t_last, self.t_count0 = 0.0, 0.0
        self.wclock = 0.0
        self.on_road = 0
        self.in_repair = 0

    # ---------------------------------------------------------- події ----
    def at(self, time, fn, *args):
        self.seq += 1
        heapq.heappush(self.fel, (time, self.seq, fn, args))
        return self.seq

    def tri(self, a, m, b):
        return a if a == b else self.rng.triangular(a, m, b)

    def can_work(self):
        return self.open and not self.alert

    # ----------------------------------------------------- статистика ----
    def _acc(self, t):
        dt = t - self.t_last
        if self.can_work():
            self.wclock += dt     # годинник робочого часу (без ночі й тривог)
        if self.counting and dt > 0:
            A = self.area
            for x in BR:
                br = self.b[x]
                # корисна робота поста: є вантажівка і навантаження не призупинене
                A["busy"][x] += dt * sum(1 for q in br.posts if q.act is not None and not q.act.paused_by)
                A["up"][x] += dt * sum(1 for q in br.posts if q.up)
                A["queue"][x] += dt * len(br.queue)
            A["repair"] += dt * self.in_repair
            A["road"] += dt * self.on_road
            A["open_time"] += dt * self.open
            A["alert_time"] += dt * self.alert
            A["work_time"] += dt * self.can_work()
        self.t_last = t

    def start_counting(self):
        self._acc(self.t)
        self.counting = True
        self.t_count0 = self.t

    # ------------------------------------------- призупинювані дії ----
    def act_start(self, act, blocked):
        if blocked:
            act.paused_by.add("block")
        else:
            act.end = self.t + act.remaining
            act.token = self.at(act.end, self._act_done, act)

    def act_pause(self, act, why):
        if not act.paused_by and act.end is not None:
            act.remaining = max(0.0, act.end - self.t)
            act.token = None
        act.paused_by.add(why)

    def act_resume(self, act, why):
        act.paused_by.discard(why)
        if not act.paused_by and act.token is None:
            act.end = self.t + act.remaining
            act.token = self.at(act.end, self._act_done, act)

    def _act_done(self, act):
        if act.token is None or act.paused_by:
            return  # подію скасовано
        act.token = None
        {"load": self._load_done, "unload": self._unload_done, "renege": self._renege}[act.kind](act.obj)

    # ---------------------------------------------- стан «можна працювати» ----
    def _work_changed(self):
        ok = self.can_work()
        for br in self.b.values():
            acts = [q.act for q in br.posts if q.act] + list(br.unloading) + [tr.renege for tr in br.queue if tr.renege]
            for a in acts:
                (self.act_resume if ok else self.act_pause)(a, "env")
        if ok:
            for br in self.b.values():
                while br.unload_wait:
                    self._begin_unload(br, br.unload_wait.popleft())
                self._serve(br)
        if self.open:
            for br in self.b.values():
                while br.depart_wait:
                    self._depart(br, br.depart_wait.popleft(), from_wait=True)

    def _open(self):
        self.open = True
        self._work_changed()
        h0, h1 = self.p.hours
        self.at(self.t + (h1 - h0) * 60, self._close)

    def _close(self):
        self.open = False
        self._work_changed()
        h0, h1 = self.p.hours
        self.at(self.t + DAY - (h1 - h0) * 60, self._open)

    def _alert_on(self):
        self.alert = True
        self._work_changed()

    def _alert_off(self):
        self.alert = False
        self._work_changed()

    # ------------------------------------------------- рух вантажівок ----
    def _arrive(self, tr: Truck, x: str):
        self.on_road -= 1
        tr.where = x
        br = self.b[x]
        if tr.loaded:
            if self.can_work():
                self._begin_unload(br, tr)
            else:
                br.unload_wait.append(tr)
        else:
            self._want_load(br, tr)

    def _begin_unload(self, br, tr):
        act = Activity(self.tri(*self.p.unload), "unload", (br, tr))
        br.unloading.append(act)
        self.act_start(act, not self.can_work())

    def _unload_done(self, obj):
        br, tr = obj
        br.unloading = [a for a in br.unloading if a.obj is not obj]
        tr.loaded = False
        if self.counting:
            self.st["deliveries"] += 1
        self._want_load(br, tr)

    def _want_load(self, br, tr):
        self._acc(self.t)
        tr.wait_since = self.wclock
        free = self._free_post(br)
        if free is not None and self.can_work():
            self._begin_load(br, free, tr)
            return
        if self.p.t_wait <= 0 and self.open:
            if self.counting:
                self.st["skips"][br.name] += 1
            self._depart(br, tr)
            return
        br.queue.append(tr)
        if math.isfinite(self.p.t_wait):
            tr.renege = Activity(self.p.t_wait, "renege", (br, tr))
            self.act_start(tr.renege, not self.can_work())

    def _free_post(self, br):
        for q in br.posts:
            if q.up and q.truck is None:
                return q
        return None

    def _serve(self, br):
        while br.queue and self.can_work():
            q = self._free_post(br)
            if q is None:
                return
            tr = br.queue.popleft()
            if tr.renege:
                tr.renege.token = None
                tr.renege.paused_by.add("cancel")
                tr.renege = None
            self._begin_load(br, q, tr)
        # базовий режим без черги: після відкриття або відбою зайвим нема чого чекати
        if self.p.t_wait <= 0 and self.can_work():
            while br.queue:
                tr = br.queue.popleft()
                if self.counting:
                    self.st["skips"][br.name] += 1
                self._depart(br, tr)

    def _begin_load(self, br, post, tr):
        if self.counting:
            self._acc(self.t)
            self.st["waits"].append(self.wclock - tr.wait_since)
            self.st["loads"][br.name] += 1
        post.truck = tr
        x = br.name
        post.act = Activity(self.rng.uniform(self.p.load_mean[x] - self.p.load_half[x],
                                             self.p.load_mean[x] + self.p.load_half[x]), "load", (br, post))
        self.act_start(post.act, not self.can_work() or not post.up)
        if not post.up:
            post.act.paused_by.add("down")

    def _load_done(self, obj):
        br, post = obj
        tr = post.truck
        post.truck, post.act = None, None
        tr.loaded = True
        self._depart(br, tr)
        self._serve(br)

    def _renege(self, obj):
        br, tr = obj
        if tr in br.queue:
            br.queue.remove(tr)
            tr.renege = None
            if self.counting:
                self.st["skips"][br.name] += 1
                self._acc(self.t)
                self.st["waits"].append(self.wclock - tr.wait_since)
            self._depart(br, tr)

    def _depart(self, br, tr, from_wait=False):
        if not self.open:
            br.depart_wait.append(tr)
            return
        if self.counting:
            self.st["departures"] += 1
            self.st["empty_departures"] += (not tr.loaded)
        x = br.name
        mu = self.p.travel[x]
        d = self.tri(0.85 * mu, mu, 1.4 * mu) if self.p.travel_noise else mu
        if self.p.jam_prob and self.rng.random() < self.p.jam_prob:
            d += self.rng.uniform(*self.p.jam_delay)
            if self.counting:
                self.st["jams"] += 1
        self.on_road += 1
        if self.p.truck_failures and tr.to_fail < d:
            self.at(self.t + tr.to_fail, self._truck_fail, tr)
            return
        tr.to_fail -= d
        self.at(self.t + d, self._arrive, tr, NEXT[x])

    # ------------------------------------------------- відмови ----
    def _truck_fail(self, tr):
        self.on_road -= 1
        if self.counting:
            self.st["truck_failures"] += 1
            self.st["lost_cargo"] += tr.loaded
        tr.loaded = False
        self.in_repair += 1
        if self.shop_busy < self.p.workshops:
            self._start_repair(tr)
        else:
            self.shop_queue.append(tr)

    def _start_repair(self, tr):
        self.shop_busy += 1
        self.at(self.t + self.tri(*self.p.repair), self._repair_done, tr)

    def _repair_done(self, tr):
        self.shop_busy -= 1
        self.in_repair -= 1
        tr.to_fail = self.rng.exponential(self.p.truck_mtbf)
        if self.shop_queue:
            self._start_repair(self.shop_queue.popleft())
        # відремонтована вантажівка повертається порожньою на базу цеху (філія A)
        self.on_road += 1
        self._arrive(tr, "A")

    def _post_fail(self, br, post):
        if self.counting:
            self.st["post_failures"] += 1
        post.up = False
        if post.act:
            self.act_pause(post.act, "down")
        self.at(self.t + self.rng.uniform(*self.p.post_repair), self._post_fixed, br, post)

    def _post_fixed(self, br, post):
        post.up = True
        if post.act:
            self.act_resume(post.act, "down")
        self.at(self.t + self.rng.exponential(self.p.post_mtbf), self._post_fail, br, post)
        self._serve(br)

    # ------------------------------------------------- запуск ----
    def run(self, days: float, warmup_days: float = 2.0):
        p = self.p
        T_end = (warmup_days + days) * DAY
        for tr in self.trucks:
            tr.to_fail = self.rng.exponential(p.truck_mtbf) if p.truck_failures else math.inf
        if p.hours is not None:
            self.at(p.hours[0] * 60, self._open)
        if p.post_failures:
            for br in self.b.values():
                for q in br.posts:
                    self.at(self.rng.exponential(p.post_mtbf), self._post_fail, br, q)
        if p.alerts == "kyiv":
            iv, span = alert_trace()
            off = self.rng.integers(0, 365) * DAY    # випадкова доба реального року (час доби збережено)
            k = p.alert_scale
            for s0, f0 in iv:
                for wrap in (0.0, span):             # циклічне повторення року
                    s = (s0 - off + wrap) / k
                    if 0 <= s < T_end:
                        self.at(s, self._alert_on)
                        self.at(s + (f0 - s0), self._alert_off)
        warm = warmup_days * DAY
        self.at(warm, self.start_counting)
        for tr in self.trucks:   # усі вантажівки стоять порожні у філії A
            self.on_road += 1
            self.at(0.0, self._arrive, tr, "A")
        while self.fel:
            t, _, fn, args = heapq.heappop(self.fel)
            if t > T_end:
                break
            self._acc(t)
            self.t = t
            fn(*args)
        self._acc(T_end)
        self.t = T_end
        return self.result(days)

    def result(self, days):
        st, A, p = self.st, self.area, self.p
        T = days * DAY
        dep = max(1, st["departures"])
        waits = np.array(st["waits"]) if st["waits"] else np.zeros(1)
        loads, skips = sum(st["loads"].values()), sum(st["skips"].values())
        return {
            "q_day": st["deliveries"] / days,
            "empty_share": st["empty_departures"] / dep,
            "p_skip": skips / max(1, loads + skips),
            "wait_mean": float(waits.mean()),
            "wait_p90": float(np.quantile(waits, .9)),
            "util": {x: A["busy"][x] / max(1e-9, A["work_time"]) / p.posts[x] for x in BR},
            "post_avail": {x: A["up"][x] / T / p.posts[x] for x in BR},
            "queue": {x: A["queue"][x] / T for x in BR},
            "fleet_avail": 1 - A["repair"] / T / p.n_trucks,
            "alert_share_open": A["open_time"] and (A["open_time"] - A["work_time"]) / A["open_time"],
            "truck_failures_day": st["truck_failures"] / days,
            "lost_cargo_day": st["lost_cargo"] / days,
            "post_failures_day": st["post_failures"] / days,
            "jams_day": st["jams"] / days,
            "on_road": A["road"] / T,
        }


def run(p: RParams = RParams(), days: float = 60.0, warmup: float = 3.0, seed: int | None = None) -> dict:
    return Sim(p, seed).run(days, warmup)


def daily_deliveries(args) -> np.ndarray:
    """Кількість доставлених вантажів за кожну добу від t = 0 (для визначення перехідного періоду)."""
    p, days, seed = args
    sim = Sim(p, seed)
    times = []
    orig = sim._unload_done

    def hook(obj):
        times.append(sim.t)
        orig(obj)
    sim._unload_done = hook
    sim.run(days, 0.0)
    return np.histogram(times, bins=np.arange(0, (days + 1) * DAY, DAY))[0]
