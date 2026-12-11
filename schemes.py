"""Структурні схеми пояснювальної записки в академічному стилі (чорно-білі,
шрифт із засічками, умовні позначення блок-схем за ДСТУ ISO 5807:2016).

Одиниця координат на всіх полотнах — 1 см друкованого рисунка, тому кегль
підписів однаковий на всіх рисунках.

Запуск:  python schemes.py [--out figures]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

from style import (FS, FS_S, GRAY, LW, arrow, canvas, data, decision, edge_point, label, place,
                   predefined, preparation, process, save, terminator, transition)

OUT = Path(__file__).parent / "figures"


def nm(base, idx=""):
    """Позначення елемента з нижнім індексом прямим шрифтом: U_A, Load_A тощо."""
    if not idx:
        return base if base.isascii() is False else rf"$\mathrm{{{base}}}$"
    return rf"$\mathrm{{{base}}}_{{\mathrm{{{idx}}}}}$"


def yes_no(ax, x, y, s, **kw):
    kw.setdefault("ha", "left"); kw.setdefault("va", "bottom")
    ax.text(x, y, s, fontsize=FS_S, **kw)


# ============================================================================
# Рис. 1.1 Структура транспортної системи
# ============================================================================
def fig_struct():
    fig, ax = canvas(13, (0, 13), (-0.6, 9.9))
    pos = {"A": (2.0, 1.7), "B": (11.0, 1.7), "C": (6.5, 7.6)}
    R = 0.85
    info = {"A": "1 пост навантаження\n" + r"$\mu_A$ = 20 ± 3 хв", "B": "1 пост навантаження\n" + r"$\mu_B$ = 20 ± 5 хв",
            "C": "2 пости навантаження\n" + r"$\mu_C$ = 13 ± 3 хв"}
    for x, (px, py) in pos.items():
        ax.add_patch(Circle((px, py), R, fc="white", ec="black", lw=1.0))
        ax.text(px, py, f"Філія {x}", ha="center", va="center", fontsize=FS)
        if x == "C":
            ax.text(px, py + R + 0.15, info[x] + "\nрозвантаження 3 хв", ha="center", va="bottom", fontsize=FS_S,
                    linespacing=1.2)
        else:
            ax.text(px, py - R - 0.15, info[x] + "\nрозвантаження 3 хв", ha="center", va="top", fontsize=FS_S,
                    linespacing=1.2)

    def edge(a, b, text, off):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        d = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        ax.add_patch(FancyArrowPatch((x0 + ux * (R + 0.08), y0 + uy * (R + 0.08)),
                                     (x1 - ux * (R + 0.08), y1 - uy * (R + 0.08)),
                                     arrowstyle="-|>", mutation_scale=10, lw=1.0, color="black",
                                     shrinkA=0, shrinkB=0))
        mx, my = (x0 + x1) / 2 - uy * off, (y0 + y1) / 2 + ux * off
        ax.text(mx, my, text, ha="center", va="center", fontsize=FS)

    edge("A", "B", r"$\mu_{AB}$ = 20 хв", -0.35)
    edge("B", "C", r"$\mu_{BC}$ = 30 хв", -0.95)
    edge("C", "A", r"$\mu_{CA}$ = 20 хв", -0.95)
    ax.text(6.5, 3.6, "N = 10 вантажівок\nрухаються по колу\nA → B → C → A", ha="center", va="center",
            fontsize=FS_S, style="italic", linespacing=1.25)
    save(fig, OUT / "fig_struct.png")


# ============================================================================
# Рис. 2.1 Концептуальна модель поведінки вантажівки у філії (блок-схема)
# ============================================================================
def fig_flow_r():
    fig, ax = canvas(13.4, (-0.6, 12.8), (0.3, 20.0))
    terminator(ax, 6.5, 19.4, 6.0, 0.8, "Прибуття вантажівки у філію X")
    decision(ax, 6.5, 17.7, 3.8, 1.4, "Навантажена?")
    decision(ax, 2.8, 15.5, 5.2, 1.9, "Філія працює\nі немає тривоги?", fs=FS_S)
    process(ax, 2.8, 13.4, 4.4, 1.0, "Розвантаження,\nTri(2; 3; 6) хв", fs=FS_S)
    decision(ax, 6.5, 11.3, 5.0, 1.8, "Є справний\nвільний пост?", fs=FS_S)
    process(ax, 2.6, 9.3, 4.6, 1.3, "Навантаження\n(пауза під час тривоги,\nуночі, при відмові поста)", fs=FS_S)
    process(ax, 10.3, 9.4, 4.4, 1.1, "Стати в чергу, запустити\nтаймер очікування $T_{wait}$", fs=FS_S)
    decision(ax, 10.3, 7.4, 4.4, 1.7, "Пост звільнився\nдо $T_{wait}$?", fs=FS_S)
    decision(ax, 6.5, 4.9, 4.2, 1.4, "Зараз 08–20?", fs=FS_S)
    process(ax, 10.9, 4.9, 2.8, 0.8, "Чекати до 08:00", fs=FS_S)
    process(ax, 6.0, 2.8, 8.2, 1.3, "Переїзд: Tri(0,85μ; μ; 1,4μ) хв; з імовірністю 5 %\n"
                                    "затор +U(30; 90) хв; можлива відмова → ремонт", fs=FS_S)
    terminator(ax, 6.0, 0.9, 6.0, 0.8, "Прибуття в наступну філію")

    arrow(ax, [(6.5, 19.0), (6.5, 18.4)])
    arrow(ax, [(4.6, 17.7), (2.8, 17.7), (2.8, 16.45)]); yes_no(ax, 3.9, 17.78, "так")
    arrow(ax, [(6.5, 17.0), (6.5, 12.2)]); yes_no(ax, 6.6, 16.6, "ні")
    # ні: чекати дозволу роботи
    arrow(ax, [(0.2, 15.5), (-0.3, 15.5), (-0.3, 16.9), (2.8, 16.9)])
    yes_no(ax, -0.25, 15.58, "ні")
    yes_no(ax, -0.25, 16.97, "чекати")
    arrow(ax, [(2.8, 14.55), (2.8, 13.9)]); yes_no(ax, 2.9, 14.1, "так")
    arrow(ax, [(2.8, 12.9), (2.8, 12.5), (6.5, 12.5)])
    arrow(ax, [(4.0, 11.3), (2.6, 11.3), (2.6, 9.95)]); yes_no(ax, 3.1, 11.38, "так")
    arrow(ax, [(9.0, 11.3), (10.3, 11.3), (10.3, 9.95)]); yes_no(ax, 9.1, 11.38, "ні")
    arrow(ax, [(10.3, 8.85), (10.3, 8.25)])
    # так: пост звільнився — до навантаження
    arrow(ax, [(8.1, 7.4), (5.6, 7.4), (5.6, 10.6), (2.6, 10.6)]); yes_no(ax, 7.3, 7.48, "так")
    # навантаження -> перевірка часу
    arrow(ax, [(2.6, 8.65), (2.6, 6.1), (6.5, 6.1), (6.5, 5.6)]); yes_no(ax, 2.7, 7.2, "з вантажем")
    arrow(ax, [(10.3, 6.55), (10.3, 6.1), (6.5, 6.1)]); yes_no(ax, 10.4, 6.15, "ні: їде порожня")
    arrow(ax, [(8.6, 4.9), (9.5, 4.9)]); yes_no(ax, 8.7, 4.98, "ні")
    arrow(ax, [(10.9, 4.5), (10.9, 2.8), (10.1, 2.8)])
    arrow(ax, [(6.5, 4.2), (6.5, 3.45)]); yes_no(ax, 6.6, 3.7, "так")
    arrow(ax, [(6.0, 2.15), (6.0, 1.3)])
    save(fig, OUT / "fig_flow_r.png")


# ============================================================================
# Рис. 3.1 Замкнена мережа масового обслуговування
# ============================================================================
def fig_qnet():
    fig, ax = canvas(16.5, (-0.6, 15.9), (-1.7, 4.5))
    seq = [("A", "B"), ("B", "C"), ("C", "A")]
    ch = {"A": 1, "B": 1, "C": 2}
    tload = {"A": "20 ± 3 хв", "B": "20 ± 5 хв", "C": "13 ± 3 хв"}
    ttrav = {"A": "20 хв", "B": "30 хв", "C": "20 хв"}
    y = 1.6
    x0 = 0.3
    first_u = None
    for s, t in seq:
        ux, sx, dx = x0 + 0.55, x0 + 2.55, x0 + 4.25
        first_u = first_u or ux
        # розвантаження: нескінченноканальна СМО
        ax.add_patch(Rectangle((ux - 0.5, y - 0.55), 1.0, 1.1, fc="white", ec="black", lw=LW))
        ax.text(ux, y, "∞", ha="center", va="center", fontsize=FS)
        ax.text(ux, y + 0.65, nm("U", s), ha="center", va="bottom", fontsize=FS)
        ax.text(ux, y - 0.65, "3 хв", ha="center", va="top", fontsize=FS_S)
        # навантаження: c-канальна СМО
        if ch[s] == 1:
            ax.add_patch(Circle((sx, y), 0.38, fc="white", ec="black", lw=LW))
            top, bot = y + 0.38, y - 0.38
            arrow(ax, [(ux + 0.5, y), (sx - 0.38, y)])
            arrow(ax, [(sx + 0.38, y), (dx - 0.6, y)])
        else:
            for k in (1, -1):
                ax.add_patch(Circle((sx, y + 0.42 * k), 0.34, fc="white", ec="black", lw=LW))
                arrow(ax, [(sx - 0.75, y), (sx - 0.55, y + 0.42 * k), (sx - 0.34, y + 0.42 * k)])
                ax.plot([sx + 0.34, sx + 0.55, sx + 0.75], [y + 0.42 * k, y + 0.42 * k, y], color="black", lw=LW)
            top, bot = y + 0.76, y - 0.76
            ax.plot([ux + 0.5, sx - 0.75], [y, y], color="black", lw=LW)
            arrow(ax, [(sx + 0.75, y), (dx - 0.6, y)])
        ax.text(sx, top + 0.1, nm("S", s), ha="center", va="bottom", fontsize=FS)
        ax.text(sx, bot - 0.1, tload[s], ha="center", va="top", fontsize=FS_S)
        # дорога: нескінченноканальна затримка
        ax.add_patch(Rectangle((dx - 0.6, y - 0.55), 1.2, 1.1, fc="white", ec="black", lw=LW))
        ax.text(dx, y, "∞", ha="center", va="center", fontsize=FS)
        ax.text(dx, y + 0.65, nm("D", s + t), ha="center", va="bottom", fontsize=FS)
        ax.text(dx, y - 0.65, ttrav[s], ha="center", va="top", fontsize=FS_S)
        # відмова в навантаженні: обхід S
        jx = sx - 0.95 if ch[s] == 1 else sx - 1.05
        arrow(ax, [(jx, y), (jx, y + 1.55), (dx, y + 1.55), (dx, y + 0.55 + 0.42)], ls=(0, (4, 2)))
        ax.plot(jx, y, "o", ms=2.5, color="black")
        # порожня вантажівка минає розвантаження
        bx = ux - 0.8
        mx = jx - 0.3
        arrow(ax, [(bx, y), (bx, y - 1.0 - 0.15), (mx, y - 1.15), (mx, y)], ls=(0, (1, 1.5)))
        ax.plot(bx, y, "o", ms=2.5, color="black")
        if t != "A":
            arrow(ax, [(dx + 0.6, y), (dx + 1.0, y)])
        x0 = dx + 0.95
    # замикання C -> A
    end = x0 - 0.95 + 0.6
    arrow(ax, [(end, y), (end + 0.35, y), (end + 0.35, -1.0), (-0.35, -1.0), (-0.35, y), (first_u - 0.5, y)])
    ax.text(7.6, -1.1, "замкнена мережа: у ній постійно N = 10 вимог (вантажівок)", ha="center", va="top",
            fontsize=FS_S, style="italic")
    # легенда
    ly = 4.25
    ax.plot([0.2, 1.1], [ly, ly], color="black", lw=LW, ls=(0, (4, 2)))
    ax.text(1.25, ly, "відмова в навантаженні: вантажівка їде далі порожньою", va="center", fontsize=FS_S)
    ax.plot([0.2, 1.1], [ly - 0.45, ly - 0.45], color="black", lw=LW, ls=(0, (1, 1.5)))
    ax.text(1.25, ly - 0.45, "порожня вантажівка не розвантажується", va="center", fontsize=FS_S)
    save(fig, OUT / "fig_qnet.png")


# ============================================================================
# Рис. 3.2 Мережа Петрі базової постановки
# ============================================================================
def fig_petri():
    fig, ax = canvas(12.6, (-2.5, 10.1), (-3.6, 12.85))
    rows = {"A": 10.2, "B": 5.1, "C": 0.0}
    nxt = {"A": "B", "B": "C", "C": "A"}
    init = {"A": "10", "B": "", "C": ""}
    ch = {"A": "1", "B": "1", "C": "2"}
    delay = {"A": "U(17; 23)", "B": "U(15; 25)", "C": "U(10; 16)"}
    trav = {"A": "20", "B": "30", "C": "20"}
    r, tw, th = 0.3, 0.13, 0.7
    xU, xUn, xR, xL, xP, xT = 0.0, 1.3, 2.6, 4.2, 5.8, 7.4
    dE = 1.8
    for X, y in rows.items():
        Y = nxt[X]
        ye = y - dE
        place(ax, xU, y, r, nm("U", X))
        transition(ax, xUn, y, tw, th, nm("Unl", X), "3")
        place(ax, xR, y, r, nm("R", X), init[X], name_pos="tl")
        place(ax, xL, y + 1.25, r, nm("F", X), ch[X], name_pos="left")
        transition(ax, xL, y, tw, th, nm("Load", X), delay[X], name_pos="tl", delay_pos="bottom")
        transition(ax, xL, ye, tw, th, nm("Skip", X), "0", name_pos="tr")
        place(ax, xP, y, r, nm("L", X))
        place(ax, xP, ye, r, nm("E", X))
        transition(ax, xT, y, tw, th, nm("TL", X + Y), trav[X])
        transition(ax, xT, ye, tw, th, nm("TE", X + Y), trav[X])
        arrow(ax, [(xU + r, y), (xUn - tw / 2, y)])
        arrow(ax, [(xUn + tw / 2, y), (xR - r, y)])
        arrow(ax, [(xR + r, y), (xL - tw / 2, y)])
        arrow(ax, [edge_point((xR, y), r, (xL, ye)), (xL - tw / 2, ye + 0.1)])
        arrow(ax, [(xL - 0.05, y + 1.25 - r), (xL - 0.05, y + th / 2)])
        arrow(ax, [(xL + 0.05, y + th / 2), (xL + 0.05, y + 1.25 - r)])
        arrow(ax, [(xL + tw / 2, y), (xP - r, y)])
        arrow(ax, [(xL + tw / 2, ye), (xP - r, ye)])
        arrow(ax, [(xP + r, y), (xT - tw / 2, y)])
        arrow(ax, [(xP + r, ye), (xT - tw / 2, ye)])
        ax.text(-2.35, y - dE / 2, f"Філія {X}", rotation=90, ha="center", va="center", fontsize=FS)
        yn = rows[Y]
        if X != "C":
            # навантажена: до U наступної філії; порожня: до R наступної філії
            g1, g2 = y - 2.85, y - 3.3
            arrow(ax, [(xT + tw / 2, y), (8.2, y), (8.2, g1), (-0.8, g1), (-0.8, yn), (xU - r, yn)])
            arrow(ax, [(xT + tw / 2, ye), (8.7, ye), (8.7, g2), (xR, g2), (xR, yn + r)])
        else:
            top = rows["A"] + 2.1
            arrow(ax, [(xT + tw / 2, y), (9.3, y), (9.3, top), (-0.8, top), (-0.8, yn), (xU - r, yn)])
            bot = y - dE - 1.05
            arrow(ax, [(xT + tw / 2, ye), (8.2, ye), (8.2, bot), (-1.6, bot), (-1.6, yn - 2.45), (xR, yn - 2.45),
                       (xR, yn - r)])
    ax.text(3.8, -3.25, r"пріоритет: $\mathrm{Load}_X$ > $\mathrm{Skip}_X$; числа біля переходів — часові затримки, хв",
            ha="center", va="top", fontsize=FS_S, style="italic")
    save(fig, OUT / "fig_petri.png")


# ============================================================================
# Рис. 3.3 Розширена мережа Петрі реалістичної моделі
# ============================================================================
def fig_petri_r():
    fig, ax = canvas(16.5, (-0.6, 15.9), (-1.3, 12.45))
    r, tw, th = 0.3, 0.13, 0.7
    y, ye = 7.0, 5.4
    xU, xUn, xR, xQ, xW, xLd, xL, xT = 0.5, 1.9, 3.3, 4.6, 5.9, 7.3, 8.8, 10.2
    xO = 7.9
    place(ax, xU, y, r, nm("U", "A"))
    transition(ax, xUn, y, tw, th, nm("Unl", "A"), "Tri(2; 3; 6)", delay_pos="below_r")
    place(ax, xR, y, r, nm("R", "A"), "N", name_pos="tl")
    transition(ax, xQ, y, tw, th, nm("Q", "A"), "0")
    place(ax, xW, y, r, nm("W", "A"))
    transition(ax, xLd, y, tw, th, nm("Load", "A"), "U(17; 23)", name_pos="tl", delay_pos="below_r")
    place(ax, xL, y, r, nm("L", "A"))
    transition(ax, xT, y, tw, th, nm("TL", "AB"), r"$\tau_{AB}$")
    transition(ax, xO, ye, tw, th, nm("Out", "A"), r"$T_{wait}$*", name_pos="top", delay_pos="bottom")
    place(ax, xL, ye, r, nm("E", "A"), name_pos="top")
    transition(ax, xT, ye, tw, th, nm("TE", "AB"), r"$\tau_{AB}$")
    # фрагмент «поломка поста»
    place(ax, xLd, 8.45, r, nm("F", "A"), r"$c_A$", name_pos="right")
    transition(ax, xLd - 1.0, 9.6, tw, th, nm("PF", "A"), "Exp(7200)", name_pos="top", delay_pos="left")
    place(ax, xLd, 10.75, r, nm("D", "A"), name_pos="top")
    transition(ax, xLd + 1.0, 9.6, tw, th, nm("PR", "A"), "U(30; 120)", name_pos="top", delay_pos="right")
    # відмови вантажівок і ремонт
    transition(ax, xT, 8.6, tw, th, nm("BrL", "A"), r"$p_{\mathrm{відм}}$", name_pos="tl", delay_pos="tr")
    transition(ax, xT, 3.8, tw, th, nm("BrE", "A"), r"$p_{\mathrm{відм}}$", name_pos="bl", delay_pos="br")
    xRQ, xRep = 12.6, 13.9
    place(ax, xRQ, 8.6, r, "RQ", name_pos="top")
    transition(ax, xRep, 8.6, tw, th, "Rep", "Tri(120;\n240; 600)", name_pos="tl", delay_pos="right")
    place(ax, xRep, 7.2, r, "S", "1", name_pos="right")
    # глобальні модулі: годинник робочого часу і генератор тривог
    gy = 0.6
    place(ax, 0.6, gy, r, "Open", "1", name_pos="left")
    transition(ax, 1.8, gy + 0.75, 0.7, tw, "Close", "12 год", name_pos="top", delay_pos="bottom")
    transition(ax, 1.8, gy - 0.75, 0.7, tw, "Open↑", "12 год", name_pos="top", delay_pos="bottom")
    place(ax, 3.0, gy, r, "Closed", name_pos="right")
    place(ax, 9.0, gy, r, "NoAl", "1", name_pos="left")
    transition(ax, 10.2, gy + 0.75, 0.7, tw, "AlOn", "з даних", name_pos="top", delay_pos="bottom")
    transition(ax, 10.2, gy - 0.75, 0.7, tw, "AlOff", "з даних", name_pos="top", delay_pos="bottom")
    place(ax, 11.4, gy, r, "Al", name_pos="right")

    A = arrow
    for x0, x1, isp in ((xU, xUn, 1), (xUn, xR, 0), (xR, xQ, 1), (xQ, xW, 0), (xW, xLd, 1), (xLd, xL, 0),
                        (xL, xT, 1)):
        A(ax, [(x0 + (r if isp else tw / 2), y), (x1 - (tw / 2 if isp else r), y)])
    A(ax, [(xW, y - r), (xW, ye), (xO - tw / 2, ye)])
    A(ax, [(xO + tw / 2, ye), (xL - r, ye)])
    A(ax, [(xL + r, ye), (xT - tw / 2, ye)])
    A(ax, [(xLd - 0.05, 8.45 - r), (xLd - 0.05, y + th / 2)])
    A(ax, [(xLd + 0.05, y + th / 2), (xLd + 0.05, 8.45 - r)])
    A(ax, [edge_point((xLd, 8.45), r, (xLd - 1.0, 9.6)), (xLd - 1.0 + tw / 2, 9.45)])
    A(ax, [(xLd - 1.0 + tw / 2, 9.75), edge_point((xLd, 10.75), r, (xLd - 1.0, 9.6))])
    A(ax, [edge_point((xLd, 10.75), r, (xLd + 1.0, 9.6)), (xLd + 1.0 - tw / 2, 9.75)])
    A(ax, [(xLd + 1.0 - tw / 2, 9.45), edge_point((xLd, 8.45), r, (xLd + 1.0, 9.6))])
    # відмови в дорозі
    A(ax, [edge_point((xL, y), r, (xT, 8.6)), (xT - tw / 2, 8.5)])
    A(ax, [edge_point((xL, ye), r, (xT, 3.8)), (xT - tw / 2, 3.9)])
    A(ax, [(xT + tw / 2, 8.6), (xRQ - r, 8.6)])
    A(ax, [(xT + tw / 2, 3.8), (xRQ, 3.8), (xRQ, 8.6 - r)])
    A(ax, [(xRQ + r, 8.6), (xRep - tw / 2, 8.6)])
    A(ax, [(xRep - 0.05, 7.2 + r), (xRep - 0.05, 8.6 - th / 2)])
    A(ax, [(xRep + 0.05, 8.6 - th / 2), (xRep + 0.05, 7.2 + r)])
    # після ремонту — у філію A порожньою
    A(ax, [(xRep, 8.6 + th / 2), (xRep, 11.75), (xR, 11.75), (xR, y + r)])
    ax.text((xR + xRep) / 2, 11.83, "після ремонту — у філію A (база цеху), порожньою", ha="center", va="bottom",
            fontsize=FS_S)
    # зв'язки з іншими філіями
    A(ax, [(xT + tw / 2, y), (11.0, y)]); ax.text(11.07, y, "до " + nm("U", "B"), va="center", fontsize=FS_S)
    A(ax, [(xT + tw / 2, ye), (11.0, ye)]); ax.text(11.07, ye, "до " + nm("R", "B"), va="center", fontsize=FS_S)
    A(ax, [(-0.55, y), (xU - r, y)]); ax.text(-0.55, y + 0.1, "з C", ha="left", va="bottom", fontsize=FS_S)
    # годинник і тривоги (кільця)
    for xp, xt, xq in ((0.6, 1.8, 3.0), (9.0, 10.2, 11.4)):
        A(ax, [edge_point((xp, gy), r, (xt - 0.35, gy + 0.75)), (xt - 0.35, gy + 0.75)])
        A(ax, [(xt + 0.35, gy + 0.75), edge_point((xq, gy), r, (xt + 0.35, gy + 0.75))])
        A(ax, [edge_point((xq, gy), r, (xt + 0.35, gy - 0.75)), (xt + 0.35, gy - 0.75)])
        A(ax, [(xt - 0.35, gy - 0.75), edge_point((xp, gy), r, (xt - 0.35, gy - 0.75))])
    # тестові дуги: Unl_A і Load_A запускаються лише за маркерів в Open і NoAl
    dash = dict(color="black", lw=0.7, ls=(0, (3, 2)))
    yb = y - th / 2
    b1, b2 = 2.75, 2.45
    dx = 0.045
    ax.plot([0.6, 0.6, xLd - dx, xLd - dx], [gy + r, b1, b1, yb], **dash)
    ax.plot([xUn - dx, xUn - dx], [b1, yb], **dash)
    ax.plot([9.0, 9.0, xUn + dx, xUn + dx], [gy + r, b2, b2, yb], **dash)
    ax.plot([xLd + dx, xLd + dx], [b2, yb], **dash)
    for xx, yy in ((xUn - dx, b1), (xLd + dx, b2)):
        ax.plot(xx, yy, "o", ms=2.2, color="black")
    # легенда
    lx, ly = 12.9, 3.1
    ax.plot([lx, lx + 0.7], [ly, ly], **dash)
    ax.text(lx + 0.85, ly, "тестова дуга", va="center", fontsize=FS_S)
    ax.text(lx, ly - 0.4, r"$\tau_{AB}$ — час переїзду:" + "\n" + r"Tri(0,85$\mu$; $\mu$; 1,4$\mu$)" +
            "\n+ U(30; 90) із ймовір-\nністю 0,05 (затор)", va="top", fontsize=FS_S, linespacing=1.2)
    ax.text(lx, ly - 2.25, "* окремий таймер\nдля кожного маркера", va="top", fontsize=FS_S, linespacing=1.2)
    ax.text(1.8, -0.7, "годинник робочого часу", ha="center", va="top", fontsize=FS_S, style="italic")
    ax.text(10.2, -0.7, "генератор тривог (реальні дані, Київ)", ha="center", va="top", fontsize=FS_S,
            style="italic")
    save(fig, OUT / "fig_petri_r.png")


# ============================================================================
# Рис. 4.1 Алгоритм подієвої імітації реалістичної моделі
# ============================================================================
def fig_events():
    fig, ax = canvas(13.0, (-0.7, 12.4), (8.1, 23.0))
    cx, w = 5.0, 9.6
    terminator(ax, cx, 22.5, 3.0, 0.8, "Початок")
    preparation(ax, cx, 21.0, w + 0.4, 1.5, "Ініціалізація: філії, пости, N вантажівок у філії A;\n"
                "запланувати відкриття (08:00), відмови постів, тривоги\nз реальної послідовності (випадковий зсув року)",
                fs=FS_S)
    process(ax, cx, 19.35, w, 0.8, "Вибрати зі списку майбутніх подій подію з найменшим часом $t_{min}$", fs=FS_S)
    decision(ax, cx, 17.8, 4.4, 1.4, "$t_{min}$ > $T_{mod}$?", fs=FS_S)
    process(ax, cx, 16.1, w, 1.0, "Оновити зважену за часом статистику на [$t$; $t_{min}$);\n"
            "$t$ = $t_{min}$; оновити годинник робочого часу", fs=FS_S)
    predefined(ax, cx, 14.6, w, 1.0, "Виконати обробник події (табл. 4.1): прибуття,\n"
               "завершення дії, таймаут, відмова, ремонт тощо", fs=FS_S)
    process(ax, cx, 13.1, w, 1.0, "Обробник змінює стан і планує нові події;\n"
            "скасовані (призупинені) події позначаються токеном", fs=FS_S)
    decision(ax, cx, 11.35, 5.8, 1.7, "Змінився дозвіл роботи\n(відкриття, тривога)?", fs=FS_S)
    process(ax, cx - 0.3, 9.4, w - 0.6, 1.0, "Призупинити або продовжити всі дії у філіях,\n"
            "обслужити черги, відправити тих, хто чекав ранку", fs=FS_S)
    process(ax, 11.0, 11.35, 2.4, 1.0, "Обчислити\nвихідні змінні", fs=FS_S)
    terminator(ax, 11.0, 9.4, 2.2, 0.8, "Кінець", fs=FS_S)
    arrow(ax, [(cx, 22.1), (cx, 21.75)])
    arrow(ax, [(cx, 20.25), (cx, 19.75)])
    arrow(ax, [(cx, 18.95), (cx, 18.5)])
    arrow(ax, [(cx, 17.1), (cx, 16.6)]); yes_no(ax, cx + 0.1, 16.75, "ні")
    arrow(ax, [(cx + 2.2, 17.8), (11.0, 17.8), (11.0, 11.85)]); yes_no(ax, cx + 2.3, 17.88, "так")
    arrow(ax, [(cx, 15.6), (cx, 15.1)])
    arrow(ax, [(cx, 14.1), (cx, 13.6)])
    arrow(ax, [(cx, 12.6), (cx, 12.2)])
    arrow(ax, [(cx, 10.5), (cx, 9.9)]); yes_no(ax, cx + 0.1, 10.05, "так")
    arrow(ax, [(11.0, 10.85), (11.0, 9.8)])
    # повернення в цикл
    arrow(ax, [(cx, 8.9), (cx, 8.4), (-0.4, 8.4), (-0.4, 20.0), (cx, 20.0)])
    ax.plot([cx - 2.9, -0.4], [11.35, 11.35], color="black", lw=LW)
    yes_no(ax, cx - 3.6, 11.43, "ні")
    save(fig, OUT / "fig_events.png")


# ============================================================================
# Рис. 4.2 Алгоритм імітації мережі Петрі з часовими затримками
# ============================================================================
def fig_algo():
    fig, ax = canvas(11.6, (-0.4, 11.2), (-0.4, 15.9))
    cx, w = 4.6, 7.2
    terminator(ax, cx, 15.4, 3.0, 0.8, "Початок")
    preparation(ax, cx, 14.0, w + 0.4, 1.1, "Задати структуру мережі, початкове\nмаркування $M_0$, часові затримки; $t$ = 0",
                fs=FS_S)
    decision(ax, cx, 12.3, 6.4, 1.7, "Є переходи з виконаною\nумовою запуску?", fs=FS_S)
    process(ax, cx, 10.6, w, 1.0, "Розв'язати конфлікт (пріоритет, далі\nімовірність); вхід маркерів у перехід", fs=FS_S)
    process(ax, cx, 9.2, w, 1.0, "Запам'ятати момент виходу $t + \\tau$\nу масиві моментів виходу переходу", fs=FS_S)
    process(ax, cx, 7.5, w, 1.0, "$t_{min}$ = min $t_{out,j}$;\n$j_{min}$ — відповідний перехід", fs=FS_S)
    decision(ax, cx, 5.9, 4.0, 1.4, "$t_{min}$ > $T_{mod}$?", fs=FS_S)
    process(ax, cx, 4.3, w, 1.0, "Оновити статистику на [$t$; $t_{min}$);\n$t$ = $t_{min}$", fs=FS_S)
    process(ax, cx, 2.9, w, 1.0, "Вихід маркерів з переходу $j_{min}$\nу вихідні позиції", fs=FS_S)
    process(ax, 9.6, 2.0, 2.4, 1.0, "Обчислити\nвихідні змінні", fs=FS_S)
    terminator(ax, 9.6, 0.3, 2.2, 0.8, "Кінець", fs=FS_S)
    arrow(ax, [(cx, 15.0), (cx, 14.55)])
    arrow(ax, [(cx, 13.45), (cx, 13.1)])
    arrow(ax, [(cx, 11.5), (cx, 11.1)]); yes_no(ax, cx + 0.1, 11.2, "так")
    arrow(ax, [(cx, 10.1), (cx, 9.7)])
    # після входу маркерів — знову перевірити умову запуску
    arrow(ax, [(cx, 8.7), (cx, 8.4), (0.4, 8.4), (0.4, 12.3), (cx - 3.2, 12.3)])
    arrow(ax, [(cx + 3.2, 12.3), (10.4, 12.3), (10.4, 8.25), (cx, 8.25), (cx, 8.0)])
    yes_no(ax, cx + 3.3, 12.38, "ні")
    arrow(ax, [(cx, 7.0), (cx, 6.6)])
    arrow(ax, [(cx, 5.2), (cx, 4.8)]); yes_no(ax, cx + 0.1, 4.9, "ні")
    arrow(ax, [(cx + 2.0, 5.9), (9.6, 5.9), (9.6, 2.5)]); yes_no(ax, cx + 2.1, 5.98, "так")
    arrow(ax, [(cx, 3.8), (cx, 3.4)])
    arrow(ax, [(cx, 2.4), (cx, 1.9), (-0.1, 1.9), (-0.1, 12.3), (0.4, 12.3)], head=False)
    ax.plot(0.4, 12.3, "o", ms=2.2, color="black")
    arrow(ax, [(9.6, 1.5), (9.6, 0.7)])
    save(fig, OUT / "fig_algo.png")


# ============================================================================
# Рис. 4.3 Діаграма класів симулятора мережі Петрі (UML)
# ============================================================================
def fig_classes():
    fig, ax = canvas(16.0, (0, 16.0), (0.8, 9.6))
    lh, hh = 0.42, 0.62

    def cls(x, top, w, name, fields, methods, stereo=""):
        h = hh + (len(fields) + len(methods)) * lh + 0.3 + (0.3 if stereo else 0)
        ax.add_patch(Rectangle((x, top - h), w, h, fc="white", ec="black", lw=LW))
        hh_ = hh + (0.3 if stereo else 0)
        if stereo:
            ax.text(x + w / 2, top - 0.3, stereo, ha="center", va="center", fontsize=FS_S)
        ax.text(x + w / 2, top - hh_ + hh / 2 - 0.02, name, ha="center", va="center", fontsize=FS, weight="bold")
        ax.plot([x, x + w], [top - hh_] * 2, color="black", lw=LW)
        yy = top - hh_ - 0.08 - lh / 2
        for f in fields:
            ax.text(x + 0.15, yy, f, va="center", fontsize=FS_S); yy -= lh
        ax.plot([x, x + w], [yy + lh / 2 - 0.05] * 2, color="black", lw=LW)
        yy -= 0.17
        for m in methods:
            ax.text(x + 0.15, yy, m, va="center", fontsize=FS_S); yy -= lh
        return x, top - h, w, h

    c1, c2, c3 = 0.05, 5.5, 11.5
    W1, W2, W3 = 4.4, 5.0, 4.45
    pl = cls(c1, 9.5, W1, "Place", ["+ name: str", "+ tokens: int", "+ max_tokens: int"],
             ["+ update(t)", "+ reset_stats(t)", "+ mean(t): float"])
    tr = cls(c1, 5.1, W1, "Transition", ["+ inputs, outputs: dict", "+ delay: Callable", "+ priority, prob, channels",
                                          "+ out_times: list (купа)", "+ n_in, n_out: int"],
             ["+ mean_inside(t): float", "+ t_out: float"])
    pn = cls(c2, 9.5, W2, "PetriNet", ["+ places: dict[str, Place]", "+ transitions: list", "+ rng, t, state_time"],
             ["+ is_enabled(tr): bool", "– _choose(enabled)", "– _enter(tr), _exit(tr)", "– _fire_all_enabled()",
              "+ run(t_end, t_warmup, …)"])
    md = cls(c2, 3.9, W2, "transport", ["+ BASE: Params"],
             ["+ build_petri(p, seed): PetriNet", "+ run_petri(p, T, …): Result", "+ run_events(p, T, …): Result"],
             stereo="«module»")
    pa = cls(c3, 9.5, W3, "Params", ["+ n_trucks, channels", "+ load_mean, load_half", "+ travel, unload"],
             ["+ with_(**kw): Params"])
    rs = cls(c3, 5.6, W3, "Result", ["+ util, loads, skips", "+ on_road, unloading", "+ deliveries, T"],
             ["+ p_skip, p_skip_total", "+ q_shift"])
    d = 0.22

    def comp(xa, ya, pts):
        """Композиція: заповнений ромб біля цілого (xa, ya), лінія до частини."""
        ax.add_patch(Polygon([(xa, ya), (xa - d, ya + d * 0.55), (xa - 2 * d, ya), (xa - d, ya - d * 0.55)],
                             fc="black", ec="black", lw=LW))
        xs, ys = zip(*([(xa - 2 * d, ya)] + pts))
        ax.plot(xs, ys, color="black", lw=LW)

    # PetriNet ◆— Place (1..*), PetriNet ◆— Transition (1..*)
    comp(c2, 8.6, [(c1 + W1, 8.6)])
    ax.text(c1 + W1 + 0.08, 8.52, "1..*", ha="left", va="top", fontsize=FS_S)
    comp(c2, 7.6, [(c1 + W1 + 0.55, 7.6), (c1 + W1 + 0.55, 3.6), (c1 + W1, 3.6)])
    ax.text(c1 + W1 + 0.08, 3.52, "1..*", ha="left", va="top", fontsize=FS_S)

    def dep(pts, text, tx, ty, ha="left", va="bottom"):
        arrow(ax, pts, ls=(0, (4, 2)))
        ax.text(tx, ty, text, ha=ha, va=va, fontsize=FS_S)

    dep([(c2 + W2 / 2, md[1] + md[3]), (c2 + W2 / 2, pn[1])], "«create»", c2 + W2 / 2 + 0.1, 4.15)
    dep([(c2 + W2, 2.2), (c3 + 0.6, 2.2), (c3 + 0.6, rs[1])], "«create»", c2 + W2 + 0.1, 2.12, va="top")
    dep([(c2 + W2, 3.3), (c2 + W2 + 0.45, 3.3), (c2 + W2 + 0.45, 8.6), (c3, 8.6)], "«use»", c2 + W2 + 0.53, 6.0)
    save(fig, OUT / "fig_classes.png")


ALL = (fig_struct, fig_flow_r, fig_qnet, fig_petri, fig_petri_r, fig_events, fig_algo, fig_classes)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ALL:
        f()
    print("схеми збережено в", OUT)
