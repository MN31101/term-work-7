"""Єдиний академічний стиль рисунків пояснювальної записки.

* шрифт із засічками (Liberation Serif — метричний аналог Times New Roman,
  запасний варіант — DejaVu Serif), математика — STIX;
* лише чорний, сірий і білий кольори, тонкі лінії;
* рисунки створюються у фізичному розмірі, з яким вставляються в записку,
  тому кегль на всіх рисунках однаковий (10 пт — основний, 9 пт — допоміжний);
* умовні позначення блок-схем — за ДСТУ ISO 5807:2016 (термінатор, процес,
  рішення, дані, підготовка, визначений процес).
"""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

CM = 1 / 2.54
FS, FS_S = 10, 9                    # основний і допоміжний кегль, пт
LW = 0.8                            # товщина ліній схем, пт
GRAY = "0.45"                       # сірий для допоміжних елементів
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": FS,
    "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS_S, "ytick.labelsize": FS_S,
    "legend.fontsize": FS_S, "legend.frameon": True, "legend.edgecolor": "0.3", "legend.fancybox": False,
    "legend.framealpha": 1.0, "legend.borderaxespad": 0.4,
    "axes.linewidth": 0.6, "axes.edgecolor": "black", "axes.prop_cycle": plt.cycler(color=["black"]),
    "axes.grid": True, "grid.color": "0.85", "grid.linewidth": 0.4, "grid.linestyle": "-",
    "axes.axisbelow": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.top": True, "ytick.right": True,
    "lines.linewidth": 1.0, "lines.markersize": 4.5, "lines.markeredgewidth": 0.8,
    "patch.linewidth": 0.6, "hatch.linewidth": 0.5,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.formatter.use_locale": False,
})

# серії на графіках розрізняються маркером і типом лінії, а не кольором
SERIES = [dict(color="black", marker="o", ls="-", mfc="black"),
          dict(color="black", marker="s", ls="--", mfc="white"),
          dict(color="0.4", marker="^", ls=":", mfc="0.4")]


def comma(ax, axis="both", d=None):
    """Десяткова кома в підписах осей (за українськими правилами)."""
    from matplotlib.ticker import FuncFormatter

    def fmt(v, _):
        s = (f"{v:.{d}f}" if d is not None else f"{v:g}")
        return s.replace(".", ",").replace("-", "−")
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(FuncFormatter(fmt))
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(FuncFormatter(fmt))


# ----------------------------------------------------------------------------- схеми
def canvas(width_cm, xlim, ylim):
    """Полотно схеми фізичної ширини width_cm (масштаб осей однаковий)."""
    w = width_cm * CM
    h = w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def arrow(ax, pts, ls="-", head=True, color="black", lw=LW):
    """Лінія потоку з ламаними сегментами; стрілка на останньому сегменті."""
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls, solid_capstyle="butt")
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>" if head else "-", mutation_scale=8,
                                 lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0))


def label(ax, x, y, s, fs=FS_S, **kw):
    kw.setdefault("ha", "left"); kw.setdefault("va", "bottom")
    ax.text(x, y, s, fontsize=fs, **kw)


def _txt(ax, x, y, s, fs):
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, linespacing=1.15)


def process(ax, x, y, w, h, s, fs=FS):
    """Процес — прямокутник."""
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="white", ec="black", lw=LW))
    _txt(ax, x, y, s, fs)


def predefined(ax, x, y, w, h, s, fs=FS):
    """Визначений процес (підпрограма) — прямокутник з подвійними бічними сторонами."""
    process(ax, x, y, w, h, s, fs)
    d = min(0.25, w * 0.06)
    for xx in (x - w / 2 + d, x + w / 2 - d):
        ax.plot([xx, xx], [y - h / 2, y + h / 2], color="black", lw=LW)


def terminator(ax, x, y, w, h, s, fs=FS):
    """Термінатор (початок/кінець) — прямокутник із заокругленими торцями."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                fc="white", ec="black", lw=LW))
    _txt(ax, x, y, s, fs)


def decision(ax, x, y, w, h, s, fs=FS):
    """Рішення — ромб."""
    ax.add_patch(Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)],
                         fc="white", ec="black", lw=LW))
    _txt(ax, x, y, s, fs)


def data(ax, x, y, w, h, s, fs=FS):
    """Дані (введення/виведення) — паралелограм."""
    k = h * 0.35
    ax.add_patch(Polygon([(x - w / 2 + k, y + h / 2), (x + w / 2, y + h / 2), (x + w / 2 - k, y - h / 2),
                          (x - w / 2, y - h / 2)], fc="white", ec="black", lw=LW))
    _txt(ax, x, y, s, fs)


def preparation(ax, x, y, w, h, s, fs=FS):
    """Підготовка (ініціалізація) — шестикутник."""
    k = h * 0.4
    ax.add_patch(Polygon([(x - w / 2, y), (x - w / 2 + k, y + h / 2), (x + w / 2 - k, y + h / 2), (x + w / 2, y),
                          (x + w / 2 - k, y - h / 2), (x - w / 2 + k, y - h / 2)], fc="white", ec="black", lw=LW))
    _txt(ax, x, y, s, fs)


def connector(ax, x, y, s, r=0.28, fs=FS_S):
    """З'єднувач — коло з позначкою."""
    ax.add_patch(Circle((x, y), r, fc="white", ec="black", lw=LW))
    _txt(ax, x, y, s, fs)


# ---- мережі Петрі
def place(ax, x, y, r, name="", tokens="", name_pos="top", fs=FS_S):
    ax.add_patch(Circle((x, y), r, fc="white", ec="black", lw=LW))
    if tokens != "":
        ax.text(x, y, str(tokens), ha="center", va="center", fontsize=fs)
    if name:
        off = {"top": (0, r + 0.08, "center", "bottom"), "bottom": (0, -r - 0.08, "center", "top"),
               "left": (-r - 0.08, 0, "right", "center"), "right": (r + 0.08, 0, "left", "center"),
               "tl": (-r * 0.75, r * 0.75, "right", "bottom"), "tr": (r * 0.75, r * 0.75, "left", "bottom")}[name_pos]
        ax.text(x + off[0], y + off[1], name, ha=off[2], va=off[3], fontsize=fs)


def transition(ax, x, y, w, h, name="", delay="", name_pos="top", delay_pos="bottom", fs=FS_S):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="black", ec="black", lw=LW))
    pos = {"top": (0, h / 2 + 0.08, "center", "bottom"), "bottom": (0, -h / 2 - 0.08, "center", "top"),
           "left": (-w / 2 - 0.08, 0, "right", "center"), "right": (w / 2 + 0.08, 0, "left", "center"),
           "tl": (-w / 2 - 0.06, h / 2 + 0.06, "right", "bottom"), "tr": (w / 2 + 0.06, h / 2 + 0.06, "left", "bottom"),
           "bl": (-w / 2 - 0.06, -h / 2, "right", "bottom"), "br": (w / 2 + 0.06, -h / 2, "left", "bottom"),
           "below_r": (w / 2 + 0.03, -h / 2 - 0.05, "left", "top")}
    for s, ps in ((name, name_pos), (delay, delay_pos)):
        if s:
            dx, dy, ha, va = pos[ps]
            ax.text(x + dx, y + dy, s, ha=ha, va=va, fontsize=fs,
                    style="italic" if s is delay else "normal")


def edge_point(c, r, toward):
    """Точка на колі (центр c, радіус r) у напрямку toward."""
    dx, dy = toward[0] - c[0], toward[1] - c[1]
    d = math.hypot(dx, dy)
    return (c[0] + r * dx / d, c[1] + r * dy / d)


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
