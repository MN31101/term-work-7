"""Експорт «файлу моделі»: структура мережі Петрі базової постановки,
отримана безпосередньо з коду (transport.build_petri).

Створює:
  model_petri_net.txt   — позиції (з початковим маркуванням), переходи
                          (вхідні/вихідні дуги, затримки, пріоритети);
  model_incidence.csv   — матриця інцидентності D = D+ − D− (рядки — переходи);
  model_petri_auto.png  — схема мережі, намальована автоматично з об'єкта PetriNet.

Запуск:  python export_model.py [--out figures]
"""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path

from style import CM, LW, plt, save
from transport import BASE, BRANCHES, build_petri

HERE = Path(__file__).parent


def describe(net, p):
    lines = ["Мережа Петрі з часовими затримками — базова постановка (варіант 28)",
             f"Параметри: N = {p.n_trucks}, пости {p.channels}, навантаження {p.load_mean} ± {p.load_half}, "
             f"переїзд {p.travel}, розвантаження {p.unload} хв", "",
             f"ПОЗИЦІЇ ({len(net.places)}):"]
    for pl in net.places.values():
        lines.append(f"  {pl.name:<6} M0 = {pl.tokens:<3} {pl.title}")
    lines += ["", f"ПЕРЕХОДИ ({len(net.transitions)}):"]
    for tr in net.transitions:
        src = inspect.getclosurevars(tr.delay).nonlocals
        if "value" in src:
            d = f"const {src['value']:g}"
        elif "mean" in src:
            d = f"U({src['mean'] - src['half']:g}; {src['mean'] + src['half']:g})"
        else:
            d = "?"
        ins = " + ".join(f"{k}" if v == 1 else f"{v}·{k}" for k, v in tr.inputs.items())
        outs = " + ".join(f"{k}" if v == 1 else f"{v}·{k}" for k, v in tr.outputs.items())
        lines.append(f"  {tr.name:<6} {ins:<12} -> {outs:<12} затримка {d:<12} пріоритет {tr.priority}   "
                     f"{tr.title}")
    return "\n".join(lines) + "\n"


def incidence(net):
    pls = list(net.places)
    rows = ["перехід;" + ";".join(pls)]
    for tr in net.transitions:
        rows.append(tr.name + ";" + ";".join(str(tr.outputs.get(q, 0) - tr.inputs.get(q, 0)) for q in pls))
    return "\n".join(rows) + "\n"


def branch_of(name):
    """Філія, до якої належить елемент (за правилом іменування в build_petri)."""
    for pre in ("Load", "Skip", "Unl", "TL", "TE", "U", "R", "F", "L", "E"):
        if name.startswith(pre):
            return pre, name[len(pre)]
    raise ValueError(name)


COL = {"U": (0, 0), "Unl": (1, 0), "R": (2, 0), "F": (3, 1), "Load": (3, 0), "Skip": (3, -1),
       "L": (4, 0), "E": (4, -1), "TL": (5, 0), "TE": (5, -1)}


def draw(net, path):
    """Автоматичне розміщення: рядок — філія, стовпець — тип елемента; дуги — з inputs/outputs."""
    pos = {}
    for name in list(net.places) + [t.name for t in net.transitions]:
        pre, br = branch_of(name)
        c, dy = COL[pre]
        pos[name] = (c * 1.9, -BRANCHES.index(br) * 4.0 + dy * 1.3)
    fig = plt.figure(figsize=(14 * CM, 15 * CM))
    ax = fig.add_axes((0, 0, 1, 1)); ax.set_aspect("equal"); ax.axis("off")
    for tr in net.transitions:
        for a, b in [(q, tr.name) for q in tr.inputs] + [(tr.name, q) for q in tr.outputs]:
            ax.annotate("", pos[b], pos[a], arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.3",
                                                            shrinkA=7, shrinkB=7, mutation_scale=7))
    for name, pl in net.places.items():
        ax.plot(*pos[name], "o", ms=13, mfc="white", mec="black", mew=LW)
        ax.text(*pos[name], str(pl.tokens) if pl.tokens else "", ha="center", va="center", fontsize=7)
        ax.text(pos[name][0], pos[name][1] + 0.42, name, ha="center", fontsize=7)
    for tr in net.transitions:
        ax.plot(*pos[tr.name], marker="|", ms=12, mew=3, color="black", ls="none")
        ax.text(pos[tr.name][0], pos[tr.name][1] + 0.42, tr.name, ha="center", fontsize=7)
    ax.set_xlim(-1, 10.5); ax.set_ylim(-10.9, 2)
    ax.text(4.75, -10.6, f"Згенеровано з transport.build_petri(): {len(net.places)} позицій, "
            f"{len(net.transitions)} переходів", ha="center", fontsize=8, style="italic")
    save(fig, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Експорт структури мережі Петрі")
    ap.add_argument("--out", default=str(HERE / "figures"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    net = build_petri(BASE, seed=0)
    (out / "model_petri_net.txt").write_text(describe(net, BASE), encoding="utf-8")
    (out / "model_incidence.csv").write_text(incidence(net), encoding="utf-8")
    draw(net, out / "model_petri_auto.png")
    print("структуру моделі збережено в", out)
