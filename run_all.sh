#!/usr/bin/env bash
# Повне відтворення результатів курсової роботи.
#   ./run_all.sh          — повний розрахунок (out/, out_r/, figures/), ~5–15 хв залежно від кількості ядер
#   ./run_all.sh --quick  — швидка перевірка працездатності (quick/), ~3 хв
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if [[ "${1:-}" == "--quick" ]]; then
    Q="--quick"; D="quick"
else
    Q=""; D="."
fi
start=$(date +%s)
echo "== 1/5 базова модель: верифікація та експерименти (experiments.py)"
"$PY" experiments.py $Q --out "$D/out"
echo "== 2/5 реалістична модель: експерименти (experiments_r.py)"
"$PY" experiments_r.py $Q --out "$D/out_r"
echo "== 3/5 графіки результатів (charts.py)"
"$PY" charts.py --base "$D/out" --real "$D/out_r" --out "$D/figures"
echo "== 4/5 структурні схеми (schemes.py)"
"$PY" schemes.py --out "$D/figures"
echo "== 5/5 структура мережі Петрі з коду (export_model.py)"
"$PY" export_model.py --out "$D/figures"
echo "Готово за $(( $(date +%s) - start )) с. Результати: $D/out*/results.json, рисунки: $D/figures/"
