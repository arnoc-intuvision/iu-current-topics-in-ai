#!/bin/zsh
# S0 with a longer budget: 10 seeds, 250k steps.
PYTHON=${PYTHON:-python}
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs/probe_250k
for seed in 0 1 2 3 4 5 6 7 8 9; do
  echo "$seed"
done | xargs -P 8 -I{} sh -c \
  "$PYTHON scripts/train_sac.py --arm S0 --seed {} --steps 250000 --out runs/probe_250k --tag S0g_seed{} > runs/probe_250k/train_seed{}.log 2>&1"
echo ALL_DONE
