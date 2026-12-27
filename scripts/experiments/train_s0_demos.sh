#!/bin/zsh
# S0 with B0 demonstrations and forward-tariff features: 10 seeds, 250k steps.
PYTHON=${PYTHON:-python}
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs/probe_recipe
run() {
  local seed=$1
  "$PYTHON" scripts/train_sac.py --arm S0 --seed "$seed" --steps 250000 \
    --out runs/probe_recipe --dispatch-features --demo-steps 30000 --demo-decay 100000 \
    --tag "S0r_seed${seed}" > "runs/probe_recipe/train_seed${seed}.log" 2>&1
}
for seed in 0 1 2 3 4 5 6 7; do run "$seed" & done
wait
for seed in 8 9; do run "$seed" & done
wait
echo ALL_DONE
