#!/bin/zsh
# Fine-tune the clean S0 models on corrupted data for 150k steps with an empty replay buffer.
PYTHON=${PYTHON:-python}
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs/probe_s12
run() {
  local seed=$1
  "$PYTHON" scripts/train_sac.py --arm S1 --seed "$seed" --steps 150000 \
    --out runs/probe_s12 --dispatch-features --hidden 1024,1024 \
    --init-from "runs/protocol/sac_S0_seed${seed}.zip" \
    --tag "S1.2_seed${seed}" > "runs/probe_s12/train_seed${seed}.log" 2>&1
}
for seed in 0 1 2 3 4 5 6 7; do run "$seed" & done
wait
for seed in 8 9; do run "$seed" & done
wait
echo ALL_DONE
