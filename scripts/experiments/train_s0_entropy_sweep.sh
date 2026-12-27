#!/bin/zsh
# S0 with fixed entropy coefficients 0.01, 0.05 and 0.2: 4 seeds, 250k steps.
PYTHON=${PYTHON:-python}
cd "$(dirname "$0")/../.." || exit 1

run() {
  local ent=$1 seed=$2
  mkdir -p "runs/probe_ent${ent}"
  "$PYTHON" scripts/train_sac.py --arm S0 --seed "$seed" --steps 250000 \
    --out "runs/probe_ent${ent}" --ent-coef "$ent" \
    --tag "S0e${ent}_seed${seed}" > "runs/probe_ent${ent}/train_seed${seed}.log" 2>&1
}

batch1=( "0.01 0" "0.01 1" "0.01 2" "0.01 3" "0.05 0" "0.05 1" "0.05 2" "0.05 3" )
for j in "${batch1[@]}"; do run ${=j} & done
wait
batch2=( "0.2 0" "0.2 1" "0.2 2" "0.2 3" )
for j in "${batch2[@]}"; do run ${=j} & done
wait
echo ALL_DONE
