#!/bin/zsh
# S3 with the CNN reliability head instead of the MLP head: 10 seeds, 300k steps.
PYTHON=${PYTHON:-python}
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs/probe_s3cnn
run() {
  local seed=$1
  "$PYTHON" scripts/train_sac.py --arm S3 --seed "$seed" --steps 300000 \
    --out runs/probe_s3cnn --dispatch-features --demo-steps 30000 --demo-decay 100000 \
    --hidden 1024,1024 --head runs/head_bench/conv_head.pt \
    --tag "S3C_seed${seed}" > "runs/probe_s3cnn/train_seed${seed}.log" 2>&1
}
for seed in 0 1 2 3 4 5 6 7; do run "$seed" & done
wait
for seed in 8 9; do run "$seed" & done
wait
echo ALL_DONE
