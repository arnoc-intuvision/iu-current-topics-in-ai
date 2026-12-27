#!/bin/zsh
# Train on clean data (200k steps), then fine-tune on corrupted data (100k) keeping the replay buffer.
PYTHON=${PYTHON:-python}
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs/probe_s12b

stage1() {
  local seed=$1
  "$PYTHON" scripts/train_sac.py --arm S0 --seed "$seed" --steps 200000 \
    --out runs/probe_s12b --dispatch-features --demo-steps 30000 --demo-decay 100000 \
    --hidden 1024,1024 --save-replay-buffer \
    --tag "S1.2b_pre_seed${seed}" > "runs/probe_s12b/train1_seed${seed}.log" 2>&1
}
stage2() {
  local seed=$1
  "$PYTHON" scripts/train_sac.py --arm S1 --seed "$seed" --steps 100000 \
    --out runs/probe_s12b --dispatch-features --hidden 1024,1024 \
    --init-from "runs/probe_s12b/sac_S1.2b_pre_seed${seed}.zip" \
    --load-buffer "runs/probe_s12b/buffer_S1.2b_pre_seed${seed}.npz" \
    --tag "S1.2b_seed${seed}" > "runs/probe_s12b/train2_seed${seed}.log" 2>&1
}

for seed in 0 1 2 3 4 5 6 7; do stage1 "$seed" & done
wait
for seed in 8 9; do stage1 "$seed" & done
wait
echo STAGE1_DONE
for seed in 0 1 2 3 4 5 6 7; do stage2 "$seed" & done
wait
for seed in 8 9; do stage2 "$seed" & done
wait
echo STAGE2_DONE
"$PYTHON" scripts/analysis/eval_arm.py --dir runs/probe_s12b --label S1.2b \
  --episodes 2 --compare S1 S0 > runs/probe_s12b/eval_report.txt 2>&1
echo ALL_DONE
