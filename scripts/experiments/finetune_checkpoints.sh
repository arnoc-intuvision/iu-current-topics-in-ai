#!/bin/zsh
# Repeat the kept-buffer fine-tuning, saving a checkpoint every 10k steps. Run finetune_kept_buffer.sh first.
PYTHON=${PYTHON:-python}
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs/probe_s12c

stage2() {
  local seed=$1
  "$PYTHON" scripts/train_sac.py --arm S1 --seed "$seed" --steps 100000 \
    --out runs/probe_s12c --dispatch-features --hidden 1024,1024 \
    --init-from "runs/probe_s12b/sac_S1.2b_pre_seed${seed}.zip" \
    --load-buffer "runs/probe_s12b/buffer_S1.2b_pre_seed${seed}.npz" \
    --checkpoint-every 10000 \
    --tag "S1.2c_seed${seed}" > "runs/probe_s12c/train2_seed${seed}.log" 2>&1
}

for seed in 0 1 2 3 4 5 6 7; do stage2 "$seed" & done
wait
for seed in 8 9; do stage2 "$seed" & done
wait
echo STAGE2_DONE
"$PYTHON" scripts/analysis/eval_ladder.py --dir runs/probe_s12c --tag S1.2c \
  --episodes 2 --workers 8 > runs/probe_s12c/ladder_report.txt 2>&1
echo ALL_DONE
