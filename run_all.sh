#!/usr/bin/env bash
# Run the full A4D evaluation (all 7 attacks of the paper) on 2 datasets,
# spread over the available GPUs. Each job has its own output folder.
#   bash run_all.sh            -> results/<dataset>/<attack>/...
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
NGPU=$(nvidia-smi -L | wc -l)
declare -A DIRS=( [imagenette]=data/imagenette2-320/val [tinyimagenet]=data/tiny-imagenet-200/val )
ATTACKS=(fgsm pgd bim square cw deepfool autoattack)

JOBS=()
for a in "${ATTACKS[@]}"; do for d in imagenette tinyimagenet; do JOBS+=("$d:$a"); done; done

mkdir -p logs
worker() {  # $1 = gpu id; takes every NGPU-th job
  local g=$1 i=0
  for job in "${JOBS[@]}"; do
    if (( i % NGPU == g )); then
      d=${job%%:*}; a=${job##*:}
      CUDA_VISIBLE_DEVICES=$g $PY A4D.py --img_dir "${DIRS[$d]}" --attack "$a" \
        --out_dir "results/$d/$a" > "logs/${d}_${a}.log" 2>&1
      echo "[gpu$g] $d $a: $(grep -E 'A4D AUROC' logs/${d}_${a}.log || echo FAILED)"
    fi
    i=$((i+1))
  done
}
for ((g=0; g<NGPU; g++)); do worker "$g" & done
wait
echo ALL_DONE
