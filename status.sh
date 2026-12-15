#!/bin/bash
CODE=/truenas/home/$USER/memflow
echo "===== jobs ====="
squeue -u $USER -o "%.8i %.14j %.2t %.10M %.10L %R"
echo; echo "===== latest step | fid per run ====="
for log in $CODE/logs/{lfw_base_n,cal-,base-}*_*.out; do
  [ -f "$log" ] || continue
  s=$(grep -o "'step': [0-9]*" "$log" | tail -1)
  f=$(grep -o "'fid': [0-9.]*" "$log" | tail -1)
  echo "$(basename "$log"): ${s:-no steps} ${f:+| $f}"
done
echo; echo "===== finished (results.json) ====="
for r in $CODE/runs/lfw_base_n*; do
  [ -f "$r/results.json" ] && echo "$(basename "$r"): DONE"
done
