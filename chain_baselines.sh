#!/bin/bash
# Runs the remaining baselines one at a time (the QOS allows ONE submitted job per user).
#   nohup setsid bash chain_baselines.sh [jobid_to_wait_for] >> ~/chain_baselines.log 2>&1 < /dev/null &
# base-n512 takes longer than the 4h wall: it is resubmitted with --resume until
# evaluate.py has written summary.json.
cd "$(dirname "$0")" || exit 1
POLL=${POLL:-120}
say() { echo "$* $(date)"; }

wait_job() {   # only a clean empty answer (or "Invalid job id") means the job is gone
  local out
  while true; do
    if out=$(squeue -h -j "$1" 2>&1); then [ -z "$out" ] && return
    elif [[ $out == *"Invalid job id"* ]]; then return; fi
    sleep "$POLL"
  done
}

submit() {     # retries: a just-finished job can still count against the limit
  local i
  for i in 1 2 3 4 5 6 7 8 9 10; do
    jid=$(sbatch --parsable "$@") && [ -n "$jid" ] && return 0
    sleep "$POLL"
  done
  say "sbatch kept failing, giving up"; exit 1
}

last_ckpt() { ls "$1"/ckpt_*.pt 2>/dev/null | tail -n 1; }

if [ -n "$1" ]; then say "waiting for job $1"; wait_job "$1"; say "job $1 left the queue"; fi

N=512; STEPS=160000; OUT=runs/celeba_base_n${N}_s0_lr1e-2
for part in 1 2 3 4; do
  [ -f "$OUT/summary.json" ] && break
  before=$(last_ckpt "$OUT")
  submit -J mf_base-n${N} -o logs/base-n${N}_%j.out run_one.sbatch $N 0 $STEPS 5000 2000 1e-2 celeba base "--resume"
  say "submitted base-n${N} part $part as $jid"
  wait_job "$jid"
  say "base-n${N} part $part ended, last checkpoint: $(last_ckpt "$OUT")"
  if [ ! -f "$OUT/summary.json" ] && [ "$(last_ckpt "$OUT")" = "$before" ]; then
    say "base-n${N} made no progress, stopping: check logs/base-n${N}_$jid.out"; exit 1
  fi
done
[ -f "$OUT/summary.json" ] && say "ALL BASELINES DONE" || say "base-n${N} NOT complete after 4 jobs"
