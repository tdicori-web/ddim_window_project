#!/bin/bash
# dicori's Phase 2 interventions, run serially after the currently-running job.
# The QOS allows ONE job (including queued), so we WAIT for each to leave the queue,
# then submit the next -- like chain_baselines.sh but no --resume (each is a single
# 100k run that fits in the 4h wall). Launch detached so it survives VPN/SSH drops:
#   nohup setsid bash chain_phase2.sh [jobid_to_wait_for] >> ~/chain_phase2.log 2>&1 < /dev/null &
cd "$(dirname "$0")" || exit 1
POLL=${POLL:-120}
say() { echo "$* $(date)"; }

wait_job() {   # a clean empty answer (or "Invalid job id") means the job is gone
  local out
  while true; do
    if out=$(squeue -h -j "$1" 2>&1); then [ -z "$out" ] && return
    elif [[ $out == *"Invalid job id"* ]]; then return; fi
    sleep "$POLL"
  done
}
submit() {     # retries: a just-finished job can still count against the 1-job limit
  local i
  for i in $(seq 1 10); do
    jid=$(sbatch --parsable "$@") && [ -n "$jid" ] && return 0
    sleep "$POLL"
  done
  say "sbatch kept failing, giving up"; exit 1
}

# tag|extra-flags, one per line. dicori owns wd + ema; wd is already running, so only
# ema remains. (To chain more of your own rows later, add lines here.)
JOBS=( "ema|--ema_decay 0.999" )

if [ -n "$1" ]; then say "waiting for running job $1"; wait_job "$1"; say "job $1 left the queue"; fi

for spec in "${JOBS[@]}"; do
  tag=${spec%%|*}; extra=${spec#*|}
  submit -J mf_${tag} -o logs/${tag}_%j.out run_one.sbatch 256 0 100000 5000 2000 1e-2 celeba "$tag" "$extra"
  say "submitted $tag as $jid"
  wait_job "$jid"
  say "$tag ended (results in runs/celeba_${tag}_n256_s0_lr1e-2/)"
done
say "PHASE2 (dicori) DONE"
