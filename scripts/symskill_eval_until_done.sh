#!/usr/bin/env bash
# Run a MuJoCo eval split on Modal to completion: re-invoke with --resume until every (spec, seed)
# pair is recorded (client drops / preemptions), at most 6 attempts.
#   bash scripts/symskill_eval_until_done.sh heldout 1000-1002 381
set -u
split=$1; seeds=$2; total=$3
dst=out/symskill_stats/eval_${split}.jsonl
for attempt in 1 2 3 4 5 6; do
  n=$( [ -f "$dst" ] && grep -c . "$dst" || echo 0 )
  [ "$n" -ge "$total" ] && break
  echo "attempt $attempt: $n/$total recorded"
  uv run --with modal python -m modal run scripts/modal_symskill_eval.py --split "$split" --seeds "$seeds" --resume
done
echo "final: $(grep -c . "$dst")/$total recorded"
