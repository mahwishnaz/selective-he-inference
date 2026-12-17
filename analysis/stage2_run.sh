#!/usr/bin/env bash
# Stage 2 (Document 4 p.4; Handbook ch.16): cost of a retry on real OpenFHE.
# Predeclared protocol (fixed before any timing was seen):
#   model/profiles/artifacts: runs/guide/optdigits (fast deg 2 + sparse_bundle,
#   precise deg 6 + precise_global); role val; input IDs from the CLI's own
#   subset rule (seed 101) so all three routes see identical rows.
#   batch sizes 1 and 16; 5 repetitions; no discarded warm-up (every invocation
#   is a fresh process with fresh keys = cold); route order rotated per rep.
#   Runs sequentially on <HOST>; no other project job runs concurrently.
# Run from SelectiveHE/:  bash ../analysis/stage2_run.sh runs/guide/stage2
set -euo pipefail
out=${1:?output root}
r=runs/guide/optdigits
bin=build/selective_he_openfhe
[[ -e "$out" ]] && { echo "refusing to reuse $out" >&2; exit 2; }
mkdir -p "$out"
common=(--model $r/model/model.json --data $r/dataset --role val --binary $bin)
fast_only()    { python -m selective_he he "${common[@]}" --limit "$1" --profile $r/model/fast.json \
                   --artifact $r/experiment/public/sparse_bundle.json --settings configs/he_fast.json --out "$2"; }
precise_only() { python -m selective_he he "${common[@]}" --limit "$1" --profile $r/model/precise.json \
                   --artifact $r/experiment/public/precise_global.json --settings configs/he_precise.json --out "$2"; }
policy()       { python -m selective_he he-policy "${common[@]}" --limit "$1" --profile $r/model/fast.json \
                   --artifact $r/experiment/public/sparse_bundle.json --precise-profile $r/model/precise.json \
                   --precise-artifact $r/experiment/public/precise_global.json \
                   --settings configs/he_fast.json --precise-settings configs/he_precise.json --out "$2"; }
orders=("fast_only precise_only policy" "precise_only policy fast_only" "policy fast_only precise_only")
for b in 1 16; do
  for rep in 1 2 3 4 5; do
    order=${orders[$(( (rep-1) % 3 ))]}
    for route in $order; do
      dir="$out/b$b/rep$rep/$route"; mkdir -p "$dir"
      echo "$(date -Is) start b=$b rep=$rep route=$route"
      $route "$b" "$dir" > "$dir/stdout.json" 2> "$dir/stderr.txt"
      echo "$(date -Is) done  b=$b rep=$rep route=$route"
    done
  done
done
echo "$(date -Is) ALL_DONE"
