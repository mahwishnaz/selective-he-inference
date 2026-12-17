#!/usr/bin/env bash
# GitHub copy: verify the 249 files of the Stage 5 freeze against SelectiveHE/runs/stage5/SHA256SUMS.freeze.
# The manifest is byte-identical to the deposited one. The two scripts it names at ../analysis/ are checked in
# frozen_scripts/. One frozen file, the compiled warm server, is stored only in the archive deposit (see README);
# if it is missing, this script reports it and exits non-zero. Exit code 0 only when all 249 files verify.
set -uo pipefail
cd "$(dirname "$0")/../SelectiveHE"
BIN_MANIFEST="../analysis/stage4_server/build/stage4_server"
BIN_PATH="analysis/stage4_server/build/stage4_server"
BIN_HASH="44dab1405e1239aa47378c3fca95f141b643740dd2b0fb9e2887f6257e309e32"
LIST=$(sed -e 's#  \.\./analysis/stage4_des\.py$#  ../frozen_scripts/stage4_des.py#' \
           -e 's#  \.\./analysis/stage4_live\.py$#  ../frozen_scripts/stage4_live.py#' \
           runs/stage5/SHA256SUMS.freeze)
TOTAL=$(printf '%s\n' "$LIST" | grep -c .)
if [ -f "$BIN_MANIFEST" ]; then
    printf '%s\n' "$LIST" | sha256sum -c -
    exit $?
fi
REST=$(printf '%s\n' "$LIST" | grep -v "  $BIN_MANIFEST\$")
printf '%s\n' "$REST" | sha256sum -c -
STATUS=$?
OK=$(printf '%s\n' "$REST" | sha256sum -c - 2>/dev/null | grep -c ': OK$')
if [ "$STATUS" -ne 0 ]; then
    echo "FAILED: only $OK of $((TOTAL - 1)) present frozen files verify (see above)." >&2
    exit 1
fi
echo "$OK OK; 1 file stored only in the archive deposit: $BIN_PATH, expected sha256 $BIN_HASH; download it from the deposit, place it at $BIN_PATH and run again for $TOTAL/$TOTAL"
exit 2
