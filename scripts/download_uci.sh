#!/usr/bin/env bash
# Download the two UCI archives into SelectiveHE/data/raw/ and check their SHA-256 sums.
# Licence of the data: CC BY 4.0 (UCI Machine Learning Repository).
#   OptDigits: Alpaydin, E. & Kaynak, C. (1998). doi:10.24432/C50P49
#   PenDigits: Alpaydin, E. & Alimoglu, F. (1996). doi:10.24432/C5MG6K
# Each archive contains the official test file (optdigits.tes, pendigits.tes). The protocol of the
# paper keeps the official test split unopened until the frozen protocol (Stage 5) is replayed:
# do not train, tune or inspect anything on the .tes files before that.
set -euo pipefail
cd "$(dirname "$0")/../SelectiveHE"
mkdir -p data/raw
curl -fL --retry 3 -o data/raw/optdigits.zip "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
curl -fL --retry 3 -o data/raw/pendigits.zip "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip"
sha256sum -c - <<'SUMS'
0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0  data/raw/optdigits.zip
1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64  data/raw/pendigits.zip
SUMS
