# Third-party data and dependencies

## Included dataset archives

The archives in `data/raw/` retain their original downloaded bytes. They were
retrieved from the official UCI repository on 27 October 2026. Both dataset pages
state CC BY 4.0; attribution is retained here and in prepared manifests.

- E. Alpaydin and F. Alimoglu (1996), *Pen-Based Recognition of Handwritten Digits*.
  UCI Machine Learning Repository, DOI:10.24432/C5MG6K.
  https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits
- E. Alpaydin and C. Kaynak (1998), *Optical Recognition of Handwritten Digits*.
  UCI Machine Learning Repository, DOI:10.24432/C50P49.
  https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits

License text: https://creativecommons.org/licenses/by/4.0/

The starter creates class-stratified roles inside the original training files and
applies the declared dyadic preprocessing. Derived model weights and experimental
outputs are research examples, not original UCI annotations. Original test files
remain separate and were not evaluated in the recorded release pilots.

| Archive | Bytes | SHA256 |
|---|---:|---|
| `pendigits.zip` | 1668118 | `1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64` |
| `optdigits.zip` | 591292 | `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0` |

Exact download URLs are in `selective_he/data.py`. Per-row writer identifiers are
not available in the processed CSV members. The original train/test row indices
are file-local identifiers.

## Dependencies downloaded separately

- Python: Python Software Foundation license; https://www.python.org/
- NumPy 2.3.5: BSD-style license; https://numpy.org/
- Optional Matplotlib 3.10.8: https://matplotlib.org/
- OpenFHE 1.5.1: official BSD-2-Clause repository and its separately licensed
  dependencies; https://github.com/openfheorg/openfhe-development/tree/v1.5.1

These dependency source trees, wheels, shared libraries, binaries, and secret
keys are not distributed in this ZIP. The build script downloads OpenFHE and its
recorded submodules from the official public repository. Consult their original
license files for their terms.

## Starter code

New code in this bundle is covered by the accompanying MIT `LICENSE`. Dataset and
dependency licenses remain separate. The handbook cites primary literature and
official documentation; it does not redistribute their paper PDFs.
