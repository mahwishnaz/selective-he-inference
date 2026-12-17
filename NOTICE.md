# Notice: starter implementation bundle

`SelectiveHE/` contains the starter implementation bundle on which the experiments build
(SelectiveHE research starter, version 0.1.0, 27 October 2026, package name `selective-he-research-starter`).

- It ships its own licence file, `SelectiveHE/LICENSE`: MIT License, "Copyright (c) 2026 The project contributors".
  That file is included unchanged.
- Its third-party notes, `SelectiveHE/THIRD_PARTY.md`, are included unchanged. They name the UCI datasets
  (CC BY 4.0) and the separately downloaded dependencies (Python, NumPy, Matplotlib, OpenFHE 1.5.1 under BSD-2-Clause).
- `SelectiveHE/MANIFEST.json` is the bundle's own file manifest (included unchanged; it is one of the 249 frozen files).
  The bundle's `data/raw/` archives, `examples/` outputs, `build/` and `.deps/` folders are not included (see `EXCLUDED.md`),
  so `scripts/verify_manifest.py` will report those files as missing.
- No starter source file was modified for the experiments; the new code of this paper is in `analysis/` and
  `paper/figure_sources/` (MIT, `LICENSE`). Files under `SelectiveHE/runs/` are results (CC BY 4.0, `LICENSE-DATA.md`).

OpenFHE itself is not included. It is built from the official repository (v1.5.1, commit
1306d14f8c26bb6150d3e6ad54f28dfe1007689e, BSD-2-Clause) by `SelectiveHE/scripts/build_openfhe.sh`.
The frozen server binary `analysis/stage4_server/build/stage4_server` was linked against that OpenFHE build;
in the GitHub copy it is not included and is stored only in the archive deposit (see README, "Where the files live").
