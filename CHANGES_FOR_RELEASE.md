# Changes made for the release

## v2.0.0 (2026-12-17)

- Added `one_pass/` (141 files, including its own `MANIFEST.sha256`) with the replication materials of the one-pass
  study. Two sentences were reworded to state that the combined v2.0.0 release carries DOI 10.5281/zenodo.25035443:
  `one_pass/README.md` (line 3) and `one_pass/MERGE.txt` (step 5). Their entries in `one_pass/MANIFEST.sha256` were
  updated. All 249 frozen experimental files remain unchanged (verify_freeze.sh: 249 OK).
- `README.md`: version set to 2.0.0, new section "One-pass study", a `one_pass/` row in the folder map, and the
  OpenFHE version used by each study (retry: 1.5.1; one-pass: 1.4.2).
- `CITATION.cff`: version 2.0.0, date-released 2026-12-17; title set to the combined release title "Selective and
  one-pass homomorphic inference with client-checkable class-margin bounds: code, frozen records and measurements";
  preferred-citation changed to the one-pass paper "One-Pass Homomorphic Inference with Compressed Class-Margin
  Certificates" (Mahwish Naz, Hyunyoung Oh).
- `SHA256SUMS`: recomputed for this repository (it had not been updated after the author-list fix) and the 141
  `one_pass/` files and `Supplementary.pdf` added; the archive-only server binary is still not listed.
  The freeze-manifest files (`SelectiveHE/runs/stage5/SHA256SUMS.freeze`, `FREEZE.json` and their copies in
  `results/stage05_2026-12-01/`) and all 249 frozen files are unchanged.
- `README.md` (revision of 2026-12-17): title and research description changed to the current manuscript, "One-Pass
  Homomorphic Inference with Compressed Class-Margin Certificates"; the release is described as the frozen
  retry-study records combined with the one-pass and multilayer experiments. The journal status line was removed.
  The description of `one_pass/` now lists only what it contains (source code, protocols,
  checksum manifest, aggregate results) and states that fitted decoders, trained models and raw measurement files
  are not included. "Quoted in the paper" for the freeze-manifest hash was replaced by its location in
  `results/stage05_2026-12-01/SHA256SUMS`.
- `CITATION.cff`: preferred-citation is now an unpublished entry (`type: unpublished`); the journal status line was
  removed.
- `Supplementary.pdf`: supplementary material of the manuscript, added at the release root.
- Authors in all release metadata: Mahwish Naz and Hyunyoung Oh.

The sections below describe the preparation of v1.0.0.

## v1.0.0

Absolute paths and hostnames were replaced by neutral placeholders in text and code files only.
Files listed in the freeze manifest (`SelectiveHE/runs/stage5/SHA256SUMS.freeze`) were never changed.

| Original | Placeholder |
|---|---|
| `/home/<user>/selective-he-inference/work` (the authors' workspace path) | `/path/to/selective-he-inference/work` |
| the lab server's full host name (not reproduced here) | `<HOST>` |
| the lab server's short host name (not reproduced here) | `<HOST>` |

Totals: 152 files, 285 replacements. No IP address, e-mail address, password, token, API key or SSH key was found (see the scan summary below).

## Not changed (frozen)

- `analysis/stage4_server/build/stage4_server` (frozen compiled binary): contains the build-time absolute paths of the
  OpenFHE header files (`/home/<user>/selective-he-inference/work/SelectiveHE/.deps/openfhe-install/include/...`), embedded
  by the compiler. Left unchanged so that its SHA-256 still matches the freeze manifest.

## Effect on checksums

The per-stage `results/*/SHA256SUMS` were not rewritten. These files listed there differ from their recorded hash only by the
replacements listed below: `results/stage03b_2026-12-01/manifest.json`, `results/stage04_2026-12-01/manifest.json`, `results/stage04_2026-12-01/protocol.json`, `results/stage04_2026-12-01/protocol_resume1.json`, `results/stage04b_2026-12-01/manifest.json`, `results/stage04b_2026-12-01/stage05_preregistration.md`, `results/stage05_2026-12-01/manifest.json`, `results/stage05_2026-12-01/stage05.md`, `results/stage05_2026-12-01/stage05_preregistration.md`, `results/stage06_2026-12-02/manifest.json`, `results/stage06_2026-12-02/stage06.md` (11 files).
Their logs (`*.log`) were not included. The release-wide `SHA256SUMS` covers the files as released.

## Every replacement (file: original → placeholder × count)

- `SelectiveHE/runs/guide/review1/manifest.json`: `<full host name>` → `<HOST>` × 1
- `SelectiveHE/runs/guide/review1/timing/timing.json`: `<full host name>` → `<HOST>` × 1
- `SelectiveHE/runs/guide/review2/manifest.json`: `<full host name>` → `<HOST>` × 1
- `SelectiveHE/runs/guide/review3/manifest.json`: `<full host name>` → `<HOST>` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep1/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep1/fast_only/openfhe-70afzpf6/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep1/fast_only/openfhe-70afzpf6/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep1/policy/fast/openfhe-8w92s453/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep1/policy/fast/openfhe-8w92s453/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep1/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep1/policy/precise/openfhe-kyoodq4n/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep1/policy/precise/openfhe-kyoodq4n/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep1/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep1/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep1/precise_only/openfhe-srjbqrc_/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep1/precise_only/openfhe-srjbqrc_/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep2/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep2/fast_only/openfhe-tvhq4mfx/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep2/fast_only/openfhe-tvhq4mfx/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep2/policy/fast/openfhe-h2ace3ye/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep2/policy/fast/openfhe-h2ace3ye/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep2/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep2/policy/precise/openfhe-6l26_1i8/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep2/policy/precise/openfhe-6l26_1i8/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep2/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep2/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep2/precise_only/openfhe-rfh8s340/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep2/precise_only/openfhe-rfh8s340/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep3/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep3/fast_only/openfhe-j9xqypqd/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep3/fast_only/openfhe-j9xqypqd/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep3/policy/fast/openfhe-_kntwop2/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep3/policy/fast/openfhe-_kntwop2/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep3/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep3/policy/precise/openfhe-ws5mmiv4/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep3/policy/precise/openfhe-ws5mmiv4/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep3/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep3/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep3/precise_only/openfhe-zxj8wiu7/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep3/precise_only/openfhe-zxj8wiu7/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep4/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep4/fast_only/openfhe-e2m8pgh9/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep4/fast_only/openfhe-e2m8pgh9/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep4/policy/fast/openfhe-q_lp2x1h/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep4/policy/fast/openfhe-q_lp2x1h/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep4/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep4/policy/precise/openfhe-nkr025l8/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep4/policy/precise/openfhe-nkr025l8/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep4/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep4/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep4/precise_only/openfhe-neyu7kyb/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep4/precise_only/openfhe-neyu7kyb/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep5/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep5/fast_only/openfhe-5k0h8o4s/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep5/fast_only/openfhe-5k0h8o4s/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep5/policy/fast/openfhe-ridsi_nk/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep5/policy/fast/openfhe-ridsi_nk/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep5/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep5/policy/precise/openfhe-sjek7xpw/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep5/policy/precise/openfhe-sjek7xpw/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b1/rep5/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep5/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep5/precise_only/openfhe-lm5fh4tk/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b1/rep5/precise_only/openfhe-lm5fh4tk/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep1/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep1/fast_only/openfhe-7vjjbuqt/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep1/fast_only/openfhe-7vjjbuqt/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep1/policy/fast/openfhe-7aroqv9d/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep1/policy/fast/openfhe-7aroqv9d/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep1/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep1/policy/precise/openfhe-uc2kgjim/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep1/policy/precise/openfhe-uc2kgjim/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep1/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep1/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep1/precise_only/openfhe-vu8uxo9i/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep1/precise_only/openfhe-vu8uxo9i/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep2/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep2/fast_only/openfhe-rk784ohn/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep2/fast_only/openfhe-rk784ohn/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep2/policy/fast/openfhe-fx1c7wps/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep2/policy/fast/openfhe-fx1c7wps/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep2/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep2/policy/precise/openfhe-gr_ob3xc/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep2/policy/precise/openfhe-gr_ob3xc/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep2/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep2/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep2/precise_only/openfhe-feo63c6z/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep2/precise_only/openfhe-feo63c6z/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep3/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep3/fast_only/openfhe-k5www7ra/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep3/fast_only/openfhe-k5www7ra/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep3/policy/fast/openfhe-xxzx7592/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep3/policy/fast/openfhe-xxzx7592/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep3/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep3/policy/precise/openfhe-9vb1rrl_/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep3/policy/precise/openfhe-9vb1rrl_/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep3/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep3/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep3/precise_only/openfhe-msishzdz/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep3/precise_only/openfhe-msishzdz/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep4/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep4/fast_only/openfhe-32gl_4rt/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep4/fast_only/openfhe-32gl_4rt/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep4/policy/fast/openfhe-sgqflj3a/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep4/policy/fast/openfhe-sgqflj3a/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep4/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep4/policy/precise/openfhe-ximo2hbb/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep4/policy/precise/openfhe-ximo2hbb/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep4/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep4/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep4/precise_only/openfhe-57tcx4d3/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep4/precise_only/openfhe-57tcx4d3/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep5/fast_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep5/fast_only/openfhe-q_1o_xhc/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep5/fast_only/openfhe-q_1o_xhc/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep5/policy/fast/openfhe-egbhyoe8/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep5/policy/fast/openfhe-egbhyoe8/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep5/policy/fast.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep5/policy/precise/openfhe-igen6lw3/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep5/policy/precise/openfhe-igen6lw3/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2/b16/rep5/policy/precise.cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep5/precise_only/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep5/precise_only/openfhe-ww6nw_5w/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2/b16/rep5/precise_only/openfhe-ww6nw_5w/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage2_probe/fast_b1/cache.private.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2_probe/fast_b1/openfhe-d262aw40/audited_result.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `SelectiveHE/runs/guide/stage2_probe/fast_b1/openfhe-d262aw40/invocation.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 4
- `SelectiveHE/runs/guide/stage4/measure/protocol.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1; `<full host name>` → `<HOST>` × 1
- `SelectiveHE/runs/guide/stage4/measure/protocol_resume1.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1; `<full host name>` → `<HOST>` × 1
- `SelectiveHE/runs/guide/stage5_step0/pendigits_measure/protocol.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1; `<full host name>` → `<HOST>` × 1
- `SelectiveHE/runs/guide/stage6/manifest.json`: `<full host name>` → `<HOST>` × 1
- `analysis/prof_2026-12-10_r1_budget.py`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 2
- `analysis/prof_2026-12-10_r3a_denominators.py`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1
- `analysis/stage2_run.sh`: `<short host name>` → `<HOST>` × 1
- `notes/manuscript_numcheck.md`: `<short host name>` → `<HOST>` × 1
- `notes/reproducibility_index.md`: `<short host name>` → `<HOST>` × 1
- `notes/stage05_preregistration.md`: `<short host name>` → `<HOST>` × 2
- `paper/figure_sources/make_figures.py`: `<short host name>` → `<HOST>` × 1
- `paper/figure_sources/make_tables.py`: `<short host name>` → `<HOST>` × 1
- `results/stage01_02_2026-11-27/environment.md`: `<full host name>` → `<HOST>` × 1; `<short host name>` → `<HOST>` × 1
- `results/stage03_2026-11-30/manifest.json`: `<full host name>` → `<HOST>` × 1
- `results/stage03b_2026-12-01/manifest.json`: `<full host name>` → `<HOST>` × 1
- `results/stage04_2026-12-01/manifest.json`: `<full host name>` → `<HOST>` × 1
- `results/stage04_2026-12-01/protocol.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1; `<full host name>` → `<HOST>` × 1
- `results/stage04_2026-12-01/protocol_resume1.json`: `/home/<user>/selective-he-inference/work` → `/path/to/selective-he-inference/work` × 1; `<full host name>` → `<HOST>` × 1
- `results/stage04b_2026-12-01/manifest.json`: `<full host name>` → `<HOST>` × 1
- `results/stage04b_2026-12-01/stage05_preregistration.md`: `<short host name>` → `<HOST>` × 2
- `results/stage05_2026-12-01/manifest.json`: `<full host name>` → `<HOST>` × 1
- `results/stage05_2026-12-01/stage05.md`: `<short host name>` → `<HOST>` × 1
- `results/stage05_2026-12-01/stage05_preregistration.md`: `<short host name>` → `<HOST>` × 2
- `results/stage06_2026-12-02/manifest.json`: `<full host name>` → `<HOST>` × 1
- `results/stage06_2026-12-02/stage06.md`: `<short host name>` → `<HOST>` × 1

## Safety scan summary (after the replacements, all files including binaries)

Patterns: IPv4 addresses; the lab host names (full and short forms); home paths `/home/...` and `~/...`; the
account name; e-mail addresses; private-key and SSH-key headers; API-key formats (GitHub, AWS, Slack,
Google) and `api_key`; the words `password`, `secret`, `token` (case-insensitive).

| Pattern | Remaining hits | Assessment |
|---|---|---|
| IPv4, e-mail, keys, API keys, `password` | 0 | — |
| host names | 0 | replaced |
| home paths | 1 frozen binary; 5 PNG figures | binary: frozen, unchanged (see above); PNG hits are random bytes of compressed image data (`~/s`, `~/K`, …), not paths |
| account name | 1 frozen binary; 3 notes files | binary: see above; notes: the author's name in approval lines of the Stage 5 pre-registration (public author, kept) |
| `secret` | 105 lines | OpenFHE API names (`secretKey`, `SecretKeyDist`) and result fields `"secret_key_saved": false` |
| `token` | 4 files | parser function `token()` in the C++ harness and a docstring about numerical tokens |

## Wording change

Three lines were reworded because they named internal workspace files that are not part of the release.
No number or result was altered, and the workspace originals are unchanged.

| File | Line | Old wording | New wording |
|---|---:|---|---|
| `notes/numcheck_round_3.md` | 15 | workspace instructions / Document 4 (Stage 2: batch 1 and 16) | experiment plan (Document 4, Stage 2: batch 1 and 16) |
| `EXCLUDED.md` | 30 | and the workspace instructions (internal files). | and the internal workspace instruction files. |
| `results/stage01_02_2026-11-27/environment.md` | 3 | Recorded 2026-11-27 (KST) at the start of FIRST_TASK.md. All Stage 1 and Stage 2 | Recorded 2026-11-27 (KST) at the start of the Stage 1/2 work. All Stage 1 and Stage 2 |

## DOI inserted

The reserved Zenodo DOI of this release was inserted. No number or result was altered.

| File | Line | Old text | New text |
|---|---|---|---|
| `README.md` | 6 | DOI: TODO-DOI | Release DOI: 10.5281/zenodo.25035443 |
| `README.md` | 8 (new line) | — | Archive deposit: https://doi.org/10.5281/zenodo.25035443 (version 1.0.0) |
| `README.md` | 27 | (DOI: TODO-DOI) | (DOI: 10.5281/zenodo.25035443) |
| `CITATION.cff` | 7 | doi: TODO-DOI | doi: 10.5281/zenodo.25035443 |
| `CITATION.cff` | 29 | doi: TODO-DOI (under preferred-citation) | line removed: preferred-citation describes the journal article, which has no DOI yet; the Zenodo DOI identifies the release, not the article |
