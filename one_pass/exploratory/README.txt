Development studies

These early validation programs show which alternatives were tried before
the final compilers. They are included for transparency. Their floating-point
screens use earlier objectives and thresholds. The manuscript's numerical
claims use the audited implementations in the three main study directories.

Use the training_only.zip and reference_only.zip prepared by the pilot adapter.
Set SELECTIVE_STARTER and SELECTIVE_RELEASE to their absolute paths as described
in paper3_pilot/README.txt. Run the following from one_pass. Neither official
digit test member is needed.

  python3 -B exploratory/score_bounds/experiment.py
  python3 -B exploratory/score_bounds/compact.py
  python3 -B exploratory/decoders/trial.py
  python3 -B exploratory/decoders/optimize.py
  python3 -B exploratory/decoders/paircomp.py

The guide models matched the frozen seed 7 models for both datasets. The
public scripts use these verified copies and reconstruct the same validation
subset from seed 101. This removes a dependency on private per-input score
records. The exact integer version of the direct envelope check lives in
paper3_pilot/src/exact.py. paircomp.py writes its checkpoints under
exploratory/decoders/results/.

The next four programs require previously fitted pilot heads. For checkbank.py
also fit the eight-cluster bank as described in paper3_pilot/README.txt.

  for script in decode decode2 decode3
  do
    python3 -B "exploratory/decoders/$script.py" --bundle "$SELECTIVE_STARTER" --release "$SELECTIVE_RELEASE" --base paper3_pilot/results/compact
  done
  python3 -B exploratory/decoders/checkbank.py

The decoder screens explore nonnegative weights, signed constrained weights
and cluster-specific weights, respectively. checkbank.py compares the fitted
bank with both original profiles on development and validation inputs.
