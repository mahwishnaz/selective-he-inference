Reading the recorded results

This directory contains aggregate tables for the original one-pass pilot and
the subsequent representation and systems studies. Paths mirror the experiment
folders so the figure scripts can run on a temporary copy of these inputs.
Run python3 -B tools/check.py from the one_pass directory to check the totals.

Study                                      Evidence relative to this directory

Digit validation and rule budgets          paper3_pilot/results/validation.csv
                                            paper3_pilot/results/sparse/
Real digit checks, same response            paper3_pilot/results/he/reduced/audit.csv
Kernel and profile comparisons              paper3_pilot/results/he/
Feature controls                            paper3_extension/ablations/summary.csv
Unlimited affine rule diagnostic            paper3_extension/oracle/results/final_unbounded.csv
Bounded coefficient control                 paper3_extension/oracle/results/final_box3.csv
Equal output budgets                        paper3_extension/equal/results/coverage.csv
Paired width comparisons                    paper3_extension/rank/results/paired_summary.csv
Official HAR test                           paper3_extension/har/summary.csv
Official Landsat test                       paper3_extension/landsat/results/results.csv
Single-host kernel controls                 paper3_extension/one/ and paper3_extension/bsgs/
Two-host digit and HAR checks               paper3_extension/net/summary.csv
Two-host width-64 layout comparison         paper3_extension/net/wide/audit.csv
Multilayer results                          ../paper3_deep/aggregates/

The files are separate from generated working directories. Subject-specific HAR
columns and individual model hashes were removed from the reporting copy. The
included HE controls retain unfavorable cases, including allowance exceedances
for the early simple kernel. Report those separately from the accepted final
configuration.

The equal-wire comparison for a single hidden layer uses the faster of the two
direct layouts. It includes the local gate. Its 53.4% reduction applies to
the measured warm batches under that layout. In the multilayer study, recorded
times end at decryption and local gate replays are reported separately. The
full-suffix control exposes the entire remaining network and certified more
decisions in that experiment. These timings have different endpoints.

The Image Segmentation and Landsat test results use ideal responses with
nonzero error guards. Per-seed counts reuse the same regions or neighborhoods.
The external test sets serve different purposes and should not be pooled.
