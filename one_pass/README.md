One-pass homomorphic inference with compressed class-margin certificates

This directory contains the experiments for the one-pass method. It can be added to the repository that contains SelectiveHE/ without replacing any of the original score-and-retry files. The 249-file freeze manifest describes that earlier study only. The combined v2.0.0 release, which contains both studies, carries the DOI 10.5281/zenodo.25035443.

Quick start

From the repository root, check the distributed files and recompute the main comparisons from the published counts. This command uses the Python standard library and does not need data, a server or an OpenFHE installation.

    python3 -B one_pass/tools/check.py

For a numerical check of the bounds and the two multilayer decoders, install the Python dependencies in an isolated environment. The synthetic check needs a C++20 compiler with signed 128-bit integers. The plotting option writes to a new directory. It reads the included aggregates, without fitting models or loading evaluation inputs.

    cd one_pass
    python3 -m venv .venv
    . .venv/bin/activate
    python3 -m pip install -r requirements.txt
    python3 -B tools/check.py --synthetic --plots build/figures

The original experiments used Python 3.13 on Linux x86-64. The supplied dependency versions reflect the research environment. Plot labels use Lato and DejaVu Sans. Matplotlib can substitute a locally available font. Keep Python assertions enabled. Use the --allow-edits option only when you have deliberately changed source files and want to rerun the numerical checks without checking file digests.

Where to start

1. paper3_pilot/README.txt covers the learned quadratic features, client rules, budget controls, digit validation and width experiments. Its input adapter accepts a v1.0.0 checkout or ZIP plus the original starter ZIP or the two UCI digit archives. It checks 30 frozen JSON files and two training members.

2. paper3_extension/README.txt covers the fixed-map obstruction, reconstruction guards, comparator layouts, activity recognition, Landsat and two-host measurements. The obstruction applies to the stated affine family on a fixed map.

3. paper3_deep/README.txt covers the recursive bounds for networks with two, three, four and six hidden ReLU layers. It includes the matched dense quadratic control, the independent Image Segmentation protocol and two-host Dry Bean checks.

4. exploratory/README.txt documents the earlier development scripts. Their screens informed the method. Use the main study folders to reproduce the reported comparisons.

5. reported/README.txt lists the sources for the main results. The CSVs in reported/ and paper3_deep/aggregates/ are summaries. The data-free check validates their consistency. Reproducing the measurements requires additional inputs and, for encrypted runs, an OpenFHE build.

Running new experiments

Use a fresh working copy for each campaign. The original digit test files and reserved Dry Bean rows are unnecessary for these checks. The external tests have already been evaluated. Their score commands are for a separately planned replication. The default checks never invoke them. Keep new outputs and manifests separate from archived measurements. Use a matched set of fitted parameters, decoder and response files throughout a run.

For the optional encrypted benchmarks, install OpenFHE 1.4.2 on Linux, native 64-bit, MATHBACKEND 4. The following command builds all nine distinct encrypted executables in build/bin. Set --prefix or --libdir for a nonstandard installation. The optional --target net builds only the shared transport kernel. Individual study guides specify where the programs must be placed for each experiment.

    python3 -B tools/build_he.py --prefix /usr/local

The benchmark programs assume trusted research hosts and honest evaluation. No remote address, credential or key is bundled. The client can learn class-weight differences and other model information from the public decoder. A bound on simultaneous CKKS error is an assumption. Observed error maxima apply to the recorded runs.

Interpretation and reuse

Coverage measures agreement that can be certified against the fixed reference. Accuracy measures correctness against task labels. A client may certify the reference decision even when the task label differs. Multiple seeds reuse the same inputs.

Code is under MIT. Original result tables, research plans and reproducibility manifests are under CC BY 4.0. See LICENSE, LICENSE-STARTER and NOTICE.txt. Verify the derivations, implementation and measurements before relying on them.
