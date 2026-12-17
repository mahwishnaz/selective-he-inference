# Selective HE research starter

**Document 3 implementation bundle, version 0.1.0 (27 October 2026).**

This is a working research foundation for *Selective Homomorphic Inference with
Client-Evaluable Error Bounds*. Read Document 0 for background and Document 1 for
the research proposal. The companion Document 2 explains this repository in detail.

The code proves whole-box **mathematical approximation** bounds for a frozen
one-hidden-ReLU network and polynomial replacement. It also runs **actual OpenFHE
CKKS** through an optional C++ harness. These are separate evidence layers: the
starter has **not proved a whole-domain CKKS execution allowance**. A gate `PASS`
on actual CKKS output remains conditional on its recorded execution premise.

## Start here

Open a terminal in this directory, containing `pyproject.toml`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m selective_he doctor
python -m unittest discover -s tests -v
python -m selective_he toy --out runs/toy
python -m selective_he pipeline --config configs/synthetic_pilot.json
```

The core verifier and its tests use the standard library. Training and complete
pilots require NumPy. The validated environment is Python 3.12.14 / NumPy 2.3.5.
Run commands from the checkout root; installation of the package is optional.
Without an OpenFHE binary, exactly the explicitly marked real-HE integration test
is skipped; the remaining tests still run. This skip does not mean HE was tested.

## What is implemented

| Component | Location | Role |
|---|---|---|
| Exact arithmetic and frozen identities | `selective_he/exact.py`, `model.py` | Fractions, canonical JSON, SHA256 content identities |
| Whole-box verifier | `selective_he/verify.py` | Exact Bernstein residual enclosure and signed class-gap projection |
| Public metadata and checker | `selective_he/artifact.py` | All-competitor strict gate, routing, inheritance, outward rounding |
| Nine compiler methods | `selective_he/compiler.py` | Four static formats, two geometric dense trees, adaptive dense and sparse methods |
| Data and MLP training | `data.py`, `training.py` | Official split preservation, NumPy training, dyadic freezing, polynomial fitting |
| One-ReLU CNN | `selective_he/cnn.py` | Train a tiny CNN, preserve shared kernels, expand exactly into supported model |
| Experiments and CLI | `experiments.py`, `cli.py` | Common score caches, paired comparisons, selective replay and real HE policy |
| Real CKKS backend | `cpp/`, `selective_he/openfhe.py` | Pinned OpenFHE 1.5.1 local functional harness |
| Diagnostics and audit | `scripts/` | Explain blockers, sweep budgets, plot, recheck owner-held proofs |

## Real datasets

The original public UCI archives are included for offline preparation. Their
authors, source URLs, license, and SHA256 hashes are listed in `THIRD_PARTY.md`.
The original test rows remain separate. Pilot configurations report validation
subsets; they are **not final held-out test results**.

```bash
python -m selective_he pipeline --config configs/pendigits_pilot.json
python -m selective_he pipeline --config configs/optdigits_pilot.json
python -m selective_he pipeline --config configs/optdigits_cnn_pilot.json
```

Each run saves a model, two polynomial profiles, exact published artifacts,
private compiler logs, a common score cache, evaluations, policy replay, and a CSV
comparison. The run manifest records the configuration, IDs, role indices, and
environment. Existing run paths can be overwritten: use a new `--out` path for an
immutable experiment record.

## Results already obtained

Read `examples/results/README.md` before interpreting the snapshots. The initial
pilots include unfavorable findings: the simplest directional global bound is a
strong baseline, and current real-data approximation bounds often accept few
inputs. This bundle demonstrates a functioning research pipeline; it does not
demonstrate the proposed method's superiority or an end-to-end speedup.

The actual CKKS evidence includes public synthetic fixtures, a trained synthetic
two-stage run, and a trained OptDigits MLP run. There is no two-host deployment,
WAN measurement, fully certified CKKS error model, or optimized encrypted CNN.

## Actual CKKS

Read `docs/OPENFHE.md` and `docs/HE_EVIDENCE_BOUNDARY.md` first.

```bash
bash scripts/build_openfhe.sh --jobs 2
SELECTIVE_HE_OPENFHE_BINARY="$PWD/build/selective_he_openfhe" \
  python -m unittest discover -s tests -p 'test_openfhe_io.py' -v
```

The build downloads the exact official OpenFHE commit and its submodules. It
installs into the checkout, needs public HTTPS access, and does not use `sudo`.
The source/build dependencies and compiled executable are intentionally not in
this ZIP. The regular Python pilots do not need them.

## Documentation map

- `docs/IMPLEMENTATION_HANDBOOK.md`: complete editable source of Document 2.
- `docs/IMPLEMENTATION_CONTRACT.md`: API and public format contract.
- `docs/COMPILER.md`: synthesis behavior, budgets, baselines, and limitations.
- `docs/OPENFHE.md`: installation, packing, actual measurements, troubleshooting.
- `docs/HE_EVIDENCE_BOUNDARY.md`: exactly what actual execution does and does not prove.
- `docs/STUDENT_TASKS.md`: ordered student deliverables and decision gates.
- `examples/results/`: saved pilot configurations, models, artifacts, reports.

Do not publish files marked `.private.json` as client metadata. They may contain
model weights, input data, reference outputs, and development diagnostics.
The only intended public scientific objects are the declared public bound
artifacts; their model-derived information is itself an explicit disclosure.

## License

New starter code: MIT (`LICENSE`). Dataset and dependency rights remain with
their original authors (`THIRD_PARTY.md`).
