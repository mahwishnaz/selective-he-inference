# Security and limitations

This is research code that accompanies a paper. It is not intended for production use, has not been audited,
and must not be used to protect real data.

- The CKKS execution allowance eta is an empirical assumption (`formal_eta_validated: false`), not a proved bound.
  An accepted label equals the reference label only under honest execution, owner-verified approximation bounds
  and that assumed allowance (Lemma 1 of the paper). Observed execution errors are observations, not guarantees.
- The threat model is honest-but-curious. There is no protection against a malicious server, and the client's
  retry request discloses one bit per request.
- OpenFHE parameters follow the library defaults at HEStd_128_classic; do not disable its security checks.
- Timings were measured on one host with a single OpenFHE thread and no network; they do not describe other machines.

Report problems in this release to the corresponding authors named in the paper.
