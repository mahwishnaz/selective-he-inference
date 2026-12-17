Independent deep-MLP control: affine surrogate and backward ReLU defect bounds

This control computes a dense quadratic in the original input for each selected
class comparison. It uses signed adjoint intervals offline and no online
plaintext network trunk. The results are ideal-arithmetic checks. No measured
CKKS cost is assigned to this control.

Reproducibility
Use Python 3.13, NumPy 2.3.5 and SciPy 1.16.3. Use one thread each for OpenBLAS, MKL
and OpenMP. Download UCI Dry Bean [Dataset] (2020), DOI 10.24432/C50S4B,
CC BY 4.0, from https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip.
Archive SHA-256: 0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f.
Cite Koklu and Ozkan (2020), Multiclass Classification of Dry Beans Using
Computer Vision and Machine Learning Techniques. The script transforms the
features via train-only standardization, clipping to [-4,4], Q8 rounding.

Execute the commands below in a new copy of this folder for every combination
of D in {2,3} and S in {7,8,9}, substituting the numeric values. No import
from another experiment tree is needed. Do not run Python with -O.

python3 train.py --data drybean.zip --depth D --seed S
python3 surrogate.py --data drybean.zip --depth D --seed S --method 0.2
python3 audit.py --data drybean.zip --depth D --seed S --method 0.2

Per-model integer audit results are written to results/exact_D_S.csv.
The historical summary is in ../aggregates/direct.csv. The run regenerates
model NPZs, selected candidate indices and an owner-side file of Q24
quadratic coefficients. The deployment client needs only pair IDs, the
threshold, and a known output order, not those private coefficients.
Optionally run "python3 supports.py --data drybean.zip --depth D --seed S" to
reproduce the much weaker preliminary diagonal-Hessian heuristic recorded in
results/D_S_scaled.csv. It is not the audited method. Do not interpret the
unrounded search CSVs or settings above 1,024 as verified results.

Data and reference models
The original development split is fixed by row-index permutation seed
20261215. Only the 9,527 training rows and 2,041 development rows are parsed.
The remaining 2,043 are skipped before value or label decoding. Development data informed the exploratory study. For each
depth we trained unrestricted width-16 ReLU layers and a linear 7-way readout
with the original Adam schedule (100 epochs, batch 128, L2 1e-4, learning rate
0.01/(1+0.01*epoch), no early stopping). Hidden weights start N(0,2/fan_in),
readout weights N(0,1/fan_in); biases start at zero. Parameters are frozen
at 16 fractional bits. Numbers of correct development labels for reference
seeds 7/8/9 are 1897,1881,1893 for two hidden layers and 1886,1889,1890
for three. Reference agreement is distinct from task accuracy.

Construction and guarantee
For a candidate class i and rival j write the reference gap as d h_L + c.
Reference preactivations are z_l=V_l h_{l-1}+b_l, h_l=ReLU(z_l), h_0=x.
A training anchor supplies a fixed binary mask s_l and a positive radius r_l
per unit. Define u_l=V_l hbar_{l-1}+b_l, hbar_l=s_l*u_l, hbar_0=x. Thus every
u_l is affine in x. Let e_l=h_l-hbar_l and delta=V_l e_{l-1}. Start the
adjoint interval at [lo,hi]=[d,d] on the final layer. For one unit with
adjoint a in [lo,hi] and fixed bit s, its contribution is
  a*(ReLU(u+delta)-s*u).
If a>=0 this is at least a*s*delta. If a<0 it is exactly
  a*rho_s(u)+a*theta*delta,
where rho_s(u)=ReLU(u)-s*u>=0 and theta belongs to [0,1] by the secant
property. Either way this admits the lower term min(0,lo)*rho_s(u) plus a
propagated coefficient in [min(0,lo), s*max(0,hi)] times delta. Push these
intervals through V_l by ordinary signed interval arithmetic. Repeat back to
the input, where e_0=0. For every positive r,
  rho_s(u)<=((1-2s)*u+r)^2/(4*r).
Consequently d*hbar_L+c minus the corresponding weighted squares over all
layers is a global lower bound on the reference gap. This does not require
that the mask predict the actual activation state. It retains cross-feature
quadratic terms; it is not diagonal at the input. No evaluation-time anchor,
cluster membership, hidden activation or weight matrix is published.

Anchors are fitted on training rows with reference winner i. The candidate
pool uses the class mean, within-class k-means on first-layer preactivations
for 2,4,...,128 clusters and up to 600 deterministic training examples. A
mask is the sign of mean preactivation; r is RMS with a 0.2 floor. From the
pool greedily cover outstanding (training row, rival) obligations, retaining
one witness per ordered pair then prioritizing marginal gains. Greedy search
is heuristic, and conjunction across all rivals still controls acceptance.
The first 512 or 1,024 scores are the two direct budgets. Each scalar is
associated with just one ordered pair. The client certifies i only if for
every j other than i at least one assigned score is strictly above eta.
Assumption: every decoded score is within eta=2^-16 of its intended dyadic
polynomial, honest execution. No malicious-server, formal noise, model
secrecy or information-leakage equivalence claim is made. Returning 512 or
1,024 scalars reveals many more model-dependent quantities than the compact 32-output representation.

Integer audit
The heuristic search is followed by an exact recompilation of the selected
witnesses. The affine surrogate and backward intervals are built using
arbitrary-size integers with the reference denominator 2^16. Each r is
rounded to a positive Q16 number. The nonnegative square penalty
 -min(0,lo)/(4*r) is rounded UP to Q24. The input polynomial is expanded in
the 153 upper-triangle monomials from [x,1]. Coefficients are rounded to Q24,
then the constant is decreased by the sum of the absolute rounding errors
times the clipped monomial bounds (16,4,1), rounded upward. Thus the final
polynomial remains conservative throughout the stated cube. At every
development input, every selected polynomial is checked against the exact
dyadic reference gap with integers; int64 is used only if a worst-case
absolute dot-product bound fits, otherwise integer objects are used.
The reported strict allowance test is applied to the ideal polynomial,
not to an actual CKKS result.

Coverage, pooled over the three fixed models on the same 2,041 development
rows each (6,123 row-model decisions, not independent inputs):
  2 hidden,  512: 1505 + 1669 + 1442 = 4616 / 6123 = 75.39%
  2 hidden, 1024: 1614 + 1743 + 1553 = 4910 / 6123 = 80.19%
  3 hidden,  512:  569 +  489 +  531 = 1589 / 6123 = 25.95%
  3 hidden, 1024:  723 +  600 +  694 = 2017 / 6123 = 32.94%
Zero accepted reference disagreements were observed. Coverage drops
substantially with depth. The controls use different output budgets.
