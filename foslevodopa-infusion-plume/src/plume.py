"""KILL TEST (fixed 2026-12-07 before running): can the levodopa released in tissue exceed its
precipitation limit around the foslevodopa-foscarbidopa cannula?

Verified facts: solution pH ≈ 7.4 (product data sheet; the alkaline plume hypothesis was wrong);
osmolality 2200-2700 mOsm/kg; foslevodopa 240 mg/mL (≈ 171 mg/mL levodopa equivalent); conversion by
alkaline phosphatases is "rapid"; levodopa Tmax after a subcutaneous bolus ≈ 1.3 h; a patent on levodopa
solutions reports precipitation above ~10 mg/mL even in supersaturation.
Unverified assumptions (wide ranges): flow 0.15-0.7 mL/h; interstitial porosity 0.2-0.4; effective
diffusivity 1-4·10⁻¹⁰ m²/s; local conversion k_c with characteristic time from 1 min to 6 h (log-uniform);
absorption into blood (solutes and water) k_a with time 0.25-2 h (log-uniform); immediate osmotic dilution at the
cannula outlet of 1 to 8 times (the solution has about 8 times the osmolality of plasma).

Model: sphere around the tip (r0 = 0.3 mm), steady state, radial convection from the infusion (with
water absorption), diffusion, conversion of prodrug P into levodopa L and absorption of both.

GATE: fraction of the 2000 scenarios in which L exceeds 10 mg/mL anywhere.
- < 10 % → DIES (local precipitation is physically improbable);
- > 50 % → CONTINUES (plausible hypothesis: move on to literature, patents and bench);
- in between → INCONCLUSIVE.
Descriptive: volume with L > 10 mg/mL and dependence on flow.
"""
import os
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
rng = np.random.default_rng(5)
r = np.geomspace(0.3e-3, 40e-3, 400); dr = np.diff(r); rc = 0.5 * (r[1:] + r[:-1])
lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))


def steady_state(Q, phi, D, kc, ka, dil):
    C0 = 171.0 / dil
    # interstitial velocity with water absorption: d(r² φ u)/dr = −ka φ r²
    flux0 = Q / (4 * np.pi)                           # r² φ u at r0
    flux = flux0 - ka * phi * (r ** 3 - r[0] ** 3) / 3
    u = np.maximum(flux, 0) / (phi * r ** 2)
    n = r.size
    def solve(k_sink, source, bc0):
        A = np.zeros((3, n)); b = np.zeros(n)
        for i in range(1, n - 1):
            dl, dh = r[i] - r[i - 1], r[i + 1] - r[i]; h = 0.5 * (dl + dh)
            al = D * rc[i - 1] ** 2 / (r[i] ** 2 * dl * h); ah = D * rc[i] ** 2 / (r[i] ** 2 * dh * h)
            cu = u[i] / dl                              # upwind convection (outward)
            A[1, i] = -(al + ah + cu + k_sink); A[0, i + 1] = ah; A[2, i - 1] = al + cu
            b[i] = -source[i]
        A[1, 0] = 1; b[0] = bc0; A[1, -1] = 1; b[-1] = 0
        M = diags([A[2, :-1], A[1], A[0, 1:]], [-1, 0, 1], format="csc")
        return spsolve(M, b)
    P = solve(kc + ka, np.zeros(n), C0)
    L = solve(ka, kc * P, 0.0)
    return P, L


N = 2000; rows = []
for _ in range(N):
    Q = lu(0.15, 0.7) * 1e-6 / 3600; phi = rng.uniform(0.2, 0.4); D = lu(1e-10, 4e-10)
    kc = 1 / lu(60, 6 * 3600); ka = 1 / lu(0.25 * 3600, 2 * 3600); dil = rng.uniform(1, 8)
    P, L = steady_state(Q, phi, D, kc, ka, dil)
    shell = 4 / 3 * np.pi * np.diff(r ** 3) * phi
    vol10 = np.sum(shell[(L[1:] > 10)]) * 1e6       # mL of interstitial fluid with L > 10
    rows.append([Q * 3.6e9, 1 / kc / 60, 1 / ka / 3600, dil, L.max(), vol10])
F = np.array(rows); np.savetxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "results_plume.csv"), F, delimiter=",", header="Q_mLh,tc_min,ta_h,dil,Lmax,vol10_mL")
frac = np.mean(F[:, 4] > 10)
print(f"Peak L (mg/mL): p5 {np.percentile(F[:,4],5):.1f}, median {np.median(F[:,4]):.1f}, p95 {np.percentile(F[:,4],95):.1f}")
print(f"Fraction with L > 10 mg/mL: {frac:.2f}")
for lo_, hi_ in [(1, 10), (10, 60), (60, 360)]:
    m = (F[:, 1] >= lo_) & (F[:, 1] < hi_)
    print(f"  conversion {lo_}-{hi_} min: fraction > 10 = {np.mean(F[m,4] > 10):.2f}; median L {np.median(F[m,4]):.1f}")
for lo_, hi_ in [(1, 3), (3, 6), (6, 8.1)]:
    m = (F[:, 3] >= lo_) & (F[:, 3] < hi_)
    print(f"  osmotic dilution {lo_}-{hi_}: fraction > 10 = {np.mean(F[m,4] > 10):.2f}")
m = F[:, 4] > 10
if m.any():
    print(f"Interstitial volume with L > 10 (median, when it occurs): {np.median(F[m,5]):.3f} mL; correlation with flow: {np.corrcoef(F[m,0], F[m,5])[0,1]:.2f}")
print("Literal decision:", "CONTINUES" if frac > 0.5 else ("DIES" if frac < 0.1 else "INCONCLUSIVE"))
