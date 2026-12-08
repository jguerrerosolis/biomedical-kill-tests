"""PLUME TEST 2, with the published pharmacokinetics (fixed 2026-12-07 before running).

New data (Swedish public assessment of Produodopa; Canadian monograph of Vyalev; Savaryn 2024):
- after an SC dose in rat and dog, the PRODRUG reaches plasma with Tmax 0.25 h → fast absorption: absorption
  time from the interstitium 0.1-0.5 h (previously 0.25-2 h);
- in humans with SC infusion, plasma foslevodopa ≈ 86-92 ng/mL against levodopa ≈ 690 ng/mL (ratio ≈ 8); in
  animals with IV infusion (no passage through tissue) the ratio is ≈ 10, "comparable" according to the regulator;
- IV half-life of the prodrug in animals 0.1-0.3 h; no IV data in humans.
Two readings of the fraction converted in tissue before absorption (f_loc):
 A) from the levodopa/prodrug ratio being equal in human SC and animal IV: f_loc ≤ 0.3;
 B) from the balance with a typical human clearance of phosphate prodrugs (20-120 L/h): f_loc 0.7-0.95.
Neither is conclusive: A compares species; B assumes the human clearance, and conversion in the capillary wall
counts as "local" but releases levodopa inside the blood, where it does not precipitate.
GATE, per reading: fraction of scenarios with interstitial levodopa > 5.8 mg/mL (solubility in water, Synagile).
< 10 % → precipitation is improbable under that reading; > 50 % → plausible.
"""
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



N = 1500
for name, a, b in [("A f_loc 0-0.3", 0.0, 0.3), ("B f_loc 0.7-0.95", 0.7, 0.95)]:
    F = []
    for _ in range(N):
        Q = lu(0.15, 0.7) * 1e-6 / 3600; phi = rng.uniform(0.2, 0.4); D = lu(1e-10, 4e-10)
        ka = 1 / lu(0.1 * 3600, 0.5 * 3600); fl = rng.uniform(a, b); kc = ka * fl / (1 - fl) + 1e-12
        dil = rng.uniform(1, 8)
        P, L = steady_state(Q, phi, D, kc, ka, dil)
        F.append([L.max(), 1 / kc / 60])
    F = np.array(F)
    print(f"{name}: median peak L {np.median(F[:,0]):.1f} mg/mL (p95 {np.percentile(F[:,0],95):.1f}); "
          f"> 5.8: {np.mean(F[:,0] > 5.8):.2f}; > 10: {np.mean(F[:,0] > 10):.2f}; median conversion time {np.median(F[:,1]):.0f} min")
