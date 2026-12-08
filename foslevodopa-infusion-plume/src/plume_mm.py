"""PLUME TEST 3: saturable conversion (Michaelis-Menten), fixed 2026-12-07 before running.

New data (US10174061B2, AbbVie, example 15): L-dopa 4'-monophosphate (foslevodopa) is dephosphorylated slowly in
human skin homogenate (t½ 592 min at 3 mg/mL), fast in human blood (t½ 31 min) and not at all in liver or
kidney S9. Substrate at µg/mL: this is the first-order constant (Vmax/Km), not the maximum rate.
Scaling to tissue: between 10 and 200 times more enzyme than the homogenate → tissue t½ 3-60 min (log-uniform).
Alkaline phosphatase saturates: Km 0.3-30 mM (log-uniform; at the cannula the prodrug is at ~870 mM).
Absorption from the interstitium 0.1-0.5 h (prodrug Tmax after SC dosing in animals: 0.25 h).
Everything else as in plume.py. Solved by fixed-point iteration with k_eff = k/(1 + P/Km).
GATE: fraction of scenarios with interstitial levodopa > 5.8 mg/mL. < 10 % → DIES; > 50 % → CONTINUES; otherwise INCONCLUSIVE.
"""
import os
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
rng = np.random.default_rng(5)
r = np.geomspace(0.3e-3, 40e-3, 400); dr = np.diff(r); rc = 0.5 * (r[1:] + r[:-1])
lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))



def solve(u, D, k_sink, source, bc0):
    n = r.size; A = np.zeros((3, n)); b = np.zeros(n)
    for i in range(1, n - 1):
        dl, dh = r[i] - r[i - 1], r[i + 1] - r[i]; h = 0.5 * (dl + dh)
        al = D * rc[i - 1] ** 2 / (r[i] ** 2 * dl * h); ah = D * rc[i] ** 2 / (r[i] ** 2 * dh * h); cu = u[i] / dl
        A[1, i] = -(al + ah + cu + k_sink[i]); A[0, i + 1] = ah; A[2, i - 1] = al + cu; b[i] = -source[i]
    A[1, 0] = 1; b[0] = bc0; A[1, -1] = 1
    return spsolve(diags([A[2, :-1], A[1], A[0, 1:]], [-1, 0, 1], format="csc"), b)

def scenario(Q, phi, D, k, Km_mM, ka, dil):
    C0 = 240.0 / dil                       # mg/mL of foslevodopa
    Km = Km_mM * 0.277                     # mg/mL (MW 277)
    flux = Q / (4 * np.pi) - ka * phi * (r ** 3 - r[0] ** 3) / 3
    u = np.maximum(flux, 0) / (phi * r ** 2)
    P = np.zeros(r.size)
    for _ in range(60):
        keff = k / (1 + P / Km)
        Pn = solve(u, D, keff + ka, np.zeros(r.size), C0)
        if np.max(np.abs(Pn - P)) < 1e-3 * C0: P = Pn; break
        P = 0.5 * P + 0.5 * Pn
    keff = k / (1 + P / Km)
    L = solve(u, D, np.full(r.size, ka), keff * P * 197 / 277, 0.0)
    return L.max()

N = 1500; R_ = []
for _ in range(N):
    Q = lu(0.15, 0.7) * 1e-6 / 3600; phi = rng.uniform(0.2, 0.4); D = lu(1e-10, 4e-10)
    k = np.log(2) / lu(3 * 60, 60 * 60); Km = lu(0.3, 30); ka = 1 / lu(0.1 * 3600, 0.5 * 3600); dil = rng.uniform(1, 8)
    R_.append([scenario(Q, phi, D, k, Km, ka, dil), Km, np.log(2) / k / 60])
R_ = np.array(R_); np.savetxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "results_plume_mm.csv"), R_, delimiter=",", header="Lmax,Km_mM,thalf_min")
frac = np.mean(R_[:, 0] > 5.8)
print(f"Peak L: median {np.median(R_[:,0]):.2f} mg/mL, p95 {np.percentile(R_[:,0],95):.2f}, max {R_[:,0].max():.1f}")
print(f"Fraction > 5.8 mg/mL: {frac:.3f}; > 10: {np.mean(R_[:,0] > 10):.3f}")
for lo_, hi_ in [(0.3, 3), (3, 10), (10, 30.1)]:
    m = (R_[:, 1] >= lo_) & (R_[:, 1] < hi_)
    print(f"  Km {lo_}-{hi_} mM: > 5.8 = {np.mean(R_[m,0] > 5.8):.2f}; median L {np.median(R_[m,0]):.2f}")
for lo_, hi_ in [(3, 10), (10, 30), (30, 60.1)]:
    m = (R_[:, 2] >= lo_) & (R_[:, 2] < hi_)
    print(f"  tissue t½ {lo_}-{hi_} min: > 5.8 = {np.mean(R_[m,0] > 5.8):.2f}")
print("Literal decision:", "CONTINUES" if frac > 0.5 else ("DIES" if frac < 0.1 else "INCONCLUSIVE"))
