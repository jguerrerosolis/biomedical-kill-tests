"""
phase2_bound.py - Local Bayesian Cramér-Rao bound for tip movement inside the depot,
with the drift confounders as nuisance parameters.
Writes outputs/bound.txt.

Parameters: theta = [backward tip movement (mm), sheath thickness (mm),
sheath conductivity (S/m), depot scale, fluid conductivity factor].
Observables: log(sigma_a) of the three configurations, noise sqrt(2) * 1 % (difference
against the baseline). With 5 parameters and 3 observables the Fisher information alone is
singular, so the nuisance parameters carry a Gaussian prior with the standard deviation of
their uniform range (range / sqrt(12)). The movement has no prior.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import model as M
from phase2_identifiability import P

g = M.Grid(1.0)
NOISE = np.sqrt(2) * 0.01

def y(theta, base):
    d, ts, ss, k, fk = theta
    dz, dr = base["dz"] * k, base["dr"] * k
    s = dict(tissue_r=base["tr"], tissue_z=base["tz"], fluid=base["fluid"] * fk,
             depot=(base["zc"] + d, dr, dz), sheath=(ts, ss))
    return np.log(M.apparent(g, s))

nominal = {
    "fat, small depot": dict(tr=0.04, tz=0.04, fluid=1.6, dr=3.0, dz=6.0, zc=0.0),
    "fat, large depot": dict(tr=0.04, tz=0.04, fluid=1.6, dr=6.0, dz=12.0, zc=-3.0),
    "muscle, small depot": dict(tr=0.12, tz=0.5, fluid=1.6, dr=3.0, dz=6.0, zc=0.0),
    "muscle, large depot": dict(tr=0.12, tz=0.5, fluid=1.6, dr=6.0, dz=12.0, zc=-3.0),
}
theta0 = np.array([0.0, 0.1, 0.4, 1.0, 1.0])
h = np.array([0.2, 0.01, 0.02, 0.02, 0.01])
prior_sd = np.array([np.inf,
                     (P["sheath_t"][1] - P["sheath_t"][0]) / np.sqrt(12),
                     (P["sheath_s"][1] - P["sheath_s"][0]) / np.sqrt(12),
                     (P["drift_scale"][1] - P["drift_scale"][0]) / np.sqrt(12),
                     (P["drift_fluid"][1] - P["drift_fluid"][0]) / np.sqrt(12)])
out = ["Local Bayesian bound on tip movement inside the depot (mm, 1 SD)",
       "Noise sqrt(2) x 1 % per observable; nuisance parameters with a prior from their range."]
for name, b in nominal.items():
    J = np.zeros((3, 5))
    for i in range(5):
        tp, tm = theta0.copy(), theta0.copy()
        tp[i] += h[i]; tm[i] -= h[i]
        J[:, i] = (y(tp, b) - y(tm, b)) / (2 * h[i])
    F = J.T @ J / NOISE ** 2 + np.diag(np.where(np.isinf(prior_sd), 0.0, 1 / prior_sd ** 2))
    crb = np.sqrt(np.linalg.inv(F)[0, 0])
    only = 1 / np.sqrt(J[:, 0] @ J[:, 0] / NOISE ** 2)
    out.append(f"{name}: bound {crb:.2f} mm (without nuisance {only:.3f} mm); "
               f"dlog(sigma_a)/d(movement) = {np.round(J[:,0],3)} per mm")
s = "\n".join(out); print(s)
os.makedirs("outputs", exist_ok=True)
open("outputs/bound.txt", "w", encoding="utf-8").write(s + "\n")
