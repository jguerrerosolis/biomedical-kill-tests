"""Gate 2 of project 12 (criteria in PLAN.md, written before computing; PLAN hash 41add502...).

Population: h ~ U(1, 4) cm, E1 ~ logU(1, 10) kPa, E2 ~ logU(2, 80) kPa, N = 2000.
Measurement: K with radii 0.5, 1.5 and 2.5 cm and 5 % multiplicative noise.
Multi-radius estimator: least squares in log on the table g(h/a, E2/E1).
Single-radius comparator (2.5 cm), assuming E1 = 3.16 kPa and h = 2.5 cm.
CONTINUE if multi-radius gives >= 80 % of E2 within ±30 % and single radius <= 50 %.
REORIENT if 80 % is reached only with h <= 2.5 cm or with 2 % noise, or if a single radius also reaches 80 %.
ABANDON otherwise.
Usage: python gate2.py   (the first time it computes the table, about 10-15 min)
"""
import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from model import g, NU

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "..", "outputs", "g_table.npz")
XI = np.geomspace(0.15, 20, 22)       # h/a
RR = np.geomspace(0.08, 160, 22)      # E2/E1
if not os.path.exists(TABLE):
    T = np.array([[g(1.0, xi, 1.0, R) for R in RR] for xi in XI])
    np.savez(TABLE, XI=XI, RR=RR, T=T)
d = np.load(TABLE)
interp = RegularGridInterpolator((np.log(d["XI"]), np.log(d["RR"])), np.log(d["T"]), method="cubic")
lg = lambda xi, R: interp(np.column_stack([np.log(np.ravel(xi)), np.log(np.ravel(R))])).reshape(np.shape(xi))

A = np.array([0.5, 1.5, 2.5])   # cm
logK = lambda a, h, E1, E2: np.log(2 * a * E1 / (1 - NU**2)) + lg(h / a, E2 / E1)

# search grid for the inversion
hg = np.geomspace(0.5, 7.0, 160)
Rg = np.geomspace(0.1, 150, 220)
H, R = np.meshgrid(hg, Rg, indexing="ij")
Gi = np.stack([np.log(2 * a / (1 - NU**2)) + lg(H / a, R) for a in A])   # without log E1
E1m, hm = np.sqrt(10.0), 2.5
G1 = np.log(2 * 2.5 * E1m / (1 - NU**2)) + lg(np.full_like(Rg, hm / 2.5), Rg)


def estimate(lk):
    res = lk[:, None, None] - Gi
    lE1 = res.mean(axis=0)
    cost = ((res - lE1) ** 2).sum(axis=0)
    i = np.unravel_index(np.argmin(cost), cost.shape)
    return np.exp(lE1[i]) * R[i]


def estimate1(lk25):
    return E1m * Rg[np.argmin(np.abs(G1 - lk25))]


def run(N, sig, hlo, hhi, seed):
    rng = np.random.default_rng(seed)
    h = rng.uniform(hlo, hhi, N); E1 = np.exp(rng.uniform(np.log(1), np.log(10), N)); E2 = np.exp(rng.uniform(np.log(2), np.log(80), N))
    lk = np.stack([logK(a, h, E1, E2) for a in A]) + rng.normal(0, sig, (3, N))
    e3 = np.array([estimate(lk[:, j]) for j in range(N)])
    e1 = np.array([estimate1(lk[2, j]) for j in range(N)])
    ok3 = np.abs(e3 / E2 - 1) <= 0.3
    ok1 = np.abs(e1 / E2 - 1) <= 0.3
    return h, E1, E2, ok3, ok1, e3


out = []
pr = lambda s: (print(s), out.append(s))
h, E1, E2, ok3, ok1, e3 = run(2000, 0.05, 1, 4, 12)
pr(f"Noise 5 %, h 1-4 cm: multi-radius {ok3.mean()*100:.1f} % within ±30 % | single radius {ok1.mean()*100:.1f} %")
pr(f"  multi-radius with h <= 2.5 cm: {ok3[h <= 2.5].mean()*100:.1f} % | h > 2.5 cm: {ok3[h > 2.5].mean()*100:.1f} %")
pr(f"  median relative error of E2 (multi-radius): {np.median(np.abs(e3/E2-1))*100:.0f} %")
for lo, hi in ((2, 8), (8, 30), (30, 80)):
    m = (E2 >= lo) & (E2 < hi)
    pr(f"  E2 {lo}-{hi} kPa: multi-radius {ok3[m].mean()*100:.1f} % | single radius {ok1[m].mean()*100:.1f} %")
_, _, _, ok3b, _, _ = run(2000, 0.02, 1, 4, 13)
pr(f"Noise 2 %, h 1-4 cm: multi-radius {ok3b.mean()*100:.1f} %")
p, p1, pl = ok3.mean(), ok1.mean(), ok3[h <= 2.5].mean()
if p >= 0.8 and p1 <= 0.5:
    dec = "CONTINUE"
elif p1 >= 0.8 or pl >= 0.8 or ok3b.mean() >= 0.8:
    dec = "REORIENT"
else:
    dec = "ABANDON"
pr("Literal decision: " + dec)
# informative
_, _, _, ok3c, _, _ = run(1000, 0.10, 1, 4, 14)
pr(f"Informative: noise 10 %: multi-radius {ok3c.mean()*100:.1f} %")
_, _, _, ok3d, _, _ = run(1000, 0.05, 4, 6, 15)
pr(f"Informative: h 4-6 cm, noise 5 %: multi-radius {ok3d.mean()*100:.1f} %")
dK = np.exp(logK(2.5, h, E1, E2) - logK(2.5, h, E1, E2 / 2)) - 1
pr(f"Informative: single-radius trend (2.5 cm), E2 halved: median change in K {np.median(dK)*100:.0f} % "
   f"(P10 {np.percentile(dK,10)*100:.0f} %, P90 {np.percentile(dK,90)*100:.0f} %); with h > 3 cm median {np.median(dK[h>3])*100:.0f} %")
open(os.path.join(HERE, "..", "outputs", "gate2_summary.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
