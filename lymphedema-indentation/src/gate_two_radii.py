"""KILL TEST: two-radius indentation in lymphedema (criteria fixed before running, 2026-12-07).

Hypothesis: in the relaxation after a held indentation, the characteristic time of a tissue with mobile fluid
scales with the square of the indenter radius, and that of fat or fibrosis (viscoelastic) does not. So the
time-scale factor s between radii 5 and 2.5 mm separates fluid-dominated subcutaneous tissue from the
others, in a layered limb with skin and thicknesses varying between people.

Model (fe_pore.py, checked in verify.py):
- axisymmetric finite elements with linear Biot and deviatoric viscoelasticity with one Prony term;
- layers: skin 1.5 to 3 mm, subcutaneous tissue 5 to 15 mm and muscle 20 mm over rigid impermeable bone;
- impermeable surface; 0.5 mm indentation held for 300 s.

Parameters per person (uniform unless marked log-uniform; drained nu 0.2 to 0.35 in each layer):
- skin: G 15 to 50 kPa; k 1e-15 to 1e-14 (log); G1/G 0.3 to 1.5; tv 1 to 100 s (log);
- muscle: G 3 to 10 kPa; k 1e-14 to 1e-13 (log); G1/G 0.5 to 2; tv 2 to 300 s (log);
- subcutaneous tissue by class, with tv 2 to 300 s (log) in all:
  - fluid (positive): k 5e-12 to 5e-11 (log), G 0.5 to 2 kPa, G1/G 0.2 to 1;
  - fat: k 1e-13 to 5e-13 (log), G 1 to 4 kPa, G1/G 1 to 3;
  - fibrosis: k 2e-14 to 1e-13 (log), G 5 to 20 kPa, G1/G 0.5 to 2;
  - normal: k 1e-13 to 3e-13 (log), G 1 to 3 kPa, G1/G 0.5 to 2.
- 30 people per class.

Simulated measurement, the same for both radii:
- reference F(0.5 s) and sampling at 1 Hz up to 300 s;
- white noise of 0.5 % of F(0.5) and random linear drift with standard deviation 1 % of F(0.5) at 300 s;
- curve y(t) = 1 - F(t)/F(0.5), smoothed with a non-negative sum of exponentials;
- index: the factor s (0.25 to 10) that best overlays y_5(t) with A*y_2.5(t/s) + B.

GATE:
- **G1:** AUC of log s (fluid against the rest) >= 0.85 -> CONTINUE; < 0.75 -> DIES; in between, INCONCLUSIVE.
- **G2, added information over the single indenter** (UMass prior art): the AUC of log s must exceed
  by >= 0.10 the best of four single-radius comparators, each in its best direction:
  y(300) and t50 for each radius. If it does not, it DIES even if it passes G1.
- Descriptive: the median s per class.
"""
import numpy as np
import os
import sys
import time
from scipy.optimize import nnls
from fe_pore import Model

rng = np.random.default_rng(11)
lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
un = lambda a, b: float(rng.uniform(a, b))
CLASSES = {
    'fluid': lambda: dict(k=lu(5e-12, 5e-11), G=un(0.5e3, 2e3), r=un(0.2, 1)),
    'fat': lambda: dict(k=lu(1e-13, 5e-13), G=un(1e3, 4e3), r=un(1, 3)),
    'fibrosis': lambda: dict(k=lu(2e-14, 1e-13), G=un(5e3, 20e3), r=un(0.5, 2)),
    'normal': lambda: dict(k=lu(1e-13, 3e-13), G=un(1e3, 3e3), r=un(0.5, 2)),
}
N_PER_CLASS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
tsim = np.concatenate([[1e-3, 0.01, 0.1, 0.5], np.geomspace(0.7, 300, 40)])
tm = np.concatenate([[0.5], np.arange(1, 301)])
TAUS = np.geomspace(0.3, 3000, 12)


def smooth(y):
    Phi = 1 - np.exp(-(tm[:, None] - 0.5) / TAUS[None, :])
    c, _ = nnls(Phi, y)
    return lambda t: (1 - np.exp(-(np.atleast_1d(t)[:, None] - 0.5) / TAUS[None, :])) @ c


def measure(F):
    Fm = np.exp(np.interp(np.log(tm), np.log(tsim), np.log(F)))
    F0 = Fm[0]
    Fm = Fm + rng.normal(0, 0.005 * F0, tm.size) + rng.normal(0, 0.01) * F0 * tm / 300
    return 1 - Fm / Fm[0]


def time_scale(f1, f2):
    best = (np.inf, 1.0)
    for s in np.geomspace(0.25, 10, 241):
        lo, hi = max(0.5, 0.5 * s), min(300, 300 * s)
        if hi / lo < 5:
            continue
        t = np.geomspace(lo, hi, 60)
        x = f1(t / s); y = f2(t)
        Aq = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(Aq, y, rcond=None)
        e = np.sqrt(np.mean((Aq @ coef - y) ** 2)) / (np.std(y) + 1e-12)
        if e < best[0]:
            best = (e, s)
    return best[1]


def t50(f):
    t = np.geomspace(0.5, 300, 400); y = f(t)
    return float(np.exp(np.interp(0.5 * y[-1], y, np.log(t)))) if y[-1] > 0 else 300.0


rows = []; t0 = time.time()
for cls, gen in CLASSES.items():
    for i in range(N_PER_CLASS):
        sub = gen()
        skin = dict(G=un(15e3, 50e3), nu=un(0.2, 0.35), k=lu(1e-15, 1e-14)); skin.update(G1=skin['G'] * un(0.3, 1.5), tv=lu(1, 100))
        mus = dict(G=un(3e3, 10e3), nu=un(0.2, 0.35), k=lu(1e-14, 1e-13)); mus.update(G1=mus['G'] * un(0.5, 2), tv=lu(2, 300))
        sc = dict(G=sub['G'], nu=un(0.2, 0.35), k=sub['k'], G1=sub['G'] * sub['r'], tv=lu(2, 300))
        ts, hs = un(1.5, 3), un(5, 15)
        m = Model([(ts, 3), (hs, 10), (20.0, 8)], [skin, sc, mus])
        y1 = measure(m.relaxation(2.5, 0.5, tsim)); y2 = measure(m.relaxation(5.0, 0.5, tsim))
        f1, f2 = smooth(y1), smooth(y2)
        s = time_scale(f1, f2)
        rows.append([cls == 'fluid', s, f1(300)[0], f2(300)[0], t50(f1), t50(f2), list(CLASSES).index(cls)])
        print(f"{cls:9s} {i+1:2d}: s = {s:5.2f}  y300 = {f1(300)[0]:.3f}/{f2(300)[0]:.3f}  t50 = {t50(f1):6.1f}/{t50(f2):6.1f} s"
              f"  ({time.time()-t0:.0f} s)", flush=True)

D = np.array(rows, dtype=float); pos = D[:, 0] == 1
np.savetxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "gate_results.csv"), D, delimiter=",", header="pos,s,y300_25,y300_5,t50_25,t50_5,class")


def auc(x, p):
    a, b = x[p], x[~p]
    return (np.sum(a[:, None] > b[None, :]) + 0.5 * np.sum(a[:, None] == b[None, :])) / (a.size * b.size)


A_s = auc(np.log(D[:, 1]), pos)
comp = {n: max(auc(D[:, j], pos), 1 - auc(D[:, j], pos)) for n, j in [('y300 a=2.5', 2), ('y300 a=5', 3), ('t50 a=2.5', 4), ('t50 a=5', 5)]}
best = max(comp.values())
print("\nMedian s per class:", {c: round(float(np.median(D[D[:, 6] == k, 1])), 2) for k, c in enumerate(CLASSES)})
print(f"AUC of log s (fluid against the rest): {A_s:.3f}")
print("AUC of the single-radius comparators:", {k: round(v, 3) for k, v in comp.items()})
g1 = "CONTINUE" if A_s >= 0.85 else ("DIES" if A_s < 0.75 else "INCONCLUSIVE")
g2 = A_s - best >= 0.10
print("G1:", g1, "| G2 (≥ 0.10 over the best comparator):", "passes" if g2 else "does not pass")
print("Literal decision:", g1 if g2 else "DIES")
