"""EXPLORATORY, after the gate (does not change it): why does s stay at 1 even with fluid?
Hypothesis: the skin, much stiffer than the subcutaneous tissue, spreads the load over a footprint set by the skin and not by the
indenter. Fixed fluid case (k 2e-11, G 1 kPa, no viscosity in the subcutaneous tissue) while varying the skin."""
import os
import numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location("p", "gate_two_radii.py")
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate_two_radii.py"), encoding="utf-8").read().split("rows = []")[0]
g = {"__name__": "x"}; exec(src, g)
Model, tsim, time_scale = g["Model"], g["tsim"], g["time_scale"]
from scipy.optimize import nnls
TAUS = g["TAUS"]; tm = g["tm"]


def curve(F):
    Fm = np.exp(np.interp(np.log(tm), np.log(tsim), np.log(F))); return 1 - Fm / Fm[0]


sc = dict(G=1e3, nu=0.3, k=2e-11, G1=0.0, tv=10.0)
mus = dict(G=5e3, nu=0.3, k=5e-14, G1=0.0, tv=10.0)
for name, skin in [("soft skin (= subcutaneous), elastic", dict(G=1e3, nu=0.3, k=2e-11, G1=0.0, tv=10.0)),
                   ("skin 5 kPa, elastic", dict(G=5e3, nu=0.3, k=1e-14, G1=0.0, tv=10.0)),
                   ("skin 30 kPa, elastic", dict(G=30e3, nu=0.3, k=1e-14, G1=0.0, tv=10.0)),
                   ("skin 30 kPa, viscoelastic (G1/G 1, tv 10 s)", dict(G=30e3, nu=0.3, k=1e-14, G1=30e3, tv=10.0))]:
    m = Model([(2.0, 3), (10.0, 10), (20.0, 8)], [skin, sc, mus])
    y1 = curve(m.relaxation(2.5, 0.5, tsim)); y2 = curve(m.relaxation(5.0, 0.5, tsim))
    f = [g["smooth"](y) for y in (y1, y2)]
    print(f"{name:45s}: s = {time_scale(*f):.2f}; relaxation at 300 s = {y1[-1]:.3f} / {y2[-1]:.3f}")
