"""EXPLORATORY (modify before discarding): radii much larger than the load-spreading length of the skin (8 and 16 mm),
with viscoelastic 30 kPa skin. Same fluid case and a fat case without mobile fluid as a control."""
import os
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate_two_radii.py"), encoding="utf-8").read().split("rows = []")[0]
g = {"__name__": "x"}; exec(src, g)
Model, tsim, tm = g["Model"], g["tsim"], g["tm"]
def curve(F):
    Fm = np.exp(np.interp(np.log(tm), np.log(tsim), np.log(F))); return 1 - Fm / Fm[0]
skin = dict(G=30e3, nu=0.3, k=1e-14, G1=30e3, tv=10.0); mus = dict(G=5e3, nu=0.3, k=5e-14, G1=5e3, tv=30.0)
for name, sc in [("fluid k 2e-11", dict(G=1e3, nu=0.3, k=2e-11, G1=500.0, tv=30.0)),
                 ("fat k 2e-13, viscous tv 100 s", dict(G=2e3, nu=0.3, k=2e-13, G1=4e3, tv=100.0))]:
    for h in (6.0, 12.0):
        m = Model([(2.0, 3), (h, 10), (20.0, 8)], [skin, sc, mus])
        y1 = curve(m.relaxation(8.0, 0.5, tsim)); y2 = curve(m.relaxation(16.0, 0.5, tsim))
        f = [g["smooth"](y) for y in (y1, y2)]
        print(f"{name:32s} subcutaneous {h:4.0f} mm: s = {g['time_scale'](*f):.2f}; relaxation 300 s = {y1[-1]:.3f}/{y2[-1]:.3f}")
