"""Code check before the gate.

- V1. Homogeneous poroelastic half-space without viscosity: F(0)/F(inf) close to 2(1-nu) = 1.4 for nu = 0.3 (flat punch).
- V2. Same medium with radii of 2.5 and 5 mm: the ratio of the times to 50 % relaxation close to 4.
- V3. Undrained viscoelastic medium: the time to 50 % is the same with both radii.
"""
import numpy as np
import time
from fe_pore import Model

t = np.concatenate([[1e-3], np.geomspace(1e-2, 1e6, 70)])


def t50(F):
    y = (F[0] - F) / (F[0] - F[-1])
    return np.exp(np.interp(0.5, y, np.log(t)))


geo = [(10.0, 10), (30.0, 10)]
poro = dict(G=2e3, nu=0.3, k=1e-11, G1=0.0, tv=1.0)
t0 = time.time(); m = Model(geo, [poro, poro]); print(f"mesh: {m.nu} u DOFs, {m.npn} p DOFs, {time.time()-t0:.1f} s")
t0 = time.time(); F1 = m.relaxation(2.5, 0.25, t); print(f"one simulation: {time.time()-t0:.1f} s")
F2 = m.relaxation(5.0, 0.25, t)
print(f"V1: F0/Finf = {F1[0]/F1[-1]:.3f} (a=2.5) and {F2[0]/F2[-1]:.3f} (a=5); theory 1.40")
print(f"V2: t50 = {t50(F1):.1f} s and {t50(F2):.1f} s; ratio {t50(F2)/t50(F1):.2f} (theory about 4)")
c = 1e-11 * 2 * 2e3 * 0.7 / 0.4
print(f"    a^2/c: {(2.5e-3)**2/c:.1f} s and {(5e-3)**2/c:.1f} s")
visc = dict(G=2e3, nu=0.3, k=1e-18, G1=4e3, tv=10.0)
mv = Model(geo, [visc, visc]); V1 = mv.relaxation(2.5, 0.25, t); V2 = mv.relaxation(5.0, 0.25, t)
print(f"V3: F0/Finf = {V1[0]/V1[-1]:.2f} and {V2[0]/V2[-1]:.2f}; t50 = {t50(V1):.2f} and {t50(V2):.2f} s")
