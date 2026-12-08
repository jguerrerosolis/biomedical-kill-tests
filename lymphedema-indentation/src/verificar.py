"""Verificación del código antes de la puerta.

- V1. Semiespacio poroelástico homogéneo sin viscosidad: F(0)/F(inf) cerca de 2(1-nu) = 1,4 para nu = 0,3 (punzón plano).
- V2. Mismo medio con radios de 2,5 y 5 mm: el cociente de tiempos al 50 % de la relajación cerca de 4.
- V3. Medio viscoelástico sin drenaje: el tiempo al 50 % es igual con los dos radios.
"""
import numpy as np
import time
from fe_poro import Modelo

t = np.concatenate([[1e-3], np.geomspace(1e-2, 1e6, 70)])


def t50(F):
    y = (F[0] - F) / (F[0] - F[-1])
    return np.exp(np.interp(0.5, y, np.log(t)))


geo = [(10.0, 10), (30.0, 10)]
poro = dict(G=2e3, nu=0.3, k=1e-11, G1=0.0, tv=1.0)
t0 = time.time(); m = Modelo(geo, [poro, poro]); print(f"malla: {m.nu} gdl u, {m.npn} gdl p, {time.time()-t0:.1f} s")
t0 = time.time(); F1 = m.relajacion(2.5, 0.25, t); print(f"una simulación: {time.time()-t0:.1f} s")
F2 = m.relajacion(5.0, 0.25, t)
print(f"V1: F0/Finf = {F1[0]/F1[-1]:.3f} (a=2,5) y {F2[0]/F2[-1]:.3f} (a=5); teoría 1,40")
print(f"V2: t50 = {t50(F1):.1f} s y {t50(F2):.1f} s; cociente {t50(F2)/t50(F1):.2f} (teoría cerca de 4)")
c = 1e-11 * 2 * 2e3 * 0.7 / 0.4
print(f"    a^2/c: {(2.5e-3)**2/c:.1f} s y {(5e-3)**2/c:.1f} s")
visc = dict(G=2e3, nu=0.3, k=1e-18, G1=4e3, tv=10.0)
mv = Modelo(geo, [visc, visc]); V1 = mv.relajacion(2.5, 0.25, t); V2 = mv.relajacion(5.0, 0.25, t)
print(f"V3: F0/Finf = {V1[0]/V1[-1]:.2f} y {V2[0]/V2[-1]:.2f}; t50 = {t50(V1):.2f} y {t50(V2):.2f} s")
