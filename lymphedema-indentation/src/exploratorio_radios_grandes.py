"""EXPLORATORIO (modificar antes de descartar): radios mucho mayores que la longitud de reparto de la piel (8 y 16 mm),
con piel de 30 kPa viscoelástica. Mismo caso líquido y un caso de grasa sin líquido móvil como control."""
import os
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "puerta_dos_radios.py"), encoding="utf-8").read().split("filas = []")[0]
g = {"__name__": "x"}; exec(src, g)
Modelo, tsim, tm = g["Modelo"], g["tsim"], g["tm"]
def curva(F):
    Fm = np.exp(np.interp(np.log(tm), np.log(tsim), np.log(F))); return 1 - Fm / Fm[0]
piel = dict(G=30e3, nu=0.3, k=1e-14, G1=30e3, tv=10.0); mus = dict(G=5e3, nu=0.3, k=5e-14, G1=5e3, tv=30.0)
for nombre, sc in [("líquido k 2e-11", dict(G=1e3, nu=0.3, k=2e-11, G1=500.0, tv=30.0)),
                   ("grasa k 2e-13, viscosa tv 100 s", dict(G=2e3, nu=0.3, k=2e-13, G1=4e3, tv=100.0))]:
    for h in (6.0, 12.0):
        m = Modelo([(2.0, 3), (h, 10), (20.0, 8)], [piel, sc, mus])
        y1 = curva(m.relajacion(8.0, 0.5, tsim)); y2 = curva(m.relajacion(16.0, 0.5, tsim))
        f = [g["suavizar"](y) for y in (y1, y2)]
        print(f"{nombre:32s} subcutáneo {h:4.0f} mm: s = {g['escala'](*f):.2f}; relajación 300 s = {y1[-1]:.3f}/{y2[-1]:.3f}")
