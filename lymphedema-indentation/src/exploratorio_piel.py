"""EXPLORATORIO, posterior a la puerta (no la cambia): ¿por qué s se queda en 1 incluso con líquido?
Hipótesis: la piel, mucho más rígida que el subcutáneo, reparte la carga sobre una huella fijada por ella y no por el
indentador. Caso líquido fijo (k 2e-11, G 1 kPa, sin viscosidad en el subcutáneo) variando la piel."""
import os
import numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location("p", "puerta_dos_radios.py")
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "puerta_dos_radios.py"), encoding="utf-8").read().split("filas = []")[0]
g = {"__name__": "x"}; exec(src, g)
Modelo, tsim, escala = g["Modelo"], g["tsim"], g["escala"]
from scipy.optimize import nnls
TAUS = g["TAUS"]; tm = g["tm"]


def curva(F):
    Fm = np.exp(np.interp(np.log(tm), np.log(tsim), np.log(F))); return 1 - Fm / Fm[0]


sc = dict(G=1e3, nu=0.3, k=2e-11, G1=0.0, tv=10.0)
mus = dict(G=5e3, nu=0.3, k=5e-14, G1=0.0, tv=10.0)
for nombre, piel in [("piel blanda (= subcutáneo), elástica", dict(G=1e3, nu=0.3, k=2e-11, G1=0.0, tv=10.0)),
                     ("piel 5 kPa, elástica", dict(G=5e3, nu=0.3, k=1e-14, G1=0.0, tv=10.0)),
                     ("piel 30 kPa, elástica", dict(G=30e3, nu=0.3, k=1e-14, G1=0.0, tv=10.0)),
                     ("piel 30 kPa, viscoelástica (G1/G 1, tv 10 s)", dict(G=30e3, nu=0.3, k=1e-14, G1=30e3, tv=10.0))]:
    m = Modelo([(2.0, 3), (10.0, 10), (20.0, 8)], [piel, sc, mus])
    y1 = curva(m.relajacion(2.5, 0.5, tsim)); y2 = curva(m.relajacion(5.0, 0.5, tsim))
    f = [g["suavizar"](y) for y in (y1, y2)]
    print(f"{nombre:45s}: s = {escala(*f):.2f}; relajación a 300 s = {y1[-1]:.3f} / {y2[-1]:.3f}")
