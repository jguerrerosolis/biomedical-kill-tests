"""Puerta 2 del proyecto 12 (criterios en PLAN.md, escritos antes de calcular; hash del PLAN 41add502...).

Población: h ~ U(1, 4) cm, E1 ~ logU(1, 10) kPa, E2 ~ logU(2, 80) kPa, N = 2000.
Medida: K con radios 0,5, 1,5 y 2,5 cm y ruido multiplicativo del 5 %.
Estimador con varios radios: mínimos cuadrados en log sobre la tabla g(h/a, E2/E1).
Comparador con un solo radio (2,5 cm), suponiendo E1 = 3,16 kPa y h = 2,5 cm.
SEGUIR si varios radios dan >= 80 % de E2 dentro de ±30 % y un radio <= 50 %.
REORIENTAR si el 80 % solo se alcanza con h <= 2,5 cm o con ruido del 2 %, o si un radio también llega al 80 %.
ABANDONAR en otro caso.
Uso: python puerta2.py   (la primera vez calcula la tabla, unos 10-15 min)
"""
import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from modelo import g, NU

AQUI = os.path.dirname(os.path.abspath(__file__))
TABLA = os.path.join(AQUI, "..", "outputs", "tabla_g.npz")
XI = np.geomspace(0.15, 20, 22)       # h/a
RR = np.geomspace(0.08, 160, 22)      # E2/E1
if not os.path.exists(TABLA):
    T = np.array([[g(1.0, xi, 1.0, R) for R in RR] for xi in XI])
    np.savez(TABLA, XI=XI, RR=RR, T=T)
d = np.load(TABLA)
interp = RegularGridInterpolator((np.log(d["XI"]), np.log(d["RR"])), np.log(d["T"]), method="cubic")
lg = lambda xi, R: interp(np.column_stack([np.log(np.ravel(xi)), np.log(np.ravel(R))])).reshape(np.shape(xi))

A = np.array([0.5, 1.5, 2.5])   # cm
logK = lambda a, h, E1, E2: np.log(2 * a * E1 / (1 - NU**2)) + lg(h / a, E2 / E1)

# rejilla de búsqueda del inverso
hg = np.geomspace(0.5, 7.0, 160)
Rg = np.geomspace(0.1, 150, 220)
H, R = np.meshgrid(hg, Rg, indexing="ij")
Gi = np.stack([np.log(2 * a / (1 - NU**2)) + lg(H / a, R) for a in A])   # sin log E1
E1m, hm = np.sqrt(10.0), 2.5
G1 = np.log(2 * 2.5 * E1m / (1 - NU**2)) + lg(np.full_like(Rg, hm / 2.5), Rg)


def estima(lk):
    res = lk[:, None, None] - Gi
    lE1 = res.mean(axis=0)
    cost = ((res - lE1) ** 2).sum(axis=0)
    i = np.unravel_index(np.argmin(cost), cost.shape)
    return np.exp(lE1[i]) * R[i]


def estima1(lk25):
    return E1m * Rg[np.argmin(np.abs(G1 - lk25))]


def corre(N, sig, hlo, hhi, semilla):
    rng = np.random.default_rng(semilla)
    h = rng.uniform(hlo, hhi, N); E1 = np.exp(rng.uniform(np.log(1), np.log(10), N)); E2 = np.exp(rng.uniform(np.log(2), np.log(80), N))
    lk = np.stack([logK(a, h, E1, E2) for a in A]) + rng.normal(0, sig, (3, N))
    e3 = np.array([estima(lk[:, j]) for j in range(N)])
    e1 = np.array([estima1(lk[2, j]) for j in range(N)])
    ok3 = np.abs(e3 / E2 - 1) <= 0.3
    ok1 = np.abs(e1 / E2 - 1) <= 0.3
    return h, E1, E2, ok3, ok1, e3


out = []
pr = lambda s: (print(s), out.append(s))
h, E1, E2, ok3, ok1, e3 = corre(2000, 0.05, 1, 4, 12)
pr(f"Ruido 5 %, h 1-4 cm: varios radios {ok3.mean()*100:.1f} % dentro de ±30 % | un radio {ok1.mean()*100:.1f} %")
pr(f"  varios radios con h <= 2,5 cm: {ok3[h <= 2.5].mean()*100:.1f} % | h > 2,5 cm: {ok3[h > 2.5].mean()*100:.1f} %")
pr(f"  error relativo mediano de E2 (varios radios): {np.median(np.abs(e3/E2-1))*100:.0f} %")
for lo, hi in ((2, 8), (8, 30), (30, 80)):
    m = (E2 >= lo) & (E2 < hi)
    pr(f"  E2 {lo}-{hi} kPa: varios radios {ok3[m].mean()*100:.1f} % | un radio {ok1[m].mean()*100:.1f} %")
_, _, _, ok3b, _, _ = corre(2000, 0.02, 1, 4, 13)
pr(f"Ruido 2 %, h 1-4 cm: varios radios {ok3b.mean()*100:.1f} %")
p, p1, pl = ok3.mean(), ok1.mean(), ok3[h <= 2.5].mean()
if p >= 0.8 and p1 <= 0.5:
    dec = "SEGUIR"
elif p1 >= 0.8 or pl >= 0.8 or ok3b.mean() >= 0.8:
    dec = "REORIENTAR"
else:
    dec = "ABANDONAR"
pr("Decisión literal: " + dec)
# informativo
_, _, _, ok3c, _, _ = corre(1000, 0.10, 1, 4, 14)
pr(f"Informativo: ruido 10 %: varios radios {ok3c.mean()*100:.1f} %")
_, _, _, ok3d, _, _ = corre(1000, 0.05, 4, 6, 15)
pr(f"Informativo: h 4-6 cm, ruido 5 %: varios radios {ok3d.mean()*100:.1f} %")
dK = np.exp(logK(2.5, h, E1, E2) - logK(2.5, h, E1, E2 / 2)) - 1
pr(f"Informativo: tendencia con un radio (2,5 cm), E2 a la mitad: cambio de K mediano {np.median(dK)*100:.0f} % "
   f"(P10 {np.percentile(dK,10)*100:.0f} %, P90 {np.percentile(dK,90)*100:.0f} %); con h > 3 cm mediano {np.median(dK[h>3])*100:.0f} %")
open(os.path.join(AQUI, "..", "outputs", "puerta2_resumen.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
