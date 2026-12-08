"""
fase2_cota.py - Cota de Cramér-Rao bayesiana local para el desplazamiento de la punta
dentro del depósito, con los confusores de deriva como parámetros molestos.
Genera outputs/cota.txt.

Parámetros: theta = [desplazamiento de la punta hacia atrás (mm), grosor de vaina (mm),
conductividad de vaina (S/m), escala del depósito, factor de conductividad del líquido].
Observables: log(sigma_a) de las tres configuraciones, ruido sqrt(2) * 1 % (diferencia
frente a la línea base). Con 5 parámetros y 3 observables la información de Fisher sola es
singular, así que los molestos llevan una información previa gaussiana con la desviación de
su rango uniforme (rango / sqrt(12)). El desplazamiento no lleva información previa.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import modelo as M
from fase2_identificabilidad import P

g = M.Grid(1.0)
NOISE = np.sqrt(2) * 0.01

def y(theta, base):
    d, ts, ss, k, fk = theta
    dz, dr = base["dz"] * k, base["dr"] * k
    s = dict(tissue_r=base["tr"], tissue_z=base["tz"], fluid=base["fluid"] * fk,
             depot=(base["zc"] + d, dr, dz), sheath=(ts, ss))
    return np.log(M.apparent(g, s))

nominal = {
    "grasa, depósito pequeño": dict(tr=0.04, tz=0.04, fluid=1.6, dr=3.0, dz=6.0, zc=0.0),
    "grasa, depósito grande": dict(tr=0.04, tz=0.04, fluid=1.6, dr=6.0, dz=12.0, zc=-3.0),
    "músculo, depósito pequeño": dict(tr=0.12, tz=0.5, fluid=1.6, dr=3.0, dz=6.0, zc=0.0),
    "músculo, depósito grande": dict(tr=0.12, tz=0.5, fluid=1.6, dr=6.0, dz=12.0, zc=-3.0),
}
theta0 = np.array([0.0, 0.1, 0.4, 1.0, 1.0])
h = np.array([0.2, 0.01, 0.02, 0.02, 0.01])
prior_sd = np.array([np.inf,
                     (P["sheath_t"][1] - P["sheath_t"][0]) / np.sqrt(12),
                     (P["sheath_s"][1] - P["sheath_s"][0]) / np.sqrt(12),
                     (P["drift_scale"][1] - P["drift_scale"][0]) / np.sqrt(12),
                     (P["drift_fluid"][1] - P["drift_fluid"][0]) / np.sqrt(12)])
out = ["Cota bayesiana local del desplazamiento de la punta dentro del depósito (mm, 1 DE)",
       "Ruido sqrt(2) x 1 % por observable; molestos con información previa de su rango."]
for name, b in nominal.items():
    J = np.zeros((3, 5))
    for i in range(5):
        tp, tm = theta0.copy(), theta0.copy()
        tp[i] += h[i]; tm[i] -= h[i]
        J[:, i] = (y(tp, b) - y(tm, b)) / (2 * h[i])
    F = J.T @ J / NOISE ** 2 + np.diag(np.where(np.isinf(prior_sd), 0.0, 1 / prior_sd ** 2))
    crb = np.sqrt(np.linalg.inv(F)[0, 0])
    only = 1 / np.sqrt(J[:, 0] @ J[:, 0] / NOISE ** 2)
    out.append(f"{name}: cota {crb:.2f} mm (sin molestos {only:.3f} mm); "
               f"dlog(sigma_a)/d(desplazamiento) = {np.round(J[:,0],3)} por mm")
s = "\n".join(out); print(s)
os.makedirs("outputs", exist_ok=True)
open("outputs/cota.txt", "w", encoding="utf-8").write(s + "\n")
