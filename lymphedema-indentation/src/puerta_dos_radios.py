"""PRUEBA QUE MATA: indentación con dos radios en linfedema (criterios fijados antes de ejecutar, 2026-12-07).

Hipótesis: en la relajación tras un hundimiento sostenido, el tiempo característico de un tejido con líquido móvil
escala con el cuadrado del radio del indentador, y el de la grasa o la fibrosis (viscoelásticas) no. Por eso el
factor de escala temporal s entre los radios 5 y 2,5 mm separa el subcutáneo con predominio de líquido de los
demás, en un miembro en capas con la piel y los grosores variando entre personas.

Modelo (fe_poro.py, verificado en verificar.py):
- elementos finitos axisimétricos con Biot lineal y viscoelasticidad desviadora con un término de Prony;
- capas: piel de 1,5–3 mm, subcutáneo de 5–15 mm y músculo de 20 mm sobre hueso rígido e impermeable;
- superficie impermeable; hundimiento de 0,5 mm sostenido 300 s.

Parámetros por persona (uniformes salvo que se indique log-uniforme; nu drenado de 0,2–0,35 en cada capa):
- piel: G 15–50 kPa; k 1e-15–1e-14 (log); G1/G 0,3–1,5; tv 1–100 s (log);
- músculo: G 3–10 kPa; k 1e-14–1e-13 (log); G1/G 0,5–2; tv 2–300 s (log);
- subcutáneo según la clase, con tv 2–300 s (log) en todas:
  - líquido (positivo): k 5e-12–5e-11 (log), G 0,5–2 kPa, G1/G 0,2–1;
  - grasa: k 1e-13–5e-13 (log), G 1–4 kPa, G1/G 1–3;
  - fibrosis: k 2e-14–1e-13 (log), G 5–20 kPa, G1/G 0,5–2;
  - normal: k 1e-13–3e-13 (log), G 1–3 kPa, G1/G 0,5–2.
- 30 personas por clase.

Medida simulada, igual para los dos radios:
- referencia F(0,5 s) y muestreo a 1 Hz hasta 300 s;
- ruido blanco del 0,5 % de F(0,5) y deriva lineal aleatoria con desviación típica del 1 % de F(0,5) a los 300 s;
- curva y(t) = 1 − F(t)/F(0,5), suavizada con una suma no negativa de exponenciales;
- índice: el factor s (de 0,25 a 10) que mejor superpone y_5(t) con A·y_2,5(t/s) + B.

PUERTA:
- **G1:** AUC de log s (líquido frente al resto) ≥ 0,85 → SIGUE; < 0,75 → MUERE; entre medias, DUDOSA.
- **G2, información añadida frente al indentador único** (antecedente de UMass): el AUC de log s debe superar
  en ≥ 0,10 al mejor de cuatro comparadores de un solo radio, cada uno en su mejor sentido:
  y(300) y t50 con cada radio. Si no lo supera, MUERE aunque pase G1.
- Descriptivo: la mediana de s por clase.
"""
import numpy as np
import os
import sys
import time
from scipy.optimize import nnls
from fe_poro import Modelo

rng = np.random.default_rng(11)
lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
un = lambda a, b: float(rng.uniform(a, b))
CLASES = {
    'liquido': lambda: dict(k=lu(5e-12, 5e-11), G=un(0.5e3, 2e3), r=un(0.2, 1)),
    'grasa': lambda: dict(k=lu(1e-13, 5e-13), G=un(1e3, 4e3), r=un(1, 3)),
    'fibrosis': lambda: dict(k=lu(2e-14, 1e-13), G=un(5e3, 20e3), r=un(0.5, 2)),
    'normal': lambda: dict(k=lu(1e-13, 3e-13), G=un(1e3, 3e3), r=un(0.5, 2)),
}
N_POR_CLASE = int(sys.argv[1]) if len(sys.argv) > 1 else 30
tsim = np.concatenate([[1e-3, 0.01, 0.1, 0.5], np.geomspace(0.7, 300, 40)])
tm = np.concatenate([[0.5], np.arange(1, 301)])
TAUS = np.geomspace(0.3, 3000, 12)


def suavizar(y):
    Phi = 1 - np.exp(-(tm[:, None] - 0.5) / TAUS[None, :])
    c, _ = nnls(Phi, y)
    return lambda t: (1 - np.exp(-(np.atleast_1d(t)[:, None] - 0.5) / TAUS[None, :])) @ c


def medir(F):
    Fm = np.exp(np.interp(np.log(tm), np.log(tsim), np.log(F)))
    F0 = Fm[0]
    Fm = Fm + rng.normal(0, 0.005 * F0, tm.size) + rng.normal(0, 0.01) * F0 * tm / 300
    return 1 - Fm / Fm[0]


def escala(f1, f2):
    mejor = (np.inf, 1.0)
    for s in np.geomspace(0.25, 10, 241):
        lo, hi = max(0.5, 0.5 * s), min(300, 300 * s)
        if hi / lo < 5:
            continue
        t = np.geomspace(lo, hi, 60)
        x = f1(t / s); y = f2(t)
        Aq = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(Aq, y, rcond=None)
        e = np.sqrt(np.mean((Aq @ coef - y) ** 2)) / (np.std(y) + 1e-12)
        if e < mejor[0]:
            mejor = (e, s)
    return mejor[1]


def t50(f):
    t = np.geomspace(0.5, 300, 400); y = f(t)
    return float(np.exp(np.interp(0.5 * y[-1], y, np.log(t)))) if y[-1] > 0 else 300.0


filas = []; t0 = time.time()
for clase, gen in CLASES.items():
    for i in range(N_POR_CLASE):
        sub = gen()
        piel = dict(G=un(15e3, 50e3), nu=un(0.2, 0.35), k=lu(1e-15, 1e-14)); piel.update(G1=piel['G'] * un(0.3, 1.5), tv=lu(1, 100))
        mus = dict(G=un(3e3, 10e3), nu=un(0.2, 0.35), k=lu(1e-14, 1e-13)); mus.update(G1=mus['G'] * un(0.5, 2), tv=lu(2, 300))
        sc = dict(G=sub['G'], nu=un(0.2, 0.35), k=sub['k'], G1=sub['G'] * sub['r'], tv=lu(2, 300))
        ts, hs = un(1.5, 3), un(5, 15)
        m = Modelo([(ts, 3), (hs, 10), (20.0, 8)], [piel, sc, mus])
        y1 = medir(m.relajacion(2.5, 0.5, tsim)); y2 = medir(m.relajacion(5.0, 0.5, tsim))
        f1, f2 = suavizar(y1), suavizar(y2)
        s = escala(f1, f2)
        filas.append([clase == 'liquido', s, f1(300)[0], f2(300)[0], t50(f1), t50(f2), list(CLASES).index(clase)])
        print(f"{clase:9s} {i+1:2d}: s = {s:5.2f}  y300 = {f1(300)[0]:.3f}/{f2(300)[0]:.3f}  t50 = {t50(f1):6.1f}/{t50(f2):6.1f} s"
              f"  ({time.time()-t0:.0f} s)", flush=True)

D = np.array(filas, dtype=float); pos = D[:, 0] == 1
np.savetxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "resultados_puerta.csv"), D, delimiter=",", header="pos,s,y300_25,y300_5,t50_25,t50_5,clase")


def auc(x, p):
    a, b = x[p], x[~p]
    return (np.sum(a[:, None] > b[None, :]) + 0.5 * np.sum(a[:, None] == b[None, :])) / (a.size * b.size)


A_s = auc(np.log(D[:, 1]), pos)
comp = {n: max(auc(D[:, j], pos), 1 - auc(D[:, j], pos)) for n, j in [('y300 a=2,5', 2), ('y300 a=5', 3), ('t50 a=2,5', 4), ('t50 a=5', 5)]}
mejor = max(comp.values())
print("\nMediana de s por clase:", {c: round(float(np.median(D[D[:, 6] == k, 1])), 2) for k, c in enumerate(CLASES)})
print(f"AUC de log s (líquido frente al resto): {A_s:.3f}")
print("AUC de los comparadores de un radio:", {k: round(v, 3) for k, v in comp.items()})
g1 = "SIGUE" if A_s >= 0.85 else ("MUERE" if A_s < 0.75 else "DUDOSA")
g2 = A_s - mejor >= 0.10
print("G1:", g1, "| G2 (≥ 0,10 sobre el mejor comparador):", "pasa" if g2 else "no pasa")
print("Decisión literal:", g1 if g2 else "MUERE")
