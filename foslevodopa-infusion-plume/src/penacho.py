"""PRUEBA QUE MATA (fijada 2026-12-07 antes de ejecutar): ¿puede la levodopa liberada en el tejido superar su
límite de precipitación alrededor de la cánula de foslevodopa-foscarbidopa?

Hechos verificados: pH de la solución ≈ 7,4 (ficha técnica; la hipótesis del penacho alcalino era errónea);
osmolalidad 2200–2700 mOsm/kg; foslevodopa 240 mg/mL (≈ 171 mg/mL de levodopa equivalente); conversión por
fosfatasas alcalinas "rápida"; Tmax de levodopa tras bolo subcutáneo ≈ 1,3 h; en una patente de soluciones de
levodopa se observa precipitación por encima de ~10 mg/mL aun en sobresaturación.
Supuestos sin verificar (rangos amplios): caudal 0,15–0,7 mL/h; porosidad intersticial 0,2–0,4; difusividad
efectiva 1–4·10⁻¹⁰ m²/s; conversión local k_c con tiempo característico de 1 min a 6 h (log-uniforme);
absorción a la sangre (solutos y agua) k_a con tiempo de 0,25–2 h (log-uniforme); dilución osmótica inmediata en la
salida de la cánula de 1 a 8 veces (la solución tiene unas 8 veces la osmolalidad del plasma).

Modelo: esfera alrededor de la punta (r0 = 0,3 mm), estado estacionario, convección radial por la infusión (con
absorción del agua), difusión, conversión del profármaco P en levodopa L y absorción de los dos.

PUERTA: fracción de los 2000 escenarios en los que L supera 10 mg/mL en algún punto.
- < 10 % → MUERE (la precipitación local es físicamente improbable);
- > 50 % → SIGUE (hipótesis plausible: pasar a literatura, patentes y banco);
- entre medias → DUDOSA.
Descriptivo: volumen con L > 10 mg/mL y dependencia con el caudal.
"""
import os
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
rng = np.random.default_rng(5)
r = np.geomspace(0.3e-3, 40e-3, 400); dr = np.diff(r); rc = 0.5 * (r[1:] + r[:-1])
lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))


def estacionario(Q, phi, D, kc, ka, dil):
    C0 = 171.0 / dil
    # velocidad intersticial con absorción del agua: d(r² φ u)/dr = −ka φ r²
    flujo0 = Q / (4 * np.pi)                          # r² φ u en r0
    flux = flujo0 - ka * phi * (r ** 3 - r[0] ** 3) / 3
    u = np.maximum(flux, 0) / (phi * r ** 2)
    n = r.size
    def resolver(k_sink, fuente, bc0):
        A = np.zeros((3, n)); b = np.zeros(n)
        for i in range(1, n - 1):
            dl, dh = r[i] - r[i - 1], r[i + 1] - r[i]; h = 0.5 * (dl + dh)
            al = D * rc[i - 1] ** 2 / (r[i] ** 2 * dl * h); ah = D * rc[i] ** 2 / (r[i] ** 2 * dh * h)
            cu = u[i] / dl                              # convección contra corriente (hacia fuera)
            A[1, i] = -(al + ah + cu + k_sink); A[0, i + 1] = ah; A[2, i - 1] = al + cu
            b[i] = -fuente[i]
        A[1, 0] = 1; b[0] = bc0; A[1, -1] = 1; b[-1] = 0
        M = diags([A[2, :-1], A[1], A[0, 1:]], [-1, 0, 1], format="csc")
        return spsolve(M, b)
    P = resolver(kc + ka, np.zeros(n), C0)
    L = resolver(ka, kc * P, 0.0)
    return P, L


N = 2000; fil = []
for _ in range(N):
    Q = lu(0.15, 0.7) * 1e-6 / 3600; phi = rng.uniform(0.2, 0.4); D = lu(1e-10, 4e-10)
    kc = 1 / lu(60, 6 * 3600); ka = 1 / lu(0.25 * 3600, 2 * 3600); dil = rng.uniform(1, 8)
    P, L = estacionario(Q, phi, D, kc, ka, dil)
    shell = 4 / 3 * np.pi * np.diff(r ** 3) * phi
    vol10 = np.sum(shell[(L[1:] > 10)]) * 1e6       # mL de líquido intersticial con L > 10
    fil.append([Q * 3.6e9, 1 / kc / 60, 1 / ka / 3600, dil, L.max(), vol10])
F = np.array(fil); np.savetxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "resultados_penacho.csv"), F, delimiter=",", header="Q_mLh,tc_min,ta_h,dil,Lmax,vol10_mL")
frac = np.mean(F[:, 4] > 10)
print(f"L máxima (mg/mL): p5 {np.percentile(F[:,4],5):.1f}, mediana {np.median(F[:,4]):.1f}, p95 {np.percentile(F[:,4],95):.1f}")
print(f"Fracción con L > 10 mg/mL: {frac:.2f}")
for lo_, hi_ in [(1, 10), (10, 60), (60, 360)]:
    m = (F[:, 1] >= lo_) & (F[:, 1] < hi_)
    print(f"  conversión {lo_}-{hi_} min: fracción > 10 = {np.mean(F[m,4] > 10):.2f}; L mediana {np.median(F[m,4]):.1f}")
for lo_, hi_ in [(1, 3), (3, 6), (6, 8.1)]:
    m = (F[:, 3] >= lo_) & (F[:, 3] < hi_)
    print(f"  dilución osmótica {lo_}-{hi_}: fracción > 10 = {np.mean(F[m,4] > 10):.2f}")
m = F[:, 4] > 10
if m.any():
    print(f"Volumen intersticial con L > 10 (mediana, cuando ocurre): {np.median(F[m,5]):.3f} mL; correlación con el caudal: {np.corrcoef(F[m,0], F[m,5])[0,1]:.2f}")
print("Decisión literal:", "SIGUE" if frac > 0.5 else ("MUERE" if frac < 0.1 else "DUDOSA"))
