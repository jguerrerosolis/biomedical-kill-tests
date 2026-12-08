"""PRUEBA 3 DEL PENACHO: conversión saturable (Michaelis-Menten), fijada 2026-12-07 antes de ejecutar.

Dato nuevo (US10174061B2, AbbVie, ejemplo 15): la L-dopa 4'-monofosfato (foslevodopa) se desfosforila despacio en
homogeneizado de piel humana (t½ 592 min a 3 mg/mL), deprisa en sangre humana (t½ 31 min) y nada en S9 de hígado o
riñón. Sustrato a µg/mL: es la constante de primer orden (Vmax/Km), no la velocidad máxima.
Escalado al tejido: entre 10 y 200 veces más enzima que el homogeneizado → t½ en el tejido 3–60 min (log-uniforme).
La fosfatasa alcalina se satura: Km 0,3–30 mM (log-uniforme; en la cánula el profármaco está a ~870 mM).
Absorción del intersticio 0,1–0,5 h (Tmax del profármaco tras dosis SC en animales: 0,25 h).
Resto como penacho.py. Solución por iteración de punto fijo con k_eff = k/(1 + P/Km).
PUERTA: fracción de escenarios con levodopa intersticial > 5,8 mg/mL. < 10 % → MUERE; > 50 % → SIGUE; si no, DUDOSA.
"""
import os
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
rng = np.random.default_rng(5)
r = np.geomspace(0.3e-3, 40e-3, 400); dr = np.diff(r); rc = 0.5 * (r[1:] + r[:-1])
lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))



def resolver(u, D, k_sink, fuente, bc0):
    n = r.size; A = np.zeros((3, n)); b = np.zeros(n)
    for i in range(1, n - 1):
        dl, dh = r[i] - r[i - 1], r[i + 1] - r[i]; h = 0.5 * (dl + dh)
        al = D * rc[i - 1] ** 2 / (r[i] ** 2 * dl * h); ah = D * rc[i] ** 2 / (r[i] ** 2 * dh * h); cu = u[i] / dl
        A[1, i] = -(al + ah + cu + k_sink[i]); A[0, i + 1] = ah; A[2, i - 1] = al + cu; b[i] = -fuente[i]
    A[1, 0] = 1; b[0] = bc0; A[1, -1] = 1
    return spsolve(diags([A[2, :-1], A[1], A[0, 1:]], [-1, 0, 1], format="csc"), b)

def caso(Q, phi, D, k, Km_mM, ka, dil):
    C0 = 240.0 / dil                       # mg/mL de foslevodopa
    Km = Km_mM * 0.277                     # mg/mL (PM 277)
    flux = Q / (4 * np.pi) - ka * phi * (r ** 3 - r[0] ** 3) / 3
    u = np.maximum(flux, 0) / (phi * r ** 2)
    P = np.zeros(r.size)
    for _ in range(60):
        keff = k / (1 + P / Km)
        Pn = resolver(u, D, keff + ka, np.zeros(r.size), C0)
        if np.max(np.abs(Pn - P)) < 1e-3 * C0: P = Pn; break
        P = 0.5 * P + 0.5 * Pn
    keff = k / (1 + P / Km)
    L = resolver(u, D, np.full(r.size, ka), keff * P * 197 / 277, 0.0)
    return L.max()

N = 1500; R_ = []
for _ in range(N):
    Q = lu(0.15, 0.7) * 1e-6 / 3600; phi = rng.uniform(0.2, 0.4); D = lu(1e-10, 4e-10)
    k = np.log(2) / lu(3 * 60, 60 * 60); Km = lu(0.3, 30); ka = 1 / lu(0.1 * 3600, 0.5 * 3600); dil = rng.uniform(1, 8)
    R_.append([caso(Q, phi, D, k, Km, ka, dil), Km, np.log(2) / k / 60])
R_ = np.array(R_); np.savetxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "resultados_penacho_mm.csv"), R_, delimiter=",", header="Lmax,Km_mM,thalf_min")
frac = np.mean(R_[:, 0] > 5.8)
print(f"L máx: mediana {np.median(R_[:,0]):.2f} mg/mL, p95 {np.percentile(R_[:,0],95):.2f}, máx {R_[:,0].max():.1f}")
print(f"Fracción > 5,8 mg/mL: {frac:.3f}; > 10: {np.mean(R_[:,0] > 10):.3f}")
for lo_, hi_ in [(0.3, 3), (3, 10), (10, 30.1)]:
    m = (R_[:, 1] >= lo_) & (R_[:, 1] < hi_)
    print(f"  Km {lo_}-{hi_} mM: > 5,8 = {np.mean(R_[m,0] > 5.8):.2f}; L mediana {np.median(R_[m,0]):.2f}")
for lo_, hi_ in [(3, 10), (10, 30), (30, 60.1)]:
    m = (R_[:, 2] >= lo_) & (R_[:, 2] < hi_)
    print(f"  t½ tejido {lo_}-{hi_} min: > 5,8 = {np.mean(R_[m,0] > 5.8):.2f}")
print("Decisión literal:", "SIGUE" if frac > 0.5 else ("MUERE" if frac < 0.1 else "DUDOSA"))
