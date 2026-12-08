"""PRUEBA 2 DEL PENACHO, con la farmacocinética publicada (fijada 2026-12-07 antes de ejecutar).

Datos nuevos (evaluación pública sueca de Produodopa; ficha canadiense de Vyalev; Savaryn 2024):
- tras una dosis SC en rata y perro, el PROFÁRMACO llega a plasma con Tmax 0,25 h → absorción rápida: tiempo de
  absorción del intersticio 0,1–0,5 h (antes 0,25–2 h);
- en humanos con infusión SC, foslevodopa en plasma ≈ 86–92 ng/mL frente a levodopa ≈ 690 ng/mL (cociente ≈ 8); en
  animales con infusión IV (sin paso por el tejido) el cociente es ≈ 10, "comparable" según el regulador;
- semivida IV del profármaco en animales 0,1–0,3 h; no hay dato IV en humanos.
Dos lecturas de la fracción convertida en el tejido antes de absorberse (f_loc):
 A) por el cociente levodopa/profármaco igual en SC humano y en IV animal: f_loc ≤ 0,3;
 B) por el balance con un aclaramiento humano típico de profármacos fosfato (20–120 L/h): f_loc 0,7–0,95.
Ninguna es concluyente: A compara especies; B supone el aclaramiento humano, y la conversión en la pared capilar
cuenta como "local" pero libera la levodopa dentro de la sangre, donde no precipita.
PUERTA, por lectura: fracción de escenarios con levodopa intersticial > 5,8 mg/mL (solubilidad en agua, Synagile).
< 10 % → la precipitación es improbable en esa lectura; > 50 % → plausible.
"""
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



N = 1500
for nombre, a, b in [("A f_loc 0-0,3", 0.0, 0.3), ("B f_loc 0,7-0,95", 0.7, 0.95)]:
    F = []
    for _ in range(N):
        Q = lu(0.15, 0.7) * 1e-6 / 3600; phi = rng.uniform(0.2, 0.4); D = lu(1e-10, 4e-10)
        ka = 1 / lu(0.1 * 3600, 0.5 * 3600); fl = rng.uniform(a, b); kc = ka * fl / (1 - fl) + 1e-12
        dil = rng.uniform(1, 8)
        P, L = estacionario(Q, phi, D, kc, ka, dil)
        F.append([L.max(), 1 / kc / 60])
    F = np.array(F)
    print(f"{nombre}: L máx mediana {np.median(F[:,0]):.1f} mg/mL (p95 {np.percentile(F[:,0],95):.1f}); "
          f"> 5,8: {np.mean(F[:,0] > 5.8):.2f}; > 10: {np.mean(F[:,0] > 10):.2f}; tiempo de conversión mediano {np.median(F[:,1]):.0f} min")
