"""Puerta 2 del proyecto 11 (criterios en PLAN.md, escritos antes de calcular).
Salida = cortocircuito b (impulso con retardo td, ancho 5 s) + (1-b) por n tanques con tiempo medio tm = V/((1-b)Q).
Exceso de conductividad relativo = c/9 g/L. Ajuste de A = m/Q, b, tm, td, línea base lineal; n = 1 o 2 (mejor residuo).
V_est = (1-b) * (m/A) * tm.  Seguir si |V_est - V| <= max(25 %, 30 mL) en >= 80 % con ventana de 30 min;
reorientar si solo con 60 min o solo con b <= 0,5; si no, abandonar.  Uso: python puerta2.py [N] [ruido 0/1]
"""
import os
import sys
import numpy as np
from math import factorial
from scipy.optimize import least_squares

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
RUIDO = int(sys.argv[2]) if len(sys.argv) > 2 else 1
rng = np.random.default_rng(11)
PRE = 120


def resp(t, A, b, tm, td, n):
    s = t - td
    bp = np.exp(-0.5 * (s / 5.0) ** 2) / (5.0 * np.sqrt(2 * np.pi))
    tau = tm / n
    sp = np.clip(s, 0, None)
    g = np.where(s > 0, sp ** (n - 1) * np.exp(-sp / tau) / (tau ** n * factorial(n - 1)), 0.0)
    return A * (b * bp + (1 - b) * g) / 9.0


def ajusta(t, y, td0, m):
    mejor = None
    pos = t >= 0
    area = max(np.trapezoid(y[pos] - np.median(y[~pos]), t[pos]), 1e-6)
    t1 = np.trapezoid((y[pos] - np.median(y[~pos])) * t[pos], t[pos]) / area
    for n in (1, 2):
        for tm0 in (max(t1, 30.0), 3 * max(t1, 30.0), 10 * max(t1, 30.0)):
            f = lambda p: resp(t, p[0], p[1], p[2], p[3], n) + p[4] + p[5] * t - y
            p0 = [9 * area * tm0 / max(t1, 30.0), 0.3, tm0, td0, float(np.median(y[~pos])), 0.0]
            lo = [1e-3, 0.0, 10.0, 0.8 * td0, -0.1, -1e-4]
            hi = [1e6, 0.99, 1e6, 1.2 * td0, 0.1, 1e-4]
            try:
                r = least_squares(f, np.clip(p0, lo, hi), bounds=(lo, hi), x_scale="jac", max_nfev=400)
            except Exception:
                continue
            if mejor is None or r.cost < mejor[0]:
                mejor = (r.cost, r.x)
    A, b, tm = mejor[1][:3]
    return (1 - b) * (m / A) * tm * 1e3   # mL (A en g*s/L, m en g -> L/s * s = L)


res = {30: [], 60: []}
V = rng.uniform(50, 400, N); Q = np.exp(rng.uniform(np.log(3), np.log(60), N))
b = rng.uniform(0, 0.9, N); n = rng.integers(1, 3, N); td = rng.uniform(10, 60, N)
m = rng.uniform(0.1, 0.5, N); sD = rng.uniform(0.003, 0.015, N)
for i in range(N):
    Qs = Q[i] / 6e4                               # L/s
    tm = (V[i] / 1e3) / ((1 - b[i]) * Qs)         # s
    for W in (30, 60):
        t = np.arange(-PRE, W * 60.0)
        y = resp(t, m[i] / Qs, b[i], tm, td[i], n[i])
        if RUIDO:
            y = y + rng.normal(0, 5e-4, t.size) + np.cumsum(rng.normal(0, sD[i] / np.sqrt(1800), t.size))
        td_conocido = td[i] * rng.uniform(0.8, 1.2) if RUIDO else td[i]
        res[W].append(ajusta(t, y, td_conocido, m[i]))
out = []
pr = lambda s: (print(s), out.append(s))
for W in (30, 60):
    Ve = np.array(res[W]); err = np.abs(Ve - V)
    ok = err <= np.maximum(0.25 * V, 30)
    pr(f"ventana {W} min: dentro de max(25 %, 30 mL) {ok.mean()*100:.1f} % | con b <= 0,5 {ok[b <= 0.5].mean()*100:.1f} %"
       f" | Q < 10 mL/min {ok[Q < 10].mean()*100:.1f} % | Q >= 10 {ok[Q >= 10].mean()*100:.1f} % | error mediano {np.median(err):.0f} mL")
    if W == 30:
        p30, p30b = ok.mean(), ok[b <= 0.5].mean()
    else:
        p60 = ok.mean()
dec = "SEGUIR" if p30 >= 0.8 else "REORIENTAR" if (p60 >= 0.8 or p30b >= 0.8) else "ABANDONAR"
pr(f"Decisión literal ({'con' if RUIDO else 'SIN'} ruido, N={N}): {dec}")
bal = 0.02 * Q * 60 * 24
pr(f"Informativo: deriva del balance de pesos en 24 h al 2 %: mediana {np.median(bal):.0f} mL (P10-P90 {np.percentile(bal,10):.0f}-{np.percentile(bal,90):.0f})")
if RUIDO:
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "puerta2_resumen.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
