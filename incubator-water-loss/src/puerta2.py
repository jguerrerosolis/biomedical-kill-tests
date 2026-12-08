"""Puerta 2 del proyecto 10 (criterios en PLAN.md, escritos antes de calcular).
Balance de vapor: H = Q (c_in - c_sala) - E. Estimador E_est = Q_est (c_in,est - c_sala,est) - H_med.
Seguir si |E_est - E| <= 20 mL/kg/día en >= 80 %; reorientar si solo con 40 o solo con HR <= 60 %; si no, abandonar.
"""
import os
import numpy as np

rng = np.random.default_rng(10)
N = 100_000
U = lambda lo, hi: rng.uniform(lo, hi, N)
LU = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), N))


def c_abs(T, HR):  # g/m3, HR en fracción
    ps = 610.94 * np.exp(17.625 * T / (T + 243.04))
    return HR * ps / (461.5 * (T + 273.15)) * 1e3


Q = U(15, 40) * 60e-3            # m3/h
Tin, HRin = U(34, 37), U(0.5, 0.9)
Ts, HRs = U(22, 26), U(0.3, 0.6)
W = U(0.5, 1.5)
BSA = 0.09 * np.sqrt(W / 0.9)
E = U(10, 60) * BSA * (1 - HRin) / 0.5 + U(0.1, 0.3)          # g/h
cin, cs = c_abs(Tin, HRin), c_abs(Ts, HRs)
H = Q * (cin - cs) - E
tol = lambda mlkgd: mlkgd * W / 24


def error(s=1.0):
    eQ = rng.normal(0, 1, N) * LU(0.02, 0.05) * s
    dHRin = rng.normal(0, 1, N) * LU(0.01, 0.02) * s
    dHRs = rng.normal(0, 1, N) * LU(0.01, 0.02) * s
    dTs = rng.normal(0, 0.3, N) * s
    eH = rng.normal(0, 1, N) * LU(0.01, 0.03) * s
    cin_e = c_abs(Tin, HRin + dHRin)
    cs_e = c_abs(Ts + dTs, HRs + dHRs)
    E_est = Q * (1 + eQ) * (cin_e - cs_e) - H * (1 + eH)
    return np.abs(E_est - E)


out = []
pr = lambda t: (print(t), out.append(t))
e = error()
p20, p40 = (e <= tol(20)).mean(), (e <= tol(40)).mean()
baja = HRin <= 0.6
pr(f"E del bebé: mediana {np.median(E):.2f} g/h (P10-P90 {np.percentile(E,10):.2f}-{np.percentile(E,90):.2f}); "
   f"ventilación Q·Δc mediana {np.median(Q*(cin-cs)):.1f} g/h; señal/ventilación mediana {np.median(E/(Q*(cin-cs)))*100:.1f} %")
pr(f"error mediano {np.median(e):.2f} g/h = {np.median(e/W*24):.0f} mL/kg/día")
pr(f"|error| <= 20 mL/kg/día: {p20*100:.1f} %  | <= 40: {p40*100:.1f} %  | <= 20 con HR <= 60 %: {(e[baja] <= tol(20)[baja]).mean()*100:.1f} %")
dec = "SEGUIR" if p20 >= 0.8 else "REORIENTAR" if (p40 >= 0.8 or (e[baja] <= tol(20)[baja]).mean() >= 0.8) else "ABANDONAR"
pr("Decisión literal: " + dec)
for s in (0.5, 0.25, 0.1, 0.05):
    pr(f"Informativo: errores de sensor x{s}: <= 20 mL/kg/día en {(error(s) <= tol(20)).mean()*100:.1f} %")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "puerta2_resumen.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
