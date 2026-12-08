"""Gate 2 of project 10 (criteria in PLAN.md, written before computing).
Vapour balance: H = Q (c_in - c_room) - E. Estimator E_est = Q_est (c_in,est - c_room,est) - H_meas.
Continue if |E_est - E| <= 20 mL/kg/day in >= 80 %; reorient if only with 40 or only with RH <= 60 %; otherwise abandon.
"""
import os
import numpy as np

rng = np.random.default_rng(10)
N = 100_000
U = lambda lo, hi: rng.uniform(lo, hi, N)
LU = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), N))


def c_abs(T, RH):  # g/m3, RH as a fraction
    ps = 610.94 * np.exp(17.625 * T / (T + 243.04))
    return RH * ps / (461.5 * (T + 273.15)) * 1e3


Q = U(15, 40) * 60e-3            # m3/h
Tin, RHin = U(34, 37), U(0.5, 0.9)
Ts, RHs = U(22, 26), U(0.3, 0.6)
W = U(0.5, 1.5)
BSA = 0.09 * np.sqrt(W / 0.9)
E = U(10, 60) * BSA * (1 - RHin) / 0.5 + U(0.1, 0.3)          # g/h
cin, cs = c_abs(Tin, RHin), c_abs(Ts, RHs)
H = Q * (cin - cs) - E
tol = lambda mlkgd: mlkgd * W / 24


def error(s=1.0):
    eQ = rng.normal(0, 1, N) * LU(0.02, 0.05) * s
    dRHin = rng.normal(0, 1, N) * LU(0.01, 0.02) * s
    dRHs = rng.normal(0, 1, N) * LU(0.01, 0.02) * s
    dTs = rng.normal(0, 0.3, N) * s
    eH = rng.normal(0, 1, N) * LU(0.01, 0.03) * s
    cin_e = c_abs(Tin, RHin + dRHin)
    cs_e = c_abs(Ts + dTs, RHs + dRHs)
    E_est = Q * (1 + eQ) * (cin_e - cs_e) - H * (1 + eH)
    return np.abs(E_est - E)


out = []
pr = lambda t: (print(t), out.append(t))
e = error()
p20, p40 = (e <= tol(20)).mean(), (e <= tol(40)).mean()
low = RHin <= 0.6
pr(f"Infant E: median {np.median(E):.2f} g/h (P10-P90 {np.percentile(E,10):.2f}-{np.percentile(E,90):.2f}); "
   f"ventilation Q·Δc median {np.median(Q*(cin-cs)):.1f} g/h; signal/ventilation median {np.median(E/(Q*(cin-cs)))*100:.1f} %")
pr(f"median error {np.median(e):.2f} g/h = {np.median(e/W*24):.0f} mL/kg/day")
pr(f"|error| <= 20 mL/kg/day: {p20*100:.1f} %  | <= 40: {p40*100:.1f} %  | <= 20 with RH <= 60 %: {(e[low] <= tol(20)[low]).mean()*100:.1f} %")
dec = "CONTINUE" if p20 >= 0.8 else "REORIENT" if (p40 >= 0.8 or (e[low] <= tol(20)[low]).mean() >= 0.8) else "ABANDON"
pr("Literal decision: " + dec)
for s in (0.5, 0.25, 0.1, 0.05):
    pr(f"Informative: sensor errors x{s}: <= 20 mL/kg/day in {(error(s) <= tol(20)).mean()*100:.1f} %")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "gate2_summary.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
