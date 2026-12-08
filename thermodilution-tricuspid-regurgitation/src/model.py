"""Kill test: correcting thermodilution for tricuspid regurgitation (2026-12-07).
Gate written before computing.

Model: cold bolus into the right atrium (RA, Va) that passes to the right ventricle (RV, Vr). TR returns a
flow Qr = Q*r/(1-r) from the RV to the RA (r = regurgitant fraction, 0-0.6). First-order heat loss k
(0-0.01 1/s) in both chambers. Pulmonary artery: 1 s delay and a thermistor with tau of 1 s.
Noise: respiratory temperature oscillation of 0.01-0.03 °C at 0.2-0.3 Hz plus 0.005 °C white noise.
Monitor: integrates until the curve falls to 30 % of the peak and extrapolates with an exponential fitted between 70 % and
30 % of the downslope (Stewart-Hamilton).
Corrected (the invention): fits the two-chamber TR model (Q, Va, Vr, r) to the whole curve (40 s), with k fixed
at the population mean (0.005), and gives Q from the fit.
Ranges: Q 1-7 L/min, Va 40-120 mL, Vr 100-300 mL (the dilated RV is the confounder), r 0-0.6.

P1 (mechanism): does the model reproduce the change in sign of the bias with flow (Heerdt: underestimates above
   ~2.3 L/min and overestimates below ~1 L/min)? Informative only.
P2 (GATE), in moderate or severe TR (r >= 0.3):
   CONTINUE if the corrected estimate is within ±10 % in >= 80 % of cases AND improves on the monitor by >= 15 points.
   DIES if the corrected estimate does not improve on the monitor by >= 5 points or falls below 60 %.
P3: does it estimate r with error <= 0.1 in >= 70 % of cases, separating it from the dilated RV? (tells whether the fit
   learns the TR or only the shape).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

rng = np.random.default_rng(2026)
dt = 0.1; T = np.arange(0, 40, dt)
M = 10 * 20 * 0.825          # mL·°C of effective indicator


def curve(Q, Va, Vr, r, k):
    Qs = Q / 60 * 1000; Qr = Qs * r / (1 - r)
    ca = cv = 0.0; out = np.empty(T.size)
    inp = np.where(T < 2, M / 2, 0.0)
    for i in range(T.size):
        dca = (inp[i] - (Qs + Qr) * ca + Qr * cv) / Va - k * ca
        dcv = ((Qs + Qr) * ca - (Qs + Qr) * cv) / Vr - k * cv
        ca += dt * dca; cv += dt * dcv
        out[i] = cv
    out = np.concatenate([np.zeros(int(1 / dt)), out])[:T.size]
    a = dt / 1.0
    return lfilter([a], [1, -(1 - a)], out)


def monitor(y):
    ip = np.argmax(y); pk = y[ip]
    d = np.where(y[ip:] < 0.3 * pk)[0]
    i30 = ip + (d[0] if d.size else y.size - ip - 1)
    i70 = ip + np.where(y[ip:] < 0.7 * pk)[0][0]
    seg = slice(i70, i30 + 1)
    yy = np.clip(y[seg], 1e-6, None)
    sl = np.polyfit(T[seg], np.log(yy), 1)[0]
    area = np.sum(y[:i30 + 1]) * dt + (y[i30] / -sl if sl < 0 else 0)
    return M / area * 60 / 1000


def corrected(y):
    best = None
    for x0 in ([5, 80, 180, 0.2], [2.5, 60, 250, 0.4], [6, 100, 120, 0.05]):
        f = lambda x: curve(x[0], x[1], x[2], x[3], 0.005) - y
        try:
            s = least_squares(f, x0, bounds=([0.5, 20, 50, 0], [9, 200, 400, 0.7]), max_nfev=60, diff_step=1e-3)
        except Exception:
            continue
        if best is None or s.cost < best.cost:
            best = s
    return best.x


# P1: bias against flow without noise, Va 70, Vr 180, r 0.4, k 0.005
print("P1, monitor bias without noise (Va 70, Vr 180, k 0.005):")
for r in (0.0, 0.4):
    row = []
    for Q in (0.8, 1.5, 2.5, 4, 6):
        row.append(f"Q {Q}: {(monitor(curve(Q, 70, 180, r, 0.005)) / Q - 1) * 100:+.0f} %")
    print(f"  r {r}: " + " | ".join(row))

N = 150
res = []
for j in range(N):
    Q = rng.uniform(1, 7); Va = rng.uniform(40, 120); Vr = rng.uniform(100, 300)
    r = rng.uniform(0.3, 0.6) if j < N * 2 // 3 else rng.uniform(0, 0.3)
    k = rng.uniform(0, 0.01)
    y = curve(Q, Va, Vr, r, k)
    y = y + rng.uniform(0.01, 0.03) * np.sin(2 * np.pi * rng.uniform(0.2, 0.3) * T + rng.uniform(0, 6.28)) \
        + rng.normal(0, 0.005, T.size)
    em = monitor(y) / Q - 1
    x = corrected(y)
    res.append((r, em, x[0] / Q - 1, x[3] - r, Vr))
    if (j + 1) % 25 == 0:
        print(f"{j+1}/{N}", flush=True)
R = np.array(res)
g = R[:, 0] >= 0.3
for name, m in (("TR >= 0.3", g), ("TR < 0.3", ~g)):
    mon = np.mean(np.abs(R[m, 1]) <= 0.1) * 100; cor = np.mean(np.abs(R[m, 2]) <= 0.1) * 100
    print(f"{name} (n={m.sum()}): monitor ±10 % {mon:.0f} % (median bias {np.median(R[m,1])*100:+.0f} %) | "
          f"corrected ±10 % {cor:.0f} % (median bias {np.median(R[m,2])*100:+.0f} %)")
mon = np.mean(np.abs(R[g, 1]) <= 0.1) * 100; cor = np.mean(np.abs(R[g, 2]) <= 0.1) * 100
p3 = np.mean(np.abs(R[:, 3]) <= 0.1) * 100
print(f"P3: r estimated with error <= 0.1 in {p3:.0f} % of cases")
dec = "CONTINUE" if cor >= 80 and cor - mon >= 15 else ("DIES" if cor - mon < 5 or cor < 60 else "INCONCLUSIVE")
print(f"Literal decision: {dec}")
