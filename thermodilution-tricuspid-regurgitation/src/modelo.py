"""Prueba que mata: corrección de la termodilución con insuficiencia tricuspídea (2026-12-07).
Puerta escrita antes de calcular.

Modelo: bolo frío en la aurícula derecha (AD, Va) que pasa al ventrículo derecho (VD, Vr). La IT devuelve un
caudal Qr = Q*r/(1-r) del VD a la AD (r = fracción regurgitante, 0-0,6). Pérdida térmica de primer orden k
(0-0,01 1/s) en las dos cámaras. Arteria pulmonar: retardo de 1 s y termistor con tau de 1 s.
Ruido: oscilación respiratoria de la temperatura de 0,01-0,03 °C a 0,2-0,3 Hz más ruido blanco de 0,005 °C.
Monitor: integra hasta que la curva baja al 30 % del pico y extrapola con una exponencial ajustada entre el 70 % y
el 30 % del descenso (Stewart-Hamilton).
Corregido (el invento): ajusta a la curva entera (40 s) el modelo de dos cámaras con IT (Q, Va, Vr, r), con k fijo
en la media poblacional (0,005), y da Q del ajuste.
Rangos: Q 1-7 L/min, Va 40-120 mL, Vr 100-300 mL (el VD dilatado es el confusor), r 0-0,6.

P1 (mecanismo): ¿reproduce el modelo el cambio de signo del sesgo con el caudal (Heerdt: subestima por encima de
   ~2,3 L/min y sobreestima por debajo de ~1 L/min)? Solo informativo.
P2 (PUERTA), en IT moderada o grave (r >= 0,3):
   SIGUE si el corregido queda dentro de ±10 % en >= 80 % de los casos Y mejora al monitor en >= 15 puntos.
   MUERE si el corregido no mejora al monitor en >= 5 puntos o queda por debajo del 60 %.
P3: ¿estima r con error <= 0,1 en >= 70 % de los casos, separándolo del VD dilatado? (informa si el ajuste
   aprende la IT o solo la forma).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

rng = np.random.default_rng(2026)
dt = 0.1; T = np.arange(0, 40, dt)
M = 10 * 20 * 0.825          # mL·°C de indicador efectivo


def curva(Q, Va, Vr, r, k):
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


def corregido(y):
    best = None
    for x0 in ([5, 80, 180, 0.2], [2.5, 60, 250, 0.4], [6, 100, 120, 0.05]):
        f = lambda x: curva(x[0], x[1], x[2], x[3], 0.005) - y
        try:
            s = least_squares(f, x0, bounds=([0.5, 20, 50, 0], [9, 200, 400, 0.7]), max_nfev=60, diff_step=1e-3)
        except Exception:
            continue
        if best is None or s.cost < best.cost:
            best = s
    return best.x


# P1: sesgo frente al caudal sin ruido, Va 70, Vr 180, r 0,4, k 0,005
print("P1, sesgo del monitor sin ruido (Va 70, Vr 180, k 0,005):")
for r in (0.0, 0.4):
    fila = []
    for Q in (0.8, 1.5, 2.5, 4, 6):
        fila.append(f"Q {Q}: {(monitor(curva(Q, 70, 180, r, 0.005)) / Q - 1) * 100:+.0f} %")
    print(f"  r {r}: " + " | ".join(fila))

N = 150
res = []
for j in range(N):
    Q = rng.uniform(1, 7); Va = rng.uniform(40, 120); Vr = rng.uniform(100, 300)
    r = rng.uniform(0.3, 0.6) if j < N * 2 // 3 else rng.uniform(0, 0.3)
    k = rng.uniform(0, 0.01)
    y = curva(Q, Va, Vr, r, k)
    y = y + rng.uniform(0.01, 0.03) * np.sin(2 * np.pi * rng.uniform(0.2, 0.3) * T + rng.uniform(0, 6.28)) \
        + rng.normal(0, 0.005, T.size)
    em = monitor(y) / Q - 1
    x = corregido(y)
    res.append((r, em, x[0] / Q - 1, x[3] - r, Vr))
    if (j + 1) % 25 == 0:
        print(f"{j+1}/{N}", flush=True)
R = np.array(res)
g = R[:, 0] >= 0.3
for nom, m in (("IT >= 0,3", g), ("IT < 0,3", ~g)):
    mon = np.mean(np.abs(R[m, 1]) <= 0.1) * 100; cor = np.mean(np.abs(R[m, 2]) <= 0.1) * 100
    print(f"{nom} (n={m.sum()}): monitor ±10 % {mon:.0f} % (sesgo mediano {np.median(R[m,1])*100:+.0f} %) | "
          f"corregido ±10 % {cor:.0f} % (sesgo mediano {np.median(R[m,2])*100:+.0f} %)")
mon = np.mean(np.abs(R[g, 1]) <= 0.1) * 100; cor = np.mean(np.abs(R[g, 2]) <= 0.1) * 100
p3 = np.mean(np.abs(R[:, 3]) <= 0.1) * 100
print(f"P3: r estimada con error <= 0,1 en {p3:.0f} % de los casos")
dec = "SIGUE" if cor >= 80 and cor - mon >= 15 else ("MUERE" if cor - mon < 5 or cor < 60 else "DUDOSA")
print(f"Decisión literal: {dec}")
