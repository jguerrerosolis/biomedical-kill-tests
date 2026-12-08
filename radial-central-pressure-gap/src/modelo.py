"""Modelo mínimo de la onda radial invasiva a partir de la presión aórtica.

Cadena (todo lineal, en el dominio de la frecuencia, por armónicos del latido):

    presión aórtica paramétrica
      -> tramo braquial (subclavia + axilar + humeral), línea de transmisión con pérdidas
      -> nudo del codo: rama en paralelo (cubital + músculos del antebrazo), carga RC
      -> tramo radial, línea de transmisión con pérdidas
      -> lecho de la mano, carga RC
      -> catéter-transductor de segundo orden (ganancia 1 en continua)
      -> onda radial observada

Pérdidas de la línea: viscosidad de la sangre (resistencia de Poiseuille por unidad de
longitud) y viscosidad de la pared (distensibilidad compleja C'/(1 + j w tau_w)).

Diana: dPAM = PAM aórtica - PAM radial = PAM_c * (1 - H(0)).
Supuestos que una auditoría debe vigilar: presión venosa despreciada (las cargas van a
0 mmHg); la aorta es una fuente de presión ideal (el brazo no la carga); el catéter no
cambia la media; flujo laminar de Poiseuille también en los armónicos altos.

Unidades internas SI; las presiones de entrada y salida van en mmHg.
"""

import numpy as np

MMHG = 133.322  # Pa
RHO = 1050.0  # kg/m3, densidad de la sangre

# Parámetros: nombre -> (nominal, mínimo, máximo). Todos positivos; se trabajan en log.
# Fuentes orientativas (comprobar en la auditoría A):
#  - geometría del brazo: árbol arterial de Stergiopulos 1992 y Avolio 1980
#    (humeral r ~ 2 mm, radial r ~ 1,4 mm y 23-24 cm);
#  - VOP del brazo 6-14 m/s (valores de referencia de VOP carótido-radial);
#  - flujo radial en reposo ~ 15-40 mL/min y humeral ~ 50-150 mL/min (Doppler);
#  - viscosidad 2,5-4,5 mPa s según hematocrito (hemodilución tras CEC la baja);
#  - catéter-transductor: fn 10-40 Hz, zeta 0,1-1,0 (Gardner 1981; Romagnoli 2014);
#  - aorta: Windkessel de 3 elementos con tau 0,6-2 s y Zc/R 0,03-0,12;
#    reflexión de la parte inferior del cuerpo 0,1-0,5 con retardo de 50-140 ms.
PARAMS = {
    # aorta (forma de la onda central)
    "map_c": (75.0, 55.0, 100.0),   # mmHg
    "pp_c": (45.0, 25.0, 75.0),     # mmHg, presión de pulso aórtica
    "et_frac": (0.35, 0.26, 0.45),  # fracción del ciclo en eyección
    "tau_wk": (1.2, 0.6, 2.0),      # s, R*C del Windkessel
    "zc_ratio": (0.06, 0.03, 0.12), # Zc/R aórtico
    "gam_lb": (0.30, 0.10, 0.50),   # coeficiente de reflexión de la parte inferior
    "tau_lb": (0.08, 0.05, 0.14),   # s, retardo de esa reflexión
    # brazo
    "L_b": (0.45, 0.38, 0.52),      # m
    "r_b": (2.0e-3, 1.6e-3, 2.5e-3),
    "c_b": (8.0, 6.0, 12.0),        # m/s
    "L_r": (0.24, 0.20, 0.28),
    "r_r": (1.3e-3, 0.8e-3, 1.7e-3),  # la vasoconstricción radial lo baja
    "c_r": (9.0, 6.0, 14.0),
    "tau_w": (3e-3, 1e-3, 8e-3),    # s, viscosidad de la pared
    "mu": (3.5e-3, 2.5e-3, 4.5e-3), # Pa s
    "R_p": (2.5e10, 0.5e10, 8e10),  # Pa s/m3, lecho de la mano (radial)
    "kappa": (0.5, 0.25, 1.5),      # R_rama / R_p (cubital + antebrazo)
    "tau_p": (0.05, 0.01, 0.20),    # s, C_p * R_p nominal: fija la distensibilidad
                                    # de los lechos periféricos aunque cambie R_p
    # catéter-transductor
    "fn": (20.0, 10.0, 40.0),       # Hz
    "zeta": (0.35, 0.10, 1.00),
}
NAMES = list(PARAMS)
NOMINAL = np.array([PARAMS[k][0] for k in NAMES])
LO = np.array([PARAMS[k][1] for k in NAMES])
HI = np.array([PARAMS[k][2] for k in NAMES])
IDX = {k: i for i, k in enumerate(NAMES)}

R_P_REF = 2.5e10  # Pa s/m3, R_p nominal; con él se define tau_p
HR = 80.0  # lpm; se observa en la onda, así que se da por conocida
F_MAX = 49.0  # Hz, último armónico que se usa


def as_dict(theta):
    return dict(zip(NAMES, theta))


def _harmonics(hr):
    f0 = hr / 60.0
    n = np.arange(0, int(F_MAX // f0) + 1)
    return n, 2 * np.pi * f0 * n


def aortic_harmonics(p, hr=HR, nfine=2048):
    """Coeficientes complejos P_n (mmHg) de la presión aórtica, n = 0..N."""
    T = 60.0 / hr
    n, w = _harmonics(hr)
    t = np.arange(nfine) * T / nfine
    et = p["et_frac"] * T
    q = np.where(t < et, np.sin(np.pi * t / et), 0.0)
    Q = np.fft.rfft(q) / nfine
    Q = Q[: len(n)]
    jw = 1j * w
    z = 1.0 / (1.0 + jw * p["tau_wk"]) + p["zc_ratio"] * (1.0 + p["gam_lb"] * np.exp(-jw * p["tau_lb"]))
    P = Q * z
    P[0] = 0.0
    # escala: presión de pulso en una rejilla fina
    full = np.zeros(nfine // 2 + 1, complex)
    full[: len(n)] = P
    wave = np.fft.irfft(full * nfine, nfine)
    P = P * p["pp_c"] / np.ptp(wave)
    P[0] = p["map_c"]
    return P


def _line(w, L, r, c, tau_w, mu):
    """Matriz ABCD de un tramo con pérdidas (w > 0)."""
    A = np.pi * r ** 2
    Lp = RHO / A
    Cp = A / (RHO * c ** 2)
    Rp = 8 * mu / (np.pi * r ** 4)
    Z = Rp + 1j * w * Lp
    Y = 1j * w * Cp / (1 + 1j * w * tau_w)
    g = np.sqrt(Z * Y)
    Zc = np.sqrt(Z / Y)
    ch, sh = np.cosh(g * L), np.sinh(g * L)
    return ch, Zc * sh, sh / Zc, ch


def poiseuille(L, r, mu):
    return 8 * mu * L / (np.pi * r ** 4)


def arm_transfer(p, w):
    """H(w) = P_radial / P_aórtica; w[0] debe ser 0."""
    H = np.empty(len(w), complex)
    Rb = poiseuille(p["L_b"], p["r_b"], p["mu"])
    Rr = poiseuille(p["L_r"], p["r_r"], p["mu"])
    Rbr = p["kappa"] * p["R_p"]
    zin_r = Rr + p["R_p"]
    znode = 1 / (1 / zin_r + 1 / Rbr)
    H[0] = znode / (Rb + znode) * p["R_p"] / (Rr + p["R_p"])
    ww = w[1:]
    jw = 1j * ww
    Cp = p["tau_p"] / R_P_REF  # distensibilidad del lecho, independiente del tono
    Zt = p["R_p"] / (1 + jw * p["R_p"] * Cp)
    Zbr = Rbr / (1 + jw * Rbr * Cp)
    a, b, c, d = _line(ww, p["L_r"], p["r_r"], p["c_r"], p["tau_w"], p["mu"])
    Hr = 1 / (a + b / Zt)
    zin = (a * Zt + b) / (c * Zt + d)
    zn = 1 / (1 / zin + 1 / Zbr)
    a, b, c, d = _line(ww, p["L_b"], p["r_b"], p["c_b"], p["tau_w"], p["mu"])
    Hb = 1 / (a + b / zn)
    H[1:] = Hb * Hr
    return H


def catheter(p, w):
    wn = 2 * np.pi * p["fn"]
    return wn ** 2 / (wn ** 2 - w ** 2 + 2j * p["zeta"] * wn * w)


def synth(C, hr, t):
    """Onda real a partir de coeficientes C_n (C_0 = media)."""
    _, w = _harmonics(hr)
    return C[0].real + 2 * np.real(np.exp(1j * np.outer(t, w[1:])) @ C[1:])


def radial(theta, hr=HR, fs=100.0, with_catheter=True):
    """Muestras de la onda radial observada (mmHg) en un latido."""
    p = as_dict(theta)
    _, w = _harmonics(hr)
    C = aortic_harmonics(p, hr) * arm_transfer(p, w)
    if with_catheter:
        C = C * catheter(p, w)
    t = np.arange(int(round(fs * 60.0 / hr))) / fs
    return synth(C, hr, t)


def aortic(theta, hr=HR, fs=100.0):
    p = as_dict(theta)
    t = np.arange(int(round(fs * 60.0 / hr))) / fs
    return synth(aortic_harmonics(p, hr), hr, t)


def dmap(theta):
    """Diana: PAM aórtica - PAM radial (mmHg)."""
    p = as_dict(theta)
    _, w = _harmonics(HR)
    return p["map_c"] * (1 - arm_transfer(p, w[:1]).real[0])
