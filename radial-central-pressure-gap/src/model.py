"""Minimal model of the invasive radial wave from aortic pressure.

Chain (all linear, in the frequency domain, per heartbeat harmonic):

    parametric aortic pressure
      -> brachial segment (subclavian + axillary + brachial), lossy transmission line
      -> elbow node: parallel branch (ulnar + forearm muscles), RC load
      -> radial segment, lossy transmission line
      -> hand bed, RC load
      -> second-order catheter-transducer (DC gain 1)
      -> observed radial wave

Line losses: blood viscosity (Poiseuille resistance per unit length) and wall
viscosity (complex compliance C'/(1 + j w tau_w)).

Target: dMAP = aortic MAP - radial MAP = MAP_c * (1 - H(0)).
Assumptions an audit should watch: venous pressure neglected (the loads go to
0 mmHg); the aorta is an ideal pressure source (the arm does not load it); the catheter
does not change the mean; laminar Poiseuille flow also at the high harmonics.

Internal units SI; input and output pressures in mmHg.
"""

import numpy as np

MMHG = 133.322  # Pa
RHO = 1050.0  # kg/m3, blood density

# Parameters: name -> (nominal, minimum, maximum). All positive; handled in log.
# Indicative sources (check in audit A):
#  - arm geometry: arterial tree of Stergiopulos 1992 and Avolio 1980
#    (brachial r ~ 2 mm, radial r ~ 1.4 mm and 23-24 cm);
#  - arm PWV 6-14 m/s (reference values of carotid-radial PWV);
#  - resting radial flow ~ 15-40 mL/min and brachial ~ 50-150 mL/min (Doppler);
#  - viscosity 2.5-4.5 mPa s depending on haematocrit (haemodilution after CPB lowers it);
#  - catheter-transducer: fn 10-40 Hz, zeta 0.1-1.0 (Gardner 1981; Romagnoli 2014);
#  - aorta: 3-element Windkessel with tau 0.6-2 s and Zc/R 0.03-0.12;
#    lower-body reflection 0.1-0.5 with a delay of 50-140 ms.
PARAMS = {
    # aorta (shape of the central wave)
    "map_c": (75.0, 55.0, 100.0),   # mmHg
    "pp_c": (45.0, 25.0, 75.0),     # mmHg, aortic pulse pressure
    "et_frac": (0.35, 0.26, 0.45),  # fraction of the cycle in ejection
    "tau_wk": (1.2, 0.6, 2.0),      # s, R*C of the Windkessel
    "zc_ratio": (0.06, 0.03, 0.12), # aortic Zc/R
    "gam_lb": (0.30, 0.10, 0.50),   # lower-body reflection coefficient
    "tau_lb": (0.08, 0.05, 0.14),   # s, delay of that reflection
    # arm
    "L_b": (0.45, 0.38, 0.52),      # m
    "r_b": (2.0e-3, 1.6e-3, 2.5e-3),
    "c_b": (8.0, 6.0, 12.0),        # m/s
    "L_r": (0.24, 0.20, 0.28),
    "r_r": (1.3e-3, 0.8e-3, 1.7e-3),  # radial vasoconstriction lowers it
    "c_r": (9.0, 6.0, 14.0),
    "tau_w": (3e-3, 1e-3, 8e-3),    # s, wall viscosity
    "mu": (3.5e-3, 2.5e-3, 4.5e-3), # Pa s
    "R_p": (2.5e10, 0.5e10, 8e10),  # Pa s/m3, hand bed (radial)
    "kappa": (0.5, 0.25, 1.5),      # R_branch / R_p (ulnar + forearm)
    "tau_p": (0.05, 0.01, 0.20),    # s, nominal C_p * R_p: sets the compliance
                                    # of the peripheral beds even if R_p changes
    # catheter-transducer
    "fn": (20.0, 10.0, 40.0),       # Hz
    "zeta": (0.35, 0.10, 1.00),
}
NAMES = list(PARAMS)
NOMINAL = np.array([PARAMS[k][0] for k in NAMES])
LO = np.array([PARAMS[k][1] for k in NAMES])
HI = np.array([PARAMS[k][2] for k in NAMES])
IDX = {k: i for i, k in enumerate(NAMES)}

R_P_REF = 2.5e10  # Pa s/m3, nominal R_p; tau_p is defined with it
HR = 80.0  # bpm; it is observed in the wave, so it is taken as known
F_MAX = 49.0  # Hz, last harmonic used


def as_dict(theta):
    return dict(zip(NAMES, theta))


def _harmonics(hr):
    f0 = hr / 60.0
    n = np.arange(0, int(F_MAX // f0) + 1)
    return n, 2 * np.pi * f0 * n


def aortic_harmonics(p, hr=HR, nfine=2048):
    """Complex coefficients P_n (mmHg) of the aortic pressure, n = 0..N."""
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
    # scale: pulse pressure on a fine grid
    full = np.zeros(nfine // 2 + 1, complex)
    full[: len(n)] = P
    wave = np.fft.irfft(full * nfine, nfine)
    P = P * p["pp_c"] / np.ptp(wave)
    P[0] = p["map_c"]
    return P


def _line(w, L, r, c, tau_w, mu):
    """ABCD matrix of a lossy segment (w > 0)."""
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
    """H(w) = P_radial / P_aortic; w[0] must be 0."""
    H = np.empty(len(w), complex)
    Rb = poiseuille(p["L_b"], p["r_b"], p["mu"])
    Rr = poiseuille(p["L_r"], p["r_r"], p["mu"])
    Rbr = p["kappa"] * p["R_p"]
    zin_r = Rr + p["R_p"]
    znode = 1 / (1 / zin_r + 1 / Rbr)
    H[0] = znode / (Rb + znode) * p["R_p"] / (Rr + p["R_p"])
    ww = w[1:]
    jw = 1j * ww
    Cp = p["tau_p"] / R_P_REF  # bed compliance, independent of tone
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
    """Real wave from coefficients C_n (C_0 = mean)."""
    _, w = _harmonics(hr)
    return C[0].real + 2 * np.real(np.exp(1j * np.outer(t, w[1:])) @ C[1:])


def radial(theta, hr=HR, fs=100.0, with_catheter=True):
    """Samples of the observed radial wave (mmHg) over one beat."""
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
    """Target: aortic MAP - radial MAP (mmHg)."""
    p = as_dict(theta)
    _, w = _harmonics(HR)
    return p["map_c"] * (1 - arm_transfer(p, w[:1]).real[0])
