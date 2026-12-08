"""Fase 2: identificabilidad de dPAM (PAM aórtica - PAM radial) solo con la onda radial.

Criterios (copiados del PLAN, escritos el 2026-12-05 antes de calcular):
- Ruido de referencia: 1 mmHg por muestra en una rejilla de 100 Hz, un latido.
  Variante optimista: media de 10 latidos (sigma / sqrt(10)).
- Seguir si, con la onda radial sola y los estorbos en su rango, en todos los puntos de
  trabajo con dPAM entre 2 y 20 mmHg:
  (1) la cota de Cramér-Rao bayesiana da sd(dPAM) <= 2,5 mmHg, y
  (2) ninguna combinación de estorbos en rango reproduce la onda radial de un caso con
      dPAM distinto en >= 10 mmHg con un residuo RMS < 1 mmHg.
- Reorientar si falla pero lo cumple una vía (lavado con fn y zeta conocidos, PAM
  braquial del manguito, oclusión distal de la mano), o si solo se separa el umbral.
- Abandonar si ni la onda sola ni ninguna vía separa diferencias de 10 mmHg.

Salidas en outputs/. Semilla fija.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize

sys.path.insert(0, os.path.dirname(__file__))
import modelo as m  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20261205)

SIGMA = 1.0  # mmHg por muestra a 100 Hz
FS = 100.0
LOG_LO, LOG_HI, LOG_NOM = np.log(m.LO), np.log(m.HI), np.log(m.NOMINAL)
PRIOR_SD = (LOG_HI - LOG_LO) / 4.0
CUFF_SD = 6.0  # mmHg, error de la PAM oscilométrica frente a la invasiva


# ---------------------------------------------------------------- observables
def radial_occluded(theta, fs=FS):
    """Onda radial con la mano ocluida por debajo del catéter (flujo radial nulo)."""
    p = m.as_dict(theta)
    _, w = m._harmonics(m.HR)
    H = np.empty(len(w), complex)
    Rb = m.poiseuille(p["L_b"], p["r_b"], p["mu"])
    Rbr = p["kappa"] * p["R_p"]
    H[0] = Rbr / (Rb + Rbr)
    ww = w[1:]
    Cp = p["tau_p"] / m.R_P_REF
    Zbr = Rbr / (1 + 1j * ww * Rbr * Cp)
    a, b, c, d = m._line(ww, p["L_r"], p["r_r"], p["c_r"], p["tau_w"], p["mu"])
    Hr = 1 / a
    zin = a / c
    zn = 1 / (1 / zin + 1 / Zbr)
    a, b, c, d = m._line(ww, p["L_b"], p["r_b"], p["c_b"], p["tau_w"], p["mu"])
    H[1:] = Hr / (a + b / zn)
    C = m.aortic_harmonics(p) * H * m.catheter(p, w)
    t = np.arange(int(round(fs * 60.0 / m.HR))) / fs
    return m.synth(C, m.HR, t)


def brachial_map(theta):
    p = m.as_dict(theta)
    Rb = m.poiseuille(p["L_b"], p["r_b"], p["mu"])
    Rr = m.poiseuille(p["L_r"], p["r_r"], p["mu"])
    zn = 1 / (1 / (Rr + p["R_p"]) + 1 / (p["kappa"] * p["R_p"]))
    return p["map_c"] * zn / (Rb + zn)


def observe(theta, route):
    """Vector de observables ya dividido por su ruido."""
    parts = [m.radial(theta, fs=FS) / SIGMA]
    if route == "oclusion":
        parts.append(radial_occluded(theta) / SIGMA)
    if route == "manguito":
        parts.append(np.array([brachial_map(theta) / CUFF_SD]))
    return np.concatenate(parts)


# ---------------------------------------------------------------- Fisher
def free_mask(route):
    mask = np.ones(len(m.NAMES), bool)
    if route == "lavado":
        mask[m.IDX["fn"]] = mask[m.IDX["zeta"]] = False
    return mask


def bcrb_sd(theta, route="onda", nbeats=1, h=1e-4):
    x = np.log(theta)
    mask = free_mask(route)
    cols, g = [], []
    for i in np.where(mask)[0]:
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        tp, tm = np.exp(xp), np.exp(xm)
        cols.append((observe(tp, route) - observe(tm, route)) / (2 * h))
        g.append((m.dmap(tp) - m.dmap(tm)) / (2 * h))
    S = np.array(cols).T
    g = np.array(g)
    J = nbeats * S.T @ S + np.diag(1 / PRIOR_SD[mask] ** 2)
    Jp = np.diag(1 / PRIOR_SD[mask] ** 2)
    sd = float(np.sqrt(g @ np.linalg.solve(J, g)))
    sd_prior = float(np.sqrt(g @ np.linalg.solve(Jp, g)))
    return sd, sd_prior


# ---------------------------------------------------------------- confusión
def confuse(theta0, target, route="onda", restarts=8):
    """Mínimo residuo RMS (mmHg por muestra) con dPAM = target y estorbos en rango."""
    y0 = observe(theta0, route)
    mask = free_mask(route)
    x0 = np.log(theta0)

    def full(z):
        x = x0.copy()
        x[mask] = z
        return np.exp(x)

    def f(z):
        r = observe(full(z), route) - y0
        return float(np.mean(r ** 2))

    cons = {"type": "eq", "fun": lambda z: (m.dmap(full(z)) - target) / 10.0}
    bounds = list(zip(LOG_LO[mask], LOG_HI[mask]))
    starts = [x0[mask], LOG_NOM[mask]]
    starts += [RNG.uniform(LOG_LO[mask], LOG_HI[mask]) for _ in range(restarts - 2)]
    best = None
    for z in starts:
        res = minimize(f, z, method="SLSQP", bounds=bounds, constraints=[cons],
                       options={"maxiter": 400, "ftol": 1e-10})
        if abs(m.dmap(full(res.x)) - target) > 0.2:
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        return None, None
    th = full(best.x)
    rms = float(np.sqrt(best.fun) * SIGMA)  # sobre todas las ondas observadas
    return rms, th


# ---------------------------------------------------------------- puntos de trabajo
def operating_points():
    pts = []
    for fam, rr in [("A_radial_1.3mm", 1.3e-3), ("B_radial_1.0mm", 1.0e-3)]:
        for d in [2, 5, 10, 15, 20]:
            th = m.NOMINAL.copy()
            th[m.IDX["r_r"]] = rr

            def g(lr):
                t = th.copy()
                t[m.IDX["R_p"]] = np.exp(lr)
                return m.dmap(t) - d

            lo, hi = LOG_LO[m.IDX["R_p"]], LOG_HI[m.IDX["R_p"]]
            if g(lo) * g(hi) > 0:
                continue
            th[m.IDX["R_p"]] = np.exp(brentq(g, lo, hi))
            pts.append((fam, d, th))
    return pts


def main():
    pts = operating_points()
    out = {"sigma_mmHg": SIGMA, "fs_Hz": FS, "puntos": []}
    for fam, d, th in pts:
        row = {"familia": fam, "dPAM": round(m.dmap(th), 2),
               "R_p": th[m.IDX["R_p"]], "r_r_mm": th[m.IDX["r_r"]] * 1e3}
        for route in ["onda", "lavado", "manguito", "oclusion"]:
            sd1, sdp = bcrb_sd(th, route, 1)
            sd10, _ = bcrb_sd(th, route, 10)
            row[f"bcrb_{route}_1lat"] = round(sd1, 2)
            row[f"bcrb_{route}_10lat"] = round(sd10, 2)
            row["sd_solo_prior"] = round(sdp, 2)
        for route in ["onda", "lavado", "oclusion"]:
            res = {}
            for sgn in (+1, -1):
                tgt = d + sgn * 10
                if tgt < 0.5:
                    continue
                rms, thc = confuse(th, tgt, route)
                res[f"{tgt:+.0f}"] = None if rms is None else round(rms, 3)
                if rms is not None:
                    np.save(os.path.join(OUT, f"confuso_{route}_{fam}_{d}_{tgt}.npy"), thc)
            row[f"confusion_{route}"] = res
        out["puntos"].append(row)
        print(json.dumps(row), flush=True)
    with open(os.path.join(OUT, "identificabilidad.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
