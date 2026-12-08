"""Fase 2: qué error de dPAM se alcanza con la población de parámetros, y comparadores.

Complementa a fase2_identificabilidad.py (cota local y prueba de confusión). Aquí:
1. Se sortean casos de la distribución previa de parámetros (log-normal truncada al rango
   de modelo.PARAMS, sd = rango en log / 4) y se simula la onda radial con ruido de
   1 mmHg por muestra a 100 Hz.
2. Se aprende dPAM desde la onda con dos regresores sencillos (ridge cuadrático sobre
   componentes principales y k vecinos). Es una aproximación de la media a posteriori:
   el mejor error que un algoritmo entrenado con esa población podría dar.
3. Comparadores: no hacer nada (dPAM = 0; también es lo que da una función de transferencia
   adaptativa tipo tubo-carga sin pérdidas, cuya ganancia en continua es 1), constante de
   población, y función de transferencia generalizada (media poblacional de H; su ganancia
   en continua da un dPAM proporcional a la PAM radial).
4. Lo mismo para las vías: lavado (fn y zeta conocidos) y oclusión distal de la mano.

Criterio de lectura: el de la puerta 2 del PLAN (sd <= 2,5 mmHg; separar 10 mmHg).
Este script es complementario y no cambia ese criterio.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import modelo as m  # noqa: E402
from fase2_identificabilidad import (LOG_HI, LOG_LO, LOG_NOM, OUT, PRIOR_SD,  # noqa: E402
                                     radial_occluded)

RNG = np.random.default_rng(7)
N_TRAIN, N_TEST = 20000, 4000
SIGMA = 1.0


def draw(n):
    x = LOG_NOM + PRIOR_SD * RNG.standard_normal((n, len(LOG_NOM)))
    x = np.clip(x, LOG_LO, LOG_HI)
    return np.exp(x)


def simulate(thetas):
    rad = np.array([m.radial(t) for t in thetas])
    occ = np.array([radial_occluded(t) for t in thetas])
    d = np.array([m.dmap(t) for t in thetas])
    return rad, occ, d


def features(rad, occ, thetas, route):
    noisy = rad + SIGMA * RNG.standard_normal(rad.shape)
    X = [noisy]
    if route == "oclusion":
        X.append(occ + SIGMA * RNG.standard_normal(occ.shape))
    if route == "lavado":
        X.append(np.log(thetas[:, [m.IDX["fn"], m.IDX["zeta"]]]) * 10)
    return np.hstack(X)


def fit_predict(Xtr, ytr, Xte, npc=15, k=30):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    P, Q = A @ Vt[:npc].T, B @ Vt[:npc].T

    def quad(Z):
        iu = np.triu_indices(Z.shape[1])
        return np.hstack([np.ones((len(Z), 1)), Z, (Z[:, :, None] * Z[:, None, :])[:, iu[0], iu[1]]])

    F, G = quad(P), quad(Q)
    lam = 1e-2 * len(F)
    beta = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ ytr)
    pred_ridge = G @ beta
    s = P.std(0)
    Pn, Qn = P / s, Q / s
    pred_knn = np.empty(len(Qn))
    for i0 in range(0, len(Qn), 50):
        D = ((Qn[i0:i0 + 50, None, :] - Pn[None]) ** 2).sum(-1)
        idx = np.argpartition(D, k, axis=1)[:, :k]
        pred_knn[i0:i0 + 50] = ytr[idx].mean(1)
    return pred_ridge, pred_knn


def summary(err, d):
    big = d >= 10
    return {"rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "sesgo": round(float(np.mean(err)), 2),
            "p95_abs": round(float(np.percentile(np.abs(err), 95)), 2),
            "rmse_dPAM>=10": round(float(np.sqrt(np.mean(err[big] ** 2))), 2) if big.any() else None}


def detection(pred, d):
    pos, neg = d >= 10, d <= 5
    thr = 7.5
    return {"n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
            "sens_umbral_7.5": round(float(np.mean(pred[pos] >= thr)), 3),
            "espec_umbral_7.5": round(float(np.mean(pred[neg] < thr)), 3)}


def main():
    th_tr, th_te = draw(N_TRAIN), draw(N_TEST)
    rad_tr, occ_tr, d_tr = simulate(th_tr)
    rad_te, occ_te, d_te = simulate(th_te)
    out = {"dPAM_poblacion": {"media": round(float(d_te.mean()), 2), "sd": round(float(d_te.std()), 2),
                              "p5": round(float(np.percentile(d_te, 5)), 2),
                              "p95": round(float(np.percentile(d_te, 95)), 2),
                              "frac>=10": round(float(np.mean(d_te >= 10)), 3)}}
    # comparadores sin aprendizaje
    out["nada_o_tubo_carga"] = summary(0 - d_te, d_te)
    out["constante"] = summary(d_tr.mean() - d_te, d_te)
    _, w = m._harmonics(m.HR)
    g0 = np.mean([m.arm_transfer(m.as_dict(t), w[:1]).real[0] for t in th_tr[:2000]])
    mapr = rad_te.mean(1)
    out["ftg_ganancia_continua"] = round(float(g0), 4)
    out["ftg"] = summary(mapr * (1 / g0 - 1) - d_te, d_te)
    for route in ["onda", "lavado", "oclusion"]:
        Xtr = features(rad_tr, occ_tr, th_tr, route)
        Xte = features(rad_te, occ_te, th_te, route)
        pr, pk = fit_predict(Xtr, d_tr, Xte)
        best = pr if np.mean((pr - d_te) ** 2) < np.mean((pk - d_te) ** 2) else pk
        out[route] = {"ridge": summary(pr - d_te, d_te), "knn": summary(pk - d_te, d_te),
                      "deteccion_mejor": detection(best, d_te)}
        print(route, json.dumps(out[route]), flush=True)
    with open(os.path.join(OUT, "comparadores.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
