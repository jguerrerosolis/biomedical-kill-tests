"""Phase 2: what dMAP error is reached with the parameter population, and comparators.

Complements phase2_identifiability.py (local bound and confusion test). Here:
1. Cases are drawn from the prior parameter distribution (log-normal truncated to the range
   of model.PARAMS, sd = log range / 4) and the radial wave is simulated with noise of
   1 mmHg per sample at 100 Hz.
2. dMAP is learned from the wave with two simple regressors (quadratic ridge on
   principal components and k nearest neighbours). It approximates the posterior mean:
   the best error an algorithm trained on that population could give.
3. Comparators: do nothing (dMAP = 0; this is also what an adaptive tube-load transfer
   function without losses gives, since its DC gain is 1), population constant, and
   generalised transfer function (population mean of H; its DC gain gives a dMAP
   proportional to radial MAP).
4. The same for the routes: flush (fn and zeta known) and distal hand occlusion.

Reading criterion: that of gate 2 of the PLAN (sd <= 2.5 mmHg; separate 10 mmHg).
This script is complementary and does not change that criterion.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import model as m  # noqa: E402
from phase2_identifiability import (LOG_HI, LOG_LO, LOG_NOM, OUT, PRIOR_SD,  # noqa: E402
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
    if route == "occlusion":
        X.append(occ + SIGMA * RNG.standard_normal(occ.shape))
    if route == "flush":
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
            "bias": round(float(np.mean(err)), 2),
            "p95_abs": round(float(np.percentile(np.abs(err), 95)), 2),
            "rmse_dMAP>=10": round(float(np.sqrt(np.mean(err[big] ** 2))), 2) if big.any() else None}


def detection(pred, d):
    pos, neg = d >= 10, d <= 5
    thr = 7.5
    return {"n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
            "sens_thr_7.5": round(float(np.mean(pred[pos] >= thr)), 3),
            "spec_thr_7.5": round(float(np.mean(pred[neg] < thr)), 3)}


def main():
    th_tr, th_te = draw(N_TRAIN), draw(N_TEST)
    rad_tr, occ_tr, d_tr = simulate(th_tr)
    rad_te, occ_te, d_te = simulate(th_te)
    out = {"dMAP_population": {"mean": round(float(d_te.mean()), 2), "sd": round(float(d_te.std()), 2),
                               "p5": round(float(np.percentile(d_te, 5)), 2),
                               "p95": round(float(np.percentile(d_te, 95)), 2),
                               "frac>=10": round(float(np.mean(d_te >= 10)), 3)}}
    # comparators without learning
    out["nothing_or_tube_load"] = summary(0 - d_te, d_te)
    out["constant"] = summary(d_tr.mean() - d_te, d_te)
    _, w = m._harmonics(m.HR)
    g0 = np.mean([m.arm_transfer(m.as_dict(t), w[:1]).real[0] for t in th_tr[:2000]])
    mapr = rad_te.mean(1)
    out["gtf_dc_gain"] = round(float(g0), 4)
    out["gtf"] = summary(mapr * (1 / g0 - 1) - d_te, d_te)
    for route in ["wave", "flush", "occlusion"]:
        Xtr = features(rad_tr, occ_tr, th_tr, route)
        Xte = features(rad_te, occ_te, th_te, route)
        pr, pk = fit_predict(Xtr, d_tr, Xte)
        best = pr if np.mean((pr - d_te) ** 2) < np.mean((pk - d_te) ** 2) else pk
        out[route] = {"ridge": summary(pr - d_te, d_te), "knn": summary(pk - d_te, d_te),
                      "detection_best": detection(best, d_te)}
        print(route, json.dumps(out[route]), flush=True)
    with open(os.path.join(OUT, "comparators.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
