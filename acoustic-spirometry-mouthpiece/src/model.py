"""Screening for project 15. Gate written in ../PLAN.md before running."""
import numpy as np

rho, c, mu = 1.2, 343.0, 1.8e-5
rng = np.random.default_rng(1)


def keefe(A, w):
    a = np.sqrt(A / np.pi)
    s = a * np.sqrt(w * rho / mu)
    k = w / c * (1 + 1.045 / s)
    al = w / c * (1.045 / s + 1.080 / s**2 + 0.750 / s**3)
    gam = al + 1j * k
    Z0 = rho * c / A
    Zc = Z0 * (1 + 0.369 / s - 1j * (0.369 / s + 1.149 / s**2 + 0.303 / s**3))
    return gam, Zc


def seg(ZL, L, A, w):
    gam, Zc = keefe(A, w)
    t = np.tanh(gam * L)
    return Zc * (ZL + Zc * t) / (Zc + ZL * t)


def par(*Z):
    return 1 / sum(1 / z for z in Z)


def slit_leak(A, l, w, width=0.02):
    h = A / width
    b = h / 2
    kap = (1 + 1j) / np.sqrt(2 * mu / (rho * w))
    x = kap * b
    return 1j * w * rho * l / (A * (1 - np.tanh(x) / x))


def zin_valid_chain(p, w, glottis_open, leak_A=0.0):
    """Driving-point impedance in the tube for a parameter set p."""
    At = np.pi * 0.0125**2
    L = 0.10
    xs = p["xs"] * L
    ka = w / c * 0.0125
    Zend = p["Rfh"] + (rho * c / At) * ((ka) ** 2 / 4 + 1j * 0.6133 * ka)
    Zleft = seg(Zend, xs, At, w)
    # load towards the mouth
    if glottis_open:
        Ztr0 = rho * c / p["Atr"]
        Zlung = p["rl"] * Ztr0 + 1 / (1j * w * p["Clung"])
        Z = seg(Zlung, p["Ltr"], p["Atr"], w)
        Z = seg(Z, p["Lg"], p["Ag"], w)
    else:
        Z = 1e12 + 0j
    Z = seg(Z, p["Lph"], p["Aph"], w)
    Z = seg(Z, p["Lor"], p["Aor"], w)
    Zw = p["Rw"] + 1j * w * p["Mw"] + 1 / (1j * w * p["Cw"])
    parts = [Z, Zw]
    if leak_A > 0:
        parts.append(slit_leak(leak_A, p["ll"], w))
    Zmouth = par(*parts)
    Zright = seg(Zmouth, L - xs, At, w)
    return par(Zleft, Zright)


def draw():
    U = rng.uniform
    Cw = U(0.3, 1.5) * 1e-9
    fw = U(60, 200)
    Mw = 1 / ((2 * np.pi * fw) ** 2 * Cw)
    Qw = U(0.7, 2.0)
    return dict(
        xs=0.5, Rfh=U(0, 1.5e5), Lor=U(0.05, 0.08), Aor=U(1.5, 5) * 1e-4,
        Lph=U(0.05, 0.08), Aph=U(2, 4.5) * 1e-4, Lg=U(0.01, 0.02),
        Ag=U(0.5, 2) * 1e-4, Ltr=U(0.09, 0.13), Atr=U(1.8, 3.2) * 1e-4,
        rl=U(0.3, 1.5), Clung=U(3e-3, 6e-3) / (rho * c**2),
        Cw=Cw, Mw=Mw, Rw=np.sqrt(Mw / Cw) / Qw, ll=U(0.005, 0.015),
        gain=10 ** (rng.normal(0, 1.0) / 20),
    )


FGRID = np.arange(400, 1801, 25.0)


def features(p, glottis_open, leak_A):
    w1, w2 = 2 * np.pi * 120, 2 * np.pi * 650
    z1 = zin_valid_chain(p, w1, glottis_open, leak_A)
    z2 = zin_valid_chain(p, w2, glottis_open, leak_A)
    mags = [abs(zin_valid_chain(p, 2 * np.pi * f, glottis_open, leak_A)) for f in FGRID]
    fpk = FGRID[int(np.argmax(mags))]
    g = p["gain"]
    return [np.angle(z1, deg=True), 20 * np.log10(abs(z1) * g),
            np.angle(z2, deg=True), 20 * np.log10(abs(z2) * g), fpk], z1, z2


def lda_cv(X, y, folds=5):
    n = len(y)
    idx = rng.permutation(n)
    score = np.zeros(n)
    for k in range(folds):
        te = idx[k::folds]
        tr = np.setdiff1d(idx, te)
        m1, m0 = X[tr][y[tr] == 1].mean(0), X[tr][y[tr] == 0].mean(0)
        S = np.cov(X[tr][y[tr] == 1].T) + np.cov(X[tr][y[tr] == 0].T) + 1e-6 * np.eye(X.shape[1])
        wv = np.linalg.solve(S, m1 - m0)
        score[te] = X[te] @ wv
    return score


def sens_at_spec(score, y, spec=0.9):
    thr = np.quantile(score[y == 0], spec)
    return float(np.mean(score[y == 1] > thr))


def auc(score, y):
    r = score.argsort().argsort() + 1
    n1, n0 = y.sum(), (1 - y).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


if __name__ == "__main__":
    # --- C1: figures from the statement
    w3 = 2 * np.pi * 300
    print("C1  X_oral(300) = %.2e (stated -1.5e6)" % (-rho * c**2 / (w3 * 50e-6)))
    print("C1  X_leak(300, 10 mm2, 10 mm) = %.2e (stated +2.26e6)" % (w3 * rho * 0.01 / 10e-6))
    print("C1  Z_leak slit 10 mm2 at 300 Hz = %.2e %+.2ej" % (
        slit_leak(10e-6, 0.01, w3).real, slit_leak(10e-6, 0.01, w3).imag))
    # nominal open airway seen from the lip node
    nom = dict(Lor=0.065, Aor=3e-4, Lph=0.065, Aph=3e-4, Lg=0.015, Ag=1e-4, Ltr=0.11,
               Atr=2.5e-4, rl=0.8, Clung=4.5e-3 / (rho * c**2))
    for f in (120, 300, 650):
        w = 2 * np.pi * f
        Ztr0 = rho * c / nom["Atr"]
        Zl = nom["rl"] * Ztr0 + 1 / (1j * w * nom["Clung"])
        Z = seg(Zl, nom["Ltr"], nom["Atr"], w)
        Z = seg(Z, nom["Lg"], nom["Ag"], w)
        Z = seg(Z, nom["Lph"], nom["Aph"], w)
        Z = seg(Z, nom["Lor"], nom["Aor"], w)
        print("C1  nominal open airway at %d Hz: Re=%.2e Im=%+.2e" % (f, Z.real, Z.imag))

    # --- Monte Carlo
    N = 3000
    classes = {"valid": (True, 0.0), "leak2": (True, 2e-6), "leak5": (True, 5e-6),
               "leak10": (True, 10e-6), "leak20": (True, 20e-6),
               "closed": (False, 0.0), "closed+leak10": (False, 10e-6)}
    F, ph120 = {}, {}
    for name, (go, la) in classes.items():
        rows, z1s = [], []
        for _ in range(N):
            p = draw()
            f, z1, z2 = features(p, go, la)
            rows.append(f)
            z1s.append(z1)
        F[name] = np.array(rows)
        ph120[name] = np.array(z1s)
    print("\nMedian of Im(Z_in) at 120 Hz and phase per class")
    for k, v in ph120.items():
        print("  %-15s Im=%+.2e  Re=%.2e  phase=%+.0f°  |Z|dB(median)=%.1f" % (
            k, np.median(v.imag), np.median(v.real), np.median(np.angle(v, deg=True)),
            np.median(20 * np.log10(abs(v)))))
    print("  fraction with Im(Z_in,120)>0: " + ", ".join(
        "%s=%.2f" % (k, np.mean(v.imag > 0)) for k, v in ph120.items()))

    def test(pos, neg, label):
        X = np.vstack([F[k] for k in pos] + [F[k] for k in neg])
        y = np.r_[np.ones(N * len(pos)), np.zeros(N * len(neg))].astype(int)
        mu_, sd = X.mean(0), X.std(0)
        Xn = (X - mu_) / sd
        s = lda_cv(Xn, y)
        a = auc(s, y)
        se = sens_at_spec(s, y, 0.9)
        # best single feature
        best = max(max(auc(Xn[:, j], y), 1 - auc(Xn[:, j], y)) for j in range(X.shape[1]))
        print("  %-42s AUC=%.3f  sens@spec90=%.2f  (best single feature AUC=%.3f)" % (label, a, se, best))
        return a, se

    print("\nSeparation (positive = reject, negative = valid)")
    test(["leak10"], ["valid"], "C2 leak 10 mm2 vs valid")
    test(["leak5"], ["valid"], "   leak 5 mm2 vs valid")
    test(["leak20"], ["valid"], "   leak 20 mm2 vs valid")
    test(["leak2"], ["valid"], "   leak 2 mm2 vs valid")
    test(["closed"], ["valid"], "C3 closed glottis vs valid")
    test(["leak5", "leak10", "leak20", "closed", "closed+leak10"], ["valid"],
         "C4 all rejects vs valid")
    print("\nPhase features only (no gain), leak10 and closed:")
    for pos in (["leak10"], ["closed"]):
        X = np.vstack([F[k][:, [0, 2]] for k in pos] + [F["valid"][:, [0, 2]]])
        y = np.r_[np.ones(N * len(pos)), np.zeros(N)].astype(int)
        Xn = (X - X.mean(0)) / X.std(0)
        s = lda_cv(Xn, y)
        print("  %-10s AUC=%.3f sens@spec90=%.2f" % (pos[0], auc(s, y), sens_at_spec(s, y)))
