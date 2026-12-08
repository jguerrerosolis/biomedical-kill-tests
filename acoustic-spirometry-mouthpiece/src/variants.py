"""Exploratory variants (not planned): source position and flowmeter."""
import numpy as np
import model as m

N = 1000


def run(xs, rfh_range, label):
    rows = {}
    for name, (go, la) in {"valid": (True, 0), "leak10": (True, 10e-6), "leak20": (True, 20e-6),
                           "closed": (False, 0)}.items():
        r = []
        for _ in range(N):
            p = m.draw()
            p["xs"] = xs
            p["Rfh"] = m.rng.uniform(*rfh_range)
            r.append(m.features(p, go, la)[0])
        rows[name] = np.array(r)
    out = []
    for pos in ("leak10", "leak20", "closed"):
        X = np.vstack([rows[pos], rows["valid"]])
        y = np.r_[np.ones(N), np.zeros(N)].astype(int)
        Xn = (X - X.mean(0)) / X.std(0)
        s = m.lda_cv(Xn, y)
        out.append("%s AUC=%.2f sens@spec90=%.2f" % (pos, m.auc(s, y), m.sens_at_spec(s, y)))
    print("%-38s | %s" % (label, " | ".join(out)))


run(0.5, (0, 1.5e5), "source at midpoint, flowmeter 0-1.5e5")
run(0.95, (0, 1.5e5), "source near the mouth, 0-1.5e5")
run(0.95, (1e6, 3e6), "source near the mouth, far end nearly closed")
run(0.05, (1e6, 3e6), "source near the flowmeter, far end nearly closed")
