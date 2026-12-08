"""Variantes exploratorias (no planificadas): posición de la fuente y flujómetro."""
import numpy as np
import modelo as m

N = 1000


def run(xs, rfh_range, label):
    rows = {}
    for name, (go, la) in {"valido": (True, 0), "fuga10": (True, 10e-6), "fuga20": (True, 20e-6),
                           "cerrada": (False, 0)}.items():
        r = []
        for _ in range(N):
            p = m.draw()
            p["xs"] = xs
            p["Rfh"] = m.rng.uniform(*rfh_range)
            r.append(m.features(p, go, la)[0])
        rows[name] = np.array(r)
    out = []
    for pos in ("fuga10", "fuga20", "cerrada"):
        X = np.vstack([rows[pos], rows["valido"]])
        y = np.r_[np.ones(N), np.zeros(N)].astype(int)
        Xn = (X - X.mean(0)) / X.std(0)
        s = m.lda_cv(Xn, y)
        out.append("%s AUC=%.2f sens@esp90=%.2f" % (pos, m.auc(s, y), m.sens_at_spec(s, y)))
    print("%-38s | %s" % (label, " | ".join(out)))


run(0.5, (0, 1.5e5), "fuente en el medio, flujómetro 0-1.5e5")
run(0.95, (0, 1.5e5), "fuente junto a la boca, 0-1.5e5")
run(0.95, (1e6, 3e6), "fuente junto a la boca, extremo casi cerrado")
run(0.05, (1e6, 3e6), "fuente junto al flujómetro, extremo casi cerrado")
