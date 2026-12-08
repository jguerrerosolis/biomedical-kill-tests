"""
phase2_exploratory.py - Hard cases (EXPLORATORY, does not decide gate 2).
Writes outputs/exploratory.txt.

1. Depot almost reabsorbed with the tip still inside (A'', scale 0.15-0.6): does it
   look like a failure? The distance from each A'' to the nearest B class of the same
   patient is measured (false alarm if d < 3).
2. B4: tip withdrawn out of the depot, which has been reabsorbed, and a small new pocket
   formed around the tip (semi-axes 1-4 mm). Distance to the patient's A' states.
Same patients, ranges and noise as phase2_identifiability.py.
"""
import sys, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import phase2_identifiability as F

NA, NB = 40, 10


def run(args):
    seed, tissue = args
    rng = np.random.default_rng(seed)
    p = F.patient(rng, tissue)
    base = F.y_of(F.baseline(p))
    A = np.array([F.y_of(F.a_prime(p, rng)) for _ in range(NA)])
    B = np.array([F.y_of(f(p, rng)) for f in (F.b1, F.b2, F.b3) for _ in range(NB)])
    thin = []
    for _ in range(NB):
        k = rng.uniform(0.15, 0.6)
        dz = p["dz"] * k
        zc = np.clip(p["zc"], -(dz - F.margin(dz)), dz - F.margin(dz))
        thin.append(F.y_of(F.scen(p, depot=(zc, p["dr"] * k, dz), sheath=F.sheath_draw(rng))))
    b4 = []
    for _ in range(NB):
        b4.append(F.y_of(F.scen(p, depot=(rng.uniform(-1, 1), rng.uniform(1, 4), rng.uniform(1, 4)),
                                sheath=F.sheath_draw(rng))))
    return dict(p=p, base=base, A=A, B=B, thin=np.array(thin), b4=np.array(b4))


if __name__ == "__main__":
    jobs = [(2000 + i, "fat" if i % 2 == 0 else "muscle") for i in range(30)]
    with Pool(6) as pool:
        res = pool.map(run, jobs)
    for r in res:
        for k in ['base', 'A', 'B', 'thin', 'b4']:
            r[k] = F.tr(r[k])
    n = np.sqrt(2) * F.NOISE
    d_thin, d_b4, d_thin_A = [], [], []
    for r in res:
        dA, dB = r["A"] - r["base"], r["B"] - r["base"]
        for y in r["thin"]:
            d = y - r["base"]
            d_thin.append(np.min(np.linalg.norm(dB - d, axis=1)) / n)
            d_thin_A.append(np.min(np.linalg.norm(dA - d, axis=1)) / n)
        for y in r["b4"]:
            d_b4.append(np.min(np.linalg.norm(dA - (y - r["base"]), axis=1)) / n)
    d_thin, d_b4, d_thin_A = map(np.array, (d_thin, d_b4, d_thin_A))
    out = ["EXPLORATORY. 30 patients; noise 1 %, mode relative to the baseline.",
           f"1. Depot almost reabsorbed (tip inside), n = {len(d_thin)}:",
           f"   distance to the nearest B class: median {np.median(d_thin):.1f}, P5 {np.percentile(d_thin,5):.1f}; "
           f"false alarm (d < 3) in {np.mean(d_thin<3)*100:.1f} %",
           f"   distance to the normal A' states: median {np.median(d_thin_A):.1f} (if large, it falls outside what the detector calls normal)",
           f"2. B4, new pocket around the withdrawn tip, n = {len(d_b4)}:",
           f"   distance to A': median {np.median(d_b4):.1f}, P5 {np.percentile(d_b4,5):.1f}; separated (d > 3) in {np.mean(d_b4>3)*100:.1f} %"]
    s = "\n".join(out); print(s)
    open("outputs/exploratory.txt", "w", encoding="utf-8").write(s + "\n")
