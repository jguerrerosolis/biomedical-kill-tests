"""
phase2_failures.py - Which withdrawals (B1) are confused with A' in the main run.
Repeats each patient's draws with the same seed to recover the parameters
(y_of consumes no random numbers). Writes outputs/failures_B1.txt.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import phase2_identifiability as F

res = np.load("outputs/confusion_main.npy", allow_pickle=True)
rows = []
for r in res:
    rng = np.random.default_rng(r["seed"])
    p = F.patient(rng, r["p"]["tissue"])
    assert np.isclose(p["fluid"], r["p"]["fluid"])
    Ap = [F.a_prime(p, rng) for _ in range(len(r["A"]))]
    B1 = [F.b1(p, rng) for _ in range(len(r["B1"]))]
    dA = F.tr(r["A"]) - F.tr(r["base"])
    for k, s in enumerate(B1):
        dB = F.tr(r["B1"][k]) - F.tr(r["base"])
        dist = np.linalg.norm(dA - dB, axis=1) / (np.sqrt(2) * F.NOISE)
        j = int(np.argmin(dist))
        gap = s["depot"][0] - s["depot"][2]
        rows.append((dist[j], p["tissue"], p["geo"], p["dr"], p["dz"], gap, s["sheath"][0], s["sheath"][1],
                     Ap[j]["sheath"][0], Ap[j]["sheath"][1], Ap[j]["depot"][1] / p["dr"],
                     np.round(r["base"], 3), np.round(r["B1"][k], 3), np.round(r["A"][j], 3)))
rows.sort(key=lambda x: x[0])
bad = [x for x in rows if x[0] <= 3]
out = [f"B1 confused (d <= 3): {len(bad)} of {len(rows)}",
       "d | tissue | geometry | depot semi-axis r, z | gap | sheath B1 (t, s) | sheath A' (t, s) | A' scale | rho base | rho B1 | rho A'"]
for x in bad:
    out.append(f"{x[0]:.2f} | {x[1]} | {x[2]} | {x[3]:.1f}, {x[4]:.0f} | {x[5]:.1f} | {x[6]*1000:.0f} µm, {x[7]:.2f} | "
               f"{x[8]*1000:.0f} µm, {x[9]:.2f} | {x[10]:.2f} | {x[11]} | {x[12]} | {x[13]}")
gaps_bad = np.array([x[5] for x in bad]); gaps_all = np.array([x[5] for x in rows])
drs_bad = np.array([x[3] for x in bad])
out.append(f"Gap in the confused cases: median {np.median(gaps_bad):.1f} mm (all: {np.median(gaps_all):.1f}); "
           f"radial semi-axis of the depot: median {np.median(drs_bad):.1f} mm")
s = "\n".join(out); print(s)
open("outputs/failures_B1.txt", "w", encoding="utf-8").write(s + "\n")
