"""
phase2_identifiability.py - Global confusion test for gate 2 (criteria in PLAN.md,
written on 2026-12-06 before computing). Writes outputs/confusion_*.npz and
outputs/confusion_summary.txt.

Classes:
  A   tip inside the depot (baseline and later state A' with drift).
  B1  tip withdrawn out of the depot (gap g between the tip and the proximal edge).
  B2  no depot; diffuse tissue infiltration around the tip.
  B3  track leak: fluid sheet along the catheter, small or no depot.

For each patient a baseline state is drawn (tissue, fluid, depot; no sheath) and
then M A' states and K states of each B class, all with the sheath already grown.

Observables: signed apparent resistivity rho_a = Z / Z_hom (ohm·m) of the three
tetrapolar configurations; it is transformed with y = asinh(rho_a / (2 rho0)), which equals
log(rho_a) when |rho_a| >> rho0 and accepts negative values (fixed on 2026-12-06: the
first run used log(sigma_a) and gave NaN when the dipole-dipole configuration changes
sign). Reference noise: 1 % of rho_a (0.01 in y), with an absolute floor of
0.01 * rho0 near zero; rho0 = 0.2 ohm·m (sensitivity with 0.05 and 0.5). In relative mode
the difference of two measurements carries sqrt(2) * 0.01.

Metric: for each B state, minimum Euclidean distance to any A' state of the same
patient, divided by the noise (relative mode), and to any A state of any
patient (absolute mode). The sampled minimum overestimates the true one; cases with
distance < 6 are refined with a local search over the A' drift parameters
(phase2_refinement.py).

Gate 2: continue if in relative mode every B class separates (d > 3) in >= 95 % of
cases with sheath <= 200 µm.
"""
import sys, os, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import model as M

# Ranges (sources in the original project's phase 2 parameter notes)
P = dict(
    fluid=(1.5, 2.1),             # saline/anaesthetic at 37 °C (1.7-2.1) mixed with interstitial fluid
    fat=(0.02, 0.20),             # fat, isotropic
    musc_r=(0.05, 0.30),          # muscle, transverse (IT'IS)
    musc_z=(0.30, 0.75),          # muscle, longitudinal (fibres parallel to the catheter)
    # sheet-shaped depot: the catheter crosses it (disk) or runs along it (spindle)
    disk_r=(10.0, 40.0), disk_z=(1.5, 5.0),
    spin_r=(1.0, 6.0), spin_z=(25.0, 75.0),
    sheath_t=(0.0, 0.2),          # 23-157 µm in rabbit vein; up to 200 µm
    sheath_s=(0.05, 1.5),         # no measurements at 2-7 days; wide sweep
    drift_scale=(0.6, 1.4),       # change in depot size between baseline and later
    drift_fluid=(0.9, 1.1),
    drift_shift=(-1.0, 1.0),      # small movement without leaving the depot (mm)
    gap=(1.0, 15.0),              # B1: gap between the tip and the depot edge (mm)
    inf_phi=(0.05, 0.30),         # B2: infiltrated fluid fraction
    inf_r=(3.0, 15.0), inf_z=(5.0, 20.0),
    leak_t=(0.05, 0.5),           # B3: leak sheet thickness (mm)
    leak_dep=(0.0, 0.5),          # B3: residual depot scale
)
ARCHIE_M = 1.5
NOISE = 0.01


def U(rng, k):
    a, b = P[k]
    return rng.uniform(a, b)


def patient(rng, tissue):
    if tissue == "fat":
        s = U(rng, "fat"); tr, tz = s, s
    else:
        tr, tz = U(rng, "musc_r"), U(rng, "musc_z")
    geo = "disk" if rng.random() < 0.5 else "spin"
    dr, dz = U(rng, geo + "_r"), U(rng, geo + "_z")
    zc = rng.uniform(-(dz - margin(dz)), dz - margin(dz))   # the tip (z = 0) stays inside
    return dict(tissue=tissue, geo=geo, tr=tr, tz=tz, fluid=U(rng, "fluid"), dr=dr, dz=dz, zc=zc)


def margin(dz):
    return min(1.0, 0.3 * dz)


def scen(p, depot=None, sheath=(0.0, 1.0), fluid=None, **kw):
    s = dict(tissue_r=p["tr"], tissue_z=p["tz"], fluid=fluid or p["fluid"], depot=depot, sheath=sheath)
    s.update(kw)
    return s


def baseline(p):
    return scen(p, depot=(p["zc"], p["dr"], p["dz"]))


def sheath_draw(rng):
    return (U(rng, "sheath_t"), U(rng, "sheath_s"))


def a_prime(p, rng):
    k = U(rng, "drift_scale")
    dz = p["dz"] * k
    zc = p["zc"] + U(rng, "drift_shift")
    zc = np.clip(zc, -(dz - margin(dz)), dz - margin(dz))
    return scen(p, depot=(zc, p["dr"] * k, dz), sheath=sheath_draw(rng),
                fluid=p["fluid"] * U(rng, "drift_fluid"))


def b1(p, rng, channel=False):
    k = U(rng, "drift_scale")
    dz, dr = p["dz"] * k, p["dr"] * k
    g = U(rng, "gap")
    extra = dict(channel=(0.0, g)) if channel else {}
    return scen(p, depot=(g + dz, dr, dz), sheath=sheath_draw(rng),
                fluid=p["fluid"] * U(rng, "drift_fluid"), **extra)


def b2(p, rng):
    phi = U(rng, "inf_phi")
    st = np.sqrt(p["tr"] * p["tz"])
    sig = st + (p["fluid"] - st) * phi ** ARCHIE_M
    return scen(p, depot=None, sheath=sheath_draw(rng),
                infil=(rng.uniform(-3, 3), U(rng, "inf_r"), U(rng, "inf_z"), sig))


def b3(p, rng):
    k = U(rng, "leak_dep")
    dep = (p["zc"], p["dr"] * k, p["dz"] * k) if k * min(p["dr"], p["dz"]) > 0.3 else None
    return scen(p, depot=dep, sheath=sheath_draw(rng), leak=(U(rng, "leak_t"), -40.0, 0.0))


_G = None
LAYOUT = None   # None = rings of the invention (ELEC_Z); list = alternative layout


def _grid():
    global _G
    if _G is None:
        _G = M.Grid(1.0, LAYOUT)
    return _G


def y_of(s):
    """Signed apparent resistivity (ohm·m); stored raw."""
    return 1.0 / M.apparent(_grid(), s)


RHO0 = 0.2


def tr(rho, rho0=None):
    return np.arcsinh(rho / (2 * (rho0 or RHO0)))


def run_patient(args):
    global LAYOUT
    seed, tissue, n_a, n_b, layout = args
    LAYOUT = layout
    rng = np.random.default_rng(seed)
    p = patient(rng, tissue)
    out = dict(p=p, base=y_of(baseline(p)))
    out["A"] = np.array([y_of(a_prime(p, rng)) for _ in range(n_a)])
    out["B1"] = np.array([y_of(b1(p, rng)) for _ in range(n_b)])
    out["B1c"] = np.array([y_of(b1(p, rng, channel=True)) for _ in range(max(1, n_b // 3))])
    out["B2"] = np.array([y_of(b2(p, rng)) for _ in range(n_b)])
    out["B3"] = np.array([y_of(b3(p, rng)) for _ in range(n_b)])
    out["seed"] = seed
    return out


def summarize(res, noise=NOISE, rho0=None):
    lines = []
    T = lambda x: tr(x, rho0)
    allA = np.vstack([np.vstack([T(r["base"])[None], T(r["A"])]) for r in res])
    assert np.all(np.isfinite(allA))
    for cls in ["B1", "B1c", "B2", "B3"]:
        rel, ab = [], []
        for r in res:
            dA = T(r["A"]) - T(r["base"])
            for yb in T(r[cls]):
                dB = yb - T(r["base"])
                rel.append(np.min(np.linalg.norm(dA - dB, axis=1)) / (np.sqrt(2) * noise))
                ab.append(np.min(np.linalg.norm(allA - yb, axis=1)) / noise)
        rel, ab = np.array(rel), np.array(ab)
        lines.append(f"{cls:4s} n={len(rel):4d} | relative: d>3 in {np.mean(rel>3)*100:5.1f} %, "
                     f"P5 = {np.percentile(rel,5):6.1f}, min = {rel.min():6.2f} | "
                     f"absolute: d>3 in {np.mean(ab>3)*100:5.1f} %, P5 = {np.percentile(ab,5):6.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    n_pat = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    n_a = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    n_b = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    tag = sys.argv[4] if len(sys.argv) > 4 else "main"
    layout = [float(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
    os.makedirs("outputs", exist_ok=True)
    jobs = [(1000 + i, "fat" if i % 2 == 0 else "muscle", n_a, n_b, layout) for i in range(n_pat)]
    t = time.time()
    with Pool(6) as pool:
        res = pool.map(run_patient, jobs)
    np.save(f"outputs/confusion_{tag}.npy", np.array(res, dtype=object), allow_pickle=True)
    txt = [f"Global confusion ({tag}): {n_pat} patients, {n_a} A' states and {n_b} per B class; "
           f"{time.time()-t:.0f} s", "Noise 1 %:", summarize(res)]
    for nz in [0.005, 0.02, 0.05]:
        txt += [f"Noise {nz*100:g} %:", summarize(res, nz)]
    for r0 in [0.05, 0.5]:
        txt += [f"Noise 1 %, rho0 = {r0}:", summarize(res, NOISE, r0)]
    for key, vals in [("tissue", ["fat", "muscle"]), ("geo", ["disk", "spin"])]:
        for v in vals:
            sub = [r for r in res if r["p"][key] == v]
            txt += [f"Only {v} ({len(sub)} patients), noise 1 %:", summarize(sub)]
    s = "\n".join(txt); print(s)
    open(f"outputs/confusion_{tag}_summary.txt", "w", encoding="utf-8").write(s + "\n")
