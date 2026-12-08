"""
fase2_identificabilidad.py - Prueba de confusión global de la puerta 2 (criterios en PLAN.md,
escritos el 2026-12-06 antes de calcular). Genera outputs/confusion_*.npz y
outputs/confusion_resumen.txt.

Clases:
  A   punta dentro del depósito (línea base y estado posterior A' con deriva).
  B1  punta retirada fuera del depósito (hueco g entre la punta y el borde proximal).
  B2  sin depósito; infiltración difusa del tejido alrededor de la punta.
  B3  fuga por el trayecto: lámina de líquido a lo largo del catéter, depósito pequeño o nulo.

Por paciente se sortea un estado de línea base (tejido, líquido, depósito; sin vaina) y
después M estados A' y K estados de cada clase B, todos con la vaina ya crecida.

Observables: resistividad aparente con signo rho_a = Z / Z_hom (ohm·m) de las tres
configuraciones tetrapolares; se transforma con y = asinh(rho_a / (2 rho0)), que equivale a
log(rho_a) cuando |rho_a| >> rho0 y admite valores negativos (corregido el 2026-12-06: la
primera corrida usaba log(sigma_a) y daba NaN cuando la configuración dipolo-dipolo cambia
de signo). Ruido de referencia: 1 % de rho_a (0,01 en y), con un suelo absoluto de
0,01 * rho0 cerca de cero; rho0 = 0,2 ohm·m (sensibilidad con 0,05 y 0,5). En modo relativo
la diferencia de dos medidas lleva sqrt(2) * 0,01.

Métrica: para cada estado B, distancia euclídea mínima a cualquier estado A' del mismo
paciente, dividida por el ruido (modo relativo), y a cualquier estado A de cualquier
paciente (modo absoluto). La mínima por muestreo sobreestima la verdadera; los casos con
distancia < 6 se refinan con una búsqueda local sobre los parámetros de deriva de A'
(fase2_refinado.py).

Puerta 2: seguir si en modo relativo cada clase B se separa (d > 3) en >= 95 % de los
casos con vaina <= 200 µm.
"""
import sys, os, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import modelo as M

# Rangos (fuentes en results/fase2_parametros.md)
P = dict(
    fluid=(1.5, 2.1),             # salino/anestésico a 37 °C (1,7-2,1) mezclado con intersticial
    fat=(0.02, 0.20),             # grasa, isótropa
    musc_r=(0.05, 0.30),          # músculo transversal (IT'IS)
    musc_z=(0.30, 0.75),          # músculo longitudinal (fibras paralelas al catéter)
    # depósito en lámina: el catéter la atraviesa (disco) o corre a lo largo (huso)
    disk_r=(10.0, 40.0), disk_z=(1.5, 5.0),
    spin_r=(1.0, 6.0), spin_z=(25.0, 75.0),
    sheath_t=(0.0, 0.2),          # 23-157 µm en vena de conejo; hasta 200 µm
    sheath_s=(0.05, 1.5),         # sin medidas a 2-7 días; barrido amplio
    drift_scale=(0.6, 1.4),       # cambio de tamaño del depósito entre línea base y después
    drift_fluid=(0.9, 1.1),
    drift_shift=(-1.0, 1.0),      # pequeño movimiento sin salir del depósito (mm)
    gap=(1.0, 15.0),              # B1: hueco entre la punta y el borde del depósito (mm)
    inf_phi=(0.05, 0.30),         # B2: fracción de líquido infiltrado
    inf_r=(3.0, 15.0), inf_z=(5.0, 20.0),
    leak_t=(0.05, 0.5),           # B3: grosor de la lámina de fuga (mm)
    leak_dep=(0.0, 0.5),          # B3: escala del depósito residual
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
    zc = rng.uniform(-(dz - margin(dz)), dz - margin(dz))   # la punta (z = 0) queda dentro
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
LAYOUT = None   # None = anillos de la invención (ELEC_Z); lista = disposición alternativa


def _grid():
    global _G
    if _G is None:
        _G = M.Grid(1.0, LAYOUT)
    return _G


def y_of(s):
    """Resistividad aparente con signo (ohm·m); se guarda en bruto."""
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
        lines.append(f"{cls:4s} n={len(rel):4d} | relativo: d>3 en {np.mean(rel>3)*100:5.1f} %, "
                     f"P5 = {np.percentile(rel,5):6.1f}, mín = {rel.min():6.2f} | "
                     f"absoluto: d>3 en {np.mean(ab>3)*100:5.1f} %, P5 = {np.percentile(ab,5):6.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    n_pat = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    n_a = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    n_b = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    tag = sys.argv[4] if len(sys.argv) > 4 else "principal"
    layout = [float(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
    os.makedirs("outputs", exist_ok=True)
    jobs = [(1000 + i, "fat" if i % 2 == 0 else "muscle", n_a, n_b, layout) for i in range(n_pat)]
    t = time.time()
    with Pool(6) as pool:
        res = pool.map(run_patient, jobs)
    np.save(f"outputs/confusion_{tag}.npy", np.array(res, dtype=object), allow_pickle=True)
    txt = [f"Confusión global ({tag}): {n_pat} pacientes, {n_a} estados A' y {n_b} por clase B; "
           f"{time.time()-t:.0f} s", "Ruido 1 %:", summarize(res)]
    for nz in [0.005, 0.02, 0.05]:
        txt += [f"Ruido {nz*100:g} %:", summarize(res, nz)]
    for r0 in [0.05, 0.5]:
        txt += [f"Ruido 1 %, rho0 = {r0}:", summarize(res, NOISE, r0)]
    for key, vals in [("tissue", ["fat", "muscle"]), ("geo", ["disk", "spin"])]:
        for v in vals:
            sub = [r for r in res if r["p"][key] == v]
            txt += [f"Solo {v} ({len(sub)} pacientes), ruido 1 %:", summarize(sub)]
    s = "\n".join(txt); print(s)
    open(f"outputs/confusion_{tag}_resumen.txt", "w", encoding="utf-8").write(s + "\n")
