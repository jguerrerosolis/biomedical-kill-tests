"""
fase2_puerta.py - Prueba definitiva de la puerta 2 (criterios en PLAN.md, escritos el 2026-12-06 antes de
calcular; rangos en results/fase2_parametros.md; escenario, comparador y frecuencias fijados en
cuaderno.md antes de esta corrida).

Frecuencias FS = 700, 1000 y 1400 Hz: banda en la que hay un solo modo limpio (la raíz coincide con el
campo de una fuerza en línea en el 90-97,5 % de los casos, archive/_banda_limpia.py). Por debajo hay
frecuencias de corte sobre tejido fino y mezcla de modos; por encima, atenuación.

1. Medibilidad: pérdida en 3 cm = 8,686·|Im k|·0,03 dB en FS_MED; una frecuencia vale si la raíz
   converge, no está sobreamortiguada (|Im k| < 0,5 Re k) y pierde < 20 dB. Criterio: alguna frecuencia
   vale en >= 80 % de las combinaciones. (La dispersión geométrica de una fuente puntual, ~6 dB entre
   1 y 4 cm, no entra; se informa.)
2. Identificabilidad y efecto técnico. Tabla de N_TAB combinaciones sorteadas de la distribución previa
   y N_TEST de prueba independientes. Solo entran en esta parte las combinaciones en las que las tres
   frecuencias de FS valen (se informa la fracción).
   Observables: log c a FS con ruido gaussiano NOISE (2 %; sensibilidad 1 y 5 %).
   Escenario "kit" (decide): log m̂ = log m + 0,25·N(0,1), log D̂ = log D + 0,5·N(0,1).
   Escenario "nada": sin m̂ ni D̂.
   (B) media a posteriori de T sobre la tabla (verosimilitud gaussiana en las coordenadas escaladas),
       con los 3000 vecinos más cercanos en un árbol k-d; tamaño efectivo de muestra informado.
   (A) T = (μ1·m̂ + μ0)·c(f)² + b (kit) o T = a·c(f)² + b (nada), mínimos cuadrados sobre la tabla, la
       mejor de las tres frecuencias.
   Presión = T / r con el radio verdadero.
   Seguir: |e_B| <= 5 mmHg en >= 95 % y P95|e_B| <= P95|e_A| / 2 (kit, 2 %).
   Abandonar: A ya da <= 5 en el 95 %, o B no reduce a la mitad el P95 de A.
   Reorientar: B solo llega a ±10 mmHg, o solo con el 1 %, o solo en un subconjunto.
Uso: python src/fase2_puerta.py N_TAB N_TEST tag
"""
import sys, os, time
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(__file__))
import modelo as M

MMHG = 133.322
P = dict(P_mmHg=(20.0, 60.0), r=(0.035, 0.065), logm=(np.log(0.3), np.log(2.0)), logD=(np.log(1e-7), np.log(1e-4)),
         logG=(np.log(2e3), np.log(4e4)), logeta=(np.log(0.3), np.log(3.0)), logh=(np.log(0.002), np.log(0.04)))
FS = [700.0, 1000.0, 1400.0]
FS_MED = [200.0, 300.0, 500.0, 700.0, 1000.0, 1400.0, 2000.0, 5000.0]
SD_M, SD_D = 0.25, 0.5
CHUNK = 20000


def draw(rng, n):
    U = lambda k: rng.uniform(*P[k], n)
    q = dict(P_mmHg=U("P_mmHg"), r=U("r"), m=np.exp(U("logm")), D=np.exp(U("logD")), G=np.exp(U("logG")),
             eta=np.exp(U("logeta")), h=np.exp(U("logh")), bonded=rng.random(n) < 0.5)
    q["T"] = q["P_mmHg"] * MMHG * q["r"]
    return q


def sub(q, a, b):
    return {k: v[a:b] for k, v in q.items()}


def solve(q, freqs):
    n = len(q["T"])
    c = np.full((n, len(freqs)), np.nan); loss = np.full((n, len(freqs)), np.inf)
    for a in range(0, n, CHUNK):
        qq = sub(q, a, a + CHUNK)
        for j, f in enumerate(freqs):
            k, conv, _ = M.root_vec(2 * np.pi * f, qq)
            ok = conv & (abs(k.imag) < 0.5 * k.real) & (k.real > 0)
            c[a:a + CHUNK, j] = np.where(ok, 2 * np.pi * f / k.real, np.nan)
            loss[a:a + CHUNK, j] = np.where(ok, 8.686 * abs(k.imag) * 0.03, np.inf)
    return c, loss


def posterior(tab_X, tab_T, X, kn=3000):
    tree = cKDTree(tab_X)
    est, ess = np.empty(len(X)), np.empty(len(X))
    for a in range(0, len(X), 500):
        d, idx = tree.query(X[a:a + 500], k=kn)
        w = np.exp(-0.5 * (d**2 - d[:, :1]**2))
        est[a:a + 500] = (w * tab_T[idx]).sum(1) / w.sum(1)
        ess[a:a + 500] = w.sum(1)**2 / (w**2).sum(1)
    return est, ess


def run_scenario(tab, test, noise, kit, rng):
    tq, tc = tab; xq, xc = test
    def coords(q, c, noisy):
        L = np.log(c)
        if noisy:
            L = L + noise * rng.standard_normal(L.shape)
        cols = [L / noise]
        if kit:
            lm = np.log(q["m"]) + SD_M * rng.standard_normal(len(L))
            lD = np.log(q["D"]) + SD_D * rng.standard_normal(len(L))
            cols += [lm[:, None] / SD_M, lD[:, None] / SD_D]
        return np.hstack(cols)
    # Tabla sin ruido + núcleo gaussiano de anchura igual al ruido = verosimilitud exacta; la media sobre
    # vecinos es la media a posteriori. (Corregido antes de la corrida definitiva: la prueba de humo
    # añadía ruido también a la tabla, lo que ensanchaba la verosimilitud √2 veces.)
    def coords_tab(q, c):
        cols = [np.log(c) / noise]
        if kit:
            cols += [np.log(q["m"])[:, None] / SD_M, np.log(q["D"])[:, None] / SD_D]
        return np.hstack(cols)
    TX = coords(tq, tc, True)          # con ruido: solo para calibrar A
    XX = coords(xq, xc, True)
    TB, ess = posterior(coords_tab(tq, tc), tq["T"], XX)
    eB = (TB - xq["T"]) / xq["r"] / MMHG
    # A: calibración sobre la tabla
    best = None
    obs_tab = np.exp(TX[:, :3] * noise); obs_x = np.exp(XX[:, :3] * noise)
    mh_tab = np.exp(TX[:, 3] * SD_M) if kit else None; mh_x = np.exp(XX[:, 3] * SD_M) if kit else None
    for j in range(len(FS)):
        c2t, c2x = obs_tab[:, j]**2, obs_x[:, j]**2
        Xt = np.c_[mh_tab * c2t, c2t, np.ones_like(c2t)] if kit else np.c_[c2t, np.ones_like(c2t)]
        Xx = np.c_[mh_x * c2x, c2x, np.ones_like(c2x)] if kit else np.c_[c2x, np.ones_like(c2x)]
        coef, *_ = np.linalg.lstsq(Xt, tq["T"], rcond=None)
        eA = (Xx @ coef - xq["T"]) / xq["r"] / MMHG
        p95 = np.percentile(abs(eA), 95)
        if best is None or p95 < best[1]:
            best = (FS[j], p95, eA)
    return eB, best[2], best[0], ess


def line(eB, eA, fA, ess, label):
    pA, pB = np.percentile(abs(eA), 95), np.percentile(abs(eB), 95)
    return (f"{label}: n = {len(eB)} | B |e|<=5 en {np.mean(abs(eB)<=5)*100:5.1f} %, <=10 en {np.mean(abs(eB)<=10)*100:5.1f} %, "
            f"P95 = {pB:5.1f}, sesgo {eB.mean():+5.2f}, ESS mediana {np.median(ess):5.0f} (P5 {np.percentile(ess,5):4.0f}) | "
            f"A ({fA:g} Hz) |e|<=5 en {np.mean(abs(eA)<=5)*100:5.1f} %, P95 = {pA:5.1f} | P95B/P95A = {pB/pA:4.2f}")


if __name__ == "__main__":
    n_tab, n_test, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    os.makedirs("outputs", exist_ok=True)
    t0 = time.time(); out = [f"Puerta 2 ({tag}): tabla {n_tab}, prueba {n_test}, FS = {FS} Hz"]
    # 1. Medibilidad, sobre el conjunto de prueba
    xq = draw(np.random.default_rng(2), n_test)
    _, lossm = solve(xq, FS_MED)
    okm = lossm < 20
    out.append(f"1. Medibilidad: alguna frecuencia con < 20 dB en 3 cm en {okm.any(1).mean()*100:.1f} % (criterio >= 80 %)")
    for j, f in enumerate(FS_MED):
        out.append(f"   {f:6g} Hz: vale en {okm[:, j].mean()*100:5.1f} %, pérdida mediana (las que convergen) "
                   f"{np.median(lossm[np.isfinite(lossm[:, j]), j]):5.1f} dB")
    # 2. Identificabilidad
    tq = draw(np.random.default_rng(1), n_tab)
    tc, tl = solve(tq, FS)
    keep_t = np.all(tl < 20, 1)
    xc, xl = solve(xq, FS)
    keep_x = np.all(xl < 20, 1)
    out.append(f"2. Las tres frecuencias valen en {keep_x.mean()*100:.1f} % de la prueba y {keep_t.mean()*100:.1f} % de la tabla "
               f"(solo esas entran); {time.time()-t0:.0f} s")
    tab = ({k: v[keep_t] for k, v in tq.items()}, tc[keep_t])
    test = ({k: v[keep_x] for k, v in xq.items()}, xc[keep_x])
    rng = np.random.default_rng(7)
    res = {}
    for name, kit, nz in [("kit", True, 0.02), ("kit", True, 0.01), ("kit", True, 0.05), ("nada", False, 0.02)]:
        eB, eA, fA, ess = run_scenario(tab, test, nz, kit, rng)
        res[(name, nz)] = (eB, eA)
        out.append("   " + line(eB, eA, fA, ess, f"{name}, ruido {nz*100:g} %"))
    eB, eA = res[("kit", 0.02)]
    q = test[0]
    out.append("   Subgrupos (kit, 2 %):")
    for key, lab, cut in [("G", "G (kPa)", 1e4), ("eta", "η (Pa·s)", 1.0), ("h", "h (mm)", 0.008), ("m", "m (kg/m²)", 0.8),
                          ("P_mmHg", "P (mmHg)", 40)]:
        for sel, s in [(q[key] < cut, "<"), (q[key] >= cut, ">=")]:
            out.append("     " + line(eB[sel], eA[sel], 0, np.ones(sel.sum()), f"{lab} {s} {cut:g}"))
    for v in [False, True]:
        sel = q["bonded"] == v
        out.append("     " + line(eB[sel], eA[sel], 0, np.ones(sel.sum()), "adherido" if v else "deslizante"))
    np.save(f"outputs/puerta_{tag}.npy", np.array([dict(test=test, res=res)], dtype=object), allow_pickle=True)
    out.append(f"Tiempo total {time.time()-t0:.0f} s")
    s = "\n".join(out); print(s)
    open(f"outputs/puerta_{tag}_resumen.txt", "w", encoding="utf-8").write(s + "\n")
