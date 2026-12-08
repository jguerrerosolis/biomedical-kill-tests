"""
fase2_exploratorio_atenuacion.py - EXPLORATORIO (no decide la puerta 2; escrito después de ver la corrida
definitiva). Vía para romper la confusión tensión-G-η: añadir la atenuación medida (amplitud entre dos
receptores) como observable, con ruido relativo de 10 % (sensibilidad 5 y 20 %). Escenario kit, ruido de
velocidad 2 %. Mismo estimador y comparador que fase2_puerta.py. Tabla de 500.000.
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import fase2_puerta as F
n_tab, n_test = 500000, 3000
tq = F.draw(np.random.default_rng(1), n_tab); xq = F.draw(np.random.default_rng(2), n_test)
tc, tl = F.solve(tq, F.FS); xc, xl = F.solve(xq, F.FS)
kt, kx = np.all(tl < 20, 1), np.all(xl < 20, 1)
tq = {k: v[kt] for k, v in tq.items()}; tc, tl = tc[kt], tl[kt]
xq = {k: v[kx] for k, v in xq.items()}; xc, xl = xc[kx], xl[kx]
rng = np.random.default_rng(11)
for sa in [0.05, 0.10, 0.20]:
    nz = 0.02
    TX = np.hstack([np.log(tc) / nz, np.log(tl) / sa, np.log(tq["m"])[:, None] / F.SD_M, np.log(tq["D"])[:, None] / F.SD_D])
    XX = np.hstack([(np.log(xc) + nz * rng.standard_normal(xc.shape)) / nz,
                    (np.log(xl) + sa * rng.standard_normal(xl.shape)) / sa,
                    (np.log(xq["m"]) + F.SD_M * rng.standard_normal(len(xc)))[:, None] / F.SD_M,
                    (np.log(xq["D"]) + F.SD_D * rng.standard_normal(len(xc)))[:, None] / F.SD_D])
    TB, ess = F.posterior(TX, tq["T"], XX)
    eB = (TB - xq["T"]) / xq["r"] / F.MMHG
    print(f"atenuación con ruido {sa*100:g} %: n = {len(eB)} | B |e|<=5 en {np.mean(abs(eB)<=5)*100:5.1f} %, <=10 en "
          f"{np.mean(abs(eB)<=10)*100:5.1f} %, P95 = {np.percentile(abs(eB),95):5.1f} mmHg, ESS mediana {np.median(ess):.0f}", flush=True)
