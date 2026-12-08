"""
phase2_exploratory_attenuation.py - EXPLORATORY (does not decide gate 2; written after seeing the final
run). A way to break the tension-G-η confusion: add the measured attenuation (amplitude between two
receivers) as an observable, with 10 % relative noise (sensitivity 5 and 20 %). Kit scenario, velocity
noise 2 %. Same estimator and comparator as phase2_gate.py. Table of 500,000.
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import phase2_gate as F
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
    print(f"attenuation with noise {sa*100:g} %: n = {len(eB)} | B |e|<=5 in {np.mean(abs(eB)<=5)*100:5.1f} %, <=10 in "
          f"{np.mean(abs(eB)<=10)*100:5.1f} %, P95 = {np.percentile(abs(eB),95):5.1f} mmHg, median ESS {np.median(ess):.0f}", flush=True)
