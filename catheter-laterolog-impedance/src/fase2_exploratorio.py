"""
fase2_exploratorio.py - Casos difíciles (EXPLORATORIO, no decide la puerta 2).
Genera outputs/exploratorio.txt.

1. Depósito casi reabsorbido con la punta todavía dentro (A'', escala 0,15-0,6): ¿se
   parece a un fallo? Se mide la distancia de cada A'' a la clase B más cercana del mismo
   paciente (falsa alarma si d < 3).
2. B4: punta retirada fuera del depósito, que se ha reabsorbido, y bolsa nueva pequeña
   formada alrededor de la punta (semiejes 1-4 mm). Distancia a los A' del paciente.
Mismos pacientes, rangos y ruido que fase2_identificabilidad.py.
"""
import sys, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import fase2_identificabilidad as F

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
    out = ["EXPLORATORIO. 30 pacientes; ruido 1 %, modo relativo a la línea base.",
           f"1. Depósito casi reabsorbido (punta dentro), n = {len(d_thin)}:",
           f"   distancia a la clase B más cercana: mediana {np.median(d_thin):.1f}, P5 {np.percentile(d_thin,5):.1f}; "
           f"falsa alarma (d < 3) en {np.mean(d_thin<3)*100:.1f} %",
           f"   distancia a los A' normales: mediana {np.median(d_thin_A):.1f} (si es grande, se sale de lo que el detector llama normal)",
           f"2. B4, bolsa nueva alrededor de la punta retirada, n = {len(d_b4)}:",
           f"   distancia a A': mediana {np.median(d_b4):.1f}, P5 {np.percentile(d_b4,5):.1f}; separada (d > 3) en {np.mean(d_b4>3)*100:.1f} %"]
    s = "\n".join(out); print(s)
    open("outputs/exploratorio.txt", "w", encoding="utf-8").write(s + "\n")
