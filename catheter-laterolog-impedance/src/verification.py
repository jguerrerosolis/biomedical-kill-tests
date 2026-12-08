"""
verification.py - Solver checks before use (writes outputs/phase2_verification.txt).
1. Point source in a homogeneous medium without catheter against 1/(4 pi sigma d).
2. Homogeneous medium with catheter: sigma_a must equal sigma.
3. Mesh convergence (fine = 1 against 0.6) in typical scenarios.
4. Time per solve.
"""
import time, sys
import numpy as np
sys.path.insert(0, "src")
import model as M

out = []
g = M.Grid(1.0)
out.append(f"Mesh: {g.nr} x {g.nz} = {g.nr*g.nz} cells")

# 1. point source: no catheter and no rings
sr = np.ones((g.nr, g.nz)); sz = sr.copy()
A = M.assemble(g, sr, sz)
import scipy.sparse.linalg as spla
j0 = np.argmin(np.abs(g.zc - 0.0))
b = np.zeros(g.nr * g.nz); b[0 * g.nz + j0] = 1.0
x = spla.spsolve(A, b).reshape(g.nr, g.nz)
out.append("1. Point source on the axis (sigma = 1): V*4*pi*sigma*d (ideal 1 minus boundary effect ~ d/80)")
for d in [1, 2, 5, 10, 20]:
    j = np.argmin(np.abs(g.zc - d))
    dd = g.zc[j] - g.zc[j0]
    v = x[0, j]
    out.append(f"   d = {dd:6.3f} mm: {v*4*np.pi*dd:.4f}   (with image boundary correction 1 - d/80: {1-dd/80:.4f})")

# 2. homogeneous with catheter
for sig in [0.04, 0.35, 1.6]:
    s = dict(tissue_r=sig, tissue_z=sig, fluid=sig, depot=None, sheath=(0.0, 1.0))
    out.append(f"2. Homogeneous sigma = {sig}: sigma_a = {np.round(M.apparent(g, s), 5)}")

# 3. convergence
scen = {
    "depot in fat": dict(tissue_r=0.04, tissue_z=0.04, fluid=1.6, depot=(-3.0, 3.0, 8.0), sheath=(0.1, 0.3)),
    "anisotropic muscle": dict(tissue_r=0.12, tissue_z=0.5, fluid=1.6, depot=None, sheath=(0.0, 1.0)),
    "track leak": dict(tissue_r=0.04, tissue_z=0.04, fluid=1.6, depot=None, leak=(0.1, -30, 0.0), sheath=(0.05, 0.3)),
}
g2 = M.Grid(0.6)
out.append(f"3. Convergence: fine mesh {g2.nr} x {g2.nz}")
for k, s in scen.items():
    a1 = M.apparent(g, s); a2 = M.apparent(g2, s)
    out.append(f"   {k}: normal {np.round(a1,4)}  fine {np.round(a2,4)}  max relative difference {np.max(np.abs(a1/a2-1))*100:.2f} %")

t = time.time()
for _ in range(3):
    M.apparent(g, scen["depot in fat"])
out.append(f"4. Time per scenario: {(time.time()-t)/3:.2f} s")
txt = "\n".join(out); print(txt)
open("outputs/phase2_verification.txt", "w", encoding="utf-8").write(txt + "\n")
