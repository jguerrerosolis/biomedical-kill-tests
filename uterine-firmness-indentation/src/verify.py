"""Model checks against known limits."""
import numpy as np
from model import compliance, boussinesq, stiffness, g, NU

# 1. Homogeneous compliance = Boussinesq
for k in (0.1, 1.0, 10.0):
    print(f"k={k}: compliance(E1=E2)/Boussinesq = {compliance(k, 1.0, 5.0, 5.0)/boussinesq(k, 5.0):.6f}")
# 2. Numerical homogeneous stiffness against 2aE/(1-nu^2)
for n in (20, 30, 60):
    print(f"n={n}: K_num/K_exact = {stiffness(1.0, None, 1.0, 1.0, n=n)/(2*1.0/(1-NU**2)):.4f}")
# 3. Thin layer (-> E2/E1) and thick layer (-> 1) limits
for R in (0.3, 3.0, 10.0):
    print(f"R={R}: g(h/a=0.02)={g(1.0, 0.02, 1.0, R):.3f} (expected ~{R})  g(h/a=30)={g(1.0, 30.0, 1.0, R):.3f} (expected ~1)")
# 4. Monotonicity in h and in R
print("g against h/a with R=5:", [round(g(1.0, h, 1.0, 5.0), 3) for h in (0.1, 0.3, 1, 3, 10)])
# 5. Weak contrast against Gao 1992 (perturbative, valid for R close to 1)
def gao(xi, nu=NU):
    I0 = 2/np.pi*np.arctan(xi) + 1/(2*np.pi*(1-nu))*((1-2*nu)*xi*np.log((1+xi**2)/xi**2) - xi/(1+xi**2))
    return I0
for xi in (0.3, 1.0, 3.0):
    R = 1.2
    print(f"h/a={xi}: g model={g(1.0, xi, 1.0, R):.4f}  Gao={R + (1-R)*gao(xi):.4f}")
