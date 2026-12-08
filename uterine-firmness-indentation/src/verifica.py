"""Verificaciones del modelo con límites conocidos."""
import numpy as np
from modelo import compliancia, boussinesq, rigidez, g, NU

# 1. Compliancia homogénea = Boussinesq
for k in (0.1, 1.0, 10.0):
    print(f"k={k}: compliancia(E1=E2)/Boussinesq = {compliancia(k, 1.0, 5.0, 5.0)/boussinesq(k, 5.0):.6f}")
# 2. Rigidez homogénea numérica frente a 2aE/(1-nu^2)
for n in (20, 30, 60):
    print(f"n={n}: K_num/K_exacta = {rigidez(1.0, None, 1.0, 1.0, n=n)/(2*1.0/(1-NU**2)):.4f}")
# 3. Límites de capa fina (-> E2/E1) y gruesa (-> 1)
for R in (0.3, 3.0, 10.0):
    print(f"R={R}: g(h/a=0.02)={g(1.0, 0.02, 1.0, R):.3f} (esperado ~{R})  g(h/a=30)={g(1.0, 30.0, 1.0, R):.3f} (esperado ~1)")
# 4. Monotonía en h y en R
print("g frente a h/a con R=5:", [round(g(1.0, h, 1.0, 5.0), 3) for h in (0.1, 0.3, 1, 3, 10)])
# 5. Contraste débil frente a Gao 1992 (perturbativo, válido para R cercano a 1)
def gao(xi, nu=NU):
    I0 = 2/np.pi*np.arctan(xi) + 1/(2*np.pi*(1-nu))*((1-2*nu)*xi*np.log((1+xi**2)/xi**2) - xi/(1+xi**2))
    return I0
for xi in (0.3, 1.0, 3.0):
    R = 1.2
    print(f"h/a={xi}: g modelo={g(1.0, xi, 1.0, R):.4f}  Gao={R + (1-R)*gao(xi):.4f}")
