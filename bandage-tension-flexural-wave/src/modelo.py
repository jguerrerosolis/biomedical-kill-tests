"""
modelo.py - Dispersión de una onda de flexión en un vendaje tensado sobre tejido blando.

Geometría plana (deformación plana), x a lo largo del vendaje, y hacia fuera de la piel:
  y = 0      membrana (vendaje): tensión T (N/m), masa m (kg/m²), rigidez a flexión D (N·m)
  -h < y < 0 tejido blando: sólido viscoelástico lineal, casi incompresible
             G*(ω) = G + iωη (Kelvin-Voigt), módulo volumétrico Kb = 2,2 GPa, densidad ρ
  y = -h     hueso rígido (desplazamiento nulo)

Ondas e^{i(kx - ωt)}. Rigidez dinámica de la superficie del tejido, K(k, ω) = σ_yy(0) / u_y(0),
con u_y(0) = 1, más una condición tangencial en la superficie:
  "slip"   (σ_xy = 0, la piel desliza bajo el vendaje)
  "bonded" (u_x = 0, el vendaje, inextensible en su plano, no deja moverse a la piel)
Membrana: -mω²w = -Tk²w - Dk⁴w - σ_yy(0)  ->  F(k, ω) = Tk² + Dk⁴ + K(k, ω) - mω² = 0.

Potenciales: u = ∇φ + rot(ψ ẑ); φ = A e^{αy} + B e^{-α(y+h)}, ψ = C e^{βy} + D' e^{-β(y+h)}
(exponenciales escaladas para que no desborden), α² = k² - ω²ρ/(λ+2G*), β² = k² - ω²ρ/G*.

Funciones:
  K_surface(k, w, p)   rigidez dinámica (vectorizada en k)
  F(k, w, p)           función de dispersión
  root(w, p)           raíz compleja k (modo de membrana) desde la aproximación cuasiestática
  field(x, w, p)       desplazamiento de la superficie por una fuerza en línea en x = 0,
                       integrando 1/F sobre k real (sirve para verificar la raíz)
  observables(p, fs)   velocidad de fase y atenuación (Np/m) del modo a las frecuencias fs
"""
import numpy as np
from scipy.optimize import newton

KB = 2.2e9          # módulo volumétrico del tejido (Pa), próximo al del agua


def _lame(w, p):
    G = p["G"] + 1j * w * p["eta"]
    lam = KB - 2.0 * G / 3.0
    return G, lam


def K_surface(k, w, p, bc=None):
    bc = bc or p.get("bc", "slip")
    k = np.atleast_1d(np.asarray(k, dtype=complex))
    rho, h = p["rho"], p["h"]
    G, lam = _lame(w, p)
    a = np.sqrt(k**2 - w**2 * rho / (lam + 2 * G))
    b = np.sqrt(k**2 - w**2 * rho / G)
    a = np.where(a.real < 0, -a, a)
    b = np.where(b.real < 0, -b, b)
    ea, eb = np.exp(-a * h), np.exp(-b * h)
    one = np.ones_like(k)
    ik = 1j * k

    def rows(eA, eB, eC, eD):
        ux = np.stack([ik * eA, ik * eB, b * eC, -b * eD], -1)
        uy = np.stack([a * eA, -a * eB, -ik * eC, -ik * eD], -1)
        sxy = np.stack([G * 2 * ik * a * eA, -G * 2 * ik * a * eB,
                        G * (b**2 + k**2) * eC, G * (b**2 + k**2) * eD], -1)
        c0 = lam * (a**2 - k**2) + 2 * G * a**2
        syy = np.stack([c0 * eA, c0 * eB, -2 * G * ik * b * eC, 2 * G * ik * b * eD], -1)
        return ux, uy, sxy, syy

    uxb, uyb, _, _ = rows(ea, one, eb, one)        # y = -h
    ux0, uy0, sxy0, syy0 = rows(one, ea, one, eb)  # y = 0
    last = sxy0 if bc == "slip" else ux0
    M = np.stack([uxb, uyb, uy0, last], -2)        # (..., 4, 4)
    rhs = np.zeros(M.shape[:-1], dtype=complex)
    rhs[..., 2] = 1.0
    coef = np.linalg.solve(M, rhs[..., None])[..., 0]
    return np.sum(syy0 * coef, -1)


def F(k, w, p, bc=None):
    k = np.asarray(k, dtype=complex)
    return p["T"] * k**2 + p["D"] * k**4 + K_surface(k, w, p, bc) - p["m"] * w**2


def guess(w, p):
    """Raíz real de la aproximación cuasiestática ω²(m + ρ/k) = Tk² + Dk⁴ + 2Gk."""
    coeffs = [p["D"], 0.0, p["T"], 2 * p["G"], -w**2 * p["m"], -w**2 * p["rho"]]
    r = np.roots(coeffs)
    r = r[(abs(r.imag) < 1e-6 * abs(r)) & (r.real > 0)].real
    return r.min() if r.size else w / 10.0


def root(w, p, bc=None, k0=None):
    k0 = guess(w, p) if k0 is None else k0
    f = lambda k: complex(F(k, w, p, bc)[0]) / (p["T"] * abs(k0)**2)
    k = newton(f, complex(k0, 0.02 * k0), tol=1e-10, maxiter=200)
    if k.real < 0:
        k = -k
    if k.imag < 0:          # onda que viaja en +x y decae: Im k > 0
        k = complex(k.real, -k.imag) if abs(F(np.conj(k), w, p, bc)[0]) < 1e-6 * p["T"] * abs(k0)**2 else k
    return k


def field(x, w, p, bc=None, kmax_factor=12.0, n=200001):
    """w(x) = (1/π) ∫_0^∞ cos(kx) / F(k) dk  (respuesta a una fuerza en línea unitaria)."""
    kc = guess(w, p)
    kk = np.linspace(1e-3 * kc, kmax_factor * kc, n)
    Fk = np.concatenate([F(kk[i:i + 20000], w, p, bc) for i in range(0, n, 20000)])
    x = np.atleast_1d(x)
    integ = np.cos(np.outer(x, kk)) / Fk
    return np.trapezoid(integ, kk, axis=1) / np.pi


def observables(p, fs, bc=None):
    """Velocidad de fase (m/s) y atenuación (Np/m) del modo de membrana a cada frecuencia."""
    c, att, ks = [], [], []
    for f in fs:
        w = 2 * np.pi * f
        k = root(w, p, bc)
        ks.append(k)
        c.append(w / k.real)
        att.append(abs(k.imag))
    return np.array(c), np.array(att), np.array(ks)


def base_params(**kw):
    p = dict(T=200.0, m=0.4, D=2e-5, G=10e3, eta=2.0, rho=1050.0, h=0.02, bc="slip")
    p.update(kw)
    return p


# ---------------------------------------------------------------------------------------------
# Versión vectorizada: N combinaciones de parámetros a la vez (arrays de forma (N,)).
# bonded: array booleano (True = adherido).  Verificada frente a root() en fase2_puerta.py --verif.

def K_surface_vec(k, w, G0, eta, h, bonded, rho=1050.0):
    G = G0 + 1j * w * eta
    lam = KB - 2.0 * G / 3.0
    a = np.sqrt(k**2 - w**2 * rho / (lam + 2 * G))
    b = np.sqrt(k**2 - w**2 * rho / G)
    a = np.where(a.real < 0, -a, a)
    b = np.where(b.real < 0, -b, b)
    ea, eb = np.exp(-a * h), np.exp(-b * h)
    one = np.ones_like(k)
    ik = 1j * k
    c0 = lam * (a**2 - k**2) + 2 * G * a**2

    def rows(eA, eB, eC, eD):
        ux = np.stack([ik * eA, ik * eB, b * eC, -b * eD], -1)
        uy = np.stack([a * eA, -a * eB, -ik * eC, -ik * eD], -1)
        sxy = np.stack([G * 2 * ik * a * eA, -G * 2 * ik * a * eB,
                        G * (b**2 + k**2) * eC, G * (b**2 + k**2) * eD], -1)
        syy = np.stack([c0 * eA, c0 * eB, -2 * G * ik * b * eC, 2 * G * ik * b * eD], -1)
        return ux, uy, sxy, syy

    uxb, uyb, _, _ = rows(ea, one, eb, one)
    ux0, uy0, sxy0, syy0 = rows(one, ea, one, eb)
    last = np.where(np.asarray(bonded)[..., None], ux0, sxy0)
    Mx = np.stack([uxb, uyb, uy0, last], -2)
    rhs = np.zeros(Mx.shape[:-1], dtype=complex)
    rhs[..., 2] = 1.0
    coef = np.linalg.solve(Mx, rhs[..., None])[..., 0]
    return np.sum(syy0 * coef, -1)


def F_vec(k, w, q):
    return q["T"] * k**2 + q["D"] * k**4 + K_surface_vec(k, w, q["G"], q["eta"], q["h"], q["bonded"]) - q["m"] * w**2


def guess_vec(w, q, rho=1050.0):
    """Única raíz positiva de D k^5 + T k^3 + 2G k^2 - ω²m k - ω²ρ (Newton desde la derecha)."""
    T, D, G, m = q["T"], q["D"], q["G"], q["m"]
    # cota superior: si T k³ > 2·max(ω²mk, ω²ρ), g > 0
    k = 1.01 * np.maximum(np.sqrt(2 * w**2 * m / T), (2 * w**2 * rho / T) ** (1 / 3))
    for _ in range(100):
        g = D * k**5 + T * k**3 + 2 * G * k**2 - w**2 * m * k - w**2 * rho
        gp = 5 * D * k**4 + 3 * T * k**2 + 4 * G * k - w**2 * m
        k = np.where(gp > 0, k - g / gp, k * 0.9)
        k = np.maximum(k, 1e-3)
    return k


def root_vec(w, q, iters=40):
    k0 = guess_vec(w, q)
    k = k0 * (1 + 0.02j)
    scale = q["T"] * k0**2
    for _ in range(iters):
        d = 1e-7 * k0
        f = F_vec(k, w, q)
        fp = (F_vec(k + d, w, q) - F_vec(k - d, w, q)) / (2 * d)
        step = f / fp
        k = k - step
        if np.all(abs(step) < 1e-10 * k0):
            break
    conv = abs(F_vec(k, w, q)) < 1e-6 * scale
    k = np.where(k.real < 0, -k, k)
    return k, conv, k0
