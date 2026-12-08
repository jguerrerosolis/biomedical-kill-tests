"""Punzón plano rígido sin fricción sobre una capa (E1, h) adherida a un semiespacio (E2).

Solución de Love en el espacio de Hankel: phi = f(z) J0(kr), con z hacia abajo y la superficie en z = 0.
Para cada k se resuelve un sistema 6x6 (4 coeficientes en la capa y 2 en el semiespacio) y se obtiene
M(k) = w(k) / w_homogéneo(E1, k). La presión del punzón se discretiza en anillos de presión uniforme;
la parte homogénea usa la fórmula cerrada del disco cargado (integrales elípticas) y la corrección
(M - 1) se integra numéricamente, porque decae como exp(-2kh).
"""
import numpy as np
from scipy.special import ellipe, ellipk, j0, j1

NU = 0.49


def _base(z, k, s, lin):
    """f, f', f'', f''' de e^{s k z} (lin=0) o de z e^{s k z} (lin=1)."""
    e = np.exp(s * k * z)
    if not lin:
        return e, s * k * e, k**2 * e, s * k**3 * e
    return z * e, (1 + s * k * z) * e, (2 * s * k + k**2 * z) * e, (3 * k**2 + s * k**3 * z) * e


def _campos(f, k, G, nu):
    f0, f1, f2, f3 = f
    ur = k * f1 / (2 * G)
    uz = ((1 - 2 * nu) * f2 - 2 * (1 - nu) * k**2 * f0) / (2 * G)
    sz = (1 - nu) * f3 - (2 - nu) * k**2 * f1
    trz = k * (nu * f2 + (1 - nu) * k**2 * f0)
    return np.array([ur, uz, sz, trz])


def compliancia(k, h, E1, E2, nu1=NU, nu2=NU):
    """w(z=0) por unidad de presión de amplitud J0(kr) (compresión positiva hacia abajo)."""
    G1, G2 = E1 / (2 * (1 + nu1)), E2 / (2 * (1 + nu2))
    # base de la capa: e^{-kz}, z e^{-kz}, e^{k(z-h)}, (z-h) e^{k(z-h)}; semiespacio: e^{-k(z-h)}, (z-h) e^{-k(z-h)}
    capa = lambda z: np.column_stack([
        _campos(_base(z, k, -1, 0), k, G1, nu1), _campos(_base(z, k, -1, 1), k, G1, nu1),
        _campos(_base(z - h, k, 1, 0), k, G1, nu1), _campos(_base(z - h, k, 1, 1), k, G1, nu1)])
    semi = np.column_stack([_campos(_base(0.0, k, -1, 0), k, G2, nu2), _campos(_base(0.0, k, -1, 1), k, G2, nu2)])
    A = np.zeros((6, 6)); b = np.zeros(6)
    C0, Ch = capa(0.0), capa(h)
    A[0, :4] = C0[2]; b[0] = -1.0          # sigma_z(0) = -p
    A[1, :4] = C0[3]                       # tau_rz(0) = 0
    A[2:, :4] = Ch; A[2:, 4:] = -semi      # continuidad de ur, uz, sz, trz en z = h
    x = np.linalg.solve(A, b)
    return C0[1] @ x[:4]


def boussinesq(k, E, nu=NU):
    return 2 * (1 - nu**2) / (E * k)


def _disco(r, c):
    """w de un disco de radio c con presión unitaria sobre un semiespacio, sin el factor (1-nu^2)/E."""
    r, c = np.broadcast_arrays(np.asarray(r, float), np.asarray(c, float))
    out = np.empty(r.shape)
    d = r < c
    out[d] = 4 * c[d] / np.pi * ellipe((r[d] / c[d]) ** 2)
    m = (c[~d] / r[~d]) ** 2
    out[~d] = 4 * r[~d] / np.pi * (ellipe(m) - (1 - m) * ellipk(m))
    return out


def rigidez(a, h, E1, E2, n=30, nu=NU):
    """Rigidez K = F/delta del punzón de radio a."""
    th = np.linspace(0, np.pi / 2, n + 1)
    re = a * np.sin(th)
    rc = 0.5 * (re[1:] + re[:-1])
    fac = (1 - nu**2) / E1
    A = fac * (_disco(rc[:, None], re[None, 1:]) - np.where(re[None, :-1] > 0, _disco(rc[:, None], np.maximum(re[None, :-1], 1e-12)), 0))
    if h is not None and E2 != E1:
        kmax = max(40.0 / h, 12.0 / a)
        k = np.linspace(1e-4 / a, kmax, int(kmax * a / 0.02) + 200)
        M = np.array([compliancia(ki, h, E1, E2) / boussinesq(ki, E1) for ki in k]) - 1.0
        Pj = (re[None, 1:] * j1(k[:, None] * re[None, 1:]) - re[None, :-1] * j1(k[:, None] * re[None, :-1])) / k[:, None]
        J = j0(k[:, None] * rc[None, :])
        integ = (M[:, None, None] * J[:, :, None] * Pj[:, None, :])
        A = A + 2 * fac * np.trapezoid(integ, k, axis=0)
    p = np.linalg.solve(A, np.ones(n))
    return float(np.sum(p * np.pi * (re[1:] ** 2 - re[:-1] ** 2)))


def g(a, h, E1, E2):
    """Rigidez relativa: K(capa sobre semiespacio) / K(homogéneo E1), con la misma discretización."""
    return rigidez(a, h, E1, E2) / rigidez(a, None, E1, E1)
