"""Rigid frictionless flat punch on a layer (E1, h) bonded to a half-space (E2).

Love solution in Hankel space: phi = f(z) J0(kr), with z pointing down and the surface at z = 0.
For each k a 6x6 system is solved (4 coefficients in the layer and 2 in the half-space), giving
M(k) = w(k) / w_homogeneous(E1, k). The punch pressure is discretised into rings of uniform pressure;
the homogeneous part uses the closed-form loaded-disk formula (elliptic integrals) and the correction
(M - 1) is integrated numerically, because it decays as exp(-2kh).
"""
import numpy as np
from scipy.special import ellipe, ellipk, j0, j1

NU = 0.49


def _base(z, k, s, lin):
    """f, f', f'', f''' of e^{s k z} (lin=0) or of z e^{s k z} (lin=1)."""
    e = np.exp(s * k * z)
    if not lin:
        return e, s * k * e, k**2 * e, s * k**3 * e
    return z * e, (1 + s * k * z) * e, (2 * s * k + k**2 * z) * e, (3 * k**2 + s * k**3 * z) * e


def _fields(f, k, G, nu):
    f0, f1, f2, f3 = f
    ur = k * f1 / (2 * G)
    uz = ((1 - 2 * nu) * f2 - 2 * (1 - nu) * k**2 * f0) / (2 * G)
    sz = (1 - nu) * f3 - (2 - nu) * k**2 * f1
    trz = k * (nu * f2 + (1 - nu) * k**2 * f0)
    return np.array([ur, uz, sz, trz])


def compliance(k, h, E1, E2, nu1=NU, nu2=NU):
    """w(z=0) per unit pressure of amplitude J0(kr) (compression positive downwards)."""
    G1, G2 = E1 / (2 * (1 + nu1)), E2 / (2 * (1 + nu2))
    # layer basis: e^{-kz}, z e^{-kz}, e^{k(z-h)}, (z-h) e^{k(z-h)}; half-space: e^{-k(z-h)}, (z-h) e^{-k(z-h)}
    layer = lambda z: np.column_stack([
        _fields(_base(z, k, -1, 0), k, G1, nu1), _fields(_base(z, k, -1, 1), k, G1, nu1),
        _fields(_base(z - h, k, 1, 0), k, G1, nu1), _fields(_base(z - h, k, 1, 1), k, G1, nu1)])
    half = np.column_stack([_fields(_base(0.0, k, -1, 0), k, G2, nu2), _fields(_base(0.0, k, -1, 1), k, G2, nu2)])
    A = np.zeros((6, 6)); b = np.zeros(6)
    C0, Ch = layer(0.0), layer(h)
    A[0, :4] = C0[2]; b[0] = -1.0          # sigma_z(0) = -p
    A[1, :4] = C0[3]                       # tau_rz(0) = 0
    A[2:, :4] = Ch; A[2:, 4:] = -half      # continuity of ur, uz, sz, trz at z = h
    x = np.linalg.solve(A, b)
    return C0[1] @ x[:4]


def boussinesq(k, E, nu=NU):
    return 2 * (1 - nu**2) / (E * k)


def _disk(r, c):
    """w of a disk of radius c with unit pressure on a half-space, without the factor (1-nu^2)/E."""
    r, c = np.broadcast_arrays(np.asarray(r, float), np.asarray(c, float))
    out = np.empty(r.shape)
    d = r < c
    out[d] = 4 * c[d] / np.pi * ellipe((r[d] / c[d]) ** 2)
    m = (c[~d] / r[~d]) ** 2
    out[~d] = 4 * r[~d] / np.pi * (ellipe(m) - (1 - m) * ellipk(m))
    return out


def stiffness(a, h, E1, E2, n=30, nu=NU):
    """Stiffness K = F/delta of the punch of radius a."""
    th = np.linspace(0, np.pi / 2, n + 1)
    re = a * np.sin(th)
    rc = 0.5 * (re[1:] + re[:-1])
    fac = (1 - nu**2) / E1
    A = fac * (_disk(rc[:, None], re[None, 1:]) - np.where(re[None, :-1] > 0, _disk(rc[:, None], np.maximum(re[None, :-1], 1e-12)), 0))
    if h is not None and E2 != E1:
        kmax = max(40.0 / h, 12.0 / a)
        k = np.linspace(1e-4 / a, kmax, int(kmax * a / 0.02) + 200)
        M = np.array([compliance(ki, h, E1, E2) / boussinesq(ki, E1) for ki in k]) - 1.0
        Pj = (re[None, 1:] * j1(k[:, None] * re[None, 1:]) - re[None, :-1] * j1(k[:, None] * re[None, :-1])) / k[:, None]
        J = j0(k[:, None] * rc[None, :])
        integ = (M[:, None, None] * J[:, :, None] * Pj[:, None, :])
        A = A + 2 * fac * np.trapezoid(integ, k, axis=0)
    p = np.linalg.solve(A, np.ones(n))
    return float(np.sum(p * np.pi * (re[1:] ** 2 - re[:-1] ** 2)))


def g(a, h, E1, E2):
    """Relative stiffness: K(layer on half-space) / K(homogeneous E1), with the same discretisation."""
    return stiffness(a, h, E1, E2) / stiffness(a, None, E1, E1)
