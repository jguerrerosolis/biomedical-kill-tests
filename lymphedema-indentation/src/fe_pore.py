"""Axisymmetric poroviscoelastic finite elements (linear Biot, incompressible constituents).

- Taylor-Hood: displacement on 6-node triangles and pressure on 3 nodes.
- Deviatoric viscoelasticity with one Prony term (recursive internal variable).
- Rigid frictionless flat indenter with a held displacement step (relaxation test).
- z positive into the tissue.
- Boundaries:
  - impermeable surface (the skin lets no water out);
  - rigid impermeable bottom (bone);
  - lateral edge with u_r = 0 and p = 0.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

PD = np.array([[4/3, -2/3, -2/3, 0], [-2/3, 4/3, -2/3, 0], [-2/3, -2/3, 4/3, 0], [0, 0, 0, 1.0]])
M = np.array([1.0, 1, 1, 0])
_a, _b = 0.445948490915965, 0.091576213509771
QP = np.array([[_a, _a], [1 - 2 * _a, _a], [_a, 1 - 2 * _a], [_b, _b], [1 - 2 * _b, _b], [_b, 1 - 2 * _b]])
QW = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3) / 2


def graded_edges(x0, x1, n, h0):
    """n cells from x0 to x1, first cell h0, geometric growth (uniform if h0 = (x1-x0)/n)."""
    if abs((x1 - x0) / n - h0) < 1e-12 or h0 * n >= (x1 - x0):
        return np.linspace(x0, x1, n + 1)
    lo, hi = 1.0 + 1e-9, 3.0
    for _ in range(200):
        q = (lo + hi) / 2
        L = h0 * (q ** n - 1) / (q - 1)
        lo, hi = (q, hi) if L < (x1 - x0) else (lo, q)
    h = h0 * q ** np.arange(n)
    return x0 + np.concatenate([[0], np.cumsum(h)]) * (x1 - x0) / h.sum()


def mesh(layers, R=60.0, rf=10.0, dr=0.5):
    re = np.concatenate([np.arange(0, rf + 1e-9, dr), graded_edges(rf, R, 12, dr)[1:]])
    ze, mat_z = [0.0], []
    for k, (t, n) in enumerate(layers):
        h0 = 0.5 if k == len(layers) - 1 else t / n
        e = graded_edges(ze[-1], ze[-1] + t, n, h0)
        ze += list(e[1:]); mat_z += [k] * n
    ze = np.array(ze)
    rr = np.zeros(2 * len(re) - 1); rr[::2] = re; rr[1::2] = (re[:-1] + re[1:]) / 2
    zz = np.zeros(2 * len(ze) - 1); zz[::2] = ze; zz[1::2] = (ze[:-1] + ze[1:]) / 2
    nr, nz = len(rr), len(zz)
    X = np.array([[rr[i], zz[j]] for j in range(nz) for i in range(nr)])
    tris, mats = [], []
    for cj in range(len(ze) - 1):
        for ci in range(len(re) - 1):
            i0, j0 = 2 * ci, 2 * cj
            g = lambda a, b: (j0 + b) * nr + (i0 + a)
            tris.append([g(0, 0), g(2, 0), g(2, 2), g(1, 0), g(2, 1), g(1, 1)])
            tris.append([g(0, 0), g(2, 2), g(0, 2), g(1, 1), g(1, 2), g(0, 1)])
            mats += [mat_z[cj]] * 2
    tris = np.array(tris)
    corners = np.unique(tris[:, :3]); pmap = -np.ones(len(X), int); pmap[corners] = np.arange(len(corners))
    return X, tris, pmap, np.array(mats)


def shape_functions(xi, eta):
    L1, L2, L3 = 1 - xi - eta, xi, eta
    N = np.array([L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), L3 * (2 * L3 - 1), 4 * L1 * L2, 4 * L2 * L3, 4 * L3 * L1])
    dN = np.array([[-(4 * L1 - 1), -(4 * L1 - 1)], [4 * L2 - 1, 0], [0, 4 * L3 - 1],
                   [4 * (L1 - L2), -4 * L2], [4 * L3, 4 * L2], [-4 * L3, 4 * (L1 - L3)]])
    Np = np.array([L1, L2, L3]); dNp = np.array([[-1, -1], [1, 0], [0, 1.0]])
    return N, dN, Np, dNp


class Model:
    def __init__(self, layer_geo, props):
        """layer_geo: [(thickness_mm, ncells)]; props per layer: G (Pa), nu, k (m^4/(N s)), G1 (Pa), tv (s)."""
        X, T, pmap, mats = mesh(layer_geo)
        self.X, self.T, self.pmap, self.mats = X / 1000.0, T, pmap, mats
        nn, npn = len(X), pmap.max() + 1
        self.nu, self.npn, self.props = 2 * nn, npn, props
        Ki, Kj, Kv = [], [], []
        K1 = [dict(i=[], j=[], v=[]) for _ in props]
        Qi, Qj, Qv, Hi, Hj, Hv = [], [], [], [], [], []
        Br, Bc, Bv, wq, matq = [], [], [], [], []
        q = 0
        for e, tri in enumerate(T):
            pr = props[mats[e]]
            G, nu, k = pr['G'], pr['nu'], pr['k']
            lam = 2 * G * nu / (1 - 2 * nu)
            D = np.array([[lam + 2 * G, lam, lam, 0], [lam, lam + 2 * G, lam, 0], [lam, lam, lam + 2 * G, 0], [0, 0, 0, G]])
            xe = self.X[tri]
            dofs = np.ravel([[2 * n, 2 * n + 1] for n in tri])
            pd = pmap[tri[:3]]
            ke = np.zeros((12, 12)); k1e = np.zeros((12, 12)); qe = np.zeros((12, 3)); he = np.zeros((3, 3))
            dNpx = np.array([[-1, -1], [1, 0], [0, 1.0]]) @ np.linalg.inv(np.array([[-1, -1], [1, 0], [0, 1.0]]).T @ xe[:3]).T
            for (xi, eta), w in zip(QP, QW):
                N, dN, Np, _ = shape_functions(xi, eta)
                J = dN.T @ xe
                dJ = np.linalg.det(J)
                dNx = dN @ np.linalg.inv(J).T
                r = N @ xe[:, 0]
                B = np.zeros((4, 12))
                B[0, 0::2] = dNx[:, 0]; B[1, 1::2] = dNx[:, 1]; B[2, 0::2] = N / r
                B[3, 0::2] = dNx[:, 1]; B[3, 1::2] = dNx[:, 0]
                wr = w * dJ * r
                ke += B.T @ D @ B * wr
                k1e += B.T @ PD @ B * wr
                qe += np.outer(B.T @ M, Np) * wr
                he += k * dNpx @ dNpx.T * wr
                for c in range(4):
                    Br += [4 * q + c] * 12; Bc += list(dofs); Bv += list(B[c])
                wq.append(wr); matq.append(mats[e]); q += 1
            Ki += list(np.repeat(dofs, 12)); Kj += list(np.tile(dofs, 12)); Kv += list(ke.ravel())
            m = K1[mats[e]]
            m['i'] += list(np.repeat(dofs, 12)); m['j'] += list(np.tile(dofs, 12)); m['v'] += list(k1e.ravel())
            Qi += list(np.repeat(dofs, 3)); Qj += list(np.tile(pd, 12)); Qv += list(qe.ravel())
            Hi += list(np.repeat(pd, 3)); Hj += list(np.tile(pd, 3)); Hv += list(he.ravel())
        n_ = self.nu
        self.K = sp.csr_matrix((Kv, (Ki, Kj)), shape=(n_, n_))
        self.K1 = [sp.csr_matrix((m['v'], (m['i'], m['j'])), shape=(n_, n_)) for m in K1]
        self.Q = sp.csr_matrix((Qv, (Qi, Qj)), shape=(n_, npn))
        self.H = sp.csr_matrix((Hv, (Hi, Hj)), shape=(npn, npn))
        self.Bq = sp.csr_matrix((Bv, (Br, Bc)), shape=(4 * q, n_))
        self.wq, self.matq, self.nq = np.array(wq), np.array(matq), q

    def relaxation(self, a_mm, delta_mm, times):
        X = self.X; a = a_mm / 1000.0; d = delta_mm / 1000.0
        R, H = X[:, 0].max(), X[:, 1].max(); tol = 1e-9
        fixed = {}
        for n, (r, z) in enumerate(X):
            if r < tol or abs(r - R) < tol:
                fixed[2 * n] = 0.0
            if abs(z - H) < tol:
                fixed[2 * n] = 0.0; fixed[2 * n + 1] = 0.0
            if z < tol and r <= a + tol:
                fixed[2 * n + 1] = d
        pf = [self.pmap[n] for n, (r, z) in enumerate(X) if self.pmap[n] >= 0 and abs(r - R) < tol]
        ntot = self.nu + self.npn
        cu = np.array(sorted(fixed)); cp = np.array(sorted(pf)) + self.nu
        cons = np.concatenate([cu, cp]); val = np.zeros(ntot); val[cu] = [fixed[c] for c in cu]
        free = np.setdiff1d(np.arange(ntot), cons)
        punch = np.array([c for c in cu if fixed[c] != 0.0])
        tv = np.array([p['tv'] for p in self.props])
        g1q = np.array([p['G1'] for p in self.props])[self.matq]; tvq = tv[self.matq]
        u = np.zeros(self.nu); h = np.zeros((self.nq, 4)); eps_old = np.zeros((self.nq, 4))
        F = []; t_old = 0.0
        for t in times:
            dt = t - t_old
            am = np.exp(-dt / tv); gm = (1 - am) * tv / dt
            Kalg = self.K + sum(gm[m] * self.props[m]['G1'] * self.K1[m] for m in range(len(self.props)))
            A = sp.bmat([[Kalg, -self.Q], [-self.Q.T, -dt * self.H]]).tocsr()
            aq = np.exp(-dt / tvq); gq = (1 - aq) * tvq / dt
            hist = (aq[:, None] * h - gq[:, None] * eps_old) * (g1q * self.wq)[:, None]
            fh = -self.Bq.T @ (hist @ PD).ravel()
            b = np.zeros(ntot); b[:self.nu] = fh; b[self.nu:] = -self.Q.T @ u
            rhs = b - A @ val
            x = val.copy()
            x[free] = splu(A[free][:, free].tocsc()).solve(rhs[free])
            reac = A @ x - b
            F.append(2 * np.pi * reac[punch].sum())
            u = x[:self.nu]
            eps = (self.Bq @ u).reshape(-1, 4)
            h = aq[:, None] * h + gq[:, None] * (eps - eps_old)
            eps_old = eps; t_old = t
        return np.array(F)
