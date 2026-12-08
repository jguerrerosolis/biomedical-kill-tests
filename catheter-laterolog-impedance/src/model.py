"""
model.py - Axisymmetric electrical model of the perineural catheter with four rings.

Finite volumes in (r, z) coordinates, equivalent direct current (quasi-static,
1-10 kHz: displacement currents and electrode impedance are neglected; the
tetrapolar measurement removes the latter).

Geometry (mm, S/m):
- Insulating catheter of radius A_CAT along the axis, z <= 0; tip at z = 0.
- Four metal rings (20 µm layer under the catheter surface, high
  conductivity) of width W_EL, centred at ELEC_Z from the tip (negative z).
- Outer medium made of regions defined by the scenario: sheath (annulus next to the
  catheter), depot (ellipsoid), leak sheet (annulus along the catheter),
  tissue (isotropic or anisotropic with sigma_r != sigma_z) and infiltration (ellipsoid).
- Outer boundary at zero potential (r = R_MAX, z = ±Z_MAX).

Output: transfer matrix T[k, i] = mean potential of ring k when 1 A enters
through ring i and returns through the boundary. Any tetrapolar configuration follows
by superposition.

Observables: apparent conductivity sigma_a = Z_hom / Z of the three independent
tetrapolar configurations, with Z_hom calibrated in a homogeneous 1 S/m medium (as
the device would be calibrated in saline).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

A_CAT = 0.45          # catheter radius (mm); 20 G ~ 0.9 mm diameter
W_EL = 0.5            # width of each ring (mm)
ELEC_Z = np.array([-1.0, -2.5, -5.0, -10.0])   # ring centres from the tip (mm)
T_EL = 0.02           # thickness of the metal layer (mm)
SIG_INS = 1e-7        # insulator conductivity (S/m)
SIG_EL = 1e3          # metal conductivity in the model (S/m)
R_MAX = 150.0
Z_MAX = 200.0

# Independent tetrapolar configurations (indices 0-3): (current+, current-, voltage+, voltage-)
CONFIGS = [(0, 3, 1, 2),   # outer rings inject, inner rings measure (long Wenner)
           (0, 1, 2, 3),   # dipole-dipole near the tip
           (0, 2, 1, 3)]   # crossed
CONFIG_NAMES = ["C14-P23", "C12-P34", "C13-P24"]


def _graded(x0, x1, h0, growth, hmax):
    """Points from x0 to x1 with initial step h0 that grows geometrically."""
    pts = [x0]
    h = h0
    while pts[-1] < x1:
        pts.append(min(pts[-1] + h, x1))
        h = min(h * growth, hmax)
    return np.array(pts)


def build_grid(fine=1.0, elec_z=None):
    elec_z = ELEC_Z if elec_z is None else np.asarray(elec_z)
    """Cell faces in r and z. fine < 1 refines (for the convergence test)."""
    a = A_CAT
    r_in = np.linspace(0, a - T_EL, max(4, int(6 / fine)) + 1)
    r_el = np.linspace(a - T_EL, a, 3)
    r_near = np.arange(a, a + 0.6 + 1e-9, 0.01 * fine)
    r_far = _graded(r_near[-1], R_MAX, 0.01 * fine, 1.07, 4.0 * fine)
    rf = np.unique(np.round(np.concatenate([r_in, r_el, r_near, r_far]), 9))
    # z: fine (25 µm) between -11 and +1 mm, covering rings and tip; graded outwards
    zc = np.arange(-11.0, 1.0 + 1e-9, 0.025 * fine)
    z_up = _graded(1.0, Z_MAX, 0.025 * fine, 1.10, 4.0 * fine)
    z_dn = -_graded(11.0, Z_MAX, 0.025 * fine, 1.10, 4.0 * fine)[::-1]
    zf = np.unique(np.round(np.concatenate([z_dn, zc, z_up]), 9))
    # make ring edges and the tip fall on faces
    extra = np.concatenate([elec_z - W_EL / 2, elec_z + W_EL / 2, [0.0]])
    zf = np.unique(np.round(np.concatenate([zf, extra]), 9))
    return rf, zf


class Grid:
    def __init__(self, fine=1.0, elec_z=None):
        self.elec_z = ELEC_Z if elec_z is None else np.asarray(elec_z)
        self.rf, self.zf = build_grid(fine, self.elec_z)
        self.rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        self.nr, self.nz = len(self.rc), len(self.zc)
        self.R, self.Z = np.meshgrid(self.rc, self.zc, indexing="ij")
        self.dr = np.diff(self.rf)
        self.dz = np.diff(self.zf)
        self.vol = np.pi * (self.rf[1:] ** 2 - self.rf[:-1] ** 2)[:, None] * self.dz[None, :]
        a = A_CAT
        self.cath = (self.R < a) & (self.Z < 0)
        self.elec = []
        for zc in self.elec_z:
            m = (self.R > a - T_EL) & (self.R < a) & (np.abs(self.Z - zc) < W_EL / 2)
            self.elec.append(m)


def assemble(g, sr, sz):
    """Conductance matrix (mm, S/m -> S·mm; potentials in V with I in A·mm^-1... it is
    normalised at the end with the calibration, so the units cancel)."""
    nr, nz = g.nr, g.nz
    idx = np.arange(nr * nz).reshape(nr, nz)
    rows, cols, vals = [], [], []
    diag = np.zeros((nr, nz))
    # inner radial faces: between i and i+1
    rface = g.rf[1:-1]
    r_i, r_ip = g.rc[:-1], g.rc[1:]
    # half-cell resistance in a cylinder: ln(r2/r1) / (2 pi sigma dz)
    Rh1 = np.log(rface / r_i)[:, None] / (2 * np.pi * sr[:-1, :] * g.dz[None, :])
    Rh2 = np.log(r_ip / rface)[:, None] / (2 * np.pi * sr[1:, :] * g.dz[None, :])
    G = 1.0 / (Rh1 + Rh2)
    i0, i1 = idx[:-1, :].ravel(), idx[1:, :].ravel()
    rows += [i0, i1]; cols += [i1, i0]; vals += [-G.ravel(), -G.ravel()]
    diag[:-1, :] += G; diag[1:, :] += G
    # boundary r = R_MAX at zero potential
    Rb = np.log(g.rf[-1] / g.rc[-1]) / (2 * np.pi * sr[-1, :] * g.dz)
    diag[-1, :] += 1.0 / Rb
    # inner axial faces
    area = np.pi * (g.rf[1:] ** 2 - g.rf[:-1] ** 2)
    hz1 = (g.zf[1:-1] - g.zc[:-1])
    hz2 = (g.zc[1:] - g.zf[1:-1])
    Rz = hz1[None, :] / (sz[:, :-1] * area[:, None]) + hz2[None, :] / (sz[:, 1:] * area[:, None])
    Gz = 1.0 / Rz
    j0, j1 = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    rows += [j0, j1]; cols += [j1, j0]; vals += [-Gz.ravel(), -Gz.ravel()]
    diag[:, :-1] += Gz; diag[:, 1:] += Gz
    # boundaries z = ±Z_MAX
    diag[:, 0] += 1.0 / ((g.zc[0] - g.zf[0]) / (sz[:, 0] * area))
    diag[:, -1] += 1.0 / ((g.zf[-1] - g.zc[-1]) / (sz[:, -1] * area))
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
    M = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nr * nz, nr * nz))
    return M


def in_ellipsoid(g, zc, rr, rz, nsub=4):
    """Fraction of each cell inside the ellipsoid (nsub x nsub subsampling), so that
    the edge does not depend on the mesh."""
    f = np.zeros((g.nr, g.nz))
    u = (np.arange(nsub) + 0.5) / nsub
    for a in u:
        rr_s = (g.rf[:-1] + a * g.dr)[:, None]
        for b in u:
            zz_s = (g.zf[:-1] + b * g.dz)[None, :]
            f += ((rr_s / rr) ** 2 + ((zz_s - zc) / rz) ** 2 <= 1.0)
    return f / nsub ** 2


def band(g, r0, r1, z0, z1):
    """Fraction of each cell inside the annulus r0 <= r < r1, z0 <= z <= z1 (exact)."""
    fr = np.clip(np.minimum(g.rf[1:], r1) - np.maximum(g.rf[:-1], r0), 0, None) / g.dr
    fz = np.clip(np.minimum(g.zf[1:], z1) - np.maximum(g.zf[:-1], z0), 0, None) / g.dz
    return fr[:, None] * fz[None, :]


def _mix(sr, sz, f, sig, radial_layer=False):
    """Mixing by fraction. In annuli (layers in series in r) sigma_r is mixed harmonically."""
    if radial_layer:
        sr[:] = 1.0 / ((1 - f) / sr + f / sig)
    else:
        sr[:] = (1 - f) * sr + f * sig
    sz[:] = (1 - f) * sz + f * sig


def conductivity(g, s):
    """Map (sigma_r, sigma_z) from the scenario dictionary s.

    Keys:
      tissue_r, tissue_z    tissue conductivity (radial, axial)
      fluid                 fluid conductivity (mixed anaesthetic)
      depot                 None or (z_centre, semi_axis_r, semi_axis_z) in mm
      infil                 None or (z_centre, semi_axis_r, semi_axis_z, sigma_infiltrated)
      leak                  None or (thickness_mm, z_from, z_to): fluid annulus next
                            to the sheath, along the catheter
      sheath                (thickness_mm, sigma) annulus next to the catheter, only where there is catheter
      channel               None or (z_from, z_to): fluid channel of radius A_CAT
                            ahead of the tip (track left by the catheter as it withdrew)
    """
    sr = np.full((g.nr, g.nz), float(s["tissue_r"]))
    sz = np.full((g.nr, g.nz), float(s["tissue_z"]))
    if s.get("infil") is not None:
        zc, rr, rz, sig = s["infil"]
        _mix(sr, sz, in_ellipsoid(g, zc, rr, rz), sig)
    if s.get("depot") is not None:
        zc, rr, rz = s["depot"]
        _mix(sr, sz, in_ellipsoid(g, zc, rr, rz), s["fluid"])
    if s.get("channel") is not None:
        z0, z1 = s["channel"]
        _mix(sr, sz, band(g, 0.0, A_CAT, z0, z1), s["fluid"])
    ts, ss = s.get("sheath", (0.0, 1.0))
    if s.get("leak") is not None:
        tl, z0, z1 = s["leak"]
        _mix(sr, sz, band(g, A_CAT + ts, A_CAT + ts + tl, z0, z1), s["fluid"], radial_layer=True)
    if ts > 0:
        _mix(sr, sz, band(g, A_CAT, A_CAT + ts, -np.inf, 0.0), ss, radial_layer=True)
    sr[g.cath] = SIG_INS; sz[g.cath] = SIG_INS
    for m in g.elec:
        sr[m] = SIG_EL; sz[m] = SIG_EL
    return sr, sz


def transfer(g, sr, sz):
    """T[k, i]: mean potential of ring k with 1 unit of current in ring i."""
    M = assemble(g, sr, sz)
    lu = spla.splu(M)
    n = g.nr * g.nz
    B = np.zeros((n, 4))
    for i, m in enumerate(g.elec):
        w = g.vol * m
        B[:, i] = (w / w.sum()).ravel()
    X = lu.solve(B)
    T = np.zeros((4, 4))
    for k, m in enumerate(g.elec):
        w = (g.vol * m).ravel()
        T[k, :] = (w @ X) / w.sum()
    return T


def config_Z(T):
    out = []
    for (p, q, m, n) in CONFIGS:
        out.append((T[m, p] - T[m, q]) - (T[n, p] - T[n, q]))
    return np.array(out)


_CAL = {}


def calibration(g):
    key = id(g)
    if key not in _CAL:
        s = dict(tissue_r=1.0, tissue_z=1.0, fluid=1.0, depot=None, sheath=(0.0, 1.0))
        _CAL[key] = config_Z(transfer(g, *conductivity(g, s)))
    return _CAL[key]


def apparent(g, s):
    """Apparent conductivities (S/m) of the three configurations."""
    Z = config_Z(transfer(g, *conductivity(g, s)))
    return calibration(g) / Z
