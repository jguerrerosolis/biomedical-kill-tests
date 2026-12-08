"""
modelo.py - Modelo eléctrico axisimétrico del catéter perineural con cuatro anillos.

Volúmenes finitos en coordenadas (r, z), corriente continua equivalente (cuasiestático,
1-10 kHz: se desprecian corrientes de desplazamiento y la impedancia de electrodo, que
la medida tetrapolar elimina).

Geometría (mm, S/m):
- Catéter aislante de radio A_CAT a lo largo del eje, z <= 0; punta en z = 0.
- Cuatro anillos metálicos (capa de 20 µm bajo la superficie del catéter, alta
  conductividad) de ancho W_EL, centrados a ELEC_Z de la punta (z negativos).
- Medio exterior por regiones que define el escenario: vaina (corona junto al
  catéter), depósito (elipsoide), lámina de fuga (corona a lo largo del catéter),
  tejido (isótropo o anisótropo con sigma_r != sigma_z) e infiltración (elipsoide).
- Contorno exterior a potencial cero (r = R_MAX, z = ±Z_MAX).

Salida: matriz de transferencia T[k, i] = potencial medio del anillo k cuando entra
1 A por el anillo i y vuelve por el contorno. Cualquier configuración tetrapolar sale
por superposición.

Observables: conductividad aparente sigma_a = Z_hom / Z de las tres configuraciones
tetrapolares independientes, con Z_hom calibrada en medio homogéneo de 1 S/m (igual
que se calibraría el aparato en suero).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

A_CAT = 0.45          # radio del catéter (mm); 20 G ~ 0,9 mm de diámetro
W_EL = 0.5            # ancho de cada anillo (mm)
ELEC_Z = np.array([-1.0, -2.5, -5.0, -10.0])   # centros de los anillos desde la punta (mm)
T_EL = 0.02           # grosor de la capa metálica (mm)
SIG_INS = 1e-7        # conductividad del aislante (S/m)
SIG_EL = 1e3          # conductividad del metal en el modelo (S/m)
R_MAX = 150.0
Z_MAX = 200.0

# Configuraciones tetrapolares independientes (índices 0-3): (corriente+, corriente-, tensión+, tensión-)
CONFIGS = [(0, 3, 1, 2),   # externos inyectan, internos miden (Wenner largo)
           (0, 1, 2, 3),   # dipolo-dipolo cercano a la punta
           (0, 2, 1, 3)]   # cruzada
CONFIG_NAMES = ["C14-P23", "C12-P34", "C13-P24"]


def _graded(x0, x1, h0, growth, hmax):
    """Puntos desde x0 hasta x1 con paso inicial h0 que crece geométricamente."""
    pts = [x0]
    h = h0
    while pts[-1] < x1:
        pts.append(min(pts[-1] + h, x1))
        h = min(h * growth, hmax)
    return np.array(pts)


def build_grid(fine=1.0, elec_z=None):
    elec_z = ELEC_Z if elec_z is None else np.asarray(elec_z)
    """Caras de las celdas en r y z. fine < 1 refina (para la prueba de convergencia)."""
    a = A_CAT
    r_in = np.linspace(0, a - T_EL, max(4, int(6 / fine)) + 1)
    r_el = np.linspace(a - T_EL, a, 3)
    r_near = np.arange(a, a + 0.6 + 1e-9, 0.01 * fine)
    r_far = _graded(r_near[-1], R_MAX, 0.01 * fine, 1.07, 4.0 * fine)
    rf = np.unique(np.round(np.concatenate([r_in, r_el, r_near, r_far]), 9))
    # z: fino (25 µm) entre -11 y +1 mm, que cubre anillos y punta; gradual hacia fuera
    zc = np.arange(-11.0, 1.0 + 1e-9, 0.025 * fine)
    z_up = _graded(1.0, Z_MAX, 0.025 * fine, 1.10, 4.0 * fine)
    z_dn = -_graded(11.0, Z_MAX, 0.025 * fine, 1.10, 4.0 * fine)[::-1]
    zf = np.unique(np.round(np.concatenate([z_dn, zc, z_up]), 9))
    # que los bordes de anillos y la punta caigan en caras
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
    """Matriz de conductancias (mm, S/m -> S·mm; potenciales en V con I en A·mm^-1... se
    normaliza al final con la calibración, así que las unidades se cancelan)."""
    nr, nz = g.nr, g.nz
    idx = np.arange(nr * nz).reshape(nr, nz)
    rows, cols, vals = [], [], []
    diag = np.zeros((nr, nz))
    # caras radiales internas: entre i e i+1
    rface = g.rf[1:-1]
    r_i, r_ip = g.rc[:-1], g.rc[1:]
    # resistencia de media celda en cilindro: ln(r2/r1) / (2 pi sigma dz)
    Rh1 = np.log(rface / r_i)[:, None] / (2 * np.pi * sr[:-1, :] * g.dz[None, :])
    Rh2 = np.log(r_ip / rface)[:, None] / (2 * np.pi * sr[1:, :] * g.dz[None, :])
    G = 1.0 / (Rh1 + Rh2)
    i0, i1 = idx[:-1, :].ravel(), idx[1:, :].ravel()
    rows += [i0, i1]; cols += [i1, i0]; vals += [-G.ravel(), -G.ravel()]
    diag[:-1, :] += G; diag[1:, :] += G
    # contorno r = R_MAX a potencial cero
    Rb = np.log(g.rf[-1] / g.rc[-1]) / (2 * np.pi * sr[-1, :] * g.dz)
    diag[-1, :] += 1.0 / Rb
    # caras axiales internas
    area = np.pi * (g.rf[1:] ** 2 - g.rf[:-1] ** 2)
    hz1 = (g.zf[1:-1] - g.zc[:-1])
    hz2 = (g.zc[1:] - g.zf[1:-1])
    Rz = hz1[None, :] / (sz[:, :-1] * area[:, None]) + hz2[None, :] / (sz[:, 1:] * area[:, None])
    Gz = 1.0 / Rz
    j0, j1 = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    rows += [j0, j1]; cols += [j1, j0]; vals += [-Gz.ravel(), -Gz.ravel()]
    diag[:, :-1] += Gz; diag[:, 1:] += Gz
    # contornos z = ±Z_MAX
    diag[:, 0] += 1.0 / ((g.zc[0] - g.zf[0]) / (sz[:, 0] * area))
    diag[:, -1] += 1.0 / ((g.zf[-1] - g.zc[-1]) / (sz[:, -1] * area))
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(diag.ravel())
    M = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nr * nz, nr * nz))
    return M


def in_ellipsoid(g, zc, rr, rz, nsub=4):
    """Fracción de cada celda dentro del elipsoide (submuestreo nsub x nsub), para que
    el borde no dependa de la malla."""
    f = np.zeros((g.nr, g.nz))
    u = (np.arange(nsub) + 0.5) / nsub
    for a in u:
        rr_s = (g.rf[:-1] + a * g.dr)[:, None]
        for b in u:
            zz_s = (g.zf[:-1] + b * g.dz)[None, :]
            f += ((rr_s / rr) ** 2 + ((zz_s - zc) / rz) ** 2 <= 1.0)
    return f / nsub ** 2


def band(g, r0, r1, z0, z1):
    """Fracción de cada celda dentro de la corona r0 <= r < r1, z0 <= z <= z1 (exacta)."""
    fr = np.clip(np.minimum(g.rf[1:], r1) - np.maximum(g.rf[:-1], r0), 0, None) / g.dr
    fz = np.clip(np.minimum(g.zf[1:], z1) - np.maximum(g.zf[:-1], z0), 0, None) / g.dz
    return fr[:, None] * fz[None, :]


def _mix(sr, sz, f, sig, radial_layer=False):
    """Mezcla por fracción. En coronas (capas en serie en r) sigma_r se mezcla en armónico."""
    if radial_layer:
        sr[:] = 1.0 / ((1 - f) / sr + f / sig)
    else:
        sr[:] = (1 - f) * sr + f * sig
    sz[:] = (1 - f) * sz + f * sig


def conductivity(g, s):
    """Mapa (sigma_r, sigma_z) a partir del diccionario de escenario s.

    Claves:
      tissue_r, tissue_z    conductividad del tejido (radial, axial)
      fluid                 conductividad del líquido (anestésico mezclado)
      depot                 None o (z_centro, semieje_r, semieje_z) en mm
      infil                 None o (z_centro, semieje_r, semieje_z, sigma_infiltrado)
      leak                  None o (grosor_mm, z_desde, z_hasta): corona de líquido junto
                            a la vaina, a lo largo del catéter
      sheath                (grosor_mm, sigma) corona junto al catéter, solo donde hay catéter
      channel               None o (z_desde, z_hasta): canal de líquido de radio A_CAT
                            delante de la punta (trayecto que dejó el catéter al retirarse)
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
    """T[k, i]: potencial medio del anillo k con 1 unidad de corriente en el anillo i."""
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
    """Conductividades aparentes (S/m) de las tres configuraciones."""
    Z = config_Z(transfer(g, *conductivity(g, s)))
    return calibration(g) / Z
