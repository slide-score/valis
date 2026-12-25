"""Colour space conversions used by VALIS, implemented with numpy only.

This module replaces the few parts of `colour-science <https://www.colour-science.org>`_
that VALIS used. It reproduces colour-science 0.4.6 for these calls:

* ``convert(a, source, target)``, i.e. ``colour.convert``, between "sRGB",
  "CIE XYZ", "RGB" (linear sRGB), "CAM16UCS", "Jzazbz", "Hunter Lab",
  "Oklab" and "IHLS". Names are case-insensitive, as in ``colour.convert``.
* ``Jab_to_JCh``, i.e. ``colour.models.Jab_to_JCh``
* ``RGB_to_IHLS``, i.e. ``colour.models.RGB_to_IHLS``
* ``polar_to_cartesian``, i.e. ``colour.algebra.polar_to_cartesian``

``convert`` follows the same path through the same intermediate spaces as
``colour.convert`` and uses the same defaults:

* the '1' domain-range scale, so sRGB and CIE XYZ are in 0-1, and CAM16-UCS
  J' is in 0-1 (colour's 0-100 values divided by 100);
* sRGB is decoded and encoded with the piecewise sRGB EOTF, using the
  IEC 61966-2-1 RGB <-> XYZ matrices, followed by colour's CAT02 adaptation
  between the sRGB whitepoint and the D65 illuminant. Those are the same, so
  that matrix is the identity up to ~1e-16, but it is applied to match colour;
* CAM16 viewing conditions: whitepoint D65 (CIE 1931 2 degree), L_A = 64 / pi * 0.2
  cd/m^2, Y_b = 20, "Average" surround (F=1, c=0.69, N_c=1), illuminant not
  discounted. CAM16-UCS uses the Li et al. (2017) CAM02-UCS coefficients
  (K_L=1, c_1=0.007, c_2=0.0228);
* Jzazbz takes CIE XYZ in the '1' scale directly as absolute luminance
  (colour does not rescale it), Safdar et al. (2017) constants;
* Hunter Lab uses the D65 Hunter whitepoint (95.02, 100, 108.82) and
  K_ab = (172.3, 67.2);
* "IHLS" via ``convert`` goes sRGB -> CIE XYZ -> linear RGB -> IHLS, so the
  sRGB values are decoded first. ``RGB_to_IHLS`` works on the values it is given.

Unlike ``colour.convert``, nothing here changes global state, so the
functions are thread-safe.
"""

import contextlib

import numpy as np

__all__ = ["convert", "Jab_to_JCh", "RGB_to_IHLS", "polar_to_cartesian",
           "suppress_warnings", "SUPPORTED_SPACES"]

_EPSILON = np.finfo(np.double).eps

# sRGB (IEC 61966-2-1) #
_M_RGB_TO_XYZ = np.array([[0.4124, 0.3576, 0.1805],
                          [0.2126, 0.7152, 0.0722],
                          [0.0193, 0.1192, 0.9505]])
_M_XYZ_TO_RGB = np.array([[3.2406, -1.5372, -0.4986],
                          [-0.9689, 1.8758, 0.0415],
                          [0.0557, -0.204, 1.057]])
_SRGB_V_THRESH = 0.0031308 * 12.92
# colour's CAT02 matrix from the sRGB whitepoint to the D65 illuminant (same in both directions)
_M_CAT = np.array([[0.9999999999999999, -1.43982048506075e-16, 0.0],
                   [4.0576266305270003e-17, 1.0000000000000002, 0.0],
                   [-1.3010426069826053e-18, 0.0, 1.0]])


def _spow(a, p):
    """colour.algebra.spow: sign(a) * |a|^p"""
    return np.copysign(np.abs(a) ** p, a)


def _sdiv(a, b):
    """colour.algebra.sdiv in its default 'Ignore Zero Conversion' mode"""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(a / b, nan=0, posinf=0, neginf=0)


# The conversions below work on channel-first (3, N) arrays, which is much
# faster than numpy operations on the strided channels of (..., 3) arrays.

def _matvec(m, x):
    """Multiply each column of the (3, N) array `x` by matrix `m`

    Sums the products in the same order as np.matmul does for colour's
    (..., 3, 3) @ (..., 3, 1) products, i.e. (m0 x0 + m2 x2) + m1 x1, so the
    results are bit-identical.
    """
    out = np.empty_like(x)
    tmp = np.empty_like(x[0])
    for i in range(3):
        o = out[i]
        np.multiply(m[i, 0], x[0], out=o)
        np.multiply(m[i, 2], x[2], out=tmp)
        o += tmp
        np.multiply(m[i, 1], x[1], out=tmp)
        o += tmp
    return out


def _matvec1(m, v):
    """colour.algebra.vecmul for a single vector"""
    return np.matmul(m, np.asarray(v, dtype=np.float64)[..., None]).squeeze(-1)


# The functions on the per-pixel path use in-place operations to avoid
# allocating large temporaries. They compute the same values as the
# expressions in their comments, which are the ones colour uses.

def _spow_new(a, p):
    """_spow(a, p) into a new array"""
    r = np.abs(a)
    np.power(r, p, out=r)
    return np.copysign(r, a, out=r)


def _eotf_sRGB(V):
    # np.where(_SRGB_V_THRESH >= V, V / 12.92, _spow((V + 0.055) / 1.055, 2.4))
    x = V + 0.055
    x /= 1.055
    L = _spow_new(x, 2.4)
    np.divide(V, 12.92, out=L, where=_SRGB_V_THRESH >= V)
    return L


def _eotf_inverse_sRGB(L):
    # np.where(L <= 0.0031308, L * 12.92, 1.055 * _spow(L, 1 / 2.4) - 0.055)
    V = _spow_new(L, 1 / 2.4)
    V *= 1.055
    V -= 0.055
    np.multiply(L, 12.92, out=V, where=L <= 0.0031308)
    return V


def _linRGB_to_XYZ(rgb):
    return _matvec(_M_CAT, _matvec(_M_RGB_TO_XYZ, rgb))


def _XYZ_to_linRGB(xyz):
    return _matvec(_M_XYZ_TO_RGB, _matvec(_M_CAT, xyz))


def _sRGB_to_XYZ(rgb):
    return _linRGB_to_XYZ(_eotf_sRGB(rgb))


def _XYZ_to_sRGB(xyz):
    return _eotf_inverse_sRGB(_XYZ_to_linRGB(xyz))


# CAM16 with colour.convert's default sRGB viewing conditions #
_M_16 = np.array([[0.401288, 0.650173, -0.051461],
                  [-0.250268, 1.204414, 0.045854],
                  [-0.002079, 0.048952, 0.953127]])
_M_16_INV = np.linalg.inv(_M_16)

# Constants are computed with numpy scalars, as in colour, so they are bit-identical
_XYZ_W = np.array([0.9504559270516715, 1.0, 1.0890577507598784]) * 100
_Y_W = _XYZ_W[1]
_L_A = np.float64(64 / np.pi * 0.2)
_Y_B = np.float64(20)
_F, _C, _N_C = 1.0, 0.69, 1.0


def _luminance_level_adaptation_factor(L_A):
    k = 1 / (5 * L_A + 1)
    k4 = k**4
    return 0.2 * k4 * (5 * L_A) + 0.1 * (1 - k4) ** 2 * _spow(5 * L_A, 1 / 3)


def _cam_compress_forward(RGB, F_L):
    # F_L_RGB = _spow(F_L * np.absolute(RGB) / 100, 0.42)
    # (400 * np.sign(RGB) * F_L_RGB) / (27.13 + F_L_RGB) + 0.1
    F_L_RGB = np.absolute(RGB)
    F_L_RGB *= F_L
    F_L_RGB /= 100
    np.power(F_L_RGB, 0.42, out=F_L_RGB)  # base >= 0, so same as _spow
    out = np.sign(RGB)
    out *= 400
    out *= F_L_RGB
    F_L_RGB += 27.13
    out /= F_L_RGB
    out += 0.1
    return out


def _cam_compress_inverse(RGB, F_L):
    # d = RGB - 0.1
    # np.sign(d) * 100 / F_L * _spow((27.13 * abs(d)) / (400 - abs(d)), 1 / 0.42)
    d = RGB - 0.1
    abs_d = np.absolute(d)
    x = abs_d * 27.13
    np.subtract(400, abs_d, out=abs_d)
    x /= abs_d
    p = _spow_new(x, 1 / 0.42)
    out = np.sign(d, out=d)
    out *= 100
    out /= F_L
    out *= p
    return out


_RGB_W = _matvec1(_M_16, _XYZ_W)
_D = np.clip(_F * (1 - (1 / 3.6) * np.exp((-_L_A - 42) / 92)), 0, 1)
_N = _Y_B / _Y_W
_F_L = _luminance_level_adaptation_factor(_L_A)
_N_BB = _N_CB = 0.725 * _spow(1 / _N, 0.2)
_Z = 1.48 + np.sqrt(_N)
_D_RGB = _D * _Y_W / _RGB_W + 1 - _D
_RGB_AW = _cam_compress_forward(_D_RGB * _RGB_W, _F_L)
_D_RGB_COL = _D_RGB[:, None]
_A_W = (2 * _RGB_AW[0] + _RGB_AW[1] + (1 / 20) * _RGB_AW[2] - 0.305) * _N_BB
_F_L_4 = _spow(_F_L, 0.25)
_CHROMA_K = _spow(1.64 - 0.29**_N, 0.73)

_M_POST_ADAPTATION = np.array([[460, 451, 288],
                               [460, -891, -261],
                               [460, -220, -6300]], dtype=np.float64)

# CAM16-UCS (Li et al. 2017), "CAM02-UCS" coefficients #
_UCS_C1, _UCS_C2 = 0.007, 0.0228


def _XYZ_to_CAM16UCS(xyz):
    XYZ = xyz * 100
    RGB = _matvec(_M_16, XYZ)
    RGB_a = _cam_compress_forward(_D_RGB_COL * RGB, _F_L)
    Ra, Ga, Ba = RGB_a[0], RGB_a[1], RGB_a[2]
    a = Ra - 12 * Ga / 11 + Ba / 11
    b = (Ra + Ga - 2 * Ba) / 9
    h = np.degrees(np.arctan2(b, a)) % 360
    e_t = 1 / 4 * (np.cos(2 + h * np.pi / 180) + 3.8)
    A = (2 * Ra + Ga + (1 / 20) * Ba - 0.305) * _N_BB
    J = 100 * _spow(_sdiv(A, _A_W), _C * _Z)
    t = ((50000 / 13) * _N_C * _N_CB) * _sdiv(e_t * _spow(a**2 + b**2, 0.5), Ra + Ga + 21 * Ba / 20)
    C = _spow(t, 0.9) * _spow(J / 100, 0.5) * _CHROMA_K
    M = C * _F_L_4
    # XYZ_to_CAM16 returns J / 100, M / 100, h / 360, which JMh_CAM16_to_UCS_Li2017 scales back
    J = J / 100 * 100
    M = M / 100 * 100
    h = h / 360 * 360

    J_p = ((1 + 100 * _UCS_C1) * J) / (1 + _UCS_C1 * J)
    M_p = (1 / _UCS_C2) * np.log1p(_UCS_C2 * M)
    hr = np.radians(h)
    return np.stack([J_p, M_p * np.cos(hr), M_p * np.sin(hr)], axis=0) / 100


def _opponent_colour_dimensions_inverse(P_1, P_2, P_3, h):
    hr = np.radians(h)
    sin_hr = np.sin(hr)
    cos_hr = np.cos(hr)
    cos_hr_sin_hr = _sdiv(cos_hr, sin_hr)
    sin_hr_cos_hr = _sdiv(sin_hr, cos_hr)
    P_4 = _sdiv(P_1, sin_hr)
    P_5 = _sdiv(P_1, cos_hr)
    n = P_2 * (2 + P_3) * (460 / 1403)
    # NaN hues fall in neither case and keep a = b = 0, as in colour
    sin_ge_cos = np.abs(sin_hr) >= np.abs(cos_hr)
    sin_lt_cos = np.abs(sin_hr) < np.abs(cos_hr)
    with np.errstate(divide="ignore", invalid="ignore"):
        b_s = n / (P_4 + (2 + P_3) * (220 / 1403) * cos_hr_sin_hr - (27 / 1403) + P_3 * (6300 / 1403))
        a_c = n / (P_5 + (2 + P_3) * (220 / 1403) - ((27 / 1403) - P_3 * (6300 / 1403)) * sin_hr_cos_hr)
    a = np.where(sin_ge_cos, b_s * cos_hr_sin_hr, np.where(sin_lt_cos, a_c, 0))
    b = np.where(sin_ge_cos, b_s, np.where(sin_lt_cos, a_c * sin_hr_cos_hr, 0))
    return a, b


def _CAM16UCS_to_XYZ(jab):
    Jab = jab * 100
    J_p, a_p, b_p = Jab[0], Jab[1], Jab[2]
    J = -J_p / (_UCS_C1 * J_p - 1 - 100 * _UCS_C1)
    M_p = np.hypot(a_p, b_p)
    h = np.degrees(np.arctan2(b_p, a_p)) % 360
    M = np.expm1(M_p / (1 / _UCS_C2)) / _UCS_C2
    # UCS_Li2017_to_JMh_CAM16 returns J / 100, M / 100, h / 360, which CAM16_to_XYZ scales back
    J = J / 100 * 100
    M = M / 100 * 100
    h = h / 360 * 360

    C = M / _F_L_4
    t = _spow(C / (np.sqrt(np.maximum(J, _EPSILON) / 100) * _CHROMA_K), 1 / 0.9)
    e_t = 1 / 4 * (np.cos(2 + h * np.pi / 180) + 3.8)
    A = _A_W * _spow(J / 100, 1 / (_C * _Z))
    P_1 = _sdiv((50000 / 13) * _N_C * _N_CB * e_t, t)
    P_2 = A / _N_BB + 0.305
    P_3 = 21 / 20
    a, b = _opponent_colour_dimensions_inverse(P_1, P_2, P_3, h)
    t_nonzero = np.where(t == 0, 0, 1)
    a = a * t_nonzero
    b = b * t_nonzero
    RGB_a = _matvec(_M_POST_ADAPTATION, np.stack([P_2, a, b], axis=0)) / 1403
    RGB = _cam_compress_inverse(RGB_a, _F_L) / _D_RGB_COL
    return _matvec(_M_16_INV, RGB) / 100


# Jzazbz (Safdar et al. 2017) #
_JZ_B, _JZ_G, _JZ_D, _JZ_D0 = 1.15, 0.66, -0.56, 1.6295499532821566 * 10**-11
_PQ_M1 = 2610 / 4096 * (1 / 4)
_PQ_M2 = 1.7 * 2523 / 2**5
_PQ_C1 = 3424 / 4096
_PQ_C2 = 2413 / 4096 * 32
_PQ_C3 = 2392 / 4096 * 32
_M_JZ_XYZ_TO_LMS = np.array([[0.41478972, 0.579999, 0.0146480],
                             [-0.2015100, 1.120649, 0.0531008],
                             [-0.0166008, 0.264800, 0.6684799]])
_M_JZ_LMS_TO_XYZ = np.linalg.inv(_M_JZ_XYZ_TO_LMS)
_M_JZ_LMS_P_TO_IZAZBZ = np.array([[0.500000, 0.500000, 0.000000],
                                  [3.524000, -4.066708, 0.542708],
                                  [0.199076, 1.096799, -1.295875]])
_M_JZ_IZAZBZ_TO_LMS_P = np.linalg.inv(_M_JZ_LMS_P_TO_IZAZBZ)


def _XYZ_to_Jzazbz(xyz):
    X, Y, Z = xyz[0], xyz[1], xyz[2]
    X_p = _JZ_B * X - (_JZ_B - 1) * Z
    Y_p = _JZ_G * Y - (_JZ_G - 1) * X
    LMS = _matvec(_M_JZ_XYZ_TO_LMS, np.stack([X_p, Y_p, Z], axis=0))
    Y_pq = _spow(LMS / 10000, _PQ_M1)
    LMS_p = _spow((_PQ_C1 + _PQ_C2 * Y_pq) / (_PQ_C3 * Y_pq + 1), _PQ_M2)
    Izazbz = _matvec(_M_JZ_LMS_P_TO_IZAZBZ, LMS_p)
    I_z = Izazbz[0]
    J_z = ((1 + _JZ_D) * I_z) / (1 + _JZ_D * I_z) - _JZ_D0
    return np.stack([J_z, Izazbz[1], Izazbz[2]], axis=0)


def _Jzazbz_to_XYZ(jzazbz):
    J_z = jzazbz[0]
    I_z = (J_z + _JZ_D0) / (1 + _JZ_D - _JZ_D * (J_z + _JZ_D0))
    LMS_p = _matvec(_M_JZ_IZAZBZ_TO_LMS_P, np.stack([I_z, jzazbz[1], jzazbz[2]], axis=0))
    V_p = _spow(LMS_p, 1 / _PQ_M2)
    n = np.maximum(0, V_p - _PQ_C1)
    LMS = 10000 * _spow(n / (_PQ_C2 - _PQ_C3 * V_p), 1 / _PQ_M1)
    XYZ_p = _matvec(_M_JZ_LMS_TO_XYZ, LMS)
    X_p, Y_p, Z_p = XYZ_p[0], XYZ_p[1], XYZ_p[2]
    X = (X_p + (_JZ_B - 1) * Z_p) / _JZ_B
    Y = (Y_p + (_JZ_G - 1) * X) / _JZ_G
    return np.stack([X, Y, Z_p], axis=0)


# Hunter Lab, D65 #
# colour.convert passes XYZ_n / 100, which XYZ_to_Hunter_Lab scales back by 100
_HUNTER_XYZ_N = np.array([95.02, 100.0, 108.82]) / 100 * 100
_HUNTER_K_AB = np.array([172.3, 67.2])


def _XYZ_to_Hunter_Lab(xyz):
    XYZ = xyz * 100
    X_n, Y_n, Z_n = _HUNTER_XYZ_N
    K_a, K_b = _HUNTER_K_AB
    Y_Y_n = XYZ[1] / Y_n
    sqrt_Y_Y_n = np.sqrt(Y_Y_n)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = K_a * ((XYZ[0] / X_n - Y_Y_n) / sqrt_Y_Y_n)
        b = K_b * ((Y_Y_n - XYZ[2] / Z_n) / sqrt_Y_Y_n)
    return np.stack([100 * sqrt_Y_Y_n, a, b], axis=0) / 100


def _Hunter_Lab_to_XYZ(lab):
    Lab = lab * 100
    X_n, Y_n, Z_n = _HUNTER_XYZ_N
    K_a, K_b = _HUNTER_K_AB
    L_100 = Lab[0] / 100
    L_100_2 = L_100**2
    Y = L_100_2 * Y_n
    X = ((Lab[1] / K_a) * L_100 + L_100_2) * X_n
    Z = -((Lab[2] / K_b) * L_100 - L_100_2) * Z_n
    return np.stack([X, Y, Z], axis=0) / 100


# Oklab #
_M_OK_XYZ_TO_LMS = np.array([[0.8189330101, 0.3618667424, -0.1288597137],
                             [0.0329845436, 0.9293118715, 0.0361456387],
                             [0.0482003018, 0.2643662691, 0.6338517070]])
_M_OK_LMS_TO_XYZ = np.linalg.inv(_M_OK_XYZ_TO_LMS)
_M_OK_LMS_TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                             [1.9779984951, -2.4285922050, 0.4505937099],
                             [0.0259040371, 0.7827717662, -0.8086757660]])
_M_OK_LAB_TO_LMS = np.linalg.inv(_M_OK_LMS_TO_LAB)


def _XYZ_to_Oklab(xyz):
    return _matvec(_M_OK_LMS_TO_LAB, _spow(_matvec(_M_OK_XYZ_TO_LMS, xyz), 1 / 3))


def _Oklab_to_XYZ(lab):
    return _matvec(_M_OK_LMS_TO_XYZ, _spow(_matvec(_M_OK_LAB_TO_LMS, lab), 3))


# IHLS (Hanbury 2003) #
_M_RGB_TO_YC1C2 = np.array([[0.2126, 0.7152, 0.0722],
                            [1, -0.5, -0.5],
                            [0, -np.sqrt(3) / 2, np.sqrt(3) / 2]])
_M_YC1C2_TO_RGB = np.linalg.inv(_M_RGB_TO_YC1C2)


def _RGB_to_IHLS(RGB):
    R, G, B = RGB[..., 0], RGB[..., 1], RGB[..., 2]
    # np.matmul as in colour: hue jumps where C_1 is exactly 0, so the rounding has to match
    YC = np.matmul(_M_RGB_TO_YC1C2, RGB[..., None]).squeeze(-1)
    Y, C_1, C_2 = YC[..., 0], YC[..., 1], YC[..., 2]
    C = np.hypot(C_1, C_2)
    C_1_C = _sdiv(C_1, C)
    arcos_C_1_C_2 = np.zeros(C_1_C.shape)
    nz = C_1_C != 0
    arcos_C_1_C_2[nz] = np.arccos(C_1_C[nz])
    H = np.where(C_2 <= 0, arcos_C_1_C_2, (np.pi * 2) - arcos_C_1_C_2)
    S = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
    return np.stack([H, Y, S], axis=-1)


def _IHLS_to_RGB(HYS):
    H, Y, S = HYS[0], HYS[1], HYS[2]
    pi_3 = np.pi / 3
    k = np.floor(H / pi_3)
    H_s = H - k * pi_3
    C = (np.sqrt(3) * S) / (2 * np.sin(2 * pi_3 - H_s))
    C_1 = C * np.cos(H)
    C_2 = -C * np.sin(H)
    return _matvec(_M_YC1C2_TO_RGB, np.stack([Y, C_1, C_2], axis=0))


# Conversion graph: every space goes through CIE XYZ, as in colour.convert #
_TO_XYZ = {
    "srgb": _sRGB_to_XYZ,
    "cie xyz": lambda x: x,
    "rgb": _linRGB_to_XYZ,
    "cam16ucs": _CAM16UCS_to_XYZ,
    "jzazbz": _Jzazbz_to_XYZ,
    "hunter lab": _Hunter_Lab_to_XYZ,
    "oklab": _Oklab_to_XYZ,
    "ihls": lambda x: _linRGB_to_XYZ(_IHLS_to_RGB(x)),
}

_FROM_XYZ = {
    "srgb": _XYZ_to_sRGB,
    "cie xyz": lambda x: x,
    "rgb": _XYZ_to_linRGB,
    "cam16ucs": _XYZ_to_CAM16UCS,
    "jzazbz": _XYZ_to_Jzazbz,
    "hunter lab": _XYZ_to_Hunter_Lab,
    "oklab": _XYZ_to_Oklab,
    "ihls": lambda x: _RGB_to_IHLS(_XYZ_to_linRGB(x).T).T,
}

# Shorter paths in colour's graph that do not go through CIE XYZ
_DIRECT = {
    ("rgb", "ihls"): lambda x: _RGB_to_IHLS(x.T).T,
    ("ihls", "rgb"): _IHLS_to_RGB,
}

SUPPORTED_SPACES = ("sRGB", "CIE XYZ", "RGB", "CAM16UCS", "Jzazbz", "Hunter Lab", "Oklab", "IHLS")


def convert(a, source, target):
    """Convert colours between colour spaces, like `colour.convert`

    Parameters
    ----------
    a : array_like
        Colours, with the 3 channels in the last axis. sRGB, linear RGB and
        CIE XYZ values are expected in 0-1.

    source, target : str
        Colour space names, case-insensitive. One of `SUPPORTED_SPACES`.

    Returns
    -------
    converted : ndarray
        float64 array with the same shape as `a`

    """
    src, dst = source.lower(), target.lower()
    for name in (src, dst):
        if name not in _TO_XYZ:
            raise ValueError(f'Unsupported colour space "{name}", must be one of {SUPPORTED_SPACES}')

    a = np.asarray(a, dtype=np.float64)
    if src == dst:
        return a.copy()

    shape = a.shape
    x = np.ascontiguousarray(a.reshape(-1, 3).T)
    direct = _DIRECT.get((src, dst))
    if direct is not None:
        y = direct(x)
    else:
        y = _FROM_XYZ[dst](_TO_XYZ[src](x))

    return np.ascontiguousarray(y.T).reshape(shape)


def Jab_to_JCh(Jab):
    """colour.models.Jab_to_JCh: hue in degrees, 0-360"""
    Jab = np.asarray(Jab, dtype=np.float64)
    a, b = Jab[..., 1], Jab[..., 2]
    return np.stack([Jab[..., 0], np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360], axis=-1)


def RGB_to_IHLS(RGB):
    """colour.models.RGB_to_IHLS: hue in radians, luminance and saturation"""
    return _RGB_to_IHLS(np.asarray(RGB, dtype=np.float64))


def polar_to_cartesian(a):
    """colour.algebra.polar_to_cartesian: (rho, phi) -> (x, y)"""
    a = np.asarray(a, dtype=np.float64)
    rho, phi = a[..., 0], a[..., 1]
    return np.stack([rho * np.cos(phi), rho * np.sin(phi)], axis=-1)


def suppress_warnings(**kwargs):
    """Stand-in for `colour.utilities.suppress_warnings(colour_usage_warnings=True)`

    That call only silenced colour's own usage warnings, which this module
    does not emit, so this is a no-op kept so the call sites stay unchanged.
    """
    return contextlib.nullcontext()
