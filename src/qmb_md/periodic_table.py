"""Universal periodic-law atomic descriptors for all Z = 1..118 (Stage 5, W5-1)."""

from __future__ import annotations

import torch

_SYM_STR = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
    "Mc Lv Ts Og"
)
SYMBOLS: tuple[str, ...] = tuple(_SYM_STR.split())
SYMBOL_TO_Z: dict[str, int] = {sym.upper(): i + 1 for i, sym in enumerate(SYMBOLS)}

# Experimental anchors: Z -> (mass, rcov, chi, eta, alpha0, C6, rvdw, max_val).
# {1, 6, 7, 8} match original QMB-MD constants bit-for-bit to preserve Gate 0..4.
_EXACT: dict[int, tuple[float, float, float, float, float, float, float, int]] = {
    1: (1.00794, 0.31, 4.528, 13.890, 0.496, 3.88, 1.20, 1),
    5: (10.811, 0.84, 4.290, 8.010, 3.03, 59.0, 1.92, 4),
    6: (12.011, 0.76, 5.343, 10.126, 1.76, 27.8, 1.70, 4),
    7: (14.0067, 0.71, 6.899, 11.760, 1.10, 14.4, 1.55, 4),
    8: (15.9994, 0.66, 8.741, 13.364, 0.837, 8.95, 1.52, 2),
    9: (18.9984, 0.57, 10.410, 14.020, 0.557, 5.69, 1.47, 1),
    11: (22.9898, 1.66, 2.850, 4.592, 24.11, 412.0, 2.27, 1),
    12: (24.305, 1.41, 3.750, 7.646, 10.60, 375.0, 1.73, 2),
    13: (26.9815, 1.21, 3.230, 5.550, 8.34, 315.0, 1.84, 4),
    14: (28.0855, 1.11, 4.770, 6.760, 5.38, 182.0, 2.10, 4),
    15: (30.9738, 1.07, 5.620, 9.740, 3.63, 110.0, 1.80, 5),
    16: (32.065, 1.05, 6.220, 8.280, 2.90, 80.0, 1.80, 6),
    17: (35.453, 1.02, 8.300, 9.360, 2.18, 56.4, 1.75, 1),
    19: (39.0983, 2.03, 2.420, 3.840, 43.40, 890.0, 2.75, 1),
    20: (40.078, 1.76, 2.200, 6.113, 22.80, 640.0, 2.31, 2),
    25: (54.938, 1.39, 3.720, 7.434, 10.10, 245.0, 2.00, 6),
    26: (55.845, 1.32, 4.060, 7.620, 9.19, 232.0, 1.94, 6),
    27: (58.9332, 1.26, 4.300, 7.200, 8.15, 210.0, 1.92, 6),
    28: (58.6934, 1.24, 4.400, 6.500, 7.25, 192.0, 1.63, 6),
    29: (63.546, 1.32, 4.480, 6.500, 6.95, 152.0, 1.40, 4),
    30: (65.38, 1.22, 4.450, 8.580, 5.75, 170.0, 1.39, 6),
    34: (78.971, 1.20, 5.890, 7.730, 3.77, 125.0, 1.90, 6),
    35: (79.904, 1.20, 7.590, 8.440, 3.05, 97.0, 1.85, 1),
    47: (107.868, 1.45, 4.440, 6.270, 7.20, 202.0, 1.72, 4),
    53: (126.904, 1.39, 6.760, 7.380, 5.35, 188.0, 1.98, 1),
    78: (195.084, 1.36, 5.600, 6.800, 7.10, 210.0, 1.75, 6),
    79: (196.967, 1.36, 5.770, 6.920, 5.80, 178.0, 1.66, 4),
}

_ROW_STARTS = (1, 3, 11, 19, 37, 55, 87, 119)


def _period_and_frac(z: int) -> tuple[int, float]:
    for p in range(7):
        s, e = _ROW_STARTS[p], _ROW_STARTS[p + 1]
        if s <= z < e:
            return p + 1, (z - s) / max(1.0, float(e - s - 1))
    return 7, 1.0


def _build_element(z: int) -> tuple[float, float, float, float, float, float, float, int]:
    if z in _EXACT:
        return _EXACT[z]
    p, f = _period_and_frac(z)
    # Periodic-law trends (mass, Pyykko r_cov, Mulliken chi, Pearson eta, alpha0, C6, Bondi r_vdW)
    mass = 4.0026 if z == 2 else (2.0 * z + 0.0068 * (z * z))
    is_noble = z in (2, 10, 18, 36, 54, 86, 118)
    rcov = max(0.28, 0.24 + 0.24 * p - 0.55 * f + (0.12 if is_noble else 0.0))
    chi = max(2.1, 2.3 + 5.6 * f - 0.16 * p + (1.4 if is_noble else 0.0))
    eta = max(3.5, 4.2 + 7.2 * f - 0.28 * p + (6.0 if is_noble else 0.0))
    alpha0 = (
        max(0.205, 0.205 + 0.65 * (p - 1) ** 1.35)
        if is_noble else max(0.35, (1.4 + 3.2 * p) * (1.35 - 0.85 * f) ** 2)
    )
    c6 = max(0.85, 9.5 * (alpha0 ** 1.25) * (eta ** 0.35))
    rvdw = max(1.40, rcov + 0.72 + 0.04 * p)
    val = 0 if is_noble else (1 if f < 0.08 or f > 0.90 else (6 if 0.18 <= f <= 0.72 and p >= 4 else 4))  # noqa: E501
    return (round(mass, 4), round(rcov, 3), round(chi, 3), round(eta, 3), round(alpha0, 3), round(c6, 2), round(rvdw, 3), val)  # noqa: E501


_ALL_ELEM = [_build_element(max(1, z)) for z in range(119)]

ATOMIC_MASS_AMU: dict[int, float] = {z: _ALL_ELEM[z][0] for z in range(1, 119)}
COVALENT_RADIUS_ANG: dict[int, float] = {z: _ALL_ELEM[z][1] for z in range(1, 119)}
ELECTRONEGATIVITY_EV: dict[int, float] = {z: _ALL_ELEM[z][2] for z in range(1, 119)}
HARDNESS_EV: dict[int, float] = {z: _ALL_ELEM[z][3] for z in range(1, 119)}
POLARIZABILITY_ANG3: dict[int, float] = {z: _ALL_ELEM[z][4] for z in range(1, 119)}
C6_EV_ANG6: dict[int, float] = {z: _ALL_ELEM[z][5] for z in range(1, 119)}
VDW_RADIUS_ANG: dict[int, float] = {z: _ALL_ELEM[z][6] for z in range(1, 119)}
MAX_VALENCE: dict[int, int] = {z: _ALL_ELEM[z][7] for z in range(1, 119)}

_T_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _lookup_col(col: int, species: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    key = (col, species.device, dtype)
    lut = _T_CACHE.get(key)
    if lut is None:
        lut = torch.tensor([row[col] for row in _ALL_ELEM], device=species.device, dtype=dtype)
        _T_CACHE[key] = lut
    return lut[species.clamp(1, 118)]


def mass_amu(species: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return _lookup_col(0, species, dtype)


def rcov_ang(species: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return _lookup_col(1, species, dtype)


def chi_ev(species: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return _lookup_col(2, species, dtype)


def eta_ev(species: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return _lookup_col(3, species, dtype)


def alpha0_ang3(species: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return _lookup_col(4, species, dtype)


def c6_ev_ang6(species: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return _lookup_col(5, species, dtype)


def rvdw_ang(species: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return _lookup_col(6, species, dtype)
