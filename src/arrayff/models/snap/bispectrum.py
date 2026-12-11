"""Vectorised 4D hyperspherical harmonics and SNAP bispectrum kernels.

All array operations inside the kernel helpers go through
:func:`arrayff.core.dispatch.do` using pure real arithmetic (real and imaginary
parts stored separately), so the same code runs on NumPy, autograd, PyTorch and
JAX without complex-number autograd caveats.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from arrayff.core.dispatch import do
from arrayff.io.snap import bispectrum_indices

__all__ = [
    "bispectrum_and_adjoint",
    "bispectrum_zero",
    "build_cg_tables",
    "uarray_and_backward",
]


def _factorial(n: int) -> float:
    return float(math.factorial(n))


def _clebsch_gordan_scalar(
    j1: int, m1: int, j2: int, m2: int, j: int, m: int
) -> float:
    """Clebsch-Gordan coefficient with integer ``2*j`` / ``2*m`` numbers.

    Matches LAMMPS ``SNA::init_clebsch_gordan`` (Condon-Shortley phase).
    """
    if m != m1 + m2:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m) > j:
        return 0.0
    if j < abs(j1 - j2) or j > j1 + j2 or (j1 + j2 - j) % 2 != 0:
        return 0.0
    a = (j1 + j2 - j) // 2
    b = (j1 - j2 + j) // 2
    c = (-j1 + j2 + j) // 2
    d = (j1 + j2 + j) // 2 + 1
    pref = math.sqrt(
        (j + 1) * _factorial(a) * _factorial(b) * _factorial(c) / _factorial(d)
    )
    pref *= math.sqrt(
        _factorial((j1 + m1) // 2)
        * _factorial((j1 - m1) // 2)
        * _factorial((j2 + m2) // 2)
        * _factorial((j2 - m2) // 2)
        * _factorial((j + m) // 2)
        * _factorial((j - m) // 2)
    )
    k_min = max(0, (j2 - j - m1) // 2, (j1 - j + m2) // 2)
    k_max = min(a, (j1 - m1) // 2, (j2 + m2) // 2)
    total = 0.0
    for k in range(k_min, k_max + 1):
        denom = (
            _factorial(k)
            * _factorial(a - k)
            * _factorial((j1 - m1) // 2 - k)
            * _factorial((j2 + m2) // 2 - k)
            * _factorial((j - j2 + m1) // 2 + k)
            * _factorial((j - j1 - m2) // 2 + k)
        )
        total += ((-1.0) ** k) / denom
    return pref * total


@functools.lru_cache(maxsize=32)
def build_cg_tables(
    twojmax: int, diagonalstyle: int = 3
) -> tuple[
    tuple[tuple[int, int, int], ...],
    dict[tuple[int, int, int], np.ndarray],
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
]:
    """Precompute Clebsch-Gordan tensors and Cayley-Klein ``rootpq`` tables.

    Returns
    -------
    idxb:
        Ordered tuple of ``(2*j1, 2*j2, 2*j)`` bispectrum indices.
    cg:
        ``{(j1, j2, j): (j1+1, j2+1, j+1)}`` float64 Clebsch-Gordan arrays.
    rootpq:
        Per ``2j = 1 .. twojmax``, the 4 coefficient arrays needed for the
        vectorised ``U^{(j-1/2)} -> U^{(j)}`` step:
        ``(r_a_body (2j+1, 2j), r_b_body (2j+1, 2j), r_b_last (2j+1,),
        r_a_last (2j+1,))``.
    """
    idxb = tuple(bispectrum_indices(twojmax, diagonalstyle))
    cg: dict[tuple[int, int, int], np.ndarray] = {}
    for j1, j2, j in idxb:
        arr = np.zeros((j1 + 1, j2 + 1, j + 1), dtype=np.float64)
        for i1 in range(j1 + 1):
            m1 = 2 * i1 - j1
            for i2 in range(j2 + 1):
                m2 = 2 * i2 - j2
                m = m1 + m2
                if abs(m) <= j and (m + j) % 2 == 0:
                    ia = (m + j) // 2
                    arr[i1, i2, ia] = _clebsch_gordan_scalar(
                        j1, m1, j2, m2, j, m
                    )
        cg[(j1, j2, j)] = arr

    rootpq: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for twoj in range(1, twojmax + 1):
        ma = np.arange(twoj + 1, dtype=np.float64)
        mb = np.arange(twoj, dtype=np.float64)
        q_body = twoj - mb[None, :]  # (1, 2j), values 2j .. 1
        r_a_body = np.sqrt(np.maximum(twoj - ma[:, None], 0.0) / q_body)
        r_b_body = np.sqrt(ma[:, None] / q_body)
        r_b_last = np.sqrt(np.maximum(twoj - ma, 0.0) / float(twoj))
        r_a_last = np.sqrt(ma / float(twoj))
        rootpq.append((r_a_body, r_b_body, r_b_last, r_a_last))
    return idxb, cg, rootpq


def _uarray_forward(
    a_r: Any,
    a_i: Any,
    b_r: Any,
    b_i: Any,
    rootpq: list[tuple[Any, Any, Any, Any]],
) -> tuple[list[Any], list[Any]]:
    """Compute ``U^{(j)}`` for ``2j = 0 .. twojmax`` on edges ``(E,)``.

    Returns ``(u_r_list, u_i_list)`` where entry ``twoj`` has shape
    ``(E, twoj+1, twoj+1)``.
    """
    n_e = int(a_r.shape[0])
    u_r_list: list[Any] = [do("ones", (n_e, 1, 1), like=a_r)]
    u_i_list: list[Any] = [do("zeros", (n_e, 1, 1), like=a_r)]

    ar = a_r[:, None, None]
    ai = a_i[:, None, None]
    br = b_r[:, None, None]
    bi = b_i[:, None, None]
    ar1 = a_r[:, None]
    ai1 = a_i[:, None]
    br1 = b_r[:, None]
    bi1 = b_i[:, None]

    for twoj, (r_a_b, r_b_b, r_b_l, r_a_l) in enumerate(rootpq, start=1):
        prev_r = u_r_list[-1]  # (E, twoj, twoj)
        prev_i = u_i_list[-1]
        z_row = do("zeros", (n_e, 1, twoj), like=a_r)
        # Pad bottom (for ma = 0 .. twoj-1) and top (for ma = 1 .. twoj).
        top_r = do("concatenate", [prev_r, z_row], axis=1)  # (E, twoj+1, twoj)
        top_i = do("concatenate", [prev_i, z_row], axis=1)
        bot_r = do("concatenate", [z_row, prev_r], axis=1)
        bot_i = do("concatenate", [z_row, prev_i], axis=1)

        # Columns mb = 0 .. twoj - 1:
        #   r_a_b * conj(a) * top - r_b_b * conj(b) * bot
        #   conj(a) * u = (ar*ur + ai*ui) + i*(ar*ui - ai*ur)
        body_r = r_a_b[None] * (ar * top_r + ai * top_i) - r_b_b[None] * (
            br * bot_r + bi * bot_i
        )
        body_i = r_a_b[None] * (ar * top_i - ai * top_r) - r_b_b[None] * (
            br * bot_i - bi * bot_r
        )

        # Last column mb = twoj (from prev[:, :, twoj - 1]):
        #   r_b_l * b * top_last + r_a_l * a * bot_last
        last_top_r = top_r[:, :, -1]  # (E, twoj+1)
        last_top_i = top_i[:, :, -1]
        last_bot_r = bot_r[:, :, -1]
        last_bot_i = bot_i[:, :, -1]
        col_r = r_b_l[None] * (br1 * last_top_r - bi1 * last_top_i) + r_a_l[
            None
        ] * (ar1 * last_bot_r - ai1 * last_bot_i)
        col_i = r_b_l[None] * (br1 * last_top_i + bi1 * last_top_r) + r_a_l[
            None
        ] * (ar1 * last_bot_i + ai1 * last_bot_r)

        u_r = do("concatenate", [body_r, col_r[:, :, None]], axis=2)
        u_i = do("concatenate", [body_i, col_i[:, :, None]], axis=2)
        u_r_list.append(u_r)
        u_i_list.append(u_i)
    return u_r_list, u_i_list


def uarray_and_backward(
    a_r: Any,
    a_i: Any,
    b_r: Any,
    b_i: Any,
    u_r_list: list[Any],
    u_i_list: list[Any],
    y_r_list: list[Any],
    y_i_list: list[Any],
    rootpq: list[tuple[Any, Any, Any, Any]],
) -> tuple[Any, Any, Any, Any]:
    """Reverse-mode adjoint of :func:`_uarray_forward`.

    Given per-edge cotangents ``y_r_list[twoj] = dE / dU_r^{(j)}`` and
    ``y_i_list[twoj] = dE / dU_i^{(j)}`` (shape ``(E, twoj+1, twoj+1)``),
    returns ``(g_ar, g_ai, g_br, g_bi)`` of shape ``(E,)``.
    """
    g_ar = a_r * 0.0
    g_ai = a_r * 0.0
    g_br = a_r * 0.0
    g_bi = a_r * 0.0

    ar = a_r[:, None, None]
    ai = a_i[:, None, None]
    br = b_r[:, None, None]
    bi = b_i[:, None, None]
    ar1 = a_r[:, None]
    ai1 = a_i[:, None]
    br1 = b_r[:, None]
    bi1 = b_i[:, None]

    n_e = int(a_r.shape[0])
    adj_r = y_r_list[-1]
    adj_i = y_i_list[-1]

    for twoj in range(len(rootpq), 0, -1):
        r_a_b, r_b_b, r_b_l, r_a_l = rootpq[twoj - 1]
        prev_r = u_r_list[twoj - 1]
        prev_i = u_i_list[twoj - 1]
        z_row = do("zeros", (n_e, 1, twoj), like=a_r)
        top_r = do("concatenate", [prev_r, z_row], axis=1)
        top_i = do("concatenate", [prev_i, z_row], axis=1)
        bot_r = do("concatenate", [z_row, prev_r], axis=1)
        bot_i = do("concatenate", [z_row, prev_i], axis=1)

        gb_r = adj_r[:, :, :-1]  # (E, twoj+1, twoj)
        gb_i = adj_i[:, :, :-1]
        gc_r = adj_r[:, :, -1]  # (E, twoj+1)
        gc_i = adj_i[:, :, -1]

        # Contributions to (a_r, a_i, b_r, b_i) from body columns
        wa_r = gb_r * r_a_b[None]
        wa_i = gb_i * r_a_b[None]
        wb_r = gb_r * r_b_b[None]
        wb_i = gb_i * r_b_b[None]
        g_ar = g_ar + do("sum", wa_r * top_r + wa_i * top_i, axis=(1, 2))
        g_ai = g_ai + do("sum", wa_r * top_i - wa_i * top_r, axis=(1, 2))
        g_br = g_br - do("sum", wb_r * bot_r + wb_i * bot_i, axis=(1, 2))
        g_bi = g_bi - do("sum", wb_r * bot_i - wb_i * bot_r, axis=(1, 2))

        # Contributions to (a_r, a_i, b_r, b_i) from last column
        lt_r, lt_i = top_r[:, :, -1], top_i[:, :, -1]
        lb_r, lb_i = bot_r[:, :, -1], bot_i[:, :, -1]
        wbl_r = gc_r * r_b_l[None]
        wbl_i = gc_i * r_b_l[None]
        wal_r = gc_r * r_a_l[None]
        wal_i = gc_i * r_a_l[None]
        g_br = g_br + do("sum", wbl_r * lt_r + wbl_i * lt_i, axis=1)
        g_bi = g_bi + do("sum", -wbl_r * lt_i + wbl_i * lt_r, axis=1)
        g_ar = g_ar + do("sum", wal_r * lb_r + wal_i * lb_i, axis=1)
        g_ai = g_ai + do("sum", -wal_r * lb_i + wal_i * lb_r, axis=1)

        # Backpropagate into prev_r, prev_i (shape (E, twoj, twoj))
        dtop_r = ar * wa_r - ai * wa_i
        dtop_i = ai * wa_r + ar * wa_i
        dbot_r = -(br * wb_r - bi * wb_i)
        dbot_i = -(bi * wb_r + br * wb_i)

        dprev_r = dtop_r[:, :-1, :] + dbot_r[:, 1:, :]
        dprev_i = dtop_i[:, :-1, :] + dbot_i[:, 1:, :]

        # Last column contributes to prev[:, :, -1]
        dlt_r = br1 * wbl_r + bi1 * wbl_i
        dlt_i = -bi1 * wbl_r + br1 * wbl_i
        dlb_r = ar1 * wal_r + ai1 * wal_i
        dlb_i = -ai1 * wal_r + ar1 * wal_i
        col_add_r = dlt_r[:, :-1] + dlb_r[:, 1:]  # (E, twoj)
        col_add_i = dlt_i[:, :-1] + dlb_i[:, 1:]

        if twoj > 1:
            dprev_r = do(
                "concatenate",
                [
                    dprev_r[:, :, :-1],
                    (dprev_r[:, :, -1] + col_add_r)[:, :, None],
                ],
                axis=2,
            )
            dprev_i = do(
                "concatenate",
                [
                    dprev_i[:, :, :-1],
                    (dprev_i[:, :, -1] + col_add_i)[:, :, None],
                ],
                axis=2,
            )
        else:
            dprev_r = dprev_r + col_add_r[:, :, None]
            dprev_i = dprev_i + col_add_i[:, :, None]

        adj_r = y_r_list[twoj - 1] + dprev_r
        adj_i = y_i_list[twoj - 1] + dprev_i

    return g_ar, g_ai, g_br, g_bi


def _contract_z(cg: Any, u1: Any, u2: Any) -> Any:
    """Real contraction ``Z_{ab} = sum cg_{xya} cg_{zwb} u1_{xz} u2_{yw}``."""
    p = do("einsum", "xya,nxz->nyaz", cg, u1)
    q = do("einsum", "nyaz,nyw->nazw", p, u2)
    return do("einsum", "nazw,zwb->nab", q, cg)


def _contract_z_adjoint(cg: Any, gz: Any, u1: Any, u2: Any) -> tuple[Any, Any]:
    """Adjoint of :func:`_contract_z` w.r.t. ``u1`` and ``u2``."""
    # h_{n,a,z,w} = sum_b gz_{n,a,b} cg_{z,w,b}
    h = do("einsum", "nab,zwb->nazw", gz, cg)
    # du1_{n,x,z} = sum_{a,y,w} h_{n,a,z,w} cg_{x,y,a} u2_{n,y,w}
    hy = do("einsum", "nazw,nyw->nazy", h, u2)
    du1 = do("einsum", "nazy,xya->nxz", hy, cg)
    # du2_{n,y,w} = sum_{a,x,z} h_{n,a,z,w} cg_{x,y,a} u1_{n,x,z}
    hx = do("einsum", "nazw,nxz->naxw", h, u1)
    du2 = do("einsum", "naxw,xya->nyw", hx, cg)
    return du1, du2


def bispectrum_zero(
    twojmax: int,
    diagonalstyle: int,
    bnormflag: int,
    wself: float,
    chemflag: int,
    wselfallflag: int,
    n_channels: int,
) -> np.ndarray:
    """Isolated-atom bispectrum ``B0`` for ``bzeroflag=1`` (numpy).

    Returns shape ``(n_channels, n_features)`` (for ``chemflag=0``,
    ``n_channels=1``).
    """
    idxb, cg, _ = build_cg_tables(twojmax, diagonalstyle)
    n_b = len(idxb)
    if not chemflag:
        u_self = [
            wself * np.eye(j + 1, dtype=np.float64)[None]
            for j in range(twojmax + 1)
        ]
        b0 = np.zeros((1, n_b), dtype=np.float64)
        for k, (j1, j2, j) in enumerate(idxb):
            z = _contract_z(cg[(j1, j2, j)], u_self[j1], u_self[j2])
            scale = 1.0 / float(j + 1) if bnormflag else 1.0
            b0[0, k] = scale * float(np.sum(u_self[j] * z))
        return b0

    b0 = np.zeros((n_channels, n_b * (n_channels**3)), dtype=np.float64)
    u_eye = [
        wself * np.eye(j + 1, dtype=np.float64)[None]
        for j in range(twojmax + 1)
    ]
    u_zero = [
        np.zeros((1, j + 1, j + 1), dtype=np.float64)
        for j in range(twojmax + 1)
    ]
    for self_ch in range(n_channels):
        idx_out = 0
        for c1 in range(n_channels):
            u1_ch = u_eye if (wselfallflag or c1 == self_ch) else u_zero
            for c2 in range(n_channels):
                u2_ch = u_eye if (wselfallflag or c2 == self_ch) else u_zero
                for c3 in range(n_channels):
                    u3_ch = u_eye if (wselfallflag or c3 == self_ch) else u_zero
                    for j1, j2, j in idxb:
                        z = _contract_z(cg[(j1, j2, j)], u1_ch[j1], u2_ch[j2])
                        scale = 1.0 / float(j + 1) if bnormflag else 1.0
                        b0[self_ch, idx_out] = scale * float(
                            np.sum(u3_ch[j] * z)
                        )
                        idx_out += 1
    return b0


def bispectrum_and_adjoint(
    utot_r: list[list[Any]],
    utot_i: list[list[Any]],
    idxb: tuple[tuple[int, int, int], ...],
    cg_backend: dict[tuple[int, int, int], Any],
    bnormflag: int,
    bzero: Any | None,
    species: Any,
    chemflag: int,
    *,
    g_b: Any | None = None,
) -> tuple[Any, list[list[Any]] | None, list[list[Any]] | None]:
    """Compute bispectrum ``B (N, n_features)`` and optionally ``dE / dU_tot``.

    ``utot_r[ch][twoj]`` has shape ``(N, twoj+1, twoj+1)``.
    If ``g_b`` is ``None``, only ``B`` is returned.  When ``g_b`` is supplied
    (shape ``(N, n_features)``), returns ``(B, y_r, y_i)`` with
    ``y_r[ch][twoj] = dE / d(utot_r[ch][twoj])``.
    """
    n_ch = len(utot_r)
    twojmax = len(utot_r[0]) - 1
    b_cols: list[Any] = []
    z_cache: list[tuple[int, int, int, int, int, int, Any, Any, float]] = []

    for c1 in range(n_ch):
        for c2 in range(n_ch):
            z_pair_r: dict[tuple[int, int, int], Any] = {}
            z_pair_i: dict[tuple[int, int, int], Any] = {}
            for j1, j2, j in idxb:
                cg = cg_backend[(j1, j2, j)]
                u1r, u1i = utot_r[c1][j1], utot_i[c1][j1]
                u2r, u2i = utot_r[c2][j2], utot_i[c2][j2]
                zr = _contract_z(cg, u1r, u2r) - _contract_z(cg, u1i, u2i)
                zi = _contract_z(cg, u1r, u2i) + _contract_z(cg, u1i, u2r)
                z_pair_r[(j1, j2, j)] = zr
                z_pair_i[(j1, j2, j)] = zi
            for c3 in range(n_ch):
                for j1, j2, j in idxb:
                    zr = z_pair_r[(j1, j2, j)]
                    zi = z_pair_i[(j1, j2, j)]
                    u3r, u3i = utot_r[c3][j], utot_i[c3][j]
                    scale = 1.0 / float(j + 1) if bnormflag else 1.0
                    val = scale * do("sum", u3r * zr + u3i * zi, axis=(1, 2))
                    b_cols.append(val)
                    if g_b is not None:
                        z_cache.append((c1, c2, c3, j1, j2, j, zr, zi, scale))

    b_mat = do("stack", b_cols, axis=-1)
    if bzero is not None:
        if chemflag:
            b_mat = b_mat - bzero[species]
        else:
            b_mat = b_mat - bzero

    if g_b is None:
        return b_mat, None, None

    y_r = [
        [utot_r[c][twoj] * 0.0 for twoj in range(twojmax + 1)]
        for c in range(n_ch)
    ]
    y_i = [
        [utot_i[c][twoj] * 0.0 for twoj in range(twojmax + 1)]
        for c in range(n_ch)
    ]

    for col, (c1, c2, c3, j1, j2, j, zr, zi, scale) in enumerate(z_cache):
        w = (scale * g_b[:, col])[:, None, None]
        # dB / dU3
        y_r[c3][j] = y_r[c3][j] + w * zr
        y_i[c3][j] = y_i[c3][j] + w * zi
        # dB / dZ = w * U3
        gz_r = w * utot_r[c3][j]
        gz_i = w * utot_i[c3][j]
        cg = cg_backend[(j1, j2, j)]
        u1r, u1i = utot_r[c1][j1], utot_i[c1][j1]
        u2r, u2i = utot_r[c2][j2], utot_i[c2][j2]

        # Re(U3* (U1 U2)) = U3r*(U1r U2r - U1i U2i) + U3i*(U1r U2i + U1i U2r)
        du1_rr, du2_rr = _contract_z_adjoint(cg, gz_r, u1r, u2r)
        du1_ii, du2_ii = _contract_z_adjoint(cg, gz_r, u1i, u2i)
        du1_ri, du2_ri = _contract_z_adjoint(cg, gz_i, u1r, u2i)
        du1_ir, du2_ir = _contract_z_adjoint(cg, gz_i, u1i, u2r)

        y_r[c1][j1] = y_r[c1][j1] + du1_rr + du1_ri
        y_i[c1][j1] = y_i[c1][j1] - du1_ii + du1_ir
        y_r[c2][j2] = y_r[c2][j2] + du2_rr + du2_ir
        y_i[c2][j2] = y_i[c2][j2] - du2_ii + du2_ri

    return b_mat, y_r, y_i
