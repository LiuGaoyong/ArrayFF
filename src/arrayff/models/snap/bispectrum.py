"""Vectorised 4D hyperspherical harmonics and SNAP bispectrum kernels.

All array operations inside the kernel helpers go through
:func:`arrayff.core.dispatch.do` using pure real arithmetic (real and imaginary
parts stored separately), so the same code runs on NumPy, autograd, PyTorch and
JAX without complex-number autograd caveats.

Exploits two exact SU(2) symmetries of the hyperspherical harmonics:

1. Time-reversal symmetry ``U^{(j)}_{j-a, j-b} = (-1)^{a-b} (U^{(j)}_{a,b})*``
   halves the columns computed in the Cayley-Klein recurrence, the edge-to-atom
   scatter, the Clebsch-Gordan contraction ``Z``, and the reverse recurrence.
2. Wigner 3j permutation symmetry replaces the Clebsch-Gordan adjoint
   contraction with LAMMPS's ``compute_yi`` linear combination of forward ``Z``
   tensors on canonical ``(j_a, c_a) <= (j_b, c_b)`` pairs, grouped by
   ``(j_a, j_b)`` so ``U^{(j_a)}`` and ``U^{(j_b)}`` are contracted once across
   all coupled ``j_c``.
"""

from __future__ import annotations

import dataclasses as dc
import functools
import math
import sys
from typing import Any

import numpy as np

from arrayff.core.dispatch import do
from arrayff.io.snap import bispectrum_indices

__all__ = [
    "apply_su2_adjoint_half_complex_numpy",
    "apply_su2_adjoint_half_numpy",
    "bispectrum_and_adjoint",
    "bispectrum_zero",
    "build_cg_tables",
    "build_snap_tables",
    "compute_yi",
    "mirror_half_columns",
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


def _cg_tensor(j1: int, j2: int, j: int) -> np.ndarray:
    arr = np.zeros((j1 + 1, j2 + 1, j + 1), dtype=np.float64)
    for i1 in range(j1 + 1):
        m1 = 2 * i1 - j1
        for i2 in range(j2 + 1):
            m2 = 2 * i2 - j2
            m = m1 + m2
            if abs(m) <= j and (m + j) % 2 == 0:
                arr[i1, i2, (m + j) // 2] = _clebsch_gordan_scalar(
                    j1, m1, j2, m2, j, m
                )
    return arr


@functools.lru_cache(maxsize=32)
def build_cg_tables(
    twojmax: int, diagonalstyle: int = 3
) -> tuple[
    tuple[tuple[int, int, int], ...],
    dict[tuple[int, int, int], np.ndarray],
    list[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]],
]:
    """Precompute Clebsch-Gordan tensors and half-column ``rootpq`` tables.

    Returns
    -------
    idxb:
        Ordered tuple of ``(2*j1, 2*j2, 2*j)`` bispectrum indices.
    cg:
        ``{(ja, jb, jc): (ja+1, jb+1, jc+1)}`` float64 Clebsch-Gordan arrays
        for every canonical ``(ja <= jb, jc)`` needed by forward ``B`` and
        backward ``compute_yi``.
    rootpq:
        Per ``2j = 1 .. twojmax``, ``(r_a_half (2j+1, cw), r_b_half (2j+1, cw),
        even_mirror_sgn (2j,) or None)`` where ``cw = 2j // 2 + 1``.
    """
    idxb = tuple(bispectrum_indices(twojmax, diagonalstyle))
    needed_triples: set[tuple[int, int, int]] = set()
    for j1, j2, j in idxb:
        needed_triples.add((j1, j2, j) if j1 <= j2 else (j2, j1, j))
        needed_triples.add((j2, j, j1) if j2 <= j else (j, j2, j1))
        needed_triples.add((j1, j, j2) if j1 <= j else (j, j1, j2))

    cg: dict[tuple[int, int, int], np.ndarray] = {
        key: _cg_tensor(*key) for key in sorted(needed_triples)
    }

    rootpq: list[
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ] = []
    for twoj in range(1, twojmax + 1):
        cw = twoj // 2 + 1
        ma = np.arange(twoj + 1, dtype=np.float64)
        mb = np.arange(cw, dtype=np.float64)
        q_body = twoj - mb[None, :]
        r_a_half = np.ascontiguousarray(
            np.sqrt(np.maximum(twoj - ma[:, None], 0.0) / q_body)
        )
        r_b_half = np.ascontiguousarray(np.sqrt(ma[:, None] / q_body))
        if twoj % 2 == 0:
            ma_prev = np.arange(twoj, dtype=np.float64)
            even_sgn: np.ndarray | None = np.ascontiguousarray(
                (-1.0) ** (ma_prev - float(cw - 1))
            )
            even_rev: np.ndarray | None = np.arange(
                twoj - 1, -1, -1, dtype=np.int64
            )
        else:
            even_sgn = None
            even_rev = None
        rootpq.append((r_a_half, r_b_half, even_sgn, even_rev))
    return idxb, cg, rootpq


def _pack_groups(
    triples_by_pair: dict[tuple[int, int], set[int]],
    cg: dict[tuple[int, int, int], np.ndarray],
) -> dict[
    tuple[int, int],
    tuple[tuple[int, ...], tuple[int, ...], np.ndarray, tuple[np.ndarray, ...]],
]:
    """Pack half-``a`` CG tensors per ``(ja, jb)`` pair."""
    groups: dict[
        tuple[int, int],
        tuple[
            tuple[int, ...],
            tuple[int, ...],
            np.ndarray,
            tuple[np.ndarray, ...],
        ],
    ] = {}
    for (ja, jb), jc_set in sorted(triples_by_pair.items()):
        jcs = tuple(sorted(jc_set))
        x, y = ja + 1, jb + 1
        has = tuple(jc // 2 + 1 for jc in jcs)
        half_slices = [
            cg[(ja, jb, jc)][:, :, :ha] for jc, ha in zip(jcs, has, strict=True)
        ]
        c_stack = np.concatenate(half_slices, axis=2)  # (x, y, d_half)
        c_x_yd = np.ascontiguousarray(c_stack.reshape(x, y * c_stack.shape[2]))
        cg_zw_list = tuple(
            np.ascontiguousarray(cg[(ja, jb, jc)].reshape(x * y, jc + 1))
            for jc in jcs
        )
        groups[(ja, jb)] = (jcs, has, c_x_yd, cg_zw_list)
    return groups


def _pack_buckets_np(
    groups_np: dict[
        tuple[int, int],
        tuple[
            tuple[int, ...],
            tuple[int, ...],
            np.ndarray,
            tuple[np.ndarray, ...],
        ],
    ],
) -> dict[tuple[int, int], tuple[Any, ...]]:
    """Pack sparse magnetic-quantum-number buckets for fast NumPy BLAS."""
    out: dict[tuple[int, int], tuple[Any, ...]] = {}
    for (ja, jb), (jcs, has, c_x_yd, cg_zw_list) in groups_np.items():
        x, y = ja + 1, jb + 1
        d_half = sum(has)
        c_stack = c_x_yd.reshape(x, y, d_half)
        cg_zw_t_list = tuple(np.ascontiguousarray(g.T) for g in cg_zw_list)
        k_to_ti: list[tuple[int, int]] = []
        for t_idx, ha in enumerate(has):
            for ia in range(ha):
                k_to_ti.append((t_idx, ia))

        def _make_buckets(
            fold_diag: bool,
            ja_: int = ja,
            jb_: int = jb,
            y_: int = y,
            c_stack_: np.ndarray = c_stack,
            k_to_ti_: list[tuple[int, int]] = k_to_ti,
        ) -> tuple[
            tuple[slice, slice, tuple[tuple[int, int], ...], np.ndarray], ...
        ]:
            buckets: list[
                tuple[slice, slice, tuple[tuple[int, int], ...], np.ndarray]
            ] = []
            for s in range((ja_ + jb_) // 2 + 1):
                lo1 = max(0, s - jb_)
                hi1 = min(ja_, s // 2 if fold_diag else s)
                if lo1 > hi1:
                    continue
                i1s = np.arange(lo1, hi1 + 1, dtype=np.intp)
                i2s = s - i1s
                c_sub_raw = c_stack_[i1s, i2s, :].T.copy()
                if fold_diag:
                    c_sub_raw *= np.where(i1s < i2s, 2.0, 1.0)[None, :]
                ks = np.flatnonzero(np.any(c_sub_raw != 0.0, axis=1))
                if len(ks) > 0:
                    hi2 = s - lo1
                    lo2 = s - hi1
                    sl1 = slice(lo1, hi1 + 1)
                    sl2_rev = slice(y_ - 1 - hi2, y_ - lo2)
                    targets = tuple(k_to_ti_[int(k)] for k in ks)
                    buckets.append(
                        (
                            sl1,
                            sl2_rev,
                            targets,
                            np.ascontiguousarray(c_sub_raw[ks]),
                        )
                    )
            return tuple(buckets)

        b_full = _make_buckets(False)
        b_diag = _make_buckets(True) if ja == jb else b_full
        out[(ja, jb)] = (jcs, has, b_full, b_diag, cg_zw_t_list)
    return out


@functools.lru_cache(maxsize=64)
def build_snap_tables(
    twojmax: int,
    diagonalstyle: int = 3,
    n_channels: int = 1,
    bnormflag: int = 0,
) -> dict[str, Any]:
    """Build all static SU(2) / Clebsch-Gordan / ``compute_yi`` tables."""
    idxb, cg, rootpq = build_cg_tables(twojmax, diagonalstyle)

    fwd_by_pair: dict[tuple[int, int], set[int]] = {}
    all_by_pair: dict[tuple[int, int], set[int]] = {}
    for j1, j2, j in idxb:
        k3 = (j1, j2) if j1 <= j2 else (j2, j1)
        fwd_by_pair.setdefault(k3, set()).add(j)
        all_by_pair.setdefault(k3, set()).add(j)
        k1 = (j2, j) if j2 <= j else (j, j2)
        all_by_pair.setdefault(k1, set()).add(j1)
        k2 = (j1, j) if j1 <= j else (j, j1)
        all_by_pair.setdefault(k2, set()).add(j2)

    groups_fwd = _pack_groups(fwd_by_pair, cg)
    groups_all = _pack_groups(all_by_pair, cg)
    buckets_fwd = _pack_buckets_np(groups_fwd)
    buckets_all = _pack_buckets_np(groups_all)

    # Map every bispectrum column to its three SU(2) permuted Z contributions.
    raw_yi: dict[
        tuple[int, int, int, int, int],
        dict[tuple[int, int], dict[int, float]],
    ] = {}
    col = 0
    for c1 in range(n_channels):
        for c2 in range(n_channels):
            for c3 in range(n_channels):
                for j1, j2, j in idxb:
                    scale = 1.0 / float(j + 1) if bnormflag else 1.0
                    entries = (
                        (j1, c1, j2, c2, j, c3, j, scale),
                        (
                            j2,
                            c2,
                            j,
                            c3,
                            j1,
                            c1,
                            j1,
                            scale * float(j + 1) / float(j1 + 1),
                        ),
                        (
                            j1,
                            c1,
                            j,
                            c3,
                            j2,
                            c2,
                            j2,
                            scale * float(j + 1) / float(j2 + 1),
                        ),
                    )
                    for ja, ca, jb, cb, jc, tc, tj, coeff in entries:
                        if (ja, ca) > (jb, cb):
                            ja, ca, jb, cb = jb, cb, ja, ca
                        tmap = raw_yi.setdefault(
                            (ja, ca, jb, cb, jc), {}
                        ).setdefault((tc, tj), {})
                        tmap[col] = tmap.get(col, 0.0) + coeff
                    col += 1

    # Freeze into compact tuples for fast runtime loops.
    yi_plan: list[
        tuple[
            int,
            int,
            int,
            int,
            int,
            tuple[tuple[int, int, tuple[int, ...], tuple[float, ...]], ...],
        ]
    ] = []
    # Also record canonical channel pairs needed for each (ja, jb) pair.
    fwd_chan_pairs: list[tuple[int, int, int, int]] = []
    all_chan_pairs: list[tuple[int, int, int, int]] = []
    seen_fwd: set[tuple[int, int, int, int]] = set()
    seen_all: set[tuple[int, int, int, int]] = set()

    for c1 in range(n_channels):
        for c2 in range(n_channels):
            for ja, jb in groups_fwd:
                ca, cb = (c1, c2) if (ja, c1) <= (jb, c2) else (c2, c1)
                if (ja, ca, jb, cb) not in seen_fwd:
                    seen_fwd.add((ja, ca, jb, cb))
                    fwd_chan_pairs.append((ja, ca, jb, cb))

    for key, tmap in raw_yi.items():
        ja, ca, jb, cb, jc = key
        if (ja, ca, jb, cb) not in seen_all:
            seen_all.add((ja, ca, jb, cb))
            all_chan_pairs.append((ja, ca, jb, cb))
        targets = tuple(
            (tc, tj, tuple(cmap.keys()), tuple(cmap.values()))
            for (tc, tj), cmap in tmap.items()
        )
        yi_plan.append((ja, ca, jb, cb, jc, targets))

    # Half-row / half-column weights, mirror signs, reverse indices, and eyes.
    half_weights: list[np.ndarray] = []
    mirror_col_sgn: list[np.ndarray | None] = []
    mirror_row_sgn: list[np.ndarray | None] = []
    adj_sgn: list[np.ndarray | None] = []
    rev_full: list[np.ndarray] = []
    rev_rem: list[np.ndarray | None] = []
    rev_col_src: list[np.ndarray | None] = []
    eye_half: list[np.ndarray] = []
    for twoj in range(twojmax + 1):
        cw = twoj // 2 + 1
        w = np.full(cw, 2.0, dtype=np.float64)
        if twoj % 2 == 0:
            w[-1] = 1.0
        half_weights.append(w)
        eye_half.append(
            np.ascontiguousarray(np.eye(twoj + 1, dtype=np.float64)[:, :cw])
        )
        rev_full.append(np.arange(twoj, -1, -1, dtype=np.int64))
        rem = twoj + 1 - cw
        if rem > 0:
            a_all = np.arange(twoj + 1, dtype=np.int64)
            b_dst = np.arange(cw, twoj + 1, dtype=np.int64)
            mirror_col_sgn.append(
                np.ascontiguousarray(
                    (-1.0) ** (a_all[:, None] - b_dst[None, :])
                )
            )
            a_dst = np.arange(cw, twoj + 1, dtype=np.int64)
            b_all = np.arange(twoj + 1, dtype=np.int64)
            mirror_row_sgn.append(
                np.ascontiguousarray(
                    (-1.0) ** (a_dst[:, None] - b_all[None, :])
                )
            )
            mb_half = np.arange(cw, dtype=np.int64)
            adj_sgn.append(
                np.ascontiguousarray(
                    (-1.0) ** (mb_half[None, :] - a_dst[:, None])
                )
            )
            rev_rem.append(np.arange(rem - 1, -1, -1, dtype=np.int64))
            rev_col_src.append(
                np.arange(twoj, twoj - cw, -1, dtype=np.int64)
            )
        else:
            mirror_col_sgn.append(None)
            mirror_row_sgn.append(None)
            adj_sgn.append(None)
            rev_rem.append(None)
            rev_col_src.append(None)

    return {
        "idxb": idxb,
        "cg": cg,
        "rootpq": rootpq,
        "groups_fwd": groups_fwd,
        "groups_all": groups_all,
        "buckets_fwd": buckets_fwd,
        "buckets_all": buckets_all,
        "fwd_chan_pairs": tuple(fwd_chan_pairs),
        "all_chan_pairs": tuple(all_chan_pairs),
        "yi_plan": tuple(yi_plan),
        "half_weights": half_weights,
        "mirror_col_sgn": mirror_col_sgn,
        "mirror_row_sgn": mirror_row_sgn,
        "adj_sgn": adj_sgn,
        "rev_full": rev_full,
        "rev_rem": rev_rem,
        "rev_col_src": rev_col_src,
        "eye_half": eye_half,
    }


def _is_numpy_array(x: Any) -> bool:
    return type(x) is np.ndarray


def _is_eager_torch_no_grad(*arrays: Any) -> bool:
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    tensor_cls = getattr(torch, "Tensor", None)
    if tensor_cls is None or not isinstance(arrays[0], tensor_cls):
        return False
    if torch.jit.is_tracing():
        return False
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and compiler.is_compiling():
        return False
    is_ft = torch._C._functorch.is_functorch_wrapped_tensor
    return not any(
        isinstance(a, tensor_cls) and (a.requires_grad or is_ft(a))
        for a in arrays
    )


def apply_su2_adjoint_half_complex_numpy(
    uh: np.ndarray,
    twoj: int,
    adj_sgn: np.ndarray | None,
) -> np.ndarray:
    """Complex128 version of :func:`apply_su2_adjoint_half_numpy`."""
    cw = twoj // 2 + 1
    rem = twoj + 1 - cw
    out = np.empty_like(uh)
    out[:, :cw, :] = uh[:, :cw, :].swapaxes(1, 2).conj()
    if rem > 0:
        assert adj_sgn is not None
        out[:, cw:, :] = (
            adj_sgn[None, :, :]
            * uh[:, twoj : twoj - cw : -1, rem - 1 :: -1].swapaxes(1, 2)
        )
    return out


def _mirror_half_columns_complex_numpy(
    uh: np.ndarray,
    twoj: int,
    col_sgn: np.ndarray | None,
) -> np.ndarray:
    """Expand complex128 ``(N, 2j+1, cw)`` half-column ``U`` to full square."""
    if col_sgn is None:
        return uh
    cw = twoj // 2 + 1
    rem = twoj + 1 - cw
    n = int(uh.shape[0])
    full = np.empty((n, twoj + 1, twoj + 1), dtype=np.complex128)
    full[:, :, :cw] = uh
    full[:, :, cw:] = col_sgn[None] * uh[:, ::-1, rem - 1 :: -1].conj()
    return full


def _uarray_forward_complex_numpy(
    a_r: np.ndarray,
    a_i: np.ndarray,
    b_r: np.ndarray,
    b_i: np.ndarray,
    rootpq: list[
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ],
) -> list[np.ndarray]:
    """Complex128 half-column NumPy fast path for forward ``U``."""
    n_e = int(a_r.shape[0])
    ac = (a_r - 1j * a_i)[:, None, None]
    bc = (b_r - 1j * b_i)[:, None, None]
    ac1 = (a_r - 1j * a_i)[:, None]
    bc1 = (b_r - 1j * b_i)[:, None]
    u_list: list[np.ndarray] = [np.ones((n_e, 1, 1), dtype=np.complex128)]

    for twoj, (r_a, r_b, even_sgn, _) in enumerate(rootpq, start=1):
        prev = u_list[-1]
        cw = twoj // 2 + 1
        pw = int(prev.shape[2])
        u = np.empty((n_e, twoj + 1, cw), dtype=np.complex128)
        pa = ac * prev
        pb = bc * prev
        ra_p = r_a[:, :pw]
        rb_p = r_b[:, :pw]
        np.multiply(ra_p[None, :-1, :], pa, out=u[:, :twoj, :pw])
        u[:, -1, :pw] = -rb_p[None, -1, :] * pb[:, -1, :]
        if twoj > 1:
            u[:, 1:twoj, :pw] -= rb_p[None, 1:twoj, :] * pb[:, :-1, :]
        if even_sgn is not None:
            m = even_sgn[None, :] * prev[:, ::-1, -1].conj()
            ca = ac1 * m
            cb = bc1 * m
            ra_c = r_a[:, -1]
            rb_c = r_b[:, -1]
            u[:, :twoj, -1] = ra_c[None, :-1] * ca
            u[:, -1, -1] = -rb_c[-1] * cb[:, -1]
            u[:, 1:twoj, -1] -= rb_c[None, 1:twoj] * cb[:, :-1]
        u_list.append(u)
    return u_list


def _uarray_backward_complex_numpy(
    a_r: np.ndarray,
    a_i: np.ndarray,
    b_r: np.ndarray,
    b_i: np.ndarray,
    u_list: list[np.ndarray],
    y_list: list[np.ndarray],
    rootpq: list[
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Complex128 half-column NumPy fast path for reverse ``U`` recurrence."""
    a = (a_r + 1j * a_i)[:, None, None]
    b = (b_r + 1j * b_i)[:, None, None]
    a1 = (a_r + 1j * a_i)[:, None]
    b1 = (b_r + 1j * b_i)[:, None]
    g_a = np.zeros(len(a_r), dtype=np.complex128)
    g_b = np.zeros(len(a_r), dtype=np.complex128)
    adj = y_list[-1]

    for twoj in range(len(rootpq), 0, -1):
        r_a, r_b, even_sgn, _ = rootpq[twoj - 1]
        prev = u_list[twoj - 1]
        pw = int(prev.shape[2])
        g_p = adj[:, :, :pw]
        wa = g_p[:, :-1, :] * r_a[None, :-1, :pw]
        wb = g_p[:, 1:, :] * r_b[None, 1:, :pw]
        pc = prev.conj()
        g_a += (wa * pc).sum(axis=(1, 2))
        g_b -= (wb * pc).sum(axis=(1, 2))
        dprev = a * wa - b * wb
        if even_sgn is not None:
            mc = even_sgn[None, :] * prev[:, ::-1, -1]
            gc = adj[:, :, -1]
            wca = gc[:, :-1] * r_a[None, :-1, -1]
            wcb = gc[:, 1:] * r_b[None, 1:, -1]
            g_a += (wca * mc).sum(axis=1)
            g_b -= (wcb * mc).sum(axis=1)
            dm = a1 * wca - b1 * wcb
            dprev[:, :, -1] += (even_sgn[None, :] * dm.conj())[:, ::-1]
        adj = y_list[twoj - 1] + dprev

    return (
        np.real(g_a).copy(),
        (-np.imag(g_a)).copy(),
        np.real(g_b).copy(),
        (-np.imag(g_b)).copy(),
    )


def apply_su2_adjoint_half_numpy(
    uh_r: np.ndarray,
    uh_i: np.ndarray,
    twoj: int,
    adj_sgn: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map half-column ``U^{(j)}(r)`` to half-column ``U^{(j)}(-r) = U†``."""
    cw = twoj // 2 + 1
    rem = twoj + 1 - cw
    out_r = np.empty_like(uh_r)
    out_i = np.empty_like(uh_i)
    out_r[:, :cw, :] = uh_r[:, :cw, :].swapaxes(1, 2)
    out_i[:, :cw, :] = -uh_i[:, :cw, :].swapaxes(1, 2)
    if rem > 0:
        assert adj_sgn is not None
        sgn = adj_sgn[None, :, :]
        src_r = uh_r[:, twoj : twoj - cw : -1, rem - 1 :: -1].swapaxes(1, 2)
        src_i = uh_i[:, twoj : twoj - cw : -1, rem - 1 :: -1].swapaxes(1, 2)
        out_r[:, cw:, :] = sgn * src_r
        out_i[:, cw:, :] = sgn * src_i
    return out_r, out_i


def _mirror_half_columns_numpy(
    u_r_half: np.ndarray,
    u_i_half: np.ndarray,
    twoj: int,
    col_sgn: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cw = twoj // 2 + 1
    rem = twoj + 1 - cw
    n = int(u_r_half.shape[0])
    full_r = np.empty((n, twoj + 1, twoj + 1), dtype=u_r_half.dtype)
    full_i = np.empty((n, twoj + 1, twoj + 1), dtype=u_i_half.dtype)
    full_r[:, :, :cw] = u_r_half
    full_i[:, :, :cw] = u_i_half
    full_r[:, :, cw:] = col_sgn[None] * u_r_half[:, ::-1, rem - 1 :: -1]
    full_i[:, :, cw:] = -col_sgn[None] * u_i_half[:, ::-1, rem - 1 :: -1]
    return full_r, full_i


def mirror_half_columns(
    u_r_half: Any,
    u_i_half: Any,
    twoj: int,
    col_sgn: Any | None,
    rev_rows: Any,
    rev_cols: Any | None,
) -> tuple[Any, Any]:
    """Expand ``(N, 2j+1, 2j//2+1)`` half-column ``U`` to full square."""
    if col_sgn is None:
        return u_r_half, u_i_half
    if _is_numpy_array(u_r_half):
        return _mirror_half_columns_numpy(u_r_half, u_i_half, twoj, col_sgn)
    mir_r = col_sgn[None] * u_r_half[:, rev_rows, :][:, :, rev_cols]
    mir_i = -col_sgn[None] * u_i_half[:, rev_rows, :][:, :, rev_cols]
    return (
        do("concatenate", [u_r_half, mir_r], axis=2),
        do("concatenate", [u_i_half, mir_i], axis=2),
    )


def _mirror_half_rows_to_folded_cols(
    y_r_half_a: Any,
    y_i_half_a: Any,
    twoj: int,
    row_sgn: Any | None,
    col_weights: Any,
    rev_rows: Any | None,
    rev_cols: Any | None,
) -> tuple[Any, Any]:
    """Convert half-row ``Y (N, ha, 2j+1)`` to folded half-column layout."""
    cw = twoj // 2 + 1
    if row_sgn is None:
        return (
            y_r_half_a * col_weights[None, None, :],
            y_i_half_a * col_weights[None, None, :],
        )
    rem = twoj + 1 - cw
    if _is_numpy_array(y_r_half_a):
        n = int(y_r_half_a.shape[0])
        out_r = np.empty((n, twoj + 1, cw), dtype=y_r_half_a.dtype)
        out_i = np.empty((n, twoj + 1, cw), dtype=y_i_half_a.dtype)
        out_r[:, :cw, :] = y_r_half_a[:, :, :cw]
        out_i[:, :cw, :] = y_i_half_a[:, :, :cw]
        # Rows ha..twoj, cols 0..cw-1 mirror rows rem-1..0, cols twoj..cw-1.
        src_col_start = twoj + 1 - cw
        sgn_c = row_sgn[None, :, :cw]
        out_r[:, cw:, :] = (
            sgn_c * y_r_half_a[:, rem - 1 :: -1, : src_col_start - 1 : -1]
            if src_col_start > 0
            else sgn_c * y_r_half_a[:, rem - 1 :: -1, ::-1]
        )
        out_i[:, cw:, :] = (
            -sgn_c * y_i_half_a[:, rem - 1 :: -1, : src_col_start - 1 : -1]
            if src_col_start > 0
            else -sgn_c * y_i_half_a[:, rem - 1 :: -1, ::-1]
        )
        out_r *= col_weights[None, None, :]
        out_i *= col_weights[None, None, :]
        return out_r, out_i

    sgn_c = row_sgn[None, :, :cw]
    bot_r = sgn_c * y_r_half_a[:, rev_rows, :][:, :, rev_cols]
    bot_i = -sgn_c * y_i_half_a[:, rev_rows, :][:, :, rev_cols]
    out_r = do("concatenate", [y_r_half_a[:, :, :cw], bot_r], axis=1)
    out_i = do("concatenate", [y_i_half_a[:, :, :cw], bot_i], axis=1)
    return (
        out_r * col_weights[None, None, :],
        out_i * col_weights[None, None, :],
    )


def _uarray_forward_numpy(
    a_r: np.ndarray,
    a_i: np.ndarray,
    b_r: np.ndarray,
    b_i: np.ndarray,
    rootpq: list[
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Zero-concatenate half-column NumPy fast path for forward U."""
    n_e = int(a_r.shape[0])
    dtype = a_r.dtype
    u_r_list: list[np.ndarray] = [np.ones((n_e, 1, 1), dtype=dtype)]
    u_i_list: list[np.ndarray] = [np.zeros((n_e, 1, 1), dtype=dtype)]

    ar = a_r[:, None, None]
    ai = a_i[:, None, None]
    br = b_r[:, None, None]
    bi = b_i[:, None, None]
    ar1 = a_r[:, None]
    ai1 = a_i[:, None]
    br1 = b_r[:, None]
    bi1 = b_i[:, None]

    for twoj, (r_a, r_b, even_sgn, _) in enumerate(rootpq, start=1):
        prev_r = u_r_list[-1]
        prev_i = u_i_list[-1]
        cw = twoj // 2 + 1
        pw = int(prev_r.shape[2])
        u_r = np.empty((n_e, twoj + 1, cw), dtype=dtype)
        u_i = np.empty((n_e, twoj + 1, cw), dtype=dtype)

        pa_r = ar * prev_r + ai * prev_i
        pa_i = ar * prev_i - ai * prev_r
        pb_r = br * prev_r + bi * prev_i
        pb_i = br * prev_i - bi * prev_r

        ra_p = r_a[:, :pw]
        rb_p = r_b[:, :pw]
        u_r[:, :twoj, :pw] = ra_p[None, :-1, :] * pa_r
        u_r[:, -1, :pw] = -rb_p[None, -1, :] * pb_r[:, -1, :]
        if twoj > 1:
            u_r[:, 1:twoj, :pw] -= rb_p[None, 1:twoj, :] * pb_r[:, :-1, :]

        u_i[:, :twoj, :pw] = ra_p[None, :-1, :] * pa_i
        u_i[:, -1, :pw] = -rb_p[None, -1, :] * pb_i[:, -1, :]
        if twoj > 1:
            u_i[:, 1:twoj, :pw] -= rb_p[None, 1:twoj, :] * pb_i[:, :-1, :]

        if even_sgn is not None:
            # Extra column cw - 1 from mirrored last column of prev.
            mr = even_sgn[None, :] * prev_r[:, ::-1, -1]
            mi = -even_sgn[None, :] * prev_i[:, ::-1, -1]
            c_ar = ar1 * mr + ai1 * mi
            c_ai = ar1 * mi - ai1 * mr
            c_br = br1 * mr + bi1 * mi
            c_bi = br1 * mi - bi1 * mr
            ra_c = r_a[:, -1]
            rb_c = r_b[:, -1]
            u_r[:, :twoj, -1] = ra_c[None, :-1] * c_ar
            u_r[:, -1, -1] = -rb_c[-1] * c_br[:, -1]
            u_r[:, 1:twoj, -1] -= rb_c[None, 1:twoj] * c_br[:, :-1]
            u_i[:, :twoj, -1] = ra_c[None, :-1] * c_ai
            u_i[:, -1, -1] = -rb_c[-1] * c_bi[:, -1]
            u_i[:, 1:twoj, -1] -= rb_c[None, 1:twoj] * c_bi[:, :-1]

        u_r_list.append(u_r)
        u_i_list.append(u_i)
    return u_r_list, u_i_list


def _uarray_backward_numpy(
    a_r: np.ndarray,
    a_i: np.ndarray,
    b_r: np.ndarray,
    b_i: np.ndarray,
    u_r_list: list[np.ndarray],
    u_i_list: list[np.ndarray],
    y_r_list: list[np.ndarray],
    y_i_list: list[np.ndarray],
    rootpq: list[
        tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]
    ],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-concatenate half-column NumPy fast path for reverse recurrence."""
    g_ar = np.zeros_like(a_r)
    g_ai = np.zeros_like(a_r)
    g_br = np.zeros_like(a_r)
    g_bi = np.zeros_like(a_r)

    ar = a_r[:, None, None]
    ai = a_i[:, None, None]
    br = b_r[:, None, None]
    bi = b_i[:, None, None]
    ar1 = a_r[:, None]
    ai1 = a_i[:, None]
    br1 = b_r[:, None]
    bi1 = b_i[:, None]

    adj_r = y_r_list[-1]
    adj_i = y_i_list[-1]

    for twoj in range(len(rootpq), 0, -1):
        r_a, r_b, even_sgn, _ = rootpq[twoj - 1]
        prev_r = u_r_list[twoj - 1]
        prev_i = u_i_list[twoj - 1]
        pw = int(prev_r.shape[2])

        gr_p = adj_r[:, :, :pw]
        gi_p = adj_i[:, :, :pw]
        ra_p = r_a[:, :pw]
        rb_p = r_b[:, :pw]

        wa_r = gr_p[:, :-1, :] * ra_p[None, :-1, :]
        wa_i = gi_p[:, :-1, :] * ra_p[None, :-1, :]
        wb_r = gr_p[:, 1:, :] * rb_p[None, 1:, :]
        wb_i = gi_p[:, 1:, :] * rb_p[None, 1:, :]

        g_ar += (wa_r * prev_r + wa_i * prev_i).sum(axis=(1, 2))
        g_ai += (wa_r * prev_i - wa_i * prev_r).sum(axis=(1, 2))
        g_br -= (wb_r * prev_r + wb_i * prev_i).sum(axis=(1, 2))
        g_bi -= (wb_r * prev_i - wb_i * prev_r).sum(axis=(1, 2))

        dprev_r = (ar * wa_r - ai * wa_i) - (br * wb_r - bi * wb_i)
        dprev_i = (ai * wa_r + ar * wa_i) - (bi * wb_r + br * wb_i)

        if even_sgn is not None:
            mr = even_sgn[None, :] * prev_r[:, ::-1, -1]
            mi = -even_sgn[None, :] * prev_i[:, ::-1, -1]
            gc_r = adj_r[:, :, -1]
            gc_i = adj_i[:, :, -1]
            wca_r = gc_r[:, :-1] * r_a[None, :-1, -1]
            wca_i = gc_i[:, :-1] * r_a[None, :-1, -1]
            wcb_r = gc_r[:, 1:] * r_b[None, 1:, -1]
            wcb_i = gc_i[:, 1:] * r_b[None, 1:, -1]

            g_ar += (wca_r * mr + wca_i * mi).sum(axis=1)
            g_ai += (wca_r * mi - wca_i * mr).sum(axis=1)
            g_br -= (wcb_r * mr + wcb_i * mi).sum(axis=1)
            g_bi -= (wcb_r * mi - wcb_i * mr).sum(axis=1)

            dm_r = (ar1 * wca_r - ai1 * wca_i) - (br1 * wcb_r - bi1 * wcb_i)
            dm_i = (ai1 * wca_r + ar1 * wca_i) - (bi1 * wcb_r + br1 * wcb_i)
            dprev_r[:, :, -1] += (even_sgn[None, :] * dm_r)[:, ::-1]
            dprev_i[:, :, -1] -= (even_sgn[None, :] * dm_i)[:, ::-1]

        adj_r = y_r_list[twoj - 1] + dprev_r
        adj_i = y_i_list[twoj - 1] + dprev_i

    return g_ar, g_ai, g_br, g_bi


def _uarray_forward_torch(
    a_r: Any,
    a_i: Any,
    b_r: Any,
    b_i: Any,
    rootpq: list[tuple[Any, Any, Any, Any]],
) -> tuple[list[Any], list[Any]]:
    """Zero-cat eager PyTorch fast path when geometry requires no grad."""
    import torch

    n_e = int(a_r.shape[0])
    dtype = a_r.dtype
    device = a_r.device
    u_r_list: list[Any] = [torch.ones((n_e, 1, 1), dtype=dtype, device=device)]
    u_i_list: list[Any] = [torch.zeros((n_e, 1, 1), dtype=dtype, device=device)]

    ar = a_r[:, None, None]
    ai = a_i[:, None, None]
    br = b_r[:, None, None]
    bi = b_i[:, None, None]
    ar1 = a_r[:, None]
    ai1 = a_i[:, None]
    br1 = b_r[:, None]
    bi1 = b_i[:, None]

    for twoj, (r_a, r_b, even_sgn, even_rev) in enumerate(rootpq, start=1):
        prev_r = u_r_list[-1]
        prev_i = u_i_list[-1]
        cw = twoj // 2 + 1
        pw = int(prev_r.shape[2])
        u_r = torch.empty((n_e, twoj + 1, cw), dtype=dtype, device=device)
        u_i = torch.empty((n_e, twoj + 1, cw), dtype=dtype, device=device)

        pa_r = ar * prev_r + ai * prev_i
        pa_i = ar * prev_i - ai * prev_r
        pb_r = br * prev_r + bi * prev_i
        pb_i = br * prev_i - bi * prev_r

        ra_p = r_a[:, :pw]
        rb_p = r_b[:, :pw]
        u_r[:, :twoj, :pw] = ra_p[None, :-1, :] * pa_r
        u_r[:, -1, :pw] = -rb_p[None, -1, :] * pb_r[:, -1, :]
        if twoj > 1:
            u_r[:, 1:twoj, :pw] -= rb_p[None, 1:twoj, :] * pb_r[:, :-1, :]

        u_i[:, :twoj, :pw] = ra_p[None, :-1, :] * pa_i
        u_i[:, -1, :pw] = -rb_p[None, -1, :] * pb_i[:, -1, :]
        if twoj > 1:
            u_i[:, 1:twoj, :pw] -= rb_p[None, 1:twoj, :] * pb_i[:, :-1, :]

        if even_sgn is not None:
            mr = even_sgn[None, :] * prev_r[:, even_rev, -1]
            mi = -even_sgn[None, :] * prev_i[:, even_rev, -1]
            c_ar = ar1 * mr + ai1 * mi
            c_ai = ar1 * mi - ai1 * mr
            c_br = br1 * mr + bi1 * mi
            c_bi = br1 * mi - bi1 * mr
            ra_c = r_a[:, -1]
            rb_c = r_b[:, -1]
            u_r[:, :twoj, -1] = ra_c[None, :-1] * c_ar
            u_r[:, -1, -1] = -rb_c[-1] * c_br[:, -1]
            u_r[:, 1:twoj, -1] -= rb_c[None, 1:twoj] * c_br[:, :-1]
            u_i[:, :twoj, -1] = ra_c[None, :-1] * c_ai
            u_i[:, -1, -1] = -rb_c[-1] * c_bi[:, -1]
            u_i[:, 1:twoj, -1] -= rb_c[None, 1:twoj] * c_bi[:, :-1]

        u_r_list.append(u_r)
        u_i_list.append(u_i)
    return u_r_list, u_i_list


def _uarray_backward_torch(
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
    """Zero-cat eager PyTorch fast path for reverse U recurrence."""
    import torch

    g_ar = torch.zeros_like(a_r)
    g_ai = torch.zeros_like(a_r)
    g_br = torch.zeros_like(a_r)
    g_bi = torch.zeros_like(a_r)

    ar = a_r[:, None, None]
    ai = a_i[:, None, None]
    br = b_r[:, None, None]
    bi = b_i[:, None, None]
    ar1 = a_r[:, None]
    ai1 = a_i[:, None]
    br1 = b_r[:, None]
    bi1 = b_i[:, None]

    adj_r = y_r_list[-1]
    adj_i = y_i_list[-1]

    for twoj in range(len(rootpq), 0, -1):
        r_a, r_b, even_sgn, even_rev = rootpq[twoj - 1]
        prev_r = u_r_list[twoj - 1]
        prev_i = u_i_list[twoj - 1]
        pw = int(prev_r.shape[2])

        gr_p = adj_r[:, :, :pw]
        gi_p = adj_i[:, :, :pw]
        ra_p = r_a[:, :pw]
        rb_p = r_b[:, :pw]

        wa_r = gr_p[:, :-1, :] * ra_p[None, :-1, :]
        wa_i = gi_p[:, :-1, :] * ra_p[None, :-1, :]
        wb_r = gr_p[:, 1:, :] * rb_p[None, 1:, :]
        wb_i = gi_p[:, 1:, :] * rb_p[None, 1:, :]

        g_ar += (wa_r * prev_r + wa_i * prev_i).sum(dim=(1, 2))
        g_ai += (wa_r * prev_i - wa_i * prev_r).sum(dim=(1, 2))
        g_br -= (wb_r * prev_r + wb_i * prev_i).sum(dim=(1, 2))
        g_bi -= (wb_r * prev_i - wb_i * prev_r).sum(dim=(1, 2))

        dprev_r = (ar * wa_r - ai * wa_i) - (br * wb_r - bi * wb_i)
        dprev_i = (ai * wa_r + ar * wa_i) - (bi * wb_r + br * wb_i)

        if even_sgn is not None:
            mr = even_sgn[None, :] * prev_r[:, even_rev, -1]
            mi = -even_sgn[None, :] * prev_i[:, even_rev, -1]
            gc_r = adj_r[:, :, -1]
            gc_i = adj_i[:, :, -1]
            wca_r = gc_r[:, :-1] * r_a[None, :-1, -1]
            wca_i = gc_i[:, :-1] * r_a[None, :-1, -1]
            wcb_r = gc_r[:, 1:] * r_b[None, 1:, -1]
            wcb_i = gc_i[:, 1:] * r_b[None, 1:, -1]

            g_ar += (wca_r * mr + wca_i * mi).sum(dim=1)
            g_ai += (wca_r * mi - wca_i * mr).sum(dim=1)
            g_br -= (wcb_r * mr + wcb_i * mi).sum(dim=1)
            g_bi -= (wcb_r * mi - wcb_i * mr).sum(dim=1)

            dm_r = (ar1 * wca_r - ai1 * wca_i) - (br1 * wcb_r - bi1 * wcb_i)
            dm_i = (ai1 * wca_r + ar1 * wca_i) - (bi1 * wcb_r + br1 * wcb_i)
            dprev_r[:, :, -1] += (even_sgn[None, :] * dm_r)[:, even_rev]
            dprev_i[:, :, -1] -= (even_sgn[None, :] * dm_i)[:, even_rev]

        adj_r = y_r_list[twoj - 1] + dprev_r
        adj_i = y_i_list[twoj - 1] + dprev_i

    return g_ar, g_ai, g_br, g_bi


def _uarray_forward(
    a_r: Any,
    a_i: Any,
    b_r: Any,
    b_i: Any,
    rootpq: list[tuple[Any, Any, Any, Any]],
) -> tuple[list[Any], list[Any]]:
    """Compute half-column ``U^{(j)}`` for ``2j = 0 .. twojmax`` on edges.

    Returns ``(u_r_list, u_i_list)`` where entry ``twoj`` has shape
    ``(E, twoj+1, twoj//2+1)``.
    """
    if _is_numpy_array(a_r):
        return _uarray_forward_numpy(a_r, a_i, b_r, b_i, rootpq)
    if _is_eager_torch_no_grad(a_r, a_i, b_r, b_i):
        return _uarray_forward_torch(a_r, a_i, b_r, b_i, rootpq)
    n_e = int(a_r.shape[0])
    u_r_list: list[Any] = [do("ones", (n_e, 1, 1), like=a_r)]
    u_i_list: list[Any] = [do("zeros", (n_e, 1, 1), like=a_r)]

    ar = a_r[:, None, None]
    ai = a_i[:, None, None]
    br = b_r[:, None, None]
    bi = b_i[:, None, None]

    for twoj, (r_a, r_b, even_sgn, even_rev) in enumerate(rootpq, start=1):
        prev_r = u_r_list[-1]
        prev_i = u_i_list[-1]
        if even_sgn is not None:
            mr = even_sgn[None, :, None] * prev_r[:, even_rev, -1:]
            mi = -even_sgn[None, :, None] * prev_i[:, even_rev, -1:]
            prev_r = do("concatenate", [prev_r, mr], axis=2)
            prev_i = do("concatenate", [prev_i, mi], axis=2)

        pa_r = ar * prev_r + ai * prev_i
        pa_i = ar * prev_i - ai * prev_r
        pb_r = br * prev_r + bi * prev_i
        pb_i = br * prev_i - bi * prev_r

        r0_r = r_a[None, :1, :] * pa_r[:, :1, :]
        r0_i = r_a[None, :1, :] * pa_i[:, :1, :]
        rl_r = -r_b[None, -1:, :] * pb_r[:, -1:, :]
        rl_i = -r_b[None, -1:, :] * pb_i[:, -1:, :]
        if twoj > 1:
            rm_r = (
                r_a[None, 1:-1, :] * pa_r[:, 1:, :]
                - r_b[None, 1:-1, :] * pb_r[:, :-1, :]
            )
            rm_i = (
                r_a[None, 1:-1, :] * pa_i[:, 1:, :]
                - r_b[None, 1:-1, :] * pb_i[:, :-1, :]
            )
            u_r = do("concatenate", [r0_r, rm_r, rl_r], axis=1)
            u_i = do("concatenate", [r0_i, rm_i, rl_i], axis=1)
        else:
            u_r = do("concatenate", [r0_r, rl_r], axis=1)
            u_i = do("concatenate", [r0_i, rl_i], axis=1)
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
    """Reverse-mode adjoint of half-column :func:`_uarray_forward`.

    Given per-edge folded half-column cotangents ``y_r_list[twoj]`` and
    ``y_i_list[twoj]`` (shape ``(E, twoj+1, twoj//2+1)``), returns
    ``(g_ar, g_ai, g_br, g_bi)`` of shape ``(E,)``.
    """
    if _is_numpy_array(a_r):
        return _uarray_backward_numpy(
            a_r, a_i, b_r, b_i, u_r_list, u_i_list, y_r_list, y_i_list, rootpq
        )
    if _is_eager_torch_no_grad(
        a_r, a_i, b_r, b_i, y_r_list[-1], y_i_list[-1]
    ):
        return _uarray_backward_torch(
            a_r, a_i, b_r, b_i, u_r_list, u_i_list, y_r_list, y_i_list, rootpq
        )
    g_ar = a_r * 0.0
    g_ai = a_r * 0.0
    g_br = a_r * 0.0
    g_bi = a_r * 0.0

    ar = a_r[:, None, None]
    ai = a_i[:, None, None]
    br = b_r[:, None, None]
    bi = b_i[:, None, None]

    adj_r = y_r_list[-1]
    adj_i = y_i_list[-1]

    for twoj in range(len(rootpq), 0, -1):
        r_a, r_b, even_sgn, even_rev = rootpq[twoj - 1]
        prev_r = u_r_list[twoj - 1]
        prev_i = u_i_list[twoj - 1]
        if even_sgn is not None:
            mr = even_sgn[None, :, None] * prev_r[:, even_rev, -1:]
            mi = -even_sgn[None, :, None] * prev_i[:, even_rev, -1:]
            prev_r = do("concatenate", [prev_r, mr], axis=2)
            prev_i = do("concatenate", [prev_i, mi], axis=2)

        wa_r = adj_r[:, :-1, :] * r_a[None, :-1, :]
        wa_i = adj_i[:, :-1, :] * r_a[None, :-1, :]
        wb_r = adj_r[:, 1:, :] * r_b[None, 1:, :]
        wb_i = adj_i[:, 1:, :] * r_b[None, 1:, :]
        g_ar = g_ar + do("sum", wa_r * prev_r + wa_i * prev_i, axis=(1, 2))
        g_ai = g_ai + do("sum", wa_r * prev_i - wa_i * prev_r, axis=(1, 2))
        g_br = g_br - do("sum", wb_r * prev_r + wb_i * prev_i, axis=(1, 2))
        g_bi = g_bi - do("sum", wb_r * prev_i - wb_i * prev_r, axis=(1, 2))

        dprev_r = (ar * wa_r - ai * wa_i) - (br * wb_r - bi * wb_i)
        dprev_i = (ai * wa_r + ar * wa_i) - (bi * wb_r + br * wb_i)

        if even_sgn is not None:
            add_r = (even_sgn[None, :] * dprev_r[:, :, -1])[:, even_rev]
            add_i = -(even_sgn[None, :] * dprev_i[:, :, -1])[:, even_rev]
            pw = int(u_r_list[twoj - 1].shape[2])
            if pw > 1:
                dprev_r = do(
                    "concatenate",
                    [
                        dprev_r[:, :, :-2],
                        (dprev_r[:, :, -2] + add_r)[:, :, None],
                    ],
                    axis=2,
                )
                dprev_i = do(
                    "concatenate",
                    [
                        dprev_i[:, :, :-2],
                        (dprev_i[:, :, -2] + add_i)[:, :, None],
                    ],
                    axis=2,
                )
            else:
                dprev_r = (dprev_r[:, :, 0] + add_r)[:, :, None]
                dprev_i = (dprev_i[:, :, 0] + add_i)[:, :, None]

        adj_r = y_r_list[twoj - 1] + dprev_r
        adj_i = y_i_list[twoj - 1] + dprev_i

    return g_ar, g_ai, g_br, g_bi


def _contract_z(cg: Any, u1: Any, u2: Any) -> Any:
    """Real contraction ``Z_{ab} = sum cg_{xya} cg_{zwb} u1_{xz} u2_{yw}``."""
    n = int(u1.shape[0])
    x, y, a = int(cg.shape[0]), int(cg.shape[1]), int(cg.shape[2])
    cg_x_ya = do("reshape", cg, (x, y * a))
    cg_zw_b = do("reshape", cg, (x * y, a))
    u1_nz_x = do("reshape", do("transpose", u1, (0, 2, 1)), (n * x, x))
    p = do("reshape", do("matmul", u1_nz_x, cg_x_ya), (n, x, y, a))
    p = do("reshape", do("transpose", p, (0, 3, 1, 2)), (n, a * x, y))
    q = do("matmul", p, u2)
    out = do("matmul", do("reshape", q, (n * a, x * y)), cg_zw_b)
    return do("reshape", out, (n, a, a))


def _contract_z_complex_numpy(
    cg: np.ndarray,
    u1r: np.ndarray,
    u1i: np.ndarray,
    u2r: np.ndarray,
    u2i: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct NumPy BLAS matmul fast path for :func:`_contract_z_complex`."""
    n = u1r.shape[0]
    x, y, a = cg.shape
    cg_x_ya = cg.reshape(x, y * a)
    cg_zw_b = cg.reshape(x * y, a)

    pr = (
        (u1r.transpose(0, 2, 1).reshape(n * x, x) @ cg_x_ya)
        .reshape(n, x, y, a)
        .transpose(0, 3, 1, 2)
        .reshape(n, a * x, y)
    )
    pi = (
        (u1i.transpose(0, 2, 1).reshape(n * x, x) @ cg_x_ya)
        .reshape(n, x, y, a)
        .transpose(0, 3, 1, 2)
        .reshape(n, a * x, y)
    )

    qr = (pr @ u2r) - (pi @ u2i)
    qi = (pr @ u2i) + (pi @ u2r)
    zr = (qr.reshape(n * a, x * y) @ cg_zw_b).reshape(n, a, a)
    zi = (qi.reshape(n * a, x * y) @ cg_zw_b).reshape(n, a, a)
    return zr, zi


def _contract_z_complex(
    cg: Any, u1r: Any, u1i: Any, u2r: Any, u2i: Any
) -> tuple[Any, Any]:
    """Complex ``Z = (u1r + i u1i) ⊗_cg (u2r + i u2i)`` via BLAS matmul."""
    if _is_numpy_array(u1r):
        return _contract_z_complex_numpy(cg, u1r, u1i, u2r, u2i)
    n = int(u1r.shape[0])
    x, y, a = int(cg.shape[0]), int(cg.shape[1]), int(cg.shape[2])
    cg_x_ya = do("reshape", cg, (x, y * a))
    cg_zw_b = do("reshape", cg, (x * y, a))

    u1r_nz_x = do("reshape", do("transpose", u1r, (0, 2, 1)), (n * x, x))
    pr = do("reshape", do("matmul", u1r_nz_x, cg_x_ya), (n, x, y, a))
    pr = do("reshape", do("transpose", pr, (0, 3, 1, 2)), (n, a * x, y))

    u1i_nz_x = do("reshape", do("transpose", u1i, (0, 2, 1)), (n * x, x))
    pi = do("reshape", do("matmul", u1i_nz_x, cg_x_ya), (n, x, y, a))
    pi = do("reshape", do("transpose", pi, (0, 3, 1, 2)), (n, a * x, y))

    qr = do("matmul", pr, u2r) - do("matmul", pi, u2i)
    qi = do("matmul", pr, u2i) + do("matmul", pi, u2r)

    zr = do(
        "reshape",
        do("matmul", do("reshape", qr, (n * a, x * y)), cg_zw_b),
        (n, a, a),
    )
    zi = do(
        "reshape",
        do("matmul", do("reshape", qi, (n * a, x * y)), cg_zw_b),
        (n, a, a),
    )
    return zr, zi


def _contract_z_group_half_numpy(
    jcs: tuple[int, ...],
    has: tuple[int, ...],
    c_x_yd: np.ndarray,
    cg_zw_list: tuple[np.ndarray, ...],
    u1r: np.ndarray,
    u1i: np.ndarray,
    u2r: np.ndarray,
    u2i: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """NumPy BLAS fast path computing half-``a`` ``Z`` for all ``jc``."""
    n = int(u1r.shape[0])
    x = int(u1r.shape[1])
    y = int(u2r.shape[1])
    d_half = sum(has)
    pr = (
        (u1r.transpose(0, 2, 1).reshape(n * x, x) @ c_x_yd)
        .reshape(n, x, y, d_half)
        .transpose(0, 3, 1, 2)
        .reshape(n, d_half * x, y)
    )
    pi = (
        (u1i.transpose(0, 2, 1).reshape(n * x, x) @ c_x_yd)
        .reshape(n, x, y, d_half)
        .transpose(0, 3, 1, 2)
        .reshape(n, d_half * x, y)
    )
    qr = ((pr @ u2r) - (pi @ u2i)).reshape(n, d_half, x * y)
    qi = ((pr @ u2i) + (pi @ u2r)).reshape(n, d_half, x * y)

    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    off = 0
    for jc, ha, cg_zw in zip(jcs, has, cg_zw_list, strict=True):
        qcr = qr[:, off : off + ha, :].reshape(n * ha, x * y)
        qci = qi[:, off : off + ha, :].reshape(n * ha, x * y)
        off += ha
        out[jc] = (
            (qcr @ cg_zw).reshape(n, ha, jc + 1),
            (qci @ cg_zw).reshape(n, ha, jc + 1),
        )
    return out


def _contract_z_group_half(
    jcs: tuple[int, ...],
    has: tuple[int, ...],
    c_x_yd: Any,
    cg_zw_list: tuple[Any, ...],
    u1r: Any,
    u1i: Any,
    u2r: Any,
    u2i: Any,
) -> dict[int, tuple[Any, Any]]:
    """Compute half-``a`` complex ``Z`` for all coupled ``jc``."""
    if _is_numpy_array(u1r):
        return _contract_z_group_half_numpy(
            jcs, has, c_x_yd, cg_zw_list, u1r, u1i, u2r, u2i
        )
    n = int(u1r.shape[0])
    x = int(u1r.shape[1])
    y = int(u2r.shape[1])
    d_half = sum(has)

    u1r_nz_x = do("reshape", do("transpose", u1r, (0, 2, 1)), (n * x, x))
    pr = do("reshape", do("matmul", u1r_nz_x, c_x_yd), (n, x, y, d_half))
    pr = do("reshape", do("transpose", pr, (0, 3, 1, 2)), (n, d_half * x, y))

    u1i_nz_x = do("reshape", do("transpose", u1i, (0, 2, 1)), (n * x, x))
    pi = do("reshape", do("matmul", u1i_nz_x, c_x_yd), (n, x, y, d_half))
    pi = do("reshape", do("transpose", pi, (0, 3, 1, 2)), (n, d_half * x, y))

    qr = do(
        "reshape",
        do("matmul", pr, u2r) - do("matmul", pi, u2i),
        (n, d_half, x * y),
    )
    qi = do(
        "reshape",
        do("matmul", pr, u2i) + do("matmul", pi, u2r),
        (n, d_half, x * y),
    )

    out: dict[int, tuple[Any, Any]] = {}
    off = 0
    for jc, ha, cg_zw in zip(jcs, has, cg_zw_list, strict=True):
        qcr = do("reshape", qr[:, off : off + ha, :], (n * ha, x * y))
        qci = do("reshape", qi[:, off : off + ha, :], (n * ha, x * y))
        off += ha
        out[jc] = (
            do("reshape", do("matmul", qcr, cg_zw), (n, ha, jc + 1)),
            do("reshape", do("matmul", qci, cg_zw), (n, ha, jc + 1)),
        )
    return out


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
            ja, jb, u1, u2 = (
                (j1, j2, u_self[j1], u_self[j2])
                if j1 <= j2
                else (j2, j1, u_self[j2], u_self[j1])
            )
            z = _contract_z(cg[(ja, jb, j)], u1, u2)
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
                        ja, jb, u1, u2 = (
                            (j1, j2, u1_ch[j1], u2_ch[j2])
                            if j1 <= j2
                            else (j2, j1, u2_ch[j2], u1_ch[j1])
                        )
                        z = _contract_z(cg[(ja, jb, j)], u1, u2)
                        scale = 1.0 / float(j + 1) if bnormflag else 1.0
                        b0[self_ch, idx_out] = scale * float(
                            np.sum(u3_ch[j] * z)
                        )
                        idx_out += 1
    return b0


@dc.dataclass
class _ComplexZMap:
    """Internal NumPy complex128 ``(ha, jc+1, N)`` cache passed to ``yi``."""

    data: dict[tuple[int, int, int, int, int], np.ndarray]
    n_atoms: int


def _bispectrum_and_z_complex_numpy(
    u_c: list[list[np.ndarray]],
    idxb: tuple[tuple[int, int, int], ...],
    buckets_np: dict[tuple[int, int], tuple[Any, ...]],
    chan_pairs: tuple[tuple[int, int, int, int], ...],
    half_weights: list[np.ndarray],
    bnormflag: int,
    bzero: np.ndarray | None,
    species: np.ndarray,
    chemflag: int,
    keep_cache: bool,
) -> tuple[np.ndarray, _ComplexZMap | None]:
    """Bucketed complex128-view BLAS path given ``u_c[ch][j] (m, m, N)``."""
    n_ch = len(u_c)
    twojmax = len(u_c[0]) - 1
    n = int(u_c[0][0].shape[2])
    n_features = len(idxb) * (n_ch**3)
    if n == 0:
        b_empty = np.zeros((0, n_features), dtype=np.float64)
        return b_empty, (_ComplexZMap({}, 0) if keep_cache else None)

    u_c_rev = [[np.ascontiguousarray(u[::-1]) for u in ch] for ch in u_c]

    max_x = twojmax + 1
    kb_buf = np.empty(max_x * max_x * max_x * n, dtype=np.complex128)
    qs_buf = np.empty(max_x * max_x * max_x * 2 * n, dtype=np.float64)

    z_map_c: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    for ja, ca, jb, cb in chan_pairs:
        jcs, has, b_full, b_diag, cg_zw_t_list = buckets_np[(ja, jb)]
        buckets = b_diag if (ja == jb and ca == cb) else b_full
        x, y = ja + 1, jb + 1
        u1c = u_c[ca][ja]
        u2c_r = u_c_rev[cb][jb]
        z_list = [
            np.empty((ha, jc + 1, 2 * n), dtype=np.float64)
            for jc, ha in zip(jcs, has, strict=True)
        ]
        for sl1, sl2_rev, targets, c_sub in buckets:
            nb = sl1.stop - sl1.start
            kb = kb_buf[: nb * x * y * n].reshape(nb, x, y, n)
            np.multiply(
                u1c[sl1][:, :, None, :],
                u2c_r[sl2_rev][:, None, :, :],
                out=kb,
            )
            nk = len(targets)
            qs = qs_buf[: nk * x * y * 2 * n].reshape(nk, x * y * 2 * n)
            np.matmul(
                c_sub,
                kb.view(np.float64).reshape(nb, x * y * 2 * n),
                out=qs,
            )
            qs3 = qs.reshape(nk, x * y, 2 * n)
            for m, (t_idx, ia) in enumerate(targets):
                np.matmul(cg_zw_t_list[t_idx], qs3[m], out=z_list[t_idx][ia])
        for t_idx, (jc, ha) in enumerate(zip(jcs, has, strict=True)):
            z_map_c[(ja, ca, jb, cb, jc)] = (
                z_list[t_idx].view(np.complex128).reshape(ha, jc + 1, n)
            )

    b_mat = np.empty((n, n_features), dtype=np.float64)
    col = 0
    for c1 in range(n_ch):
        for c2 in range(n_ch):
            for c3 in range(n_ch):
                for j1, j2, j in idxb:
                    key = (
                        (j1, c1, j2, c2, j)
                        if (j1, c1) <= (j2, c2)
                        else (j2, c2, j1, c1, j)
                    )
                    zc = z_map_c[key]
                    ha = j // 2 + 1
                    u3c = u_c[c3][j][:ha]
                    scale = 1.0 / float(j + 1) if bnormflag else 1.0
                    wa = half_weights[j][:, None, None]
                    b_mat[:, col] = scale * np.sum(
                        wa
                        * (
                            np.real(u3c) * np.real(zc)
                            + np.imag(u3c) * np.imag(zc)
                        ),
                        axis=(0, 1),
                    )
                    col += 1

    if bzero is not None:
        if chemflag:
            b_mat -= bzero[species]
        else:
            b_mat -= bzero
    return b_mat, (_ComplexZMap(z_map_c, n) if keep_cache else None)


def _bispectrum_and_z_numpy(
    utot_r: list[list[np.ndarray]],
    utot_i: list[list[np.ndarray]],
    idxb: tuple[tuple[int, int, int], ...],
    buckets_np: dict[tuple[int, int], tuple[Any, ...]],
    chan_pairs: tuple[tuple[int, int, int, int], ...],
    half_weights: list[np.ndarray],
    bnormflag: int,
    bzero: np.ndarray | None,
    species: np.ndarray,
    chemflag: int,
    keep_cache: bool,
) -> tuple[np.ndarray, _ComplexZMap | None]:
    """Bucketed complex128-view BLAS path for NumPy float64 bispectrum."""
    n_ch = len(utot_r)
    u_c = [
        [
            np.ascontiguousarray((ur + 1j * ui).transpose(1, 2, 0))
            for ur, ui in zip(utot_r[c], utot_i[c], strict=True)
        ]
        for c in range(n_ch)
    ]
    return _bispectrum_and_z_complex_numpy(
        u_c,
        idxb,
        buckets_np,
        chan_pairs,
        half_weights,
        bnormflag,
        bzero,
        species,
        chemflag,
        keep_cache,
    )


def _compute_yi_folded_complex_numpy(
    z_cache: _ComplexZMap,
    yi_plan: tuple[Any, ...],
    g_b: np.ndarray,
    n_ch: int,
    twojmax: int,
    mirror_row_sgn: list[np.ndarray | None],
    half_weights: list[np.ndarray],
    adj_sgn: list[np.ndarray | None],
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    """Return complex128 folded ``(y_c, y_adj_c)`` for half-edge SNAP."""
    n = z_cache.n_atoms
    z_map_c = z_cache.data
    y_acc: list[list[np.ndarray]] = [
        [
            np.zeros((j // 2 + 1, j + 1, n), dtype=np.complex128)
            for j in range(twojmax + 1)
        ]
        for _ in range(n_ch)
    ]
    if n > 0:
        for ja, ca, jb, cb, jc, targets in yi_plan:
            zc = z_map_c[(ja, ca, jb, cb, jc)]
            for tc, tj, cols, coeffs in targets:
                w = coeffs[0] * g_b[:, cols[0]]
                for col_i, coeff_i in zip(cols[1:], coeffs[1:], strict=True):
                    w = w + coeff_i * g_b[:, col_i]
                y_acc[tc][tj] += w[None, None, :] * zc

    y_out: list[list[np.ndarray]] = []
    y_adj: list[list[np.ndarray]] = []
    for c in range(n_ch):
        ch_y: list[np.ndarray] = []
        ch_a: list[np.ndarray] = []
        for j in range(twojmax + 1):
            cw = j // 2 + 1
            rem = j + 1 - cw
            y_ha = y_acc[c][j].transpose(2, 0, 1)  # (N, ha, 2j+1)
            row_sgn = mirror_row_sgn[j]
            hw = half_weights[j][None, None, :]
            if row_sgn is None:
                unfold = np.ascontiguousarray(y_ha)
            else:
                unfold = np.empty((n, j + 1, cw), dtype=np.complex128)
                unfold[:, :cw, :] = y_ha[:, :, :cw]
                src_col_start = j + 1 - cw
                sgn_c = row_sgn[None, :, :cw]
                tail = (
                    y_ha[:, rem - 1 :: -1, : src_col_start - 1 : -1].conj()
                    if src_col_start > 0
                    else y_ha[:, rem - 1 :: -1, ::-1].conj()
                )
                unfold[:, cw:, :] = sgn_c * tail
            adj = apply_su2_adjoint_half_complex_numpy(unfold, j, adj_sgn[j])
            adj *= hw
            unfold *= hw
            ch_y.append(unfold)
            ch_a.append(adj)
        y_out.append(ch_y)
        y_adj.append(ch_a)
    return y_out, y_adj


def _compute_yi_complex_numpy(
    z_cache: _ComplexZMap,
    yi_plan: tuple[Any, ...],
    g_b: np.ndarray,
    n_ch: int,
    twojmax: int,
    mirror_row_sgn: list[np.ndarray | None],
    half_weights: list[np.ndarray],
    adj_sgn: list[np.ndarray | None] | None = None,
) -> tuple[
    list[list[np.ndarray]],
    list[list[np.ndarray]],
    list[list[np.ndarray]] | None,
    list[list[np.ndarray]] | None,
]:
    """In-place NumPy ``compute_yi`` consuming :class:`_ComplexZMap`."""
    n = z_cache.n_atoms
    z_map_c = z_cache.data
    y_c: list[list[np.ndarray]] = [
        [
            np.zeros((j // 2 + 1, j + 1, n), dtype=np.complex128)
            for j in range(twojmax + 1)
        ]
        for _ in range(n_ch)
    ]
    if n > 0:
        for ja, ca, jb, cb, jc, targets in yi_plan:
            zc = z_map_c[(ja, ca, jb, cb, jc)]
            for tc, tj, cols, coeffs in targets:
                w = coeffs[0] * g_b[:, cols[0]]
                for col_i, coeff_i in zip(cols[1:], coeffs[1:], strict=True):
                    w = w + coeff_i * g_b[:, col_i]
                y_c[tc][tj] += w[None, None, :] * zc

    y_r_out: list[list[np.ndarray]] = []
    y_i_out: list[list[np.ndarray]] = []
    y_adj_r: list[list[np.ndarray]] | None = [] if adj_sgn is not None else None
    y_adj_i: list[list[np.ndarray]] | None = [] if adj_sgn is not None else None

    for c in range(n_ch):
        ch_r: list[np.ndarray] = []
        ch_i: list[np.ndarray] = []
        ch_ar: list[np.ndarray] = []
        ch_ai: list[np.ndarray] = []
        for j in range(twojmax + 1):
            cw = j // 2 + 1
            rem = j + 1 - cw
            yc = y_c[c][j]
            yr_ha = np.real(yc).transpose(2, 0, 1)
            yi_ha = np.imag(yc).transpose(2, 0, 1)
            row_sgn = mirror_row_sgn[j]
            hw = half_weights[j][None, None, :]
            if row_sgn is None:
                unfold_r = np.ascontiguousarray(yr_ha)
                unfold_i = np.ascontiguousarray(yi_ha)
            else:
                unfold_r = np.empty((n, j + 1, cw), dtype=np.float64)
                unfold_i = np.empty((n, j + 1, cw), dtype=np.float64)
                unfold_r[:, :cw, :] = yr_ha[:, :, :cw]
                unfold_i[:, :cw, :] = yi_ha[:, :, :cw]
                src_col_start = j + 1 - cw
                sgn_c = row_sgn[None, :, :cw]
                unfold_r[:, cw:, :] = (
                    sgn_c
                    * yr_ha[:, rem - 1 :: -1, : src_col_start - 1 : -1]
                    if src_col_start > 0
                    else sgn_c * yr_ha[:, rem - 1 :: -1, ::-1]
                )
                unfold_i[:, cw:, :] = (
                    -sgn_c
                    * yi_ha[:, rem - 1 :: -1, : src_col_start - 1 : -1]
                    if src_col_start > 0
                    else -sgn_c * yi_ha[:, rem - 1 :: -1, ::-1]
                )
            if adj_sgn is not None:
                ar, ai = apply_su2_adjoint_half_numpy(
                    unfold_r, unfold_i, j, adj_sgn[j]
                )
                ar *= hw
                ai *= hw
                ch_ar.append(ar)
                ch_ai.append(ai)
            unfold_r *= hw
            unfold_i *= hw
            ch_r.append(unfold_r)
            ch_i.append(unfold_i)
        y_r_out.append(ch_r)
        y_i_out.append(ch_i)
        if y_adj_r is not None and y_adj_i is not None:
            y_adj_r.append(ch_ar)
            y_adj_i.append(ch_ai)
    return y_r_out, y_i_out, y_adj_r, y_adj_i


def bispectrum_and_adjoint(
    utot_r: list[list[Any]],
    utot_i: list[list[Any]],
    idxb: tuple[tuple[int, int, int], ...],
    groups: dict[tuple[int, int], tuple[Any, ...]],
    chan_pairs: tuple[tuple[int, int, int, int], ...],
    half_weights: list[Any],
    bnormflag: int,
    bzero: Any | None,
    species: Any,
    chemflag: int,
    *,
    keep_cache: bool = False,
    buckets_np: dict[tuple[int, int], tuple[Any, ...]] | None = None,
) -> tuple[Any, Any]:
    """Compute bispectrum ``B (N, n_features)`` using grouped half-``a`` ``Z``.

    When ``keep_cache=True``, ``groups`` and ``chan_pairs`` cover all canonical
    ``idxz`` triples needed by :func:`compute_yi` and the resulting half-``a``
    ``Z`` map is returned for reuse in the backward pass.
    """
    if (
        buckets_np is not None
        and _is_numpy_array(utot_r[0][0])
        and utot_r[0][0].dtype == "float64"
    ):
        return _bispectrum_and_z_numpy(
            utot_r,
            utot_i,
            idxb,
            buckets_np,
            chan_pairs,
            half_weights,
            bnormflag,
            bzero,
            species,
            chemflag,
            keep_cache,
        )
    n_ch = len(utot_r)
    z_map: dict[tuple[int, int, int, int, int], tuple[Any, Any]] = {}
    for ja, ca, jb, cb in chan_pairs:
        jcs, has, c_x_yd, cg_zw_list = groups[(ja, jb)]
        z_group = _contract_z_group_half(
            jcs,
            has,
            c_x_yd,
            cg_zw_list,
            utot_r[ca][ja],
            utot_i[ca][ja],
            utot_r[cb][jb],
            utot_i[cb][jb],
        )
        for jc, z_pair in z_group.items():
            z_map[(ja, ca, jb, cb, jc)] = z_pair

    b_cols: list[Any] = []
    for c1 in range(n_ch):
        for c2 in range(n_ch):
            for c3 in range(n_ch):
                for j1, j2, j in idxb:
                    key = (
                        (j1, c1, j2, c2, j)
                        if (j1, c1) <= (j2, c2)
                        else (j2, c2, j1, c1, j)
                    )
                    zr, zi = z_map[key]
                    ha = j // 2 + 1
                    u3r = utot_r[c3][j][:, :ha, :]
                    u3i = utot_i[c3][j][:, :ha, :]
                    scale = 1.0 / float(j + 1) if bnormflag else 1.0
                    wa = half_weights[j][None, :, None]
                    val = scale * do(
                        "sum", wa * (u3r * zr + u3i * zi), axis=(1, 2)
                    )
                    b_cols.append(val)

    b_mat = do("stack", b_cols, axis=-1)
    if bzero is not None:
        if chemflag:
            b_mat = b_mat - bzero[species]
        else:
            b_mat = b_mat - bzero
    return b_mat, (z_map if keep_cache else None)


def compute_yi(
    utot_r: list[list[Any]],
    z_map: Any,
    yi_plan: tuple[Any, ...],
    g_b: Any,
    mirror_row_sgn: list[Any | None],
    half_weights: list[Any],
    rev_rem: list[Any | None],
    rev_col_src: list[Any | None],
) -> tuple[list[list[Any]], list[list[Any]]]:
    """Compute folded half-column ``Y[ch][twoj] = dE / dU_tot`` via SU(2) 3j.

    Accumulates directly from cached half-``a`` ``Z`` tensors using Wigner 3j
    permutation symmetry (no Clebsch-Gordan adjoint contraction), then converts
    each ``(N, ha, 2j+1)`` half-row tensor to the folded half-column layout
    ``(N, 2j+1, 2j//2+1)`` consumed by :func:`uarray_and_backward`.
    """
    n_ch = len(utot_r)
    twojmax = len(utot_r[0]) - 1
    if isinstance(z_map, _ComplexZMap):
        yr, yi, _, _ = _compute_yi_complex_numpy(
            z_map,
            yi_plan,
            g_b,
            n_ch,
            twojmax,
            mirror_row_sgn,
            half_weights,
        )
        return yr, yi
    y_r_ha: list[list[Any]] = [
        [utot_r[c][j][:, : j // 2 + 1, :] * 0.0 for j in range(twojmax + 1)]
        for c in range(n_ch)
    ]
    y_i_ha: list[list[Any]] = [
        [utot_r[c][j][:, : j // 2 + 1, :] * 0.0 for j in range(twojmax + 1)]
        for c in range(n_ch)
    ]

    for ja, ca, jb, cb, jc, targets in yi_plan:
        zr, zi = z_map[(ja, ca, jb, cb, jc)]
        for tc, tj, cols, coeffs in targets:
            w = coeffs[0] * g_b[:, cols[0]]
            for col_i, coeff_i in zip(cols[1:], coeffs[1:], strict=True):
                w = w + coeff_i * g_b[:, col_i]
            w3 = w[:, None, None]
            y_r_ha[tc][tj] = y_r_ha[tc][tj] + w3 * zr
            y_i_ha[tc][tj] = y_i_ha[tc][tj] + w3 * zi

    y_r_out: list[list[Any]] = []
    y_i_out: list[list[Any]] = []
    for c in range(n_ch):
        ch_r: list[Any] = []
        ch_i: list[Any] = []
        for j in range(twojmax + 1):
            fr, fi = _mirror_half_rows_to_folded_cols(
                y_r_ha[c][j],
                y_i_ha[c][j],
                j,
                mirror_row_sgn[j],
                half_weights[j],
                rev_rem[j],
                rev_col_src[j],
            )
            ch_r.append(fr)
            ch_i.append(fi)
        y_r_out.append(ch_r)
        y_i_out.append(ch_i)
    return y_r_out, y_i_out
